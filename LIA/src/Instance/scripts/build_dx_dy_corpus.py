from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.Instance.processes.complexity.default_complexity_scorer import (
    DefaultComplexityScorerFactory,
)
from src.Framework.data_classes.entities.complexity import ComplexityResult
from src.Instance.processes.complexity.reader_profiles import (
    DYSLEXIA_SUPPORT_PROFILE,
)
from src.Framework.processes.corpus_builder.dx_dy_corpus_builder import (
    DxDyCorpusBuilder,
)
from src.Instance.processes.simplify.concrete_text_processor import (
    SpacyTextProcessor,
)
from src.Framework.utils.logger import logger

LEXICAL_DIR = Path("resources/lexical")
SENTENCE_SPLITS_DIR = Path("resources/corpus/sentence_splits")
SENTENCE_SPLITS_CSV = SENTENCE_SPLITS_DIR / "sentence_splits.csv"
OUTPUT_DIR = Path("resources/corpus/generated")

REQUIRED_COLUMNS = {
    "sentence",
    "source",
    "source_type",
    "document_id",
    "split",
}

DEFAULT_SIMPLE_SOURCE_TYPE = "tsv"
DEFAULT_COMPLEX_SOURCE_TYPE = "pdf"

READER_PROFILES = {
    "dyslexia": DYSLEXIA_SUPPORT_PROFILE,
}


def read_sentence_split_rows(
    input_csv: Path,
    split: str = "all",
) -> list[dict[str, str]]:
    """
    Read sentence records produced by build_sentence_split_dataset.py.

    This function assumes the CSV was already normalized, filtered, deduplicated, and split by SentenceSplitDatasetBuilder. It does not re-clean or re-split sentences.
    """
    if not input_csv.exists():
        raise FileNotFoundError(
            "Sentence split CSV not found.\n\n" f"Expected file: {input_csv}"
        )

    rows: list[dict[str, str]] = []

    with input_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {input_csv}")

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"CSV file is missing required columns: {sorted(missing_columns)}"
            )

        for row in reader:
            sentence = row.get("sentence", "")

            if not sentence:
                continue

            if split != "all" and row.get("split") != split:
                continue

            rows.append(row)

    return rows


def matches_source_patterns(
    row: dict[str, str],
    patterns: Sequence[str],
) -> bool:
    """
    Check whether a row matches any source pattern.

    Patterns are matched case-insensitively against both `source` and
    `document_id`, so values such as "machado", "adapt2kids", or
    "leg2kids_metrics" are accepted.
    """
    source = row.get("source", "").casefold()
    document_id = row.get("document_id", "").casefold()

    return any(
        pattern.casefold() in source or pattern.casefold() in document_id
        for pattern in patterns
    )


def split_rows(
    rows: Iterable[dict[str, str]],
    simple_sources: Sequence[str] = (),
    complex_sources: Sequence[str] = (),
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    Split sentence rows into candidate simple and candidate complex groups.

    If source patterns are provided through --simple-source or --complex-source,
    they are used. Otherwise, rows with the new `corpus` column are split by:

        corpus == "simple" -> candidate simple sentence
        corpus == "complex" -> candidate complex sentence

    For older CSVs without corpus metadata, the fallback convention is:

        source_type == "tsv" -> candidate simple sentence
        source_type == "pdf" -> candidate complex sentence
    """
    simple_rows: list[dict[str, str]] = []
    complex_rows: list[dict[str, str]] = []
    use_explicit_sources = bool(simple_sources or complex_sources)

    for row in rows:
        if use_explicit_sources:
            is_simple = matches_source_patterns(row, simple_sources)
            is_complex = matches_source_patterns(row, complex_sources)
        elif row.get("corpus"):
            corpus = row.get("corpus", "").casefold()
            is_simple = corpus == "simple"
            is_complex = corpus == "complex"
        else:
            source_type = row.get("source_type", "").casefold()
            is_simple = source_type == DEFAULT_SIMPLE_SOURCE_TYPE
            is_complex = source_type == DEFAULT_COMPLEX_SOURCE_TYPE

        if is_simple and is_complex:
            raise ValueError(
                "A sentence row matched both simple and complex source rules: " f"{row}"
            )

        if is_simple:
            simple_rows.append(row)
        elif is_complex:
            complex_rows.append(row)

    return simple_rows, complex_rows


def extract_sentences(rows: Iterable[dict[str, str]]) -> list[str]:
    """
    Extract sentence strings from already prepared sentence split rows.

    No additional normalization is applied here. Sentence cleaning belongs to
    SentenceSplitDatasetBuilder.
    """
    return [row["sentence"] for row in rows if row.get("sentence")]


def save_sentences(path: Path, sentences: Iterable[str]) -> None:
    """Save one sentence per line."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for sentence in sentences:
            file.write(sentence + "\n")


def save_analyses_csv(path: Path, analyses: Iterable[ComplexityResult]) -> None:
    """Save sentence-level complexity analyses as CSV."""
    analyses = list(analyses)
    path.parent.mkdir(parents=True, exist_ok=True)

    feature_names = sorted(
        {
            feature_name
            for analysis in analyses
            for feature_name in analysis.feature_scores.keys()
        }
    )

    fieldnames = [
        "sentence",
        "score",
        "level",
        "reader_profile",
        *feature_names,
    ]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for analysis in analyses:
            row = {
                "sentence": analysis.sentence,
                "score": f"{analysis.score:.6f}",
                "level": analysis.level.value if analysis.level is not None else "",
                "reader_profile": analysis.reader_profile,
            }

            for feature_name in feature_names:
                row[feature_name] = (
                    f"{analysis.feature_scores.get(feature_name, 0.0):.6f}"
                )

            writer.writerow(row)


def save_outputs(
    output_dir: Path,
    result,
    simple_candidates: list[str],
    complex_candidates: list[str],
    save_candidates: bool,
) -> None:
    """Save Dx/Dy corpus files and optional candidate-source files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    save_sentences(output_dir / "dy_pt.txt", result.dy_pt)
    save_sentences(output_dir / "dx_pt.txt", result.dx_pt)

    save_sentences(
        output_dir / "discarded_from_simple_source.txt",
        result.discarded_from_simple_source,
    )
    save_sentences(
        output_dir / "discarded_from_complex_source.txt",
        result.discarded_from_complex_source,
    )

    save_analyses_csv(
        output_dir / "simple_source_analyses.csv",
        result.simple_source_analyses,
    )
    save_analyses_csv(
        output_dir / "complex_source_analyses.csv",
        result.complex_source_analyses,
    )

    if save_candidates:
        save_sentences(output_dir / "simple_source_candidates.txt", simple_candidates)
        save_sentences(output_dir / "complex_source_candidates.txt", complex_candidates)


def build_output_dir(
    base_output_dir: Path,
    reader_profile_name: str,
    split: str,
) -> Path:
    """Build the output directory for this scoring run."""
    output_dir = base_output_dir / reader_profile_name

    if split != "all":
        output_dir = output_dir / split

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Dx/Dy Portuguese corpus from the canonical "
            "sentence_splits.csv generated by build_sentence_split_dataset.py."
        )
    )

    parser.add_argument(
        "--input-csv",
        type=Path,
        default=SENTENCE_SPLITS_CSV,
        help=(
            "CSV generated by build_sentence_split_dataset.py. "
            "Default: configured by SENTENCE_SPLITS_CSV."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where generated Dx/Dy corpus files will be saved.",
    )

    parser.add_argument(
        "--reader-profile",
        choices=sorted(READER_PROFILES.keys()),
        default="dyslexia",
        help="Reader profile used to score and classify sentences.",
    )

    parser.add_argument(
        "--split",
        choices=["all", "train", "validation", "test"],
        default="all",
        help="Which split from sentence_splits.csv should be scored.",
    )

    parser.add_argument(
        "--simple-source",
        action="append",
        default=[],
        help=(
            "Optional source pattern treated as candidate simple source. "
            "Can be repeated. If omitted, source_type='tsv' is used."
        ),
    )

    parser.add_argument(
        "--complex-source",
        action="append",
        default=[],
        help=(
            "Optional source pattern treated as candidate complex source. "
            "Can be repeated. If omitted, source_type='pdf' is used."
        ),
    )

    parser.add_argument(
        "--save-candidates",
        action="store_true",
        help="Also save candidate simple and complex sentences before score filtering.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reader_profile = READER_PROFILES[args.reader_profile]

    logger.info(f"Reading sentence split dataset from: {args.input_csv}")

    rows = read_sentence_split_rows(
        input_csv=args.input_csv,
        split=args.split,
    )

    simple_rows, complex_rows = split_rows(
        rows=rows,
        simple_sources=args.simple_source,
        complex_sources=args.complex_source,
    )

    simple_sentences = extract_sentences(simple_rows)
    complex_sentences = extract_sentences(complex_rows)

    if not simple_sentences:
        raise ValueError(
            "No candidate simple sentences found. "
            "Expected source_type='tsv' or pass --simple-source explicitly."
        )

    if not complex_sentences:
        raise ValueError(
            "No candidate complex sentences found. "
            "Expected source_type='pdf' or pass --complex-source explicitly."
        )

    logger.info(f"Split used: {args.split}")
    logger.info(f"Candidate simple sentences: {len(simple_sentences)}")
    logger.info(f"Candidate complex sentences: {len(complex_sentences)}")

    logger.info("Building complexity scorer.")
    text_processor = SpacyTextProcessor()
    scorer = DefaultComplexityScorerFactory(
        text_processor=text_processor,
        reader_profile=reader_profile,
        lexical_dir=LEXICAL_DIR,
        level_thresholds=None,
    ).build()

    logger.info("Building Dx/Dy corpus.")
    builder = DxDyCorpusBuilder(
        scorer=scorer,
        reader_profile=reader_profile,
    )

    result = builder.build(
        simple_source_sentences=simple_sentences,
        complex_source_sentences=complex_sentences,
    )

    output_dir = build_output_dir(
        base_output_dir=args.output_dir,
        reader_profile_name=reader_profile.name,
        split=args.split,
    )

    save_outputs(
        output_dir=output_dir,
        result=result,
        simple_candidates=simple_sentences,
        complex_candidates=complex_sentences,
        save_candidates=args.save_candidates,
    )

    logger.info("Dx/Dy corpus built.")
    logger.info(f"Reader profile: {reader_profile.name}")
    logger.info(f"Simple threshold: {reader_profile.simple_threshold}")
    logger.info(f"Complex threshold: {reader_profile.complex_threshold}")
    logger.info(f"Dy_pt easy sentences: {len(result.dy_pt)}")
    logger.info(f"Dx_pt difficult sentences: {len(result.dx_pt)}")
    logger.info(
        f"Discarded from simple source: {len(result.discarded_from_simple_source)}"
    )
    logger.info(
        f"Discarded from complex source: {len(result.discarded_from_complex_source)}"
    )
    logger.info(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()

"""
Examples
--------

1. Build the general Dx/Dy corpus from the canonical sentence split dataset:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --reader-profile dyslexia `
  --save-candidates

2. Build the dyslexia-support Dx/Dy corpus:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --reader-profile dyslexia `
  --save-candidates

3. Build only from the training split:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --split train `
  --reader-profile dyslexia

4. Test with sentence_splits_temp.csv:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --input-csv resources/corpus/sentence_splits/sentence_splits_temp.csv `
  --output-dir resources/corpus/generated_temp `
  --reader-profile dyslexia `
  --save-candidates

5. Test only from the training split of sentence_splits_temp.csv:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --input-csv resources/corpus/sentence_splits/sentence_splits_temp.csv `
  --output-dir resources/corpus/generated_temp `
  --split train `
  --reader-profile dyslexia `
  --save-candidates 

6. Override source role inference explicitly:

python -m LIA.src.Instance.scripts.build_dx_dy_corpus `
  --simple-source adapt2kids `
  --simple-source adole-sendo `
  --simple-source leg2kids `
  --complex-source machado `
  --reader-profile dyslexia
"""
