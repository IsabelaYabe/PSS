from __future__ import annotations

import argparse
from pathlib import Path

from src.Framework.processes.dataset.scored_sentence_dataset_builder import (
    ScoredSentenceDatasetBuilder,
)
from src.Framework.processes.dataset.sentence_split_dataset_builder import (
    SentenceNormalizer,
    SentenceSplitDatasetBuilder,
    TsvSentenceExtractor,
)
from src.Instance.processes.simplify.concrete_text_extractor import (
    TextExtractor,
)
from src.Framework.utils.logger import logger
from src.Instance.processes.complexity.default_complexity_scorer import (
    DefaultComplexityScorerFactory,
)
from src.Instance.processes.complexity.reader_profiles import (
    DYSLEXIA_SUPPORT_PROFILE,
)
from src.Instance.processes.simplify.concrete_text_processor import (
    SpacyTextProcessor,
)

LEXICAL_DIR = Path("resources/lexical")
OUTPUT_DIR = Path("resources/corpus/scored_sentence_dataset")

READER_PROFILES = {
    "dyslexia": DYSLEXIA_SUPPORT_PROFILE,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a scored sentence dataset: split first, score sentences, "
            "then label bottom/top percentiles as simple/complex."
        )
    )

    parser.add_argument(
        "--complex-corpus-file",
        action="append",
        type=Path,
        required=True,
        help="Complex corpus source file. Can be repeated. Supported: PDF, CSV, TSV.",
    )

    parser.add_argument(
        "--simple-corpus-file",
        action="append",
        type=Path,
        required=True,
        help="Simple corpus source file. Can be repeated. Supported: PDF, CSV, TSV.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where the scored dataset will be saved.",
    )

    parser.add_argument(
        "--reader-profile",
        choices=sorted(READER_PROFILES.keys()),
        default="dyslexia",
        help="Reader profile. Its thresholds are interpreted as percentiles.",
    )

    parser.add_argument(
        "--label-scope",
        choices=["split", "all"],
        default="split",
        help=(
            "Use 'split' to rank/label inside train, validation, and test separately. "
            "Use 'all' to rank/label the entire dataset at once."
        ),
    )

    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--text-column", type=str, default="text")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reader_profile = READER_PROFILES[args.reader_profile]

    logger.info("Building sentence split dataset.")
    sentence_split_builder = SentenceSplitDatasetBuilder(
        pdf_extractor=TextExtractor(),
        delimited_extractor=TsvSentenceExtractor(text_column=args.text_column),
        normalizer=SentenceNormalizer(
            min_words=args.min_words,
            max_words=args.max_words,
        ),
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
    )

    logger.info("Building complexity scorer.")
    text_processor = SpacyTextProcessor()
    scorer = DefaultComplexityScorerFactory(
        text_processor=text_processor,
        reader_profile=reader_profile,
        lexical_dir=LEXICAL_DIR,
    ).build()

    logger.info("Scoring and labeling sentence dataset.")
    builder = ScoredSentenceDatasetBuilder(
        sentence_split_builder=sentence_split_builder,
        scorer=scorer,
        reader_profile=reader_profile,
        label_scope=args.label_scope,
    )

    dataset = builder.build(
        complex_corpus_files=args.complex_corpus_file,
        simple_corpus_files=args.simple_corpus_file,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset.save_csv(args.output_dir / "scored_sentence_dataset.csv")
    threshold_csv_path = dataset.save_threshold_summaries_csv(
        args.output_dir / "threshold_score_summary.csv"
    )
    dataset.save_label_txts(args.output_dir)

    logger.info(f"Saved scored CSV to: {csv_path}")
    logger.info(f"Saved threshold score summary CSV to: {threshold_csv_path}")
    logger.info(f"Train records: {len(dataset.train)}")
    logger.info(f"Validation records: {len(dataset.validation)}")
    logger.info(f"Test records: {len(dataset.test)}")
    logger.info(f"Simple records: {len(dataset.simple_records)}")
    logger.info(f"Complex records: {len(dataset.complex_records)}")

    for summary in dataset.threshold_summaries:
        logger.info(
            "Threshold score summary "
            f"[{summary.scope}/{summary.split}]: "
            f"simple_max_score={summary.simple_max_score}, "
            f"complex_min_score={summary.complex_min_score}, "
            f"n={summary.n_records}"
        )


if __name__ == "__main__":
    main()
