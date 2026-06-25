from __future__ import annotations

import argparse
from pathlib import Path

from src.Instance.processes.lexical.builders.concreteness_lexicon_builder import (
    ConcretenessLexiconBuilder,
    ConcretenessLexiconBuilderConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a standardized concreteness lexicon."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("LIA/resources/lexical/raw/janczura_concreteness_raw.csv"),
        help="Path to the raw concreteness CSV file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("LIA/resources/lexical/concreteness_janczura.csv"),
        help="Output CSV path.",
    )

    parser.add_argument(
        "--word-column",
        type=str,
        default="palavra",
        help="Column containing the word or lemma.",
    )

    parser.add_argument(
        "--mean-column",
        type=str,
        default="m",
        help="Column containing the mean concreteness score.",
    )

    parser.add_argument(
        "--sd-column",
        type=str,
        default="dp",
        help="Column containing the standard deviation.",
    )

    parser.add_argument(
        "--concrete-threshold",
        type=float,
        default=4.47,
        help="Minimum mean score used to classify a word as concrete.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = ConcretenessLexiconBuilderConfig(
        word_column=args.word_column,
        mean_column=args.mean_column,
        sd_column=args.sd_column,
        concrete_threshold=args.concrete_threshold,
    )

    builder = ConcretenessLexiconBuilder(config=config)

    builder.build(
        input_path=args.input,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

# How to run:
# python -m LIA.scripts.build_concreteness_lexicon `
#   --input LIA/resources/lexical/raw/janczura_concreteness_raw.csv `
#   --output LIA/resources/lexical/concreteness_janczura.csv
