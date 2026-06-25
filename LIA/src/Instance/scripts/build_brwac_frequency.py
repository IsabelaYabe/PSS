from __future__ import annotations

import argparse
from pathlib import Path

from src.Instance.processes.lexical.builders import (
    BrwacFrequencyBuilder,
    BrwacFrequencyBuilderConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a lemma frequency dictionary from BrWaC."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to brwac.vert.gz.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("resources/lexical/brwac_frequency.csv"),
        help="Output CSV path.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="pt_core_news_lg",
        help="spaCy Portuguese model.",
    )

    parser.add_argument(
        "--max-sentences",
        type=int,
        default=None,
        help="Limit sentences for testing. Use None for full corpus.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="spaCy batch size.",
    )

    parser.add_argument(
        "--only-content-words",
        action="store_true",
        help="Count only NOUN, PROPN, VERB, ADJ, ADV.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = BrwacFrequencyBuilderConfig(
        model_name=args.model,
        max_sentences=args.max_sentences,
        batch_size=args.batch_size,
        only_content_words=args.only_content_words,
    )

    builder = BrwacFrequencyBuilder(config=config)

    builder.build(
        input_path=args.input,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

"""
Use this script to build a lemma frequency dictionary from a BrWaC `.vert.gz` corpus file.

Example usage:
  python -m LIA.src.Instance.scripts.build_brwac_frequency `
    --input resources/lexical/raw/brwac.vert.gz `
    --output resources/lexical/brwac_frequency_sample_teste_100.csv `
    --max-sentences 100 `
    --only-content-words
"""
