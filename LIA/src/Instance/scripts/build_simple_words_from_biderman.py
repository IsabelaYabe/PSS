from __future__ import annotations

import argparse
from pathlib import Path

from src.Instance.processes.lexical.builders import (
    BidermanSimpleWordsBuilder,
    BidermanSimpleWordsBuilderConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build simple word lists from Biderman's dictionary."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("resources/lexical/raw/list_biderman.txt"),
        help="Path to the raw Biderman word list.",
    )

    parser.add_argument(
        "--words-output",
        type=Path,
        default=Path("resources/lexical/simple_words_biderman.txt"),
        help="Output path for simple single words.",
    )

    parser.add_argument(
        "--expressions-output",
        type=Path,
        default=Path("resources/lexical/simple_expressions_biderman.txt"),
        help="Output path for simple expressions.",
    )

    parser.add_argument(
        "--encoding",
        type=str,
        default="utf-8",
        help="Input file encoding.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = BidermanSimpleWordsBuilderConfig(
        input_encoding=args.encoding,
    )

    builder = BidermanSimpleWordsBuilder(config=config)

    result = builder.build(
        input_path=args.input,
        words_output_path=args.words_output,
        expressions_output_path=args.expressions_output,
    )

    print(f"Saved {result.n_simple_words} simple words to {args.words_output}")
    print(
        f"Saved {result.n_simple_expressions} simple expressions to "
        f"{args.expressions_output}"
    )


if __name__ == "__main__":
    main()

# How to run:
# python -m LIA.src.Instance.scripts.build_simple_words_from_biderman `
# --input resources/lexical/raw/list_biderman.txt `
# --words-output resources/lexical/simple_words_biderman.txt `
# --expressions-output resources/lexical/simple_expressions_biderman.txt
