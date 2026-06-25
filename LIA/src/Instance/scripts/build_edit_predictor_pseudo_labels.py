from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.Instance.processes.shared.concrete_llm_model import GroqLLM
from src.Instance.processes.train_word_explainer.llm_difficult_word_labeler import (
    LLMDifficultWordLabeler,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(
        description="Build raw LLM pseudo-labels for Edit Predictor training."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="TXT file with one complex sentence per line.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL file with sentence and complex_words.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of sentences to label.",
    )

    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional delay between LLM requests.",
    )

    return parser.parse_args()


def read_sentences(path: Path, limit: int | None = None) -> list[str]:
    """Read one sentence per line from a TXT file.

    Args:
        path: Input TXT path.
        limit: Optional maximum number of sentences.

    Returns:
        List of non-empty sentences.

    Raises:
        FileNotFoundError: If the input file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input sentence file not found: {path}")

    sentences: list[str] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            sentence = line.strip()

            if not sentence:
                continue

            sentences.append(sentence)

            if limit is not None and len(sentences) >= limit:
                break

    return sentences


def main() -> None:
    """Generate raw difficult-word pseudo-labels using Groq."""
    args = parse_args()

    sentences = read_sentences(args.input, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    labeler = LLMDifficultWordLabeler(llm=GroqLLM())

    written = 0
    failed = 0

    with args.output.open("w", encoding="utf-8") as outfile:
        for index, sentence in enumerate(sentences, start=1):
            try:
                label = labeler.label_sentence(sentence)
                outfile.write(
                    json.dumps(
                        {
                            "sentence": label.sentence,
                            "complex_words": label.complex_words,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                outfile.flush()
                written += 1
                print(
                    f"[{index}/{len(sentences)}] OK "
                    f"complex_words={label.complex_words}"
                )

            except Exception as exc:
                failed += 1
                print(f"[{index}/{len(sentences)}] FAILED: {exc}")

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    print(f"Saved pseudo-labels to: {args.output}")
    print(f"Written: {written}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
