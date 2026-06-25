from __future__ import annotations

import argparse
from pathlib import Path

from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor
from src.Instance.processes.train_word_explainer.edit_predictor_dataset_builder import (
    EditPredictorDatasetBuilder,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(
        description="Build token-level K/M dataset for Edit Predictor training."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Raw pseudo-label JSONL with sentence and complex_words.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL with sentence, tokens, labels and label_ids.",
    )

    parser.add_argument(
        "--spacy-model",
        type=str,
        default="pt_core_news_lg",
        help="spaCy Portuguese model used for tokenization.",
    )

    return parser.parse_args()


def main() -> None:
    """Build the Edit Predictor token-level dataset."""
    args = parse_args()

    text_processor = SpacyTextProcessor(model_name=args.spacy_model)
    builder = EditPredictorDatasetBuilder(text_processor=text_processor)

    records = builder.build_from_pseudo_labels(
        input_path=args.input,
        output_path=args.output,
    )

    total_tokens = sum(len(record.tokens) for record in records)
    masked_tokens = sum(
        1 for record in records for label in record.labels if label == "M"
    )

    print(f"Saved Edit Predictor dataset to: {args.output}")
    print(f"Records: {len(records)}")
    print(f"Tokens: {total_tokens}")
    print(f"Masked tokens: {masked_tokens}")

    if total_tokens:
        print(f"Masked ratio: {masked_tokens / total_tokens:.4f}")


if __name__ == "__main__":
    main()
