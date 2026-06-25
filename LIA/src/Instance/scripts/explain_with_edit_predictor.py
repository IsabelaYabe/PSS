from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.Instance.processes.shared.concrete_llm_model import GroqLLM
from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor
from src.Instance.processes.train_word_explainer.difficulty_aware_explainer import (
    DifficultyAwareExplainer,
)
from src.Instance.scripts.predict_edit_predictor import (
    aggregate_subtoken_predictions,
    build_masked_tokens_and_spans,
    encode_original_tokens,
    print_predictions,
    rebuild_sentence,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Explain difficult words detected by the Edit Predictor."
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing the trained Edit Predictor model.",
    )

    parser.add_argument(
        "--sentence",
        type=str,
        required=True,
        help="Sentence whose difficult words should be explained.",
    )

    parser.add_argument(
        "--spacy-model",
        type=str,
        default="pt_core_news_lg",
        help="spaCy model used to recover original sentence tokens.",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum BERT WordPiece sequence length.",
    )

    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.70,
        help="Minimum M probability required to explain a token span.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the final result as JSON.",
    )

    return parser.parse_args()


def main() -> None:
    """Detect difficult spans and generate contextual explanations."""
    args = parse_args()

    predictions = predict_word_labels(
        model_dir=args.model_dir,
        sentence=args.sentence,
        spacy_model=args.spacy_model,
        max_length=args.max_length,
    )

    masked_tokens, mask_spans = build_masked_tokens_and_spans(
        predictions=predictions,
        mask_threshold=args.mask_threshold,
    )

    masked_sentence = rebuild_sentence(masked_tokens)

    explainer = DifficultyAwareExplainer(llm=GroqLLM())
    result = explainer.explain(
        sentence=args.sentence,
        masked_sentence=masked_sentence,
        mask_spans=mask_spans,
    )

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return

    print_predictions(
        predictions=predictions,
        mask_threshold=args.mask_threshold,
    )

    print()
    print(f"Original sentence: {args.sentence}")
    print(f"Masked sentence:   {masked_sentence}")

    print()
    print("Explanations:")

    if not result.explanations:
        print("none")
        return

    for explanation in result.explanations:
        print(
            f"[MASK {explanation.mask_index}] "
            f"{explanation.word}: {explanation.explanation}"
        )


def predict_word_labels(
    model_dir: Path,
    sentence: str,
    spacy_model: str,
    max_length: int,
) -> list[dict]:
    """Predict K/M labels and M probabilities for original sentence tokens.

    Args:
        model_dir: Directory containing the trained Edit Predictor.
        sentence: Sentence to analyze.
        spacy_model: spaCy model name.
        max_length: Maximum BERT WordPiece sequence length.

    Returns:
        List of word-level prediction dictionaries.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        use_fast=False,
    )

    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()

    text_processor = SpacyTextProcessor(model_name=spacy_model)
    morphology = text_processor.analyze(sentence)
    text_processor._validate_morphology(morphology)

    tokens = list(morphology["tokens"])

    encoded = encode_original_tokens(
        tokenizer=tokenizer,
        tokens=tokens,
        max_length=max_length,
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            token_type_ids=encoded["token_type_ids"],
        )

    return aggregate_subtoken_predictions(
        logits=outputs.logits.squeeze(0),
        token_spans=encoded["token_spans"],
        id2label=model.config.id2label,
    )


if __name__ == "__main__":
    main()
