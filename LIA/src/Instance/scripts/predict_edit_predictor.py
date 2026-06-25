from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run word-level inference with a trained Edit Predictor model."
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
        help="Sentence to classify token by token.",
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
        help="Minimum M probability required to replace a token with [MASK].",
    )

    return parser.parse_args()


def main() -> None:
    """Load the trained Edit Predictor and print word-level K/M predictions."""
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        use_fast=False,
    )

    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.eval()

    text_processor = SpacyTextProcessor(model_name=args.spacy_model)
    morphology = text_processor.analyze(args.sentence)
    text_processor._validate_morphology(morphology)

    original_tokens = list(morphology["tokens"])

    encoded = encode_original_tokens(
        tokenizer=tokenizer,
        tokens=original_tokens,
        max_length=args.max_length,
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            token_type_ids=encoded["token_type_ids"],
        )

    predictions = aggregate_subtoken_predictions(
        logits=outputs.logits.squeeze(0),
        token_spans=encoded["token_spans"],
        id2label=model.config.id2label,
    )

    masked_tokens, mask_spans = build_masked_tokens_and_spans(
        predictions=predictions,
        mask_threshold=args.mask_threshold,
    )

    print_predictions(
        predictions=predictions,
        mask_threshold=args.mask_threshold,
    )

    masked_sentence = rebuild_sentence(masked_tokens)

    print()
    print(f"Masked sentence: {masked_sentence}")

    print()
    print_mask_spans(mask_spans)


def encode_original_tokens(
    tokenizer: Any,
    tokens: list[str],
    max_length: int,
) -> dict[str, Any]:
    """Encode original spaCy tokens into BERT WordPieces.

    This function preserves the mapping between each original token and the
    WordPiece positions generated from it.

    Args:
        tokenizer: Hugging Face tokenizer.
        tokens: Original sentence tokens extracted by spaCy.
        max_length: Maximum WordPiece sequence length.

    Returns:
        Dictionary containing input tensors and token-to-subtoken spans.
    """
    wordpiece_tokens: list[str] = [tokenizer.cls_token or "[CLS]"]
    token_spans: list[dict[str, Any]] = []

    for token in tokens:
        subtokens = tokenizer.tokenize(token)

        if not subtokens:
            continue

        start = len(wordpiece_tokens)
        wordpiece_tokens.extend(subtokens)
        end = len(wordpiece_tokens)

        token_spans.append(
            {
                "token": token,
                "start": start,
                "end": end,
                "subtokens": subtokens,
            }
        )

    wordpiece_tokens.append(tokenizer.sep_token or "[SEP]")

    if len(wordpiece_tokens) > max_length:
        wordpiece_tokens = wordpiece_tokens[:max_length]
        wordpiece_tokens[-1] = tokenizer.sep_token or "[SEP]"

        token_spans = [span for span in token_spans if span["end"] < max_length]

    input_ids = tokenizer.convert_tokens_to_ids(wordpiece_tokens)
    attention_mask = [1] * len(input_ids)
    token_type_ids = [0] * len(input_ids)

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        "token_type_ids": torch.tensor([token_type_ids], dtype=torch.long),
        "token_spans": token_spans,
        "wordpiece_tokens": wordpiece_tokens,
    }


def aggregate_subtoken_predictions(
    logits: torch.Tensor,
    token_spans: list[dict[str, Any]],
    id2label: dict,
) -> list[dict[str, Any]]:
    """Aggregate WordPiece predictions back to original tokens.

    Each original token may correspond to multiple WordPieces. This function
    averages the logits across all subtokens and predicts one final K/M label
    per original token.

    Args:
        logits: Model logits with shape [sequence_length, num_labels].
        token_spans: Mapping from original tokens to WordPiece spans.
        id2label: Model id-to-label mapping.

    Returns:
        List of word-level prediction dictionaries.
    """
    predictions: list[dict[str, Any]] = []

    for span in token_spans:
        subtoken_logits = logits[span["start"] : span["end"]]
        mean_logits = subtoken_logits.mean(dim=0)
        probabilities = torch.softmax(mean_logits, dim=-1)

        label_id = int(torch.argmax(probabilities).item())
        label = resolve_label(id2label, label_id)

        mask_probability = get_label_probability(
            probabilities=probabilities,
            id2label=id2label,
            target_label="M",
        )

        predictions.append(
            {
                "token": span["token"],
                "label": label,
                "mask_probability": mask_probability,
                "subtokens": span["subtokens"],
            }
        )

    return predictions


def build_masked_tokens_and_spans(
    predictions: list[dict[str, Any]],
    mask_threshold: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build a masked token sequence and collapse consecutive masks.

    Consecutive tokens whose M probability is greater than or equal to the
    threshold are represented by a single [MASK]. The removed original tokens are
    stored as mask spans so the filling module can later recover the original
    difficult phrase.

    Args:
        predictions: Word-level prediction dictionaries generated by the Edit
            Predictor.
        mask_threshold: Minimum M probability required to mask a token.

    Returns:
        Tuple containing:
            - token sequence with collapsed [MASK] markers;
            - list of mask span dictionaries.
    """
    masked_tokens: list[str] = []
    mask_spans: list[dict[str, Any]] = []

    active_span: dict[str, Any] | None = None

    for prediction_index, prediction in enumerate(predictions):
        token = str(prediction["token"])
        mask_probability = float(prediction["mask_probability"])
        should_mask = mask_probability >= mask_threshold

        if should_mask:
            if active_span is None:
                masked_tokens.append("[MASK]")

                active_span = {
                    "mask_index": len(mask_spans),
                    "start_prediction_index": prediction_index,
                    "end_prediction_index": prediction_index,
                    "original_tokens": [],
                    "token_probabilities": [],
                }

                mask_spans.append(active_span)

            active_span["original_tokens"].append(token)
            active_span["token_probabilities"].append(mask_probability)
            active_span["end_prediction_index"] = prediction_index
            continue

        active_span = None
        masked_tokens.append(token)

    for span in mask_spans:
        probabilities = span["token_probabilities"]
        original_tokens = span["original_tokens"]

        span["original_text"] = rebuild_sentence(original_tokens)
        span["mean_mask_probability"] = (
            sum(probabilities) / len(probabilities) if probabilities else 0.0
        )
        span["max_mask_probability"] = max(probabilities) if probabilities else 0.0

    return masked_tokens, mask_spans


def print_mask_spans(mask_spans: list[dict[str, Any]]) -> None:
    """Print collapsed mask spans.

    Args:
        mask_spans: List of mask span dictionaries generated by
            build_masked_tokens_and_spans.
    """
    if not mask_spans:
        print("Mask spans: none")
        return

    print("Mask spans:")

    for span in mask_spans:
        print(
            f"[MASK {span['mask_index']}]\t"
            f"original='{span['original_text']}'\t"
            f"mean_M_prob={span['mean_mask_probability']:.4f}\t"
            f"max_M_prob={span['max_mask_probability']:.4f}"
        )


def print_predictions(
    predictions: list[dict[str, Any]],
    mask_threshold: float,
) -> None:
    """Print word-level Edit Predictor decisions.

    Args:
        predictions: Word-level prediction dictionaries.
        mask_threshold: Minimum M probability required to mask a token.
    """
    for prediction in predictions:
        token = prediction["token"]
        label = prediction["label"]
        mask_probability = float(prediction["mask_probability"])
        decision = "MASK" if mask_probability >= mask_threshold else "KEEP"

        print(
            f"{token}\t"
            f"{label}\t"
            f"M_prob={mask_probability:.4f}\t"
            f"decision={decision}"
        )


def resolve_label(id2label: dict, label_id: int) -> str:
    """Resolve a numeric label id into its string label.

    Args:
        id2label: Model id-to-label mapping.
        label_id: Numeric label id.

    Returns:
        Label string.
    """
    return str(
        id2label.get(
            label_id,
            id2label.get(str(label_id), label_id),
        )
    )


def get_label_probability(
    probabilities: torch.Tensor,
    id2label: dict,
    target_label: str,
) -> float:
    """Get the probability assigned to a specific label.

    Args:
        probabilities: Probability tensor over labels.
        id2label: Model id-to-label mapping.
        target_label: Label to search for.

    Returns:
        Probability assigned to the target label, or 0.0 if absent.
    """
    for label_id in range(probabilities.shape[0]):
        label = resolve_label(id2label, label_id)

        if label == target_label:
            return float(probabilities[label_id].item())

    return 0.0


def rebuild_sentence(tokens: list[str]) -> str:
    """Rebuild a readable sentence from tokenized words.

    Args:
        tokens: Token sequence with original tokens or [MASK].

    Returns:
        Reconstructed sentence string.
    """
    sentence = " ".join(tokens)

    sentence = sentence.replace(" ,", ",")
    sentence = sentence.replace(" .", ".")
    sentence = sentence.replace(" !", "!")
    sentence = sentence.replace(" ?", "?")
    sentence = sentence.replace(" ;", ";")
    sentence = sentence.replace(" :", ":")
    sentence = sentence.replace("( ", "(")
    sentence = sentence.replace(" )", ")")
    sentence = sentence.replace(" `` ", ' "')
    sentence = sentence.replace(" ''", '"')

    return sentence


if __name__ == "__main__":
    main()
