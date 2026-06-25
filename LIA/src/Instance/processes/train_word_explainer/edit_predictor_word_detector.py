from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.Framework.utils.logger import logger
from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor
from src.Instance.scripts.predict_edit_predictor import (
    aggregate_subtoken_predictions,
    build_masked_tokens_and_spans,
    encode_original_tokens,
    rebuild_sentence,
)


@dataclass(frozen=True)
class WordDetectionResult:
    sentence: str
    masked_sentence: str
    predictions: list[dict[str, Any]]
    mask_spans: list[dict[str, Any]]


class EditPredictorWordDetector:
    """Production wrapper for Edit Predictor token-classification inference.

    Loads the trained model once and exposes sentence-level detection via detect().
    Reuses the tokenization and aggregation logic from predict_edit_predictor.py
    without duplicating it.

    Args:
        model_dir: Directory containing the trained Edit Predictor checkpoint.
        text_processor: spaCy-based processor used to tokenize the input sentence.
        mask_threshold: Minimum M probability to flag a token as difficult (default 0.70).
        max_length: Maximum WordPiece sequence length accepted by the BERT model.
    """

    def __init__(
        self,
        model_dir: str | Path,
        text_processor: SpacyTextProcessor,
        mask_threshold: float = 0.70,
        max_length: int = 128,
    ) -> None:
        model_dir = Path(model_dir)
        self.text_processor = text_processor
        self.mask_threshold = mask_threshold
        self.max_length = max_length

        logger.info(f"EditPredictorWordDetector: Loading tokenizer from {model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)

        logger.info(f"EditPredictorWordDetector: Loading model from {model_dir}")
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
        self.model.eval()
        logger.info("EditPredictorWordDetector: Ready.")

    def detect(self, sentence: str) -> WordDetectionResult:
        """Run Edit Predictor inference on a single sentence.

        Args:
            sentence: Input sentence to classify token by token.

        Returns:
            WordDetectionResult with token predictions, the diagnostic masked sentence,
            and the collapsed mask spans ready for the explainer.
        """
        morphology = self.text_processor.analyze(sentence)
        original_tokens = list(morphology["tokens"])

        encoded = encode_original_tokens(
            tokenizer=self.tokenizer,
            tokens=original_tokens,
            max_length=self.max_length,
        )

        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                token_type_ids=encoded["token_type_ids"],
            )

        predictions = aggregate_subtoken_predictions(
            logits=outputs.logits.squeeze(0),
            token_spans=encoded["token_spans"],
            id2label=self.model.config.id2label,
        )

        masked_tokens, mask_spans = build_masked_tokens_and_spans(
            predictions=predictions,
            mask_threshold=self.mask_threshold,
        )

        return WordDetectionResult(
            sentence=sentence,
            masked_sentence=rebuild_sentence(masked_tokens),
            predictions=predictions,
            mask_spans=mask_spans,
        )
