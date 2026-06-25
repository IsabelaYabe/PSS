from __future__ import annotations

import re
import unicodedata

from src.Framework.processes.train_word_explainer.edit_predictor_data import (
    EditPredictorLabel,
)

_WORD_PATTERN = re.compile(r"[A-Za-zÀ-ÿ0-9]+")


def normalize_for_alignment(text: str) -> str:
    """Normalize text for token/word alignment.

    The normalization is intentionally lossy: it lowercases, removes accents,
    and keeps only alphanumeric word chunks. This improves matching when the LLM
    returns a slightly normalized form of the original word.

    Args:
        text: Raw token, word, or expression.

    Returns:
        Normalized text used for alignment.
    """
    text = unicodedata.normalize("NFD", str(text).casefold())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    chunks = _WORD_PATTERN.findall(text)
    return " ".join(chunks)


def split_expression_for_alignment(text: str) -> list[str]:
    """Split a word or expression into normalized alignment units.

    Args:
        text: Word or multiword expression.

    Returns:
        List of normalized word units. Empty units are removed.
    """
    normalized = normalize_for_alignment(text)
    return [part for part in normalized.split(" ") if part]


def align_complex_words_to_tokens(
    tokens: list[str],
    complex_words: list[str],
) -> list[EditPredictorLabel]:
    """Align difficult words or expressions with sentence tokens.

    Args:
        tokens: Token sequence extracted from the original sentence.
        complex_words: Difficult words or expressions predicted by a labeler.

    Returns:
        Token-level labels where `M` means mask and `K` means keep.
    """
    labels: list[EditPredictorLabel] = ["K" for _ in tokens]

    normalized_tokens = [normalize_for_alignment(token) for token in tokens]

    complex_spans = [split_expression_for_alignment(word) for word in complex_words]
    complex_spans = [span for span in complex_spans if span]

    for span in complex_spans:
        _mark_span_matches(
            normalized_tokens=normalized_tokens,
            span=span,
            labels=labels,
        )

    return labels


def _mark_span_matches(
    normalized_tokens: list[str],
    span: list[str],
    labels: list[EditPredictorLabel],
) -> None:
    """Mark all token spans matching a complex expression as mask labels.

    Args:
        normalized_tokens: Normalized token sequence.
        span: Normalized difficult word or expression.
        labels: Mutable label sequence to update in place.
    """
    span_length = len(span)

    if span_length == 1:
        target = span[0]

        for index, token in enumerate(normalized_tokens):
            if token == target:
                labels[index] = "M"

        return

    for start in range(0, len(normalized_tokens) - span_length + 1):
        candidate = normalized_tokens[start : start + span_length]

        if candidate == span:
            for index in range(start, start + span_length):
                labels[index] = "M"
