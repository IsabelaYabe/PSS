from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EditPredictorLabel = Literal["K", "M"]

EDIT_LABEL2ID: dict[EditPredictorLabel, int] = {
    "K": 0,
    "M": 1,
}

EDIT_ID2LABEL: dict[int, EditPredictorLabel] = {
    0: "K",
    1: "M",
}


@dataclass(frozen=True)
class DifficultWordLabel:
    """Stores difficult lexical items predicted for one sentence.

    Args:
        sentence: Original sentence analyzed by the labeler.
        complex_words: Words or expressions considered lexically difficult.
    """

    sentence: str
    complex_words: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and normalize the difficult-word label record."""
        if not self.sentence.strip():
            raise ValueError("DifficultWordLabel requires a non-empty sentence.")

        cleaned_words = [
            str(word).strip() for word in self.complex_words if str(word).strip()
        ]

        object.__setattr__(self, "sentence", self.sentence.strip())
        object.__setattr__(self, "complex_words", cleaned_words)


@dataclass(frozen=True)
class EditPredictorRecord:
    """Stores one token-level training record for the Edit Predictor.

    The Edit Predictor learns whether each token should be kept or masked.

    Args:
        sentence: Original sentence.
        tokens: Token sequence extracted from the sentence.
        labels: Token-level labels aligned with `tokens`.
        complex_words: Source difficult words used to derive the labels.

    Raises:
        ValueError: If `tokens` and `labels` have different lengths, if the
            token list is empty, or if an unsupported label is present.
    """

    sentence: str
    tokens: list[str]
    labels: list[EditPredictorLabel]
    complex_words: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the token-level training record."""
        if not self.sentence.strip():
            raise ValueError("EditPredictorRecord requires a non-empty sentence.")

        if not self.tokens:
            raise ValueError("EditPredictorRecord requires at least one token.")

        if len(self.tokens) != len(self.labels):
            raise ValueError(
                "EditPredictorRecord requires tokens and labels with the same length."
            )

        unsupported_labels = [
            label for label in self.labels if label not in EDIT_LABEL2ID
        ]

        if unsupported_labels:
            raise ValueError(f"Unsupported edit labels: {unsupported_labels}")

    @property
    def label_ids(self) -> list[int]:
        """Return numeric label ids aligned with `tokens`.

        Returns:
            List of integer label ids using `EDIT_LABEL2ID`.
        """
        return [EDIT_LABEL2ID[label] for label in self.labels]

    def to_dict(self) -> dict:
        """Serialize the record to a JSON-compatible dictionary.

        Returns:
            Dictionary with sentence, tokens, labels, label_ids and complex_words.
        """
        return {
            "sentence": self.sentence,
            "tokens": self.tokens,
            "labels": self.labels,
            "label_ids": self.label_ids,
            "complex_words": self.complex_words,
        }
