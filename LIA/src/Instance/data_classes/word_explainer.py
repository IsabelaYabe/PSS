from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FillingSubstitution:
    """Stores one lexical replacement proposed for a masked span."""

    mask_index: int
    original_text: str
    replacement: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_index": self.mask_index,
            "original_text": self.original_text,
            "replacement": self.replacement,
        }


@dataclass(frozen=True)
class FillingResult:
    """Stores the result of difficulty-aware lexical filling."""

    original_sentence: str
    masked_sentence: str
    simplified_sentence: str
    substitutions: list[FillingSubstitution] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_sentence": self.original_sentence,
            "masked_sentence": self.masked_sentence,
            "simplified_sentence": self.simplified_sentence,
            "substitutions": [
                substitution.to_dict() for substitution in self.substitutions
            ],
        }


@dataclass(frozen=True)
class WordExplanation:
    """Stores one contextual explanation for a difficult lexical span."""

    mask_index: int
    word: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_index": self.mask_index,
            "word": self.word,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class ExplanationResult:
    """Stores contextual explanations for one sentence."""

    sentence: str
    masked_sentence: str
    explanations: list[WordExplanation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence": self.sentence,
            "masked_sentence": self.masked_sentence,
            "explanations": [
                explanation.to_dict() for explanation in self.explanations
            ],
        }
