from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


class ComplexityLevel(str, Enum):
    SIMPLE = "simple"
    INTERMEDIATE = "intermediate"
    COMPLEX = "complex"


@dataclass(frozen=True)
class ReaderProfile:
    name: str
    weights: Mapping[str, float]
    simple_threshold: float = 0.30
    complex_threshold: float = 0.70


@dataclass(frozen=True)
class ComplexityResult:
    sentence: str
    score: float
    level: ComplexityLevel | None
    feature_scores: Mapping[str, float]
    reader_profile: str
