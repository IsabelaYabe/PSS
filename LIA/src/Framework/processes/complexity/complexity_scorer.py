from __future__ import annotations

from abc import ABC, abstractmethod

from src.Framework.data_classes.entities.complexity import ComplexityResult


class ComplexityScorer(ABC):
    @abstractmethod
    def score(self, sentence: str) -> float:
        pass

    @abstractmethod
    def analyze(self, sentence: str) -> ComplexityResult:
        pass
