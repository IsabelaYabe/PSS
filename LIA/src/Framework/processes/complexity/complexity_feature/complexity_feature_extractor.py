from __future__ import annotations

from abc import ABC, abstractmethod


class ComplexityFeatureExtractor(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def extract(self, sentence: str) -> float:
        pass
