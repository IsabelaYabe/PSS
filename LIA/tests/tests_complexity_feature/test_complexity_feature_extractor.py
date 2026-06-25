from __future__ import annotations

import pytest

from LIA.src.Framework.processes.complexity.complexity_feature import (
    ComplexityFeatureExtractor,
)


def test_complexity_feature_extractor_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        ComplexityFeatureExtractor()


class DummyComplexityFeatureExtractor(ComplexityFeatureExtractor):
    @property
    def name(self) -> str:
        return "dummy_feature"

    def extract(self, sentence: str) -> float:
        return 0.42


def test_concrete_feature_extractor_can_be_instantiated() -> None:
    extractor = DummyComplexityFeatureExtractor()

    assert extractor.name == "dummy_feature"
    assert extractor.extract("Frase de teste.") == 0.42
