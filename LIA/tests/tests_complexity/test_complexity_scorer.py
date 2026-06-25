import pytest

from LIA.src.Framework.processes.complexity import ComplexityScorer
from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
)


def test_complexity_scorer_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        ComplexityScorer()


class DummyComplexityScorer(ComplexityScorer):
    def score(self, sentence: str) -> float:
        return 0.5

    def analyze(self, sentence: str) -> ComplexityResult:
        return ComplexityResult(
            sentence=sentence,
            score=0.5,
            level=ComplexityLevel.INTERMEDIATE,
            feature_scores={"dummy": 0.5},
            reader_profile="dummy_profile",
        )


def test_concrete_complexity_scorer_can_be_instantiated() -> None:
    scorer = DummyComplexityScorer()

    assert scorer.score("Frase de teste.") == 0.5


def test_concrete_complexity_scorer_analyze_returns_complexity_result() -> None:
    scorer = DummyComplexityScorer()

    result = scorer.analyze("Frase de teste.")

    assert result.sentence == "Frase de teste."
    assert result.score == 0.5
    assert result.level == ComplexityLevel.INTERMEDIATE
    assert result.feature_scores == {"dummy": 0.5}
    assert result.reader_profile == "dummy_profile"
