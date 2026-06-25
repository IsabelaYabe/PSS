from __future__ import annotations

from dataclasses import dataclass

import pytest

from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ReaderProfile,
)
from LIA.src.Framework.processes.complexity.complexity_feature.complexity_feature_extractor import (
    ComplexityFeatureExtractor,
)
from LIA.src.Instance.processes.complexity.weighted_complexity_scorer import (
    WeightedComplexityScorer,
)


@dataclass(frozen=True)
class FakeFeature(ComplexityFeatureExtractor):
    feature_name: str
    value: float

    @property
    def name(self) -> str:
        return self.feature_name

    def extract(self, sentence: str) -> float:
        return self.value


def make_profile() -> ReaderProfile:
    return ReaderProfile(
        name="test_profile",
        weights={"fake": 1.0},
        simple_threshold=0.30,
        complex_threshold=0.70,
    )


def test_weighted_complexity_scorer_returns_score_only_when_level_thresholds_are_none():
    scorer = WeightedComplexityScorer(
        feature_extractors=[FakeFeature(feature_name="fake", value=0.95)],
        reader_profile=make_profile(),
        level_thresholds=None,
    )

    analysis = scorer.analyze("sentença teste")

    assert analysis.score == 0.95
    assert analysis.level is None
    assert analysis.feature_scores == {"fake": 0.95}


@pytest.mark.parametrize(
    ("score", "expected_level"),
    [
        (0.30, ComplexityLevel.SIMPLE),
        (0.31, ComplexityLevel.INTERMEDIATE),
        (0.69, ComplexityLevel.INTERMEDIATE),
        (0.70, ComplexityLevel.COMPLEX),
    ],
)
def test_weighted_complexity_scorer_classifies_with_explicit_level_thresholds(
    score: float,
    expected_level: ComplexityLevel,
):
    scorer = WeightedComplexityScorer(
        feature_extractors=[FakeFeature(feature_name="fake", value=score)],
        reader_profile=make_profile(),
        level_thresholds=(0.30, 0.70),
    )

    analysis = scorer.analyze("sentença teste")

    assert analysis.score == score
    assert analysis.level == expected_level


@pytest.mark.parametrize(
    "level_thresholds",
    [
        (-0.1, 0.7),
        (0.3, 1.1),
        (0.7, 0.7),
        (0.8, 0.7),
    ],
)
def test_weighted_complexity_scorer_rejects_invalid_level_thresholds(
    level_thresholds: tuple[float, float],
):
    with pytest.raises(ValueError):
        WeightedComplexityScorer(
            feature_extractors=[FakeFeature(feature_name="fake", value=0.5)],
            reader_profile=make_profile(),
            level_thresholds=level_thresholds,
        )
