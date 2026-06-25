from dataclasses import FrozenInstanceError

import pytest

from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
    ReaderProfile,
)


def test_complexity_level_values() -> None:
    assert ComplexityLevel.SIMPLE.value == "simple"
    assert ComplexityLevel.INTERMEDIATE.value == "intermediate"
    assert ComplexityLevel.COMPLEX.value == "complex"


def test_reader_profile_default_percentile_thresholds() -> None:
    profile = ReaderProfile(
        name="test_profile",
        weights={"feature_a": 1.0},
    )

    assert profile.name == "test_profile"
    assert profile.weights == {"feature_a": 1.0}
    assert profile.simple_threshold == 0.30
    assert profile.complex_threshold == 0.70


def test_reader_profile_accepts_custom_percentile_thresholds() -> None:
    profile = ReaderProfile(
        name="custom_profile",
        weights={"feature_a": 1.0},
        simple_threshold=0.25,
        complex_threshold=0.75,
    )

    assert profile.simple_threshold == 0.25
    assert profile.complex_threshold == 0.75


def test_reader_profile_is_frozen() -> None:
    profile = ReaderProfile(
        name="test_profile",
        weights={"feature_a": 1.0},
    )

    with pytest.raises(FrozenInstanceError):
        profile.name = "changed"  # type: ignore[misc]


def test_complexity_result_stores_labeled_analysis_data() -> None:
    result = ComplexityResult(
        sentence="O menino abriu a porta.",
        score=0.2,
        level=ComplexityLevel.SIMPLE,
        feature_scores={"portuguese_flesch": 0.2},
        reader_profile="general_reader",
    )

    assert result.sentence == "O menino abriu a porta."
    assert result.score == 0.2
    assert result.level == ComplexityLevel.SIMPLE
    assert result.feature_scores == {"portuguese_flesch": 0.2}
    assert result.reader_profile == "general_reader"


def test_complexity_result_accepts_none_level_for_score_only_analysis() -> None:
    result = ComplexityResult(
        sentence="O menino abriu a porta.",
        score=0.2,
        level=None,
        feature_scores={"portuguese_flesch": 0.2},
        reader_profile="general_reader",
    )

    assert result.sentence == "O menino abriu a porta."
    assert result.score == 0.2
    assert result.level is None
    assert result.feature_scores == {"portuguese_flesch": 0.2}
    assert result.reader_profile == "general_reader"


def test_complexity_result_is_frozen() -> None:
    result = ComplexityResult(
        sentence="O menino abriu a porta.",
        score=0.2,
        level=ComplexityLevel.SIMPLE,
        feature_scores={"portuguese_flesch": 0.2},
        reader_profile="general_reader",
    )

    with pytest.raises(FrozenInstanceError):
        result.score = 0.9  # type: ignore[misc]
