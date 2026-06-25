import pytest

from LIA.src.Framework.data_classes.Entities.complexity import ReaderProfile
from LIA.src.Instance.processes.complexity.reader_profiles import (
    DYSLEXIA_SUPPORT_PROFILE,
)


def assert_valid_reader_profile(profile: ReaderProfile) -> None:
    assert profile.name
    assert profile.weights
    assert profile.simple_threshold < profile.complex_threshold
    assert sum(profile.weights.values()) == pytest.approx(1.0)
    assert all(weight >= 0.0 for weight in profile.weights.values())


def test_dyslexia_support_profile_is_valid() -> None:
    assert_valid_reader_profile(DYSLEXIA_SUPPORT_PROFILE)


def test_dyslexia_support_profile_values() -> None:
    assert DYSLEXIA_SUPPORT_PROFILE.name == "dyslexia_support"
    assert DYSLEXIA_SUPPORT_PROFILE.simple_threshold == 0.3
    assert DYSLEXIA_SUPPORT_PROFILE.complex_threshold == 0.7


def test_reader_profiles_include_expected_features() -> None:
    expected_features = {
        "portuguese_flesch",
        "content_density",
        "lexical_rarity_brwac",
        "simple_word_ratio",
    }
    assert set(DYSLEXIA_SUPPORT_PROFILE.weights) == expected_features
