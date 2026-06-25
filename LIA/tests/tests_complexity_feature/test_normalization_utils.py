from __future__ import annotations

import pytest

from LIA.src.Instance.processes.complexity.complexity_feature import (
    NormalizationUtils,
)


def test_clamp_with_default_bounds() -> None:
    assert NormalizationUtils.clamp(-1.0) == 0.0
    assert NormalizationUtils.clamp(0.5) == 0.5
    assert NormalizationUtils.clamp(2.0) == 1.0


def test_clamp_with_custom_bounds() -> None:
    assert NormalizationUtils.clamp(5.0, minimum=10.0, maximum=20.0) == 10.0
    assert NormalizationUtils.clamp(15.0, minimum=10.0, maximum=20.0) == 15.0
    assert NormalizationUtils.clamp(25.0, minimum=10.0, maximum=20.0) == 20.0


def test_safe_divide_returns_division_when_denominator_is_not_zero() -> None:
    assert NormalizationUtils.safe_divide(10.0, 2.0) == 5.0


def test_safe_divide_returns_default_when_denominator_is_zero() -> None:
    assert NormalizationUtils.safe_divide(10.0, 0.0) == 0.0
    assert NormalizationUtils.safe_divide(10.0, 0.0, default=-1.0) == -1.0


def test_min_max_normalize_when_higher_is_more_complex() -> None:
    assert (
        NormalizationUtils.min_max_normalize(
            value=5.0,
            min_value=0.0,
            max_value=10.0,
            higher_is_more_complex=True,
        )
        == 0.5
    )


def test_min_max_normalize_when_higher_is_less_complex() -> None:
    assert (
        NormalizationUtils.min_max_normalize(
            value=5.0,
            min_value=0.0,
            max_value=10.0,
            higher_is_more_complex=False,
        )
        == 0.5
    )

    assert NormalizationUtils.min_max_normalize(
        value=8.0,
        min_value=0.0,
        max_value=10.0,
        higher_is_more_complex=False,
    ) == pytest.approx(0.2)


def test_min_max_normalize_clamps_values() -> None:
    assert (
        NormalizationUtils.min_max_normalize(
            value=-5.0,
            min_value=0.0,
            max_value=10.0,
        )
        == 0.0
    )

    assert (
        NormalizationUtils.min_max_normalize(
            value=15.0,
            min_value=0.0,
            max_value=10.0,
        )
        == 1.0
    )


def test_min_max_normalize_raises_error_when_max_is_not_greater_than_min() -> None:
    with pytest.raises(ValueError) as error:
        NormalizationUtils.min_max_normalize(
            value=5.0,
            min_value=10.0,
            max_value=10.0,
        )

    assert "max_value must be greater than min_value" in str(error.value)
