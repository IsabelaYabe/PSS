from __future__ import annotations


class NormalizationUtils:
    """
    Utility methods for numeric normalization in complexity features.
    """

    def __new__(cls) -> NormalizationUtils:
        raise TypeError(
            f"{cls.__name__} is a utility class and cannot be instantiated."
        )

    @staticmethod
    def clamp(
        value: float,
        minimum: float = 0.0,
        maximum: float = 1.0,
    ) -> float:
        return max(minimum, min(maximum, value))

    @staticmethod
    def safe_divide(
        numerator: float,
        denominator: float,
        default: float = 0.0,
    ) -> float:
        if denominator == 0:
            return default

        return numerator / denominator

    @staticmethod
    def min_max_normalize(
        value: float,
        min_value: float,
        max_value: float,
        higher_is_more_complex: bool = True,
    ) -> float:
        if max_value <= min_value:
            raise ValueError("max_value must be greater than min_value.")

        normalized = (value - min_value) / (max_value - min_value)
        normalized = NormalizationUtils.clamp(normalized)

        if not higher_is_more_complex:
            normalized = 1.0 - normalized

        return normalized
