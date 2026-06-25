from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.Framework.processes.complexity.complexity_feature.complexity_feature_extractor import (
    ComplexityFeatureExtractor,
)
from src.Framework.processes.complexity.complexity_scorer import ComplexityScorer
from src.Framework.data_classes.entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
    ReaderProfile,
)

LevelThresholds = tuple[float, float]


class WeightedComplexityScorer(ComplexityScorer):
    """
    Computes a weighted sentence complexity score.

    By default, this scorer is score-only:
        level_thresholds=None -> ComplexityResult.level is None.

    When absolute score thresholds are explicitly provided:
        level_thresholds=(x, y), x < y
        score <= x -> SIMPLE
        x < score < y -> INTERMEDIATE
        score >= y -> COMPLEX

    ReaderProfile.simple_threshold and ReaderProfile.complex_threshold remain
    available for rank/percentile-based dataset builders. They are not used as
    absolute score cutoffs here unless passed explicitly as level_thresholds.
    """

    def __init__(
        self,
        feature_extractors: Sequence[ComplexityFeatureExtractor],
        reader_profile: ReaderProfile,
        level_thresholds: LevelThresholds | None = None,
    ) -> None:
        self.feature_extractors = list(feature_extractors)
        self.reader_profile = reader_profile
        self.level_thresholds = level_thresholds

        self._validate_weights()
        self._validate_level_thresholds()

    def score(self, sentence: str) -> float:
        return self.analyze(sentence).score

    def analyze(self, sentence: str) -> ComplexityResult:
        feature_scores = self._extract_feature_scores(sentence)
        final_score = self._build_score(feature_scores)

        return ComplexityResult(
            sentence=sentence,
            score=final_score,
            level=self._classify(final_score),
            feature_scores=feature_scores,
            reader_profile=self.reader_profile.name,
        )

    def _extract_feature_scores(self, sentence: str) -> dict[str, float]:
        return {
            extractor.name: extractor.extract(sentence)
            for extractor in self.feature_extractors
        }

    def _build_score(self, feature_scores: Mapping[str, float]) -> float:
        weighted_sum = sum(
            self.reader_profile.weights[name] * value
            for name, value in feature_scores.items()
        )
        return max(0.0, min(1.0, weighted_sum))

    def _classify(self, score: float) -> ComplexityLevel | None:
        if self.level_thresholds is None:
            return None

        simple_threshold, complex_threshold = self.level_thresholds

        if score <= simple_threshold:
            return ComplexityLevel.SIMPLE

        if score >= complex_threshold:
            return ComplexityLevel.COMPLEX

        return ComplexityLevel.INTERMEDIATE

    def _validate_level_thresholds(self) -> None:
        if self.level_thresholds is None:
            return

        simple_threshold, complex_threshold = self.level_thresholds

        if not 0.0 <= simple_threshold <= 1.0:
            raise ValueError("level_thresholds[0] must be between 0.0 and 1.0.")

        if not 0.0 <= complex_threshold <= 1.0:
            raise ValueError("level_thresholds[1] must be between 0.0 and 1.0.")

        if simple_threshold >= complex_threshold:
            raise ValueError("level_thresholds must satisfy x < y.")

    def _validate_weights(self) -> None:
        feature_names = {extractor.name for extractor in self.feature_extractors}
        weight_names = set(self.reader_profile.weights.keys())

        missing_weights = feature_names - weight_names
        unknown_weights = weight_names - feature_names

        if missing_weights:
            raise ValueError(f"Missing weights for features: {sorted(missing_weights)}")

        if unknown_weights:
            raise ValueError(
                f"Reader profile has weights for unknown features: "
                f"{sorted(unknown_weights)}"
            )

        total = sum(self.reader_profile.weights.values())

        if total <= 0:
            raise ValueError("Reader profile weights must sum to a positive value.")

        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Reader profile weights must sum to 1.0. Current sum: {total:.4f}"
            )
