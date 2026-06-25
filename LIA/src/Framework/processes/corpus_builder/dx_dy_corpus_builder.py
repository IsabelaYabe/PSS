from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from src.Framework.utils.logger import logger

from src.Framework.processes.complexity import ComplexityScorer
from src.Framework.data_classes.entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
    ReaderProfile,
)

from src.Framework.data_classes.entities.corpus_dx_dy import DxDyCorpus

SourceGroup = Literal["simple_source", "complex_source"]


@dataclass(frozen=True)
class _ScoredCandidate:
    source_group: SourceGroup
    analysis: ComplexityResult


class DxDyCorpusBuilder:
    """
    Builds a Dx/Dy corpus using rank-based labels.

    This builder no longer trusts `ComplexityResult.level` produced by the scorer,
    because ReaderProfile thresholds are now percentile cutoffs, not absolute
    score cutoffs.

    Flow:
      1. score all candidate sentences;
      2. sort all candidates by score;
      3. label the bottom `reader_profile.simple_threshold` proportion as SIMPLE;
      4. label sentences above `reader_profile.complex_threshold` as COMPLEX;
      5. keep the middle region as INTERMEDIATE.

    Example:
      simple_threshold = 0.30 -> bottom 30% are SIMPLE.
      complex_threshold = 0.70 -> top 30% are COMPLEX.
    """

    def __init__(
        self,
        scorer: ComplexityScorer,
        reader_profile: ReaderProfile | None = None,
    ) -> None:
        self._scorer = scorer
        self._reader_profile = reader_profile

    def build(
        self,
        simple_source_sentences: Iterable[str],
        complex_source_sentences: Iterable[str],
    ) -> DxDyCorpus:
        simple_analyses = self._score_all(simple_source_sentences)
        complex_analyses = self._score_all(complex_source_sentences)

        candidates: list[_ScoredCandidate] = [
            *(
                _ScoredCandidate(source_group="simple_source", analysis=analysis)
                for analysis in simple_analyses
            ),
            *(
                _ScoredCandidate(source_group="complex_source", analysis=analysis)
                for analysis in complex_analyses
            ),
        ]

        labeled_candidates = self._label_candidates_by_rank(candidates)

        dy_pt: list[str] = []
        dx_pt: list[str] = []
        discarded_from_simple_source: list[str] = []
        discarded_from_complex_source: list[str] = []
        labeled_simple_analyses: list[ComplexityResult] = []
        labeled_complex_analyses: list[ComplexityResult] = []

        for candidate in labeled_candidates:
            analysis = candidate.analysis

            if candidate.source_group == "simple_source":
                labeled_simple_analyses.append(analysis)
            else:
                labeled_complex_analyses.append(analysis)

            if analysis.level == ComplexityLevel.SIMPLE:
                dy_pt.append(analysis.sentence)
                continue

            if analysis.level == ComplexityLevel.COMPLEX:
                dx_pt.append(analysis.sentence)
                continue

            if candidate.source_group == "simple_source":
                discarded_from_simple_source.append(analysis.sentence)
            else:
                discarded_from_complex_source.append(analysis.sentence)

        result = DxDyCorpus(
            dx_pt=dx_pt,
            dy_pt=dy_pt,
            discarded_from_simple_source=discarded_from_simple_source,
            discarded_from_complex_source=discarded_from_complex_source,
            simple_source_analyses=labeled_simple_analyses,
            complex_source_analyses=labeled_complex_analyses,
        )

        logger.info(
            "Dx/Dy corpus built with rank-based labels: "
            f"{len(result.dy_pt)} simple sentences, "
            f"{len(result.dx_pt)} complex sentences, "
            f"{len(result.discarded_from_simple_source)} intermediate from simple source, "
            f"{len(result.discarded_from_complex_source)} intermediate from complex source."
        )

        return result

    def _score_all(
        self,
        sentences: Iterable[str],
    ) -> list[ComplexityResult]:
        analyses: list[ComplexityResult] = []

        for sentence in sentences:
            normalized_sentence = sentence.strip()

            if not normalized_sentence:
                logger.debug("Skipping empty sentence.")
                continue

            analyses.append(self._scorer.analyze(normalized_sentence))

        return analyses

    def _label_candidates_by_rank(
        self,
        candidates: list[_ScoredCandidate],
    ) -> list[_ScoredCandidate]:
        if not candidates:
            return []

        reader_profile = self._resolve_reader_profile()
        self._validate_reader_profile_thresholds(reader_profile)

        indexed_candidates = list(enumerate(candidates))
        sorted_indexed_candidates = sorted(
            indexed_candidates,
            key=lambda item: (
                item[1].analysis.score,
                item[1].analysis.sentence,
                item[0],
            ),
        )

        n_candidates = len(sorted_indexed_candidates)
        labeled_by_original_index: dict[int, _ScoredCandidate] = {}

        for rank, (original_index, candidate) in enumerate(
            sorted_indexed_candidates,
            start=1,
        ):
            percentile = rank / n_candidates
            level = self._level_for_percentile(percentile, reader_profile)
            labeled_by_original_index[original_index] = _ScoredCandidate(
                source_group=candidate.source_group,
                analysis=self._copy_analysis_with_level(candidate.analysis, level),
            )

        return [
            labeled_by_original_index[original_index]
            for original_index in range(len(candidates))
        ]

    def _resolve_reader_profile(self) -> ReaderProfile:
        if self._reader_profile is not None:
            return self._reader_profile

        scorer_reader_profile = getattr(self._scorer, "reader_profile", None)

        if scorer_reader_profile is not None:
            return scorer_reader_profile

        raise ValueError(
            "DxDyCorpusBuilder requires a ReaderProfile because thresholds are "
            "now interpreted as rank percentiles. Pass reader_profile explicitly "
            "or use a scorer with a reader_profile attribute."
        )

    @staticmethod
    def _level_for_percentile(
        percentile: float,
        reader_profile: ReaderProfile,
    ) -> ComplexityLevel:
        if percentile <= reader_profile.simple_threshold:
            return ComplexityLevel.SIMPLE

        if percentile > reader_profile.complex_threshold:
            return ComplexityLevel.COMPLEX

        return ComplexityLevel.INTERMEDIATE

    @staticmethod
    def _copy_analysis_with_level(
        analysis: ComplexityResult,
        level: ComplexityLevel,
    ) -> ComplexityResult:
        return ComplexityResult(
            sentence=analysis.sentence,
            score=analysis.score,
            level=level,
            feature_scores=analysis.feature_scores,
            reader_profile=analysis.reader_profile,
        )

    @staticmethod
    def _validate_reader_profile_thresholds(reader_profile: ReaderProfile) -> None:
        simple_threshold = reader_profile.simple_threshold
        complex_threshold = reader_profile.complex_threshold

        if not 0.0 < simple_threshold < 1.0:
            raise ValueError(
                "reader_profile.simple_threshold must be a percentile between 0 and 1."
            )

        if not 0.0 < complex_threshold < 1.0:
            raise ValueError(
                "reader_profile.complex_threshold must be a percentile between 0 and 1."
            )

        if simple_threshold >= complex_threshold:
            raise ValueError(
                "reader_profile.simple_threshold must be lower than "
                "reader_profile.complex_threshold."
            )
