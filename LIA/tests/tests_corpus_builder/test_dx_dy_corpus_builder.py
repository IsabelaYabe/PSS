from __future__ import annotations

from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
    ReaderProfile,
)
from LIA.src.Framework.processes.corpus_builder.dx_dy_corpus_builder import (
    DxDyCorpusBuilder,
)


class FakeScorer:
    def __init__(self, reader_profile: ReaderProfile) -> None:
        self.reader_profile = reader_profile

    def analyze(self, sentence: str) -> ComplexityResult:
        score = float(sentence.replace("s", "")) / 10.0
        return ComplexityResult(
            sentence=sentence,
            score=score,
            level=None,
            feature_scores={"fake": score},
            reader_profile=self.reader_profile.name,
        )

    def score(self, sentence: str) -> float:
        return self.analyze(sentence).score


def test_dx_dy_builder_labels_bottom_30_and_top_30_by_rank():
    profile = ReaderProfile(
        name="test_profile",
        weights={"fake": 1.0},
        simple_threshold=0.30,
        complex_threshold=0.70,
    )

    builder = DxDyCorpusBuilder(
        scorer=FakeScorer(reader_profile=profile),
        reader_profile=profile,
    )

    result = builder.build(
        simple_source_sentences=["s1", "s2", "s3", "s4", "s5"],
        complex_source_sentences=["s6", "s7", "s8", "s9", "s10"],
    )

    assert result.dy_pt == ["s1", "s2", "s3"]
    assert result.dx_pt == ["s8", "s9", "s10"]
    assert result.discarded_from_simple_source == ["s4", "s5"]
    assert result.discarded_from_complex_source == ["s6", "s7"]

    all_levels = {
        analysis.sentence: analysis.level
        for analysis in result.simple_source_analyses + result.complex_source_analyses
    }

    assert all_levels["s1"] == ComplexityLevel.SIMPLE
    assert all_levels["s5"] == ComplexityLevel.INTERMEDIATE
    assert all_levels["s10"] == ComplexityLevel.COMPLEX
