from __future__ import annotations

import csv
from dataclasses import dataclass

from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
    ReaderProfile,
)
from LIA.src.Framework.data_classes.Entities.sentence_record import SentenceRecord
from LIA.src.Framework.processes.dataset.scored_sentence_dataset_builder import (
    ScoredSentenceDatasetBuilder,
    SentenceComplexityLabel,
)
from LIA.src.Framework.processes.dataset.sentence_split_dataset_builder import (
    SentenceSplitDataset,
)


class FakeScorer:
    def analyze(self, sentence: str) -> ComplexityResult:
        score = float(sentence.replace("s", "")) / 10.0
        return ComplexityResult(
            sentence=sentence,
            score=score,
            level=ComplexityLevel.INTERMEDIATE,
            feature_scores={"fake": score},
            reader_profile="test_profile",
        )

    def score(self, sentence: str) -> float:
        return self.analyze(sentence).score


@dataclass(frozen=True)
class UnusedSentenceSplitBuilder:
    def build(self, *args, **kwargs):
        raise AssertionError("This test uses build_from_split_dataset directly.")


def make_record(sentence: str, split: str) -> SentenceRecord:
    return SentenceRecord(
        sentence=sentence,
        source="fixture",
        source_type="txt",
        document_id="fixture.txt",
        corpus="mixed",
        split=split,
    )


def make_builder(label_scope: str = "split") -> ScoredSentenceDatasetBuilder:
    profile = ReaderProfile(
        name="test_profile",
        weights={"fake": 1.0},
        simple_threshold=0.30,
        complex_threshold=0.70,
    )

    return ScoredSentenceDatasetBuilder(
        sentence_split_builder=UnusedSentenceSplitBuilder(),
        scorer=FakeScorer(),
        reader_profile=profile,
        label_scope=label_scope,
    )


def test_labels_bottom_30_and_top_30_inside_each_split():
    split_dataset = SentenceSplitDataset(
        train=[make_record(f"s{i}", "train") for i in range(1, 11)],
        validation=[make_record(f"s{i}", "validation") for i in range(1, 11)],
        test=[make_record(f"s{i}", "test") for i in range(1, 11)],
    )

    dataset = make_builder(label_scope="split").build_from_split_dataset(split_dataset)

    for split_records in [dataset.train, dataset.validation, dataset.test]:
        simple = [
            record
            for record in split_records
            if record.label == SentenceComplexityLabel.SIMPLE
        ]
        complex_ = [
            record
            for record in split_records
            if record.label == SentenceComplexityLabel.COMPLEX
        ]
        intermediate = [
            record
            for record in split_records
            if record.label == SentenceComplexityLabel.INTERMEDIATE
        ]

        assert [record.sentence for record in simple] == ["s1", "s2", "s3"]
        assert [record.sentence for record in complex_] == ["s8", "s9", "s10"]
        assert [record.sentence for record in intermediate] == ["s4", "s5", "s6", "s7"]


def test_threshold_summaries_return_boundary_scores_for_each_split():
    split_dataset = SentenceSplitDataset(
        train=[make_record(f"s{i}", "train") for i in range(1, 11)],
        validation=[make_record(f"s{i}", "validation") for i in range(1, 11)],
        test=[make_record(f"s{i}", "test") for i in range(1, 11)],
    )

    dataset = make_builder(label_scope="split").build_from_split_dataset(split_dataset)

    assert len(dataset.threshold_summaries) == 3

    train_summary = next(
        summary for summary in dataset.threshold_summaries if summary.split == "train"
    )

    assert train_summary.scope == "split"
    assert train_summary.n_records == 10
    assert train_summary.simple_percentile_cutoff == 0.30
    assert train_summary.complex_percentile_cutoff == 0.70
    assert train_summary.n_simple == 3
    assert train_summary.n_intermediate == 4
    assert train_summary.n_complex == 3
    assert train_summary.simple_max_score == 0.3
    assert train_summary.simple_boundary_sentence == "s3"
    assert train_summary.complex_min_score == 0.8
    assert train_summary.complex_boundary_sentence == "s8"


def test_threshold_summary_csv_is_saved(tmp_path):
    split_dataset = SentenceSplitDataset(
        train=[make_record(f"s{i}", "train") for i in range(1, 11)],
        validation=[],
        test=[],
    )

    dataset = make_builder(label_scope="split").build_from_split_dataset(split_dataset)
    output_path = dataset.save_threshold_summaries_csv(
        tmp_path / "threshold_score_summary.csv"
    )

    with output_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    train_row = next(row for row in rows if row["split"] == "train")

    assert train_row["simple_max_score"] == "0.300000"
    assert train_row["simple_boundary_sentence"] == "s3"
    assert train_row["complex_min_score"] == "0.800000"
    assert train_row["complex_boundary_sentence"] == "s8"
