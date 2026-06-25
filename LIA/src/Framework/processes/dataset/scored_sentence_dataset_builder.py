from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Literal

from src.Framework.data_classes.entities.complexity import ReaderProfile
from src.Framework.data_classes.entities.sentence_record import SentenceRecord
from src.Framework.processes.complexity.complexity_scorer import ComplexityScorer
from src.Framework.processes.dataset.sentence_split_dataset_builder import (
    SentenceSplitDataset,
    SentenceSplitDatasetBuilder,
)

LabelScope = Literal["split", "all"]


class SentenceComplexityLabel(str, Enum):
    """Rank-based complexity label for a scored sentence."""

    SIMPLE = "simple"
    INTERMEDIATE = "intermediate"
    COMPLEX = "complex"


@dataclass(frozen=True)
class ThresholdScoreSummary:
    """
    Score boundaries used to label a ranked sentence group.

    The percentile cutoffs come from ReaderProfile:
      - simple_percentile_cutoff: bottom proportion labeled as simple.
      - complex_percentile_cutoff: records with percentile above this cutoff are
        labeled as complex.

    The score cutoffs are empirical values from the actually ranked dataset:
      - simple_max_score: highest score still labeled simple.
      - complex_min_score: lowest score already labeled complex.

    For very small groups, one of the labels can be absent. In that case the
    corresponding score/sentence fields are None.
    """

    scope: LabelScope
    split: str
    n_records: int
    simple_percentile_cutoff: float
    complex_percentile_cutoff: float
    n_simple: int
    n_intermediate: int
    n_complex: int
    simple_max_score: float | None
    simple_boundary_sentence: str | None
    complex_min_score: float | None
    complex_boundary_sentence: str | None


@dataclass(frozen=True)
class ScoredSentenceRecord:
    """Sentence metadata plus complexity score and rank-based label."""

    sentence: str
    source: str
    source_type: str
    document_id: str
    corpus: str | None
    split: str | None
    score: float
    percentile: float
    rank: int
    label: SentenceComplexityLabel
    reader_profile: str
    feature_scores: dict[str, float]

    @classmethod
    def from_sentence_record(
        cls,
        record: SentenceRecord,
        score: float,
        feature_scores: dict[str, float],
        reader_profile: str,
        percentile: float = 0.0,
        rank: int = 0,
        label: SentenceComplexityLabel = SentenceComplexityLabel.INTERMEDIATE,
    ) -> ScoredSentenceRecord:
        return cls(
            sentence=record.sentence,
            source=record.source,
            source_type=record.source_type,
            document_id=record.document_id,
            corpus=getattr(record, "corpus", None),
            split=record.split,
            score=score,
            percentile=percentile,
            rank=rank,
            label=label,
            reader_profile=reader_profile,
            feature_scores=feature_scores,
        )


@dataclass(frozen=True)
class ScoredSentenceDataset:
    """Train/validation/test dataset with complexity scores and labels."""

    train: list[ScoredSentenceRecord]
    validation: list[ScoredSentenceRecord]
    test: list[ScoredSentenceRecord]
    threshold_summaries: list[ThresholdScoreSummary]

    def all_records(self) -> list[ScoredSentenceRecord]:
        return self.train + self.validation + self.test

    def by_label(
        self,
        label: SentenceComplexityLabel,
        split: str | None = None,
    ) -> list[ScoredSentenceRecord]:
        records = self.all_records()

        if split is not None:
            records = [record for record in records if record.split == split]

        return [record for record in records if record.label == label]

    @property
    def simple_records(self) -> list[ScoredSentenceRecord]:
        return self.by_label(SentenceComplexityLabel.SIMPLE)

    @property
    def complex_records(self) -> list[ScoredSentenceRecord]:
        return self.by_label(SentenceComplexityLabel.COMPLEX)

    def save_csv(self, output_path: str | Path) -> Path:
        """Save the full scored dataset as a CSV file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        records = self.all_records()
        feature_names = sorted(
            {
                feature_name
                for record in records
                for feature_name in record.feature_scores.keys()
            }
        )

        fieldnames = [
            "sentence",
            "source",
            "source_type",
            "document_id",
            "corpus",
            "split",
            "score",
            "percentile",
            "rank",
            "label",
            "reader_profile",
            *feature_names,
        ]

        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for record in records:
                row = {
                    "sentence": record.sentence,
                    "source": record.source,
                    "source_type": record.source_type,
                    "document_id": record.document_id,
                    "corpus": record.corpus or "",
                    "split": record.split or "",
                    "score": f"{record.score:.6f}",
                    "percentile": f"{record.percentile:.6f}",
                    "rank": record.rank,
                    "label": record.label.value,
                    "reader_profile": record.reader_profile,
                }

                for feature_name in feature_names:
                    row[feature_name] = (
                        f"{record.feature_scores.get(feature_name, 0.0):.6f}"
                    )

                writer.writerow(row)

        return output_path

    def save_threshold_summaries_csv(self, output_path: str | Path) -> Path:
        """Save empirical score boundaries used for rank-based labels."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "scope",
            "split",
            "n_records",
            "simple_percentile_cutoff",
            "complex_percentile_cutoff",
            "n_simple",
            "n_intermediate",
            "n_complex",
            "simple_max_score",
            "simple_boundary_sentence",
            "complex_min_score",
            "complex_boundary_sentence",
        ]

        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for summary in self.threshold_summaries:
                writer.writerow(
                    {
                        "scope": summary.scope,
                        "split": summary.split,
                        "n_records": summary.n_records,
                        "simple_percentile_cutoff": f"{summary.simple_percentile_cutoff:.6f}",
                        "complex_percentile_cutoff": f"{summary.complex_percentile_cutoff:.6f}",
                        "n_simple": summary.n_simple,
                        "n_intermediate": summary.n_intermediate,
                        "n_complex": summary.n_complex,
                        "simple_max_score": self._format_optional_float(
                            summary.simple_max_score
                        ),
                        "simple_boundary_sentence": summary.simple_boundary_sentence
                        or "",
                        "complex_min_score": self._format_optional_float(
                            summary.complex_min_score
                        ),
                        "complex_boundary_sentence": summary.complex_boundary_sentence
                        or "",
                    }
                )

        return output_path

    def save_label_txts(self, output_dir: str | Path) -> list[Path]:
        """Save one sentence-per-line TXT files grouped by split and label."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        written_paths: list[Path] = []

        for split_name, records in {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }.items():
            for label in SentenceComplexityLabel:
                label_records = [record for record in records if record.label == label]
                path = output_dir / f"{split_name}_{label.value}.txt"
                self._save_sentences(
                    path, [record.sentence for record in label_records]
                )
                written_paths.append(path)

        self._save_sentences(
            output_dir / "simple_sentences.txt",
            [record.sentence for record in self.simple_records],
        )
        written_paths.append(output_dir / "simple_sentences.txt")

        self._save_sentences(
            output_dir / "complex_sentences.txt",
            [record.sentence for record in self.complex_records],
        )
        written_paths.append(output_dir / "complex_sentences.txt")

        return written_paths

    @staticmethod
    def _save_sentences(path: Path, sentences: Iterable[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for sentence in sentences:
                file.write(sentence + "\n")

    @staticmethod
    def _format_optional_float(value: float | None) -> str:
        if value is None:
            return ""
        return f"{value:.6f}"


class ScoredSentenceDatasetBuilder:
    """
    Build a split dataset, score each sentence, then label sentences by rank.

    Label semantics:
      - `reader_profile.simple_threshold` is interpreted as the lower percentile
        cutoff. With 0.30, the bottom 30% by score are labeled `simple`.
      - `reader_profile.complex_threshold` is interpreted as the upper percentile
        cutoff. With 0.70, the sentences above the 70th percentile are labeled
        `complex`.
      - The remaining sentences are labeled `intermediate`.

    By default, labels are computed independently inside each split. This keeps
    the requested pipeline order: split first, then score, then label.
    """

    def __init__(
        self,
        sentence_split_builder: SentenceSplitDatasetBuilder,
        scorer: ComplexityScorer,
        reader_profile: ReaderProfile,
        label_scope: LabelScope = "split",
    ) -> None:
        self.sentence_split_builder = sentence_split_builder
        self.scorer = scorer
        self.reader_profile = reader_profile
        self.label_scope = label_scope
        self._validate_reader_profile_thresholds()

    def build(
        self,
        complex_corpus_files: Iterable[str | Path] = (),
        simple_corpus_files: Iterable[str | Path] = (),
    ) -> ScoredSentenceDataset:
        split_dataset = self.sentence_split_builder.build(
            complex_corpus_files=complex_corpus_files,
            simple_corpus_files=simple_corpus_files,
        )
        return self.build_from_split_dataset(split_dataset)

    def build_from_split_dataset(
        self,
        split_dataset: SentenceSplitDataset,
    ) -> ScoredSentenceDataset:
        scored_train = self._score_records(split_dataset.train)
        scored_validation = self._score_records(split_dataset.validation)
        scored_test = self._score_records(split_dataset.test)

        if self.label_scope == "split":
            train, train_summary = self._label_ranked_records(
                records=scored_train,
                split_name="train",
            )
            validation, validation_summary = self._label_ranked_records(
                records=scored_validation,
                split_name="validation",
            )
            test, test_summary = self._label_ranked_records(
                records=scored_test,
                split_name="test",
            )
            return ScoredSentenceDataset(
                train=train,
                validation=validation,
                test=test,
                threshold_summaries=[train_summary, validation_summary, test_summary],
            )

        if self.label_scope == "all":
            labeled_records, summary = self._label_ranked_records(
                records=scored_train + scored_validation + scored_test,
                split_name="all",
            )
            return ScoredSentenceDataset(
                train=[record for record in labeled_records if record.split == "train"],
                validation=[
                    record for record in labeled_records if record.split == "validation"
                ],
                test=[record for record in labeled_records if record.split == "test"],
                threshold_summaries=[summary],
            )

        raise ValueError(f"Unsupported label_scope: {self.label_scope}")

    def _score_records(
        self,
        records: Iterable[SentenceRecord],
    ) -> list[ScoredSentenceRecord]:
        scored_records: list[ScoredSentenceRecord] = []

        for record in records:
            analysis = self.scorer.analyze(record.sentence)
            scored_records.append(
                ScoredSentenceRecord.from_sentence_record(
                    record=record,
                    score=analysis.score,
                    feature_scores=dict(analysis.feature_scores),
                    reader_profile=self.reader_profile.name,
                )
            )

        return scored_records

    def _label_ranked_records(
        self,
        records: list[ScoredSentenceRecord],
        split_name: str,
    ) -> tuple[list[ScoredSentenceRecord], ThresholdScoreSummary]:
        if not records:
            return [], self._build_empty_threshold_summary(split_name)

        indexed_records = list(enumerate(records))
        sorted_indexed_records = sorted(
            indexed_records,
            key=lambda item: (item[1].score, item[1].sentence, item[0]),
        )
        n_records = len(sorted_indexed_records)
        labeled_by_original_index: dict[int, ScoredSentenceRecord] = {}
        labeled_sorted_records: list[ScoredSentenceRecord] = []

        for rank, (original_index, record) in enumerate(
            sorted_indexed_records, start=1
        ):
            percentile = rank / n_records
            label = self._label_for_percentile(percentile)

            labeled_record = ScoredSentenceRecord(
                sentence=record.sentence,
                source=record.source,
                source_type=record.source_type,
                document_id=record.document_id,
                corpus=record.corpus,
                split=record.split,
                score=record.score,
                percentile=percentile,
                rank=rank,
                label=label,
                reader_profile=record.reader_profile,
                feature_scores=record.feature_scores,
            )
            labeled_by_original_index[original_index] = labeled_record
            labeled_sorted_records.append(labeled_record)

        summary = self._build_threshold_summary(
            split_name=split_name,
            labeled_sorted_records=labeled_sorted_records,
        )

        labeled_records = [
            labeled_by_original_index[original_index]
            for original_index in range(len(records))
        ]

        return labeled_records, summary

    def _label_for_percentile(self, percentile: float) -> SentenceComplexityLabel:
        if percentile <= self.reader_profile.simple_threshold:
            return SentenceComplexityLabel.SIMPLE

        if percentile > self.reader_profile.complex_threshold:
            return SentenceComplexityLabel.COMPLEX

        return SentenceComplexityLabel.INTERMEDIATE

    def _build_threshold_summary(
        self,
        split_name: str,
        labeled_sorted_records: list[ScoredSentenceRecord],
    ) -> ThresholdScoreSummary:
        simple_records = [
            record
            for record in labeled_sorted_records
            if record.label == SentenceComplexityLabel.SIMPLE
        ]
        complex_records = [
            record
            for record in labeled_sorted_records
            if record.label == SentenceComplexityLabel.COMPLEX
        ]
        intermediate_records = [
            record
            for record in labeled_sorted_records
            if record.label == SentenceComplexityLabel.INTERMEDIATE
        ]

        simple_boundary = simple_records[-1] if simple_records else None
        complex_boundary = complex_records[0] if complex_records else None

        return ThresholdScoreSummary(
            scope=self.label_scope,
            split=split_name,
            n_records=len(labeled_sorted_records),
            simple_percentile_cutoff=self.reader_profile.simple_threshold,
            complex_percentile_cutoff=self.reader_profile.complex_threshold,
            n_simple=len(simple_records),
            n_intermediate=len(intermediate_records),
            n_complex=len(complex_records),
            simple_max_score=simple_boundary.score if simple_boundary else None,
            simple_boundary_sentence=(
                simple_boundary.sentence if simple_boundary else None
            ),
            complex_min_score=complex_boundary.score if complex_boundary else None,
            complex_boundary_sentence=(
                complex_boundary.sentence if complex_boundary else None
            ),
        )

    def _build_empty_threshold_summary(self, split_name: str) -> ThresholdScoreSummary:
        return ThresholdScoreSummary(
            scope=self.label_scope,
            split=split_name,
            n_records=0,
            simple_percentile_cutoff=self.reader_profile.simple_threshold,
            complex_percentile_cutoff=self.reader_profile.complex_threshold,
            n_simple=0,
            n_intermediate=0,
            n_complex=0,
            simple_max_score=None,
            simple_boundary_sentence=None,
            complex_min_score=None,
            complex_boundary_sentence=None,
        )

    def _validate_reader_profile_thresholds(self) -> None:
        simple_threshold = self.reader_profile.simple_threshold
        complex_threshold = self.reader_profile.complex_threshold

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
