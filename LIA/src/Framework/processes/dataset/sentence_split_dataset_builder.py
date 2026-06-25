"""
Utilities for building balanced train, validation, and test sentence datasets.

This module extracts raw sentences from a complex corpus and a simple corpus,
normalizes and filters them, removes duplicated sentences, balances both corpora
to the size of the smaller one, and splits each corpus into train, validation,
and test subsets.

The module is intentionally focused on dataset preparation only.

Main components:
    SentenceExtractor:
        Protocol implemented by sentence extractors. Any extractor that provides an extract_sentences(input_file) method can be used by the dataset builder.

    SentenceRecord:
        Data structure representing one extracted sentence and its metadata.

    SentenceSplitDataset:
        Container for train, validation, and test sentence records. It also provides methods for saving the splits as TXT or CSV files.

    SentenceNormalizer:
        Cleans, normalizes, and validates extracted sentences.

    TsvSentenceExtractor:
        Extracts sentence candidates from CSV or TSV files using a configurable text column.

    SentenceSplitDatasetBuilder:
        Orchestrates extraction, normalization, deduplication, balancing, and dataset splitting.

Typical usage:
    pdf_extractor = PyMuPDFSentenceExtractor()
    tsv_extractor = TsvSentenceExtractor(text_column="text")
    normalizer = SentenceNormalizer(min_words=3, max_words=120)

    builder = SentenceSplitDatasetBuilder(
        pdf_extractor=pdf_extractor,
        delimited_extractor=tsv_extractor,
        normalizer=normalizer,
    )

    dataset = builder.build(
        complex_corpus_files=["LIA/resources/datasets/obra_completa_machado_de_assis.pdf"],
        simple_corpus_files=[
            "LIA/resources/datasets/adapt2kids_metrics.tsv",
            "LIA/resources/datasets/adole-sendo_metrics.tsv",
            "LIA/resources/datasets/leg2kids_metrics.tsv",
        ],
    )

    dataset.save_txt("LIA/resources/corpus/sentence_splits")
    dataset.save_csv("LIA/resources/corpus/sentence_splits/sentence_splits.csv")
"""

from __future__ import annotations

import csv
import html
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Literal, Protocol

from src.Framework.data_classes.entities.sentence_record import SentenceRecord

SplitName = Literal["train", "validation", "test"]
CorpusName = Literal["complex", "simple"]


class SentenceExtractor(Protocol):
    """
    Protocol for sentence extraction components.

    Any class that implements this protocol can be used by SentenceSplitDatasetBuilder as a source-specific extractor.

    Implementations should receive a file path and return a list of raw sentence candidates. Cleaning, filtering, and deduplication are handled later by SentenceNormalizer and SentenceSplitDatasetBuilder.
    """

    def extract_sentences(self, input_file: Path) -> list[str]:
        """
        Extract sentence candidates from an input file.

        Args:
            input_file: Path to the file from which sentences will be extracted.

        Returns:
            A list of raw sentence strings.
        """
        ...


@dataclass(frozen=True)
class SentenceSplitDataset:
    """
    Stores sentence records divided into train, validation, and test splits.

    This class is a lightweight result object returned by SentenceSplitDatasetBuilder. It also provides persistence methods for saving the generated splits as plain text files or as a single CSV file with metadata.
    """

    train: list[SentenceRecord]
    validation: list[SentenceRecord]
    test: list[SentenceRecord]

    def all_records(self) -> list[SentenceRecord]:
        return self.train + self.validation + self.test

    def save_txt(self, output_dir: str | Path) -> list[Path]:
        """
        Save each dataset split as a separate TXT file.

        The generated files are:
            train_sentences.txt
            validation_sentences.txt
            test_sentences.txt

        Args:
            output_dir: Directory where the TXT files will be written.

        Returns:
            Paths to the generated files.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: list[Path] = []

        for split_name, records in {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }.items():
            output_path = output_dir / f"{split_name}_sentences.txt"

            with output_path.open("w", encoding="utf-8") as file:
                for record in records:
                    file.write(record.sentence + "\n")

            paths.append(output_path)

        return paths

    def save_csv(self, output_path: str | Path) -> Path:
        """
        Save all dataset records into a single CSV file.

        The CSV contains the sentence text, source metadata, document identifier, and assigned split.

        Args:
            output_path: Path to the output CSV file.

        Returns:
            Path to the generated CSV file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "sentence",
            "source",
            "source_type",
            "document_id",
            "corpus",
            "split",
        ]

        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for record in self.all_records():
                writer.writerow(asdict(record))

        return output_path


class SentenceNormalizer:
    """
    Cleans, normalizes, and validates extracted sentences.

    The normalizer removes common extraction artifacts, normalizes Unicode, decodes HTML entities, fixes spacing around punctuation, and filters out invalid sentence candidates.

    It is designed to remove noisy examples such as empty strings, numeric-only lines, very short fragments, overly long sentences, and strings mostly composed of symbols.
    """

    def __init__(
        self,
        min_words: int = 3,
        max_words: int = 120,
    ) -> None:
        self.min_words = min_words
        self.max_words = max_words

    def normalize_many(self, sentences: Iterable[str]) -> list[str]:
        """
        Normalize and validate multiple sentence candidates.

        Args:
            sentences: Raw sentence candidates.

        Returns:
            Cleaned sentences that passed validation.
        """
        normalized: list[str] = []

        for sentence in sentences:
            sentence = self.normalize(sentence)

            if self.is_valid(sentence):
                normalized.append(sentence)

        return normalized

    def normalize(self, sentence: str) -> str:
        """
        Normalize a single sentence candidate.

        Args:
            sentence: Raw sentence string.

        Returns:
            Normalized sentence string.
        """
        sentence = str(sentence)
        sentence = html.unescape(sentence)
        sentence = unicodedata.normalize("NFKC", sentence)

        sentence = sentence.replace("\ufeff", "")
        sentence = sentence.replace("\u00ad", "")
        sentence = sentence.replace("￾", "")

        sentence = re.sub(r"<br\s*/?>", " ", sentence, flags=re.IGNORECASE)
        sentence = re.sub(r"<[^>]+>", " ", sentence)

        sentence = sentence.replace("“", '"')
        sentence = sentence.replace("”", '"')
        sentence = sentence.replace("’", "'")

        sentence = re.sub(r"\s+", " ", sentence)
        sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
        sentence = re.sub(r"\.{4,}", "...", sentence)

        return sentence.strip()

    def is_valid(self, sentence: str) -> bool:
        """
        Check whether a normalized sentence should be kept in the dataset.

        Args:
            sentence: Normalized sentence string.

        Returns:
            True if the sentence is valid for the dataset; otherwise, False.
        """
        if not sentence:
            return False

        if not re.search(r"[A-Za-zÀ-ÿ]", sentence):
            return False

        if re.fullmatch(r"[\d\s.,;:/\\\-–—]+", sentence):
            return False

        words = re.findall(r"[A-Za-zÀ-ÿ]+", sentence)

        if len(words) < self.min_words:
            return False

        if len(words) > self.max_words:
            return False

        letter_count = sum(char.isalpha() for char in sentence)

        if letter_count / max(len(sentence), 1) < 0.35:
            return False

        return True


class TsvSentenceExtractor:
    """
    Extracts sentence candidates from CSV or TSV files.

    The extractor reads a configurable text column from a delimited file and
    splits each cell into sentence candidates using punctuation boundaries and
    HTML line break markers. The delimiter is detected from the file extension:
    ".tsv" uses tabs and ".csv" uses commas.

    The extractor does not perform final cleaning or validation. That step is handled by SentenceNormalizer.
    """

    def __init__(
        self,
        text_column: str = "text",
    ) -> None:
        self.text_column = text_column

    def extract_sentences(self, input_file: Path) -> list[str]:
        """
        Extract raw sentence candidates from a CSV or TSV file.

        Args:
            input_file: Path to the CSV or TSV file.

        Returns:
            List of raw sentence candidates extracted from the configured text column.

        Raises:
            ValueError: If the file has no header, if the configured text column
            is not present, or if the file extension is not supported.
        """
        sentences: list[str] = []
        delimiter = self._delimiter_for(input_file)

        with input_file.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter=delimiter)

            if not reader.fieldnames:
                raise ValueError(f"Delimited file without header: {input_file}")

            if self.text_column not in reader.fieldnames:
                raise ValueError(
                    f"Column '{self.text_column}' not found in {input_file}. "
                    f"Available columns: {reader.fieldnames}"
                )

            for row in reader:
                text = row.get(self.text_column, "")
                sentences.extend(self._split_text(text))

        return sentences

    @staticmethod
    def _delimiter_for(input_file: Path) -> str:
        suffix = input_file.suffix.casefold()

        if suffix == ".tsv":
            return "\t"

        if suffix == ".csv":
            return ","

        raise ValueError(f"Unsupported delimited file extension: {input_file}")

    def _split_text(self, text: str) -> list[str]:
        text = str(text)
        text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)

        parts = re.split(
            r"(?<=[.!?…])\s+(?=[A-ZÁÉÍÓÚÀÂÊÔÃÕÇ0-9\"“—-])",
            text,
        )

        return [part.strip() for part in parts if part.strip()]


class SentenceSplitDatasetBuilder:
    """
    Builds balanced train, validation, and test sentence datasets from a complex
    corpus and a simple corpus.

    This class coordinates the full dataset preparation workflow:

        1. Extract raw sentence candidates from the complex corpus files.
        2. Extract raw sentence candidates from the simple corpus files.
        3. Detect whether each source is PDF, CSV, or TSV by file extension.
        4. Normalize and validate all extracted sentences.
        5. Remove duplicated and cross-corpus overlapping sentences.
        6. Balance both corpora to the size of the smaller corpus.
        7. Randomly split each corpus into train, validation, and test subsets.

    The builder receives extractor objects through dependency injection. This
    keeps source-specific extraction logic outside the builder and allows the
    system to reuse existing extractors, such as PyMuPDFSentenceExtractor.

    This class does not assign complexity labels and does not calculate
    readability metrics.
    """

    def __init__(
        self,
        pdf_extractor: SentenceExtractor,
        delimited_extractor: SentenceExtractor | None = None,
        normalizer: SentenceNormalizer | None = None,
        train_ratio: float = 0.80,
        validation_ratio: float = 0.10,
        test_ratio: float = 0.10,
        random_seed: int = 42,
        tsv_extractor: SentenceExtractor | None = None,
    ) -> None:
        if delimited_extractor is None:
            delimited_extractor = tsv_extractor

        if delimited_extractor is None:
            raise ValueError("A delimited_extractor or tsv_extractor is required.")

        if normalizer is None:
            raise ValueError("A normalizer is required.")

        self.pdf_extractor = pdf_extractor
        self.delimited_extractor = delimited_extractor
        self.normalizer = normalizer
        self.train_ratio = train_ratio
        self.validation_ratio = validation_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

        self._validate_ratios()

    def build(
        self,
        complex_corpus_files: Iterable[str | Path] = (),
        simple_corpus_files: Iterable[str | Path] = (),
        pdf_files: Iterable[str | Path] | None = None,
        tsv_files: Iterable[str | Path] | None = None,
    ) -> SentenceSplitDataset:
        """
        Build a balanced sentence split dataset from complex and simple corpora.

        Args:
            complex_corpus_files: Files that compose the complex corpus.
            simple_corpus_files: Files that compose the simple corpus.
            pdf_files: Backward-compatible alias for complex_corpus_files.
            tsv_files: Backward-compatible alias for simple_corpus_files.

        Returns:
            A SentenceSplitDataset containing balanced train, validation, and
            test records. Each split contains the same number of complex and
            simple sentences.
        """
        if pdf_files is not None:
            complex_corpus_files = pdf_files

        if tsv_files is not None:
            simple_corpus_files = tsv_files

        complex_records = self._build_corpus_records(
            corpus_files=complex_corpus_files,
            corpus="complex",
        )
        simple_records = self._build_corpus_records(
            corpus_files=simple_corpus_files,
            corpus="simple",
        )

        complex_records = self._deduplicate(complex_records)
        simple_records = self._deduplicate(simple_records)
        complex_records, simple_records = self._remove_cross_corpus_overlaps(
            complex_records=complex_records,
            simple_records=simple_records,
        )
        complex_records, simple_records = self._balance_corpora(
            complex_records=complex_records,
            simple_records=simple_records,
        )

        return self._split_balanced(
            complex_records=complex_records,
            simple_records=simple_records,
        )

    def _build_corpus_records(
        self,
        corpus_files: Iterable[str | Path],
        corpus: CorpusName,
    ) -> list[SentenceRecord]:
        records: list[SentenceRecord] = []

        for corpus_file in corpus_files:
            corpus_file = Path(corpus_file)
            raw_sentences = self._extract_sentences(corpus_file)
            clean_sentences = self.normalizer.normalize_many(raw_sentences)
            source_type = corpus_file.suffix.casefold().lstrip(".")

            records.extend(
                SentenceRecord(
                    sentence=sentence,
                    source=corpus_file.stem,
                    source_type=source_type,
                    document_id=corpus_file.name,
                    corpus=corpus,
                )
                for sentence in clean_sentences
            )

        return records

    def _extract_sentences(self, input_file: Path) -> list[str]:
        suffix = input_file.suffix.casefold()

        if suffix == ".pdf":
            return self.pdf_extractor.extract_sentences(input_file)

        if suffix in {".csv", ".tsv"}:
            return self.delimited_extractor.extract_sentences(input_file)

        raise ValueError(
            f"Unsupported corpus file extension: {input_file}. "
            "Supported extensions: .pdf, .csv, .tsv."
        )

    def _deduplicate(self, records: list[SentenceRecord]) -> list[SentenceRecord]:
        seen: dict[str, SentenceRecord] = {}

        for record in records:
            key = self._dedup_key(record.sentence)

            if key not in seen:
                seen[key] = record

        return list(seen.values())

    def _remove_cross_corpus_overlaps(
        self,
        complex_records: list[SentenceRecord],
        simple_records: list[SentenceRecord],
    ) -> tuple[list[SentenceRecord], list[SentenceRecord]]:
        complex_keys = {self._dedup_key(record.sentence) for record in complex_records}
        simple_keys = {self._dedup_key(record.sentence) for record in simple_records}
        overlapping_keys = complex_keys & simple_keys

        if not overlapping_keys:
            return complex_records, simple_records

        return (
            [
                record
                for record in complex_records
                if self._dedup_key(record.sentence) not in overlapping_keys
            ],
            [
                record
                for record in simple_records
                if self._dedup_key(record.sentence) not in overlapping_keys
            ],
        )

    def _balance_corpora(
        self,
        complex_records: list[SentenceRecord],
        simple_records: list[SentenceRecord],
    ) -> tuple[list[SentenceRecord], list[SentenceRecord]]:
        balanced_size = min(len(complex_records), len(simple_records))

        if balanced_size == 0:
            raise ValueError(
                "Both corpora must contain at least one valid sentence after "
                "normalization, deduplication, and overlap removal."
            )

        rng = random.Random(self.random_seed)
        complex_records = complex_records.copy()
        simple_records = simple_records.copy()
        rng.shuffle(complex_records)
        rng.shuffle(simple_records)

        return complex_records[:balanced_size], simple_records[:balanced_size]

    def _split_balanced(
        self,
        complex_records: list[SentenceRecord],
        simple_records: list[SentenceRecord],
    ) -> SentenceSplitDataset:
        complex_split = self._split_records(complex_records)
        simple_split = self._split_records(simple_records)
        rng = random.Random(self.random_seed)

        train = complex_split.train + simple_split.train
        validation = complex_split.validation + simple_split.validation
        test = complex_split.test + simple_split.test

        rng.shuffle(train)
        rng.shuffle(validation)
        rng.shuffle(test)

        return SentenceSplitDataset(
            train=train,
            validation=validation,
            test=test,
        )

    def _split_records(self, records: list[SentenceRecord]) -> SentenceSplitDataset:
        rng = random.Random(self.random_seed)

        records = records.copy()
        rng.shuffle(records)

        total = len(records)

        n_train = int(total * self.train_ratio)
        n_validation = int(total * self.validation_ratio)

        train_records = records[:n_train]
        validation_records = records[n_train : n_train + n_validation]
        test_records = records[n_train + n_validation :]

        return SentenceSplitDataset(
            train=[replace(record, split="train") for record in train_records],
            validation=[
                replace(record, split="validation") for record in validation_records
            ],
            test=[replace(record, split="test") for record in test_records],
        )

    @staticmethod
    def _dedup_key(sentence: str) -> str:
        sentence = sentence.casefold().strip()
        sentence = re.sub(r"\s+", " ", sentence)
        return sentence

    def _validate_ratios(self) -> None:
        total = self.train_ratio + self.validation_ratio + self.test_ratio

        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "train_ratio + validation_ratio + test_ratio should sum 1.0."
            )
