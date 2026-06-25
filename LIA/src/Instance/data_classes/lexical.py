from __future__ import annotations

import csv
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimpleWordLexicon:
    """
    Read-only lexicon used to check whether a word belongs to a simple-word list.
    """

    words: frozenset[str]

    @classmethod
    def from_txt(cls, path: str | Path) -> SimpleWordLexicon:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Simple word file not found: {path}")

        words: set[str] = set()

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                word = cls.normalize(line)

                if word:
                    words.add(word)

        return cls(words=frozenset(words))

    @staticmethod
    def normalize(word: str) -> str:
        word = word.strip().lower()
        return unicodedata.normalize("NFC", word)

    def contains(self, word: str) -> bool:
        return self.normalize(word) in self.words


@dataclass(frozen=True)
class FrequencyLexicon:
    """
    Read-only frequency lexicon used to retrieve word frequency scores.
    """

    frequencies: Mapping[str, float]
    unknown_frequency: float = 0.0

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        word_column: str = "lemma",
        frequency_column: str = "zipf",
        unknown_frequency: float = 0.0,
    ) -> FrequencyLexicon:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Frequency file not found: {path}")

        frequencies: dict[str, float] = {}

        with path.open(mode="r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(f"CSV has no header: {path}")

            missing_columns = {word_column, frequency_column} - set(reader.fieldnames)

            if missing_columns:
                raise ValueError(
                    f"Missing columns in {path}: {sorted(missing_columns)}"
                )

            for row in reader:
                word = (row[word_column] or "").strip().lower()

                if not word:
                    continue

                try:
                    frequencies[word] = float(row[frequency_column])
                except ValueError:
                    continue

        return cls(
            frequencies=frequencies,
            unknown_frequency=unknown_frequency,
        )

    def get(self, word: str) -> float:
        normalized_word = word.strip().lower()
        return self.frequencies.get(normalized_word, self.unknown_frequency)
