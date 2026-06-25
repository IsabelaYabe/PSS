from __future__ import annotations

import csv
import gzip
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import spacy
from tqdm import tqdm

from src.Instance.data_classes.lexical_builders import (
    DEFAULT_CONTENT_POS,
    BrwacFrequencyBuilderConfig,
    LemmaFrequencyEntry,
)
from src.Framework.utils.logger import logger

VALID_BRWAC_SUFFIXES = [".vert", ".gz"]


class BrwacFrequencyBuilder:
    """
    Build a lemma frequency dictionary from a BrWaC vertical corpus file.

    This class reads a BrWaC file in `.vert.gz` format, reconstructs sentences, processes them with spaCy, counts lemma frequencies, and saves the result as a CSV file.

    Output CSV columns:
        lemma: Lowercased lemma extracted by spaCy.
        count: Absolute number of occurrences.
        fpm: Frequency per million processed tokens.
        zipf: Log-scaled frequency computed as log10(fpm + 1.0).
    """

    def __init__(
        self,
        config: BrwacFrequencyBuilderConfig | None = None,
        nlp: Any | None = None,
    ) -> None:
        self.config = config or BrwacFrequencyBuilderConfig()
        self._nlp = nlp

    def validate_input_path(self, path: str | Path) -> Path:
        """
        Validate that the input file is a BrWaC `.vert.gz` file.

        Args:
            path: Path to the input file.

        Returns:
            The validated path as a `Path`.

        Raises:
            ValueError: If the file is not a `.vert.gz` file.
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)

        if path.suffixes[-2:] != VALID_BRWAC_SUFFIXES:
            raise ValueError(
                f"Invalid BrWaC input format: {path}. " "Expected a `.vert.gz` file."
            )

        if not path.exists():
            raise FileNotFoundError(f"BrWaC input file not found: {path}")

        return path

    def build(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        """
        Build the frequency dictionary and save it as CSV.

        Args:
            input_path: Path to the `.vert.gz` BrWaC file.
            output_path: Path where the output CSV will be saved.

        Returns:
            Path to the generated CSV file.
        """
        input_path = self.validate_input_path(input_path)
        output_path = Path(output_path)

        counter, total_tokens = self.count_lemmas(input_path)

        if total_tokens == 0:
            raise ValueError("No valid tokens were processed from BrWaC.")

        entries = self.build_frequency_entries(
            counter=counter,
            total_tokens=total_tokens,
        )

        self.save_csv(entries=entries, output_path=output_path)

        logger.info(f"Saved {len(entries)} lemmas to: {output_path}")
        logger.info(f"Total processed tokens: {total_tokens}")

        return output_path

    def count_lemmas(self, input_path: str | Path) -> tuple[Counter[str], int]:
        """
        Count lemma occurrences in the BrWaC corpus.

        Args:
            input_path: Path to the `.vert.gz` BrWaC input file.

        Returns:
            A tuple containing the lemma counter and the total number of valid
            processed tokens.
        """
        input_path = self.validate_input_path(input_path)

        nlp = self._get_nlp()
        counter: Counter[str] = Counter()
        total_tokens = 0

        sentences = self.iter_sentences(
            input_path=input_path,
            max_sentences=self.config.max_sentences,
        )

        for doc in tqdm(
            nlp.pipe(sentences, batch_size=self.config.batch_size),
            desc="Processing BrWaC",
        ):
            for token in doc:
                if not self.is_valid_token(token):
                    continue

                lemma = self.normalize_lemma(token)

                if not lemma:
                    continue

                counter[lemma] += 1
                total_tokens += 1

        return counter, total_tokens

    def iter_sentences(
        self,
        input_path: str | Path,
        max_sentences: int | None = None,
    ) -> Iterator[str]:
        """
        Iterate over reconstructed sentences from a BrWaC `.vert.gz` file.

        Sentence boundaries are detected with `</s>`. Glue markers such as `<g/>` are used to join tokens without spaces.
        """
        input_path = self.validate_input_path(input_path)

        current_sentence = ""
        add_space = True
        produced = 0

        with self.open_brwac_file(input_path) as file:
            for raw_line in file:
                line = raw_line.strip()

                if not line:
                    continue

                if line in {"<p>", "</p>", "<s>"}:
                    continue

                if line == "<g/>":
                    add_space = False
                    continue

                if line == "</s>":
                    sentence = current_sentence.strip()

                    if sentence:
                        yield sentence
                        produced += 1

                        if max_sentences is not None and produced >= max_sentences:
                            return

                    current_sentence = ""
                    add_space = True
                    continue

                if self.is_xml_tag(line):
                    continue

                token = self.clean_token_line(line)

                if not token:
                    continue

                if not current_sentence:
                    current_sentence = token
                else:
                    separator = "" if not add_space else " "
                    current_sentence = f"{current_sentence}{separator}{token}"

                add_space = True

    def build_frequency_entries(
        self,
        counter: Counter[str],
        total_tokens: int,
    ) -> list[LemmaFrequencyEntry]:
        """
        Convert lemma counts into frequency entries.

        Args:
            counter: Lemma frequency counter.
            total_tokens: Total number of valid processed tokens.

        Returns:
            Frequency entries sorted by descending count.
        """
        entries: list[LemmaFrequencyEntry] = []

        for lemma, count in counter.most_common():
            fpm = (count / total_tokens) * 1_000_000
            zipf = math.log10(fpm + 1.0)

            entries.append(
                LemmaFrequencyEntry(
                    lemma=lemma,
                    count=count,
                    fpm=fpm,
                    zipf=zipf,
                )
            )

        return entries

    def save_csv(
        self,
        entries: list[LemmaFrequencyEntry],
        output_path: str | Path,
    ) -> Path:
        """
        Save frequency entries to a CSV file.

        Args:
            entries: Frequency entries to save.
            output_path: Output CSV path.

        Returns:
            Path to the generated CSV file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open(mode="w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["lemma", "count", "fpm", "zipf"],
            )
            writer.writeheader()

            for entry in entries:
                writer.writerow(
                    {
                        "lemma": entry.lemma,
                        "count": entry.count,
                        "fpm": f"{entry.fpm:.8f}",
                        "zipf": f"{entry.zipf:.8f}",
                    }
                )

        return output_path

    def open_brwac_file(self, path: str | Path) -> Any:
        """
        Open a BrWaC `.vert.gz` file.

        Args:
            path: Path to a `.vert.gz` file.

        Returns:
            A gzip text file object opened with UTF-8 encoding.
        """
        path = self.validate_input_path(path)

        return gzip.open(
            path,
            mode="rt",
            encoding="utf-8",
            errors="ignore",
        )

    def clean_token_line(self, line: str) -> str:
        """
        Extract the token column from a BrWaC vertical-format line.
        """
        return line.split("\t", maxsplit=1)[0].strip()

    def is_xml_tag(self, line: str) -> bool:
        """
        Check whether a line is a BrWaC/XML structural tag.
        """
        return line.startswith("<doc") or line == "</doc>" or line.startswith("<")

    def is_valid_token(self, token: Any) -> bool:
        """
        Check whether a spaCy token should be counted.
        """
        if token.is_space or token.is_punct or not token.is_alpha:
            return False

        if self.config.only_content_words and token.pos_ not in self.config.content_pos:
            return False

        return True

    def normalize_lemma(self, token: Any) -> str:
        """
        Normalize the lemma extracted from a spaCy token.
        """
        return (token.lemma_ or token.text).strip().lower()

    def _get_nlp(self) -> Any:
        """
        Lazily load the configured spaCy model.
        """
        if self._nlp is None:
            self._nlp = spacy.load(
                self.config.model_name,
                disable=["parser", "ner"],
            )

        return self._nlp
