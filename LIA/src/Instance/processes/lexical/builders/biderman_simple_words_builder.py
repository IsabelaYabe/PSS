from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

from src.Instance.data_classes.lexical_builders import (
    BidermanSimpleWordsBuilderConfig,
    BidermanSimpleWordsBuildResult,
)
from src.Framework.utils.logger import logger


class BidermanSimpleWordsBuilder:
    """
    Build simple word and simple expression lists from Biderman's dictionary.

    The input file is expected to contain one lexical item per row. The first column is read as the word or expression.

    Outputs:
        simple_words_biderman.txt:
            Single alphabetic or hyphenated words.

        simple_expressions_biderman.txt:
            Multiword expressions containing spaces.
    """

    def __init__(
        self,
        config: BidermanSimpleWordsBuilderConfig | None = None,
    ) -> None:
        self.config = config or BidermanSimpleWordsBuilderConfig()

    def build(
        self,
        input_path: str | Path,
        words_output_path: str | Path,
        expressions_output_path: str | Path,
    ) -> BidermanSimpleWordsBuildResult:
        """
        Build and save simple words and simple expressions.

        Args:
            input_path: Path to the raw Biderman word list. words_output_path: Path where simple single words will be saved. expressions_output_path: Path where simple expressions will be saved.

        Returns:
            A `BidermanSimpleWordsBuildResult` containing the extracted sets.
        """
        input_path = Path(input_path)
        words_output_path = Path(words_output_path)
        expressions_output_path = Path(expressions_output_path)

        result = self.load_entries(input_path)

        self.save_entries(
            entries=result.simple_words,
            output_path=words_output_path,
        )

        self.save_entries(
            entries=result.simple_expressions,
            output_path=expressions_output_path,
        )

        logger.info(
            f"Saved {result.n_simple_words} simple words to: {words_output_path}"
        )
        logger.info(
            "Saved "
            f"{result.n_simple_expressions} simple expressions to: "
            f"{expressions_output_path}"
        )

        return result

    def load_entries(
        self,
        input_path: str | Path,
    ) -> BidermanSimpleWordsBuildResult:
        """
        Load and classify entries from the raw Biderman file.

        Args:
            input_path: Path to the raw Biderman word list.

        Returns:
            A result object with simple words and simple expressions.

        Raises:
            FileNotFoundError: If the input file does not exist.
        """
        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Biderman word list not found: {input_path}")

        simple_words: set[str] = set()
        simple_expressions: set[str] = set()

        with input_path.open(
            "r",
            encoding=self.config.input_encoding,
            newline="",
        ) as file:
            reader = csv.reader(file)

            for row in reader:
                if not row:
                    continue

                entry = self.normalize_entry(row[0])

                if not entry:
                    continue

                if self.is_expression(entry):
                    simple_expressions.add(entry)
                    continue

                if self.is_valid_single_word(entry):
                    simple_words.add(entry)

        return BidermanSimpleWordsBuildResult(
            simple_words=simple_words,
            simple_expressions=simple_expressions,
        )

    def save_entries(
        self,
        entries: set[str],
        output_path: str | Path,
    ) -> Path:
        """
        Save entries to a text file, one entry per line.

        Args:
            entries: Entries to save.
            output_path: Output TXT path.

        Returns:
            The output path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            for entry in sorted(entries):
                file.write(f"{entry}\n")

        return output_path

    def normalize_entry(self, entry: str) -> str:
        """
        Normalize a word or expression.
        """
        entry = entry.strip().lower()
        return unicodedata.normalize(self.config.normalize_unicode_form, entry)

    def is_expression(self, entry: str) -> bool:
        """
        Check whether an entry is a multiword expression.
        """
        return " " in entry

    def is_valid_single_word(self, word: str) -> bool:
        """
        Accept alphabetic words and hyphenated words.

        Examples:
            abacate -> valid
            abaixo-assinado -> valid
            abaixo de -> invalid for this output file
        """
        return word.replace("-", "").isalpha()
