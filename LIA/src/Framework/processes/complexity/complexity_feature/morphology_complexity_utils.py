from __future__ import annotations

import re
import unicodedata
from typing import ClassVar

from src.Framework.data_classes.entities.text_unit_data import MorphologyData


class MorphologyComplexityUtils:
    """
    Utility methods for morphology-based complexity feature extraction.
    """

    WORD_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
    VOWELS_PT: ClassVar[frozenset[str]] = frozenset("aeiouáéíóúâêôãõàü")

    CONTENT_POS: ClassVar[frozenset[str]] = frozenset(
        {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    )
    FUNCTION_POS: ClassVar[frozenset[str]] = frozenset(
        {"ADP", "DET", "CCONJ", "SCONJ", "PRON", "AUX", "PART"}
    )

    def __new__(cls) -> "MorphologyComplexityUtils":
        """
        Prevents instantiation of this utility class.

        Raises:
          TypeError: If the class is instantiated.
        """
        raise TypeError(
            f"{cls.__name__} is a utility class and cannot be instantiated."
        )

    @staticmethod
    def normalize_word(word: str) -> str:
        """
        Normalizes a word for lexical comparison.

        Args:
          word: The word to normalize.

        Returns:
          The normalized word.
        """
        word = word.lower().strip()
        return unicodedata.normalize("NFC", word)

    @staticmethod
    def is_word(token: str) -> bool:
        """
        Checks whether a token contains alphabetic characters.

        Args:
          token: The token to check.

        Returns:
          True if the token contains alphabetic characters; otherwise, False.
        """
        return bool(MorphologyComplexityUtils.WORD_PATTERN.search(token))

    @staticmethod
    def count_syllables_pt(word: str) -> int:
        """
        Estimates the number of syllables in a Portuguese word.

        Args:
          word: The word whose syllables will be counted.

        Returns:
          The estimated number of syllables.
        """
        word = MorphologyComplexityUtils.normalize_word(word)

        count = 0
        previous_was_vowel = False

        for char in word:
            is_vowel = char in MorphologyComplexityUtils.VOWELS_PT

            if is_vowel and not previous_was_vowel:
                count += 1

            previous_was_vowel = is_vowel

        return max(count, 1)

    @staticmethod
    def get_tokens(morphology: MorphologyData) -> list[str]:
        """
        Gets token values from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The list of token strings.
        """
        return list(morphology.get("tokens", []))

    @staticmethod
    def get_lemmas(morphology: MorphologyData) -> list[str]:
        """
        Gets lemma values from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The list of lemma strings.
        """
        return list(morphology.get("lemma", []))

    @staticmethod
    def get_pos_tags(morphology: MorphologyData) -> list[str]:
        """
        Gets part-of-speech tags from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The list of part-of-speech tags.
        """
        return list(morphology.get("pos_tags", []))

    @staticmethod
    def get_word_indexes(morphology: MorphologyData) -> list[int]:
        """
        Gets indexes of tokens that are valid words.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The indexes of word tokens.
        """
        tokens = MorphologyComplexityUtils.get_tokens(morphology)

        return [
            index
            for index, token in enumerate(tokens)
            if MorphologyComplexityUtils.is_word(token)
        ]

    @staticmethod
    def get_content_word_indexes(morphology: MorphologyData) -> list[int]:
        """
        Gets indexes of content words.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The indexes of content-word tokens.
        """
        tokens = MorphologyComplexityUtils.get_tokens(morphology)
        pos_tags = MorphologyComplexityUtils.get_pos_tags(morphology)

        return [
            index
            for index, (token, pos_tag) in enumerate(zip(tokens, pos_tags))
            if MorphologyComplexityUtils.is_word(token)
            and pos_tag in MorphologyComplexityUtils.CONTENT_POS
        ]

    @staticmethod
    def get_function_word_indexes(morphology: MorphologyData) -> list[int]:
        """
        Gets indexes of function words.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The indexes of function-word tokens.
        """
        tokens = MorphologyComplexityUtils.get_tokens(morphology)
        pos_tags = MorphologyComplexityUtils.get_pos_tags(morphology)

        return [
            index
            for index, (token, pos_tag) in enumerate(zip(tokens, pos_tags))
            if MorphologyComplexityUtils.is_word(token)
            and pos_tag in MorphologyComplexityUtils.FUNCTION_POS
        ]

    @staticmethod
    def get_words(morphology: MorphologyData) -> list[str]:
        """
        Gets valid word tokens from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The list of word tokens.
        """
        tokens = MorphologyComplexityUtils.get_tokens(morphology)

        return [
            tokens[index]
            for index in MorphologyComplexityUtils.get_word_indexes(morphology)
        ]

    @staticmethod
    def get_content_words(
        morphology: MorphologyData,
        use_lemma: bool = False,
    ) -> list[str]:
        """
        Gets normalized content words from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.
          use_lemma: Whether to return lemmas instead of surface tokens.

        Returns:
          The list of normalized content words.
        """
        indexes = MorphologyComplexityUtils.get_content_word_indexes(morphology)
        values = (
            MorphologyComplexityUtils.get_lemmas(morphology)
            if use_lemma
            else MorphologyComplexityUtils.get_tokens(morphology)
        )

        return [
            MorphologyComplexityUtils.normalize_word(values[index])
            for index in indexes
            if index < len(values)
        ]

    @staticmethod
    def get_function_words(morphology: MorphologyData) -> list[str]:
        """
        Gets normalized function words from a morphology analysis.

        Args:
          morphology: The morphology analysis dictionary.

        Returns:
          The list of normalized function words.
        """
        tokens = MorphologyComplexityUtils.get_tokens(morphology)

        return [
            MorphologyComplexityUtils.normalize_word(tokens[index])
            for index in MorphologyComplexityUtils.get_function_word_indexes(morphology)
        ]

    # @staticmethod
    # def load_word_set(path: str | Path) -> set[str]:
    # """
    # Loads a normalized word set from a text file.


#
# Args:
# path: The path to the text file.
#
# Returns:
# A set of normalized words.
#
# Raises:
# FileNotFoundError: If the text file does not exist.
# """
# path = Path(path)
#
# if not path.exists():
# raise FileNotFoundError(f"Word set file not found: {path}")
#
# words: set[str] = set()
#
# with path.open("r", encoding="utf-8") as file:
# for line in file:
# word = MorphologyComplexityUtils.normalize_word(line.strip())
#
# if word:
# words.add(word)
#
# return words
