from __future__ import annotations

import pytest

from LIA.src.Framework.processes.complexity.complexity_feature import (
    MorphologyComplexityUtils,
)
from LIA.src.Framework.data_classes.Entities.text_unit_data import MorphologyData


def basic_morphology() -> MorphologyData:
    return {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", "", "", ""],
    }


def test_normalize_word_lowercases_and_strips() -> None:
    assert MorphologyComplexityUtils.normalize_word("  Menino  ") == "menino"


def test_normalize_word_preserves_accents_in_nfc() -> None:
    assert MorphologyComplexityUtils.normalize_word("ÁRVORE") == "árvore"


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("menino", True),
        ("árvore", True),
        ("ação", True),
        (".", False),
        ("123", False),
        ("!", False),
    ],
)
def test_is_word(token: str, expected: bool) -> None:
    assert MorphologyComplexityUtils.is_word(token) is expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("casa", 2),
        ("menino", 3),
        ("livro", 2),
        ("ação", 2),
        ("céu", 1),
        ("", 1),
    ],
)
def test_count_syllables_pt(word: str, expected: int) -> None:
    assert MorphologyComplexityUtils.count_syllables_pt(word) == expected


def test_get_tokens_returns_tokens() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_tokens(morphology) == [
        "O",
        "menino",
        "leu",
        "o",
        "livro",
        ".",
    ]


def test_get_tokens_returns_empty_list_when_missing() -> None:
    morphology: MorphologyData = {}

    assert MorphologyComplexityUtils.get_tokens(morphology) == []


def test_get_lemmas_returns_lemmas() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_lemmas(morphology) == [
        "o",
        "menino",
        "ler",
        "o",
        "livro",
        ".",
    ]


def test_get_pos_tags_returns_pos_tags() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_pos_tags(morphology) == [
        "DET",
        "NOUN",
        "VERB",
        "DET",
        "NOUN",
        "PUNCT",
    ]


def test_get_word_indexes_ignores_punctuation() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_word_indexes(morphology) == [0, 1, 2, 3, 4]


def test_get_content_word_indexes_uses_content_pos() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_content_word_indexes(morphology) == [1, 2, 4]


def test_get_function_word_indexes_uses_function_pos() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_function_word_indexes(morphology) == [0, 3]


def test_get_words_returns_only_word_tokens() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_words(morphology) == [
        "O",
        "menino",
        "leu",
        "o",
        "livro",
    ]


def test_get_content_words_uses_tokens_by_default() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_content_words(morphology) == [
        "menino",
        "leu",
        "livro",
    ]


def test_get_content_words_can_use_lemmas() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_content_words(morphology, use_lemma=True) == [
        "menino",
        "ler",
        "livro",
    ]


def test_get_function_words_returns_normalized_function_words() -> None:
    morphology = basic_morphology()

    assert MorphologyComplexityUtils.get_function_words(morphology) == ["o", "o"]


def test_get_content_words_handles_missing_lemma_index_safely() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", "leu"],
        "pos_tags": ["DET", "NOUN", "VERB"],
        "lemma": ["o", "menino"],
    }

    assert MorphologyComplexityUtils.get_content_words(morphology, use_lemma=True) == [
        "menino"
    ]


def test_get_content_word_indexes_stops_at_shortest_tokens_pos_length() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", "leu", "livro"],
        "pos_tags": ["DET", "NOUN"],
        "lemma": ["o", "menino", "ler", "livro"],
    }

    assert MorphologyComplexityUtils.get_content_word_indexes(morphology) == [1]


# def test_load_word_set_loads_and_normalizes_words(tmp_path) -> None:
# file_path = tmp_path / "simple_words.txt"
#
# file_path.write_text(
# "Casa\n" " árvore \n" "\n" "MENINO\n",
# encoding="utf-8",
# )
#
# words = MorphologyComplexityUtils.load_word_set(file_path)
#
# assert words == {"casa", "árvore", "menino"}
