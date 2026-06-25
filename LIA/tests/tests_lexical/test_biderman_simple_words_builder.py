from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.lexical.builders import (
    BidermanSimpleWordsBuilder,
    BidermanSimpleWordsBuilderConfig,
    BidermanSimpleWordsBuildResult,
)


def test_config_has_expected_defaults() -> None:
    config = BidermanSimpleWordsBuilderConfig()

    assert config.input_encoding == "utf-8"
    assert config.normalize_unicode_form == "NFC"


def test_build_result_counts_entries() -> None:
    result = BidermanSimpleWordsBuildResult(
        simple_words={"casa", "livro"},
        simple_expressions={"abaixo de"},
    )

    assert result.n_simple_words == 2
    assert result.n_simple_expressions == 1


def test_builder_uses_default_config_when_none_is_provided() -> None:
    builder = BidermanSimpleWordsBuilder()

    assert builder.config == BidermanSimpleWordsBuilderConfig()


def test_builder_uses_custom_config() -> None:
    config = BidermanSimpleWordsBuilderConfig(
        input_encoding="latin-1",
        normalize_unicode_form="NFC",
    )

    builder = BidermanSimpleWordsBuilder(config=config)

    assert builder.config is config


def test_normalize_entry_lowercases_strips_and_normalizes_unicode() -> None:
    builder = BidermanSimpleWordsBuilder()

    assert builder.normalize_entry("  CAFÉ  ") == "café"


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("abaixo de", True),
        ("fim de semana", True),
        ("casa", False),
        ("abaixo-assinado", False),
    ],
)
def test_is_expression(entry: str, expected: bool) -> None:
    builder = BidermanSimpleWordsBuilder()

    assert builder.is_expression(entry) is expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("abacate", True),
        ("abaixo-assinado", True),
        ("café", True),
        ("casa2", False),
        ("123", False),
        ("abaixo de", False),
        ("casa!", False),
    ],
)
def test_is_valid_single_word(word: str, expected: bool) -> None:
    builder = BidermanSimpleWordsBuilder()

    assert builder.is_valid_single_word(word) is expected


def test_load_entries_separates_words_and_expressions(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"

    input_path.write_text(
        "Casa\n" "ABACATE\n" "abaixo-assinado\n" "abaixo de\n" "fim de semana\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.load_entries(input_path)

    assert result.simple_words == {
        "abacate",
        "abaixo-assinado",
        "casa",
    }

    assert result.simple_expressions == {
        "abaixo de",
        "fim de semana",
    }


def test_load_entries_uses_only_first_csv_column(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"

    input_path.write_text(
        "casa,substantivo\n" "livro,substantivo\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.load_entries(input_path)

    assert result.simple_words == {"casa", "livro"}
    assert result.simple_expressions == set()


def test_load_entries_skips_empty_rows_and_empty_entries(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"

    input_path.write_text(
        "\n" "   \n" "casa\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.load_entries(input_path)

    assert result.simple_words == {"casa"}
    assert result.simple_expressions == set()


def test_load_entries_skips_invalid_single_words(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"

    input_path.write_text(
        "casa\n" "123\n" "casa!\n" "livro2\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.load_entries(input_path)

    assert result.simple_words == {"casa"}
    assert result.simple_expressions == set()


def test_load_entries_removes_duplicates(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"

    input_path.write_text(
        "Casa\n" "casa\n" "CASA\n" "abaixo de\n" "Abaixo de\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.load_entries(input_path)

    assert result.simple_words == {"casa"}
    assert result.simple_expressions == {"abaixo de"}


def test_load_entries_raises_error_when_file_does_not_exist(tmp_path: Path) -> None:
    input_path = tmp_path / "missing.txt"

    builder = BidermanSimpleWordsBuilder()

    with pytest.raises(FileNotFoundError, match="Biderman word list not found"):
        builder.load_entries(input_path)


def test_save_entries_writes_sorted_entries(tmp_path: Path) -> None:
    output_path = tmp_path / "simple_words_biderman.txt"

    builder = BidermanSimpleWordsBuilder()

    returned_path = builder.save_entries(
        entries={"livro", "abacate", "casa"},
        output_path=output_path,
    )

    assert returned_path == output_path

    assert output_path.read_text(encoding="utf-8") == ("abacate\n" "casa\n" "livro\n")


def test_build_writes_words_and_expressions_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "list_biderman.txt"
    words_output_path = tmp_path / "simple_words_biderman.txt"
    expressions_output_path = tmp_path / "simple_expressions_biderman.txt"

    input_path.write_text(
        "Casa\n"
        "abacate\n"
        "abaixo-assinado\n"
        "abaixo de\n"
        "fim de semana\n"
        "123\n",
        encoding="utf-8",
    )

    builder = BidermanSimpleWordsBuilder()

    result = builder.build(
        input_path=input_path,
        words_output_path=words_output_path,
        expressions_output_path=expressions_output_path,
    )

    assert result.simple_words == {
        "abacate",
        "abaixo-assinado",
        "casa",
    }

    assert result.simple_expressions == {
        "abaixo de",
        "fim de semana",
    }

    assert words_output_path.read_text(encoding="utf-8") == (
        "abacate\n" "abaixo-assinado\n" "casa\n"
    )

    assert expressions_output_path.read_text(encoding="utf-8") == (
        "abaixo de\n" "fim de semana\n"
    )
