from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.lexical.frequency_lexicon import FrequencyLexicon


def test_get_returns_frequency_for_known_word() -> None:
    lexicon = FrequencyLexicon(
        frequencies={
            "casa": 5.4,
        },
        unknown_frequency=0.0,
    )

    assert lexicon.get(" CASA ") == 5.4


def test_get_returns_unknown_frequency_for_unknown_word() -> None:
    lexicon = FrequencyLexicon(
        frequencies={},
        unknown_frequency=-1.0,
    )

    assert lexicon.get("palavra_inexistente") == -1.0


def test_from_csv_loads_frequencies_with_default_columns(tmp_path: Path) -> None:
    input_file = tmp_path / "frequency.csv"

    input_file.write_text(
        "lemma,zipf\n" "casa,5.4\n" "menina,4.8\n",
        encoding="utf-8",
    )

    lexicon = FrequencyLexicon.from_csv(input_file)

    assert lexicon.get("casa") == 5.4
    assert lexicon.get("menina") == 4.8


def test_from_csv_loads_frequencies_with_custom_columns(tmp_path: Path) -> None:
    input_file = tmp_path / "custom_frequency.csv"

    input_file.write_text(
        "word,frequency\n" "água,6.1\n",
        encoding="utf-8",
    )

    lexicon = FrequencyLexicon.from_csv(
        input_file,
        word_column="word",
        frequency_column="frequency",
        unknown_frequency=-1.0,
    )

    assert lexicon.get("água") == 6.1
    assert lexicon.get("desconhecida") == -1.0


def test_from_csv_normalizes_words_by_stripping_and_lowercasing(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "frequency.csv"

    input_file.write_text(
        "lemma,zipf\n" " Casa ,5.4\n",
        encoding="utf-8",
    )

    lexicon = FrequencyLexicon.from_csv(input_file)

    assert lexicon.get("casa") == 5.4
    assert lexicon.get(" CASA ") == 5.4


def test_from_csv_skips_empty_words_and_invalid_frequency_rows(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "frequency.csv"

    input_file.write_text(
        "lemma,zipf\n" ",5.0\n" "ideia,not_a_number\n" "cachorro,4.7\n",
        encoding="utf-8",
    )

    lexicon = FrequencyLexicon.from_csv(input_file)

    assert lexicon.frequencies == {
        "cachorro": 4.7,
    }


def test_from_csv_overwrites_duplicate_words_with_last_value(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "frequency.csv"

    input_file.write_text(
        "lemma,zipf\n" "casa,5.0\n" "casa,6.0\n",
        encoding="utf-8",
    )

    lexicon = FrequencyLexicon.from_csv(input_file)

    assert lexicon.get("casa") == 6.0


def test_from_csv_raises_file_not_found_for_missing_file(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Frequency file not found"):
        FrequencyLexicon.from_csv(missing_file)


def test_from_csv_raises_value_error_when_csv_has_no_header(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "empty.csv"
    input_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV has no header"):
        FrequencyLexicon.from_csv(input_file)


def test_from_csv_raises_value_error_when_required_columns_are_missing(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "wrong_columns.csv"

    input_file.write_text(
        "word,value\n" "casa,5.4\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing columns"):
        FrequencyLexicon.from_csv(input_file)
