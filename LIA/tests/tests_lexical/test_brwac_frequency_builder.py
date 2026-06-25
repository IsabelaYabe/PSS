from __future__ import annotations

import csv
import gzip
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pytest

from LIA.src.Instance.processes.lexical.builders import (
    brwac_frequency_builder as module,
)
from LIA.src.Instance.processes.lexical.builders import (
    DEFAULT_CONTENT_POS,
    VALID_BRWAC_SUFFIXES,
    BrwacFrequencyBuilder,
    BrwacFrequencyBuilderConfig,
    LemmaFrequencyEntry,
)


@dataclass(frozen=True)
class FakeToken:
    text: str
    lemma_: str = ""
    pos_: str = "NOUN"
    is_space: bool = False
    is_punct: bool = False
    is_alpha: bool = True


class FakeNLP:
    def __init__(self, docs_by_sentence: dict[str, list[FakeToken]]) -> None:
        self.docs_by_sentence = docs_by_sentence
        self.seen_sentences: list[str] = []
        self.batch_sizes: list[int] = []

    def pipe(
        self,
        sentences: Iterable[str],
        batch_size: int,
    ) -> Iterable[list[FakeToken]]:
        self.batch_sizes.append(batch_size)

        for sentence in sentences:
            self.seen_sentences.append(sentence)
            yield self.docs_by_sentence.get(sentence, [])


def write_gzip_text(path: Path, text: str) -> None:
    with gzip.open(path, mode="wt", encoding="utf-8") as file:
        file.write(text)


def test_config_has_expected_defaults() -> None:
    config = BrwacFrequencyBuilderConfig()

    assert config.model_name == "pt_core_news_lg"
    assert config.max_sentences is None
    assert config.batch_size == 100
    assert config.only_content_words is False
    assert config.content_pos == DEFAULT_CONTENT_POS


def test_valid_brwac_suffixes_accept_only_vert_gz() -> None:
    assert VALID_BRWAC_SUFFIXES == [".vert", ".gz"]


def test_lemma_frequency_entry_stores_values() -> None:
    entry = LemmaFrequencyEntry(
        lemma="casa",
        count=10,
        fpm=100.0,
        zipf=2.004321,
    )

    assert entry.lemma == "casa"
    assert entry.count == 10
    assert entry.fpm == 100.0
    assert entry.zipf == 2.004321


def test_validate_input_path_accepts_existing_vert_gz_file(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"
    write_gzip_text(input_path, "conteúdo\n")

    builder = BrwacFrequencyBuilder()

    assert builder.validate_input_path(input_path) == input_path


@pytest.mark.parametrize(
    "filename",
    [
        "brwac.vert",
        "brwac.gz",
        "brwac.txt",
        "brwac.vert.zip",
    ],
)
def test_validate_input_path_rejects_non_vert_gz_files(
    tmp_path: Path,
    filename: str,
) -> None:
    input_path = tmp_path / filename
    input_path.write_text("conteúdo\n", encoding="utf-8")

    builder = BrwacFrequencyBuilder()

    with pytest.raises(ValueError, match="Expected a `.vert.gz` file"):
        builder.validate_input_path(input_path)


def test_validate_input_path_raises_error_when_vert_gz_file_does_not_exist(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "missing.vert.gz"

    builder = BrwacFrequencyBuilder()

    with pytest.raises(FileNotFoundError, match="BrWaC input file not found"):
        builder.validate_input_path(input_path)


def test_open_brwac_file_rejects_plain_vert_file(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert"
    input_path.write_text("conteúdo\n", encoding="utf-8")

    builder = BrwacFrequencyBuilder()

    with pytest.raises(ValueError, match="Expected a `.vert.gz` file"):
        builder.open_brwac_file(input_path)


def test_open_brwac_file_reads_gzip_file(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"
    write_gzip_text(input_path, "conteúdo compactado\n")

    builder = BrwacFrequencyBuilder()

    with builder.open_brwac_file(input_path) as file:
        assert file.read() == "conteúdo compactado\n"


def test_clean_token_line_keeps_only_first_tab_column() -> None:
    builder = BrwacFrequencyBuilder()

    assert builder.clean_token_line("casa\tNOUN\tlemma") == "casa"
    assert builder.clean_token_line("  menina  ") == "menina"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("<doc id='1'>", True),
        ("</doc>", True),
        ("<metadata>", True),
        ("casa", False),
        ("menina\tNOUN", False),
    ],
)
def test_is_xml_tag(line: str, expected: bool) -> None:
    builder = BrwacFrequencyBuilder()

    assert builder.is_xml_tag(line) is expected


def test_iter_sentences_reconstructs_brwac_sentences(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"

    write_gzip_text(
        input_path,
        "<doc id='1'>\n"
        "<p>\n"
        "<s>\n"
        "Olá\n"
        "<g/>\n"
        ",\n"
        "mundo\n"
        "<g/>\n"
        "!\n"
        "</s>\n"
        "<s>\n"
        "Bom\n"
        "dia\n"
        "</s>\n"
        "</p>\n"
        "</doc>\n",
    )

    builder = BrwacFrequencyBuilder()

    sentences = list(builder.iter_sentences(input_path))

    assert sentences == [
        "Olá, mundo!",
        "Bom dia",
    ]


def test_iter_sentences_respects_max_sentences(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"

    write_gzip_text(
        input_path,
        "<s>\n" "Primeira\n" "frase\n" "</s>\n" "<s>\n" "Segunda\n" "frase\n" "</s>\n",
    )

    builder = BrwacFrequencyBuilder()

    sentences = list(builder.iter_sentences(input_path, max_sentences=1))

    assert sentences == ["Primeira frase"]


def test_is_valid_token_accepts_regular_alpha_token() -> None:
    builder = BrwacFrequencyBuilder()

    token = FakeToken(text="casa", lemma_="casa", pos_="NOUN")

    assert builder.is_valid_token(token) is True


@pytest.mark.parametrize(
    "token",
    [
        FakeToken(text=" ", is_space=True),
        FakeToken(text=".", is_punct=True, is_alpha=False),
        FakeToken(text="123", is_alpha=False),
    ],
)
def test_is_valid_token_rejects_invalid_tokens(token: FakeToken) -> None:
    builder = BrwacFrequencyBuilder()

    assert builder.is_valid_token(token) is False


def test_is_valid_token_filters_non_content_words_when_enabled() -> None:
    config = BrwacFrequencyBuilderConfig(only_content_words=True)
    builder = BrwacFrequencyBuilder(config=config)

    noun = FakeToken(text="casa", lemma_="casa", pos_="NOUN")
    determiner = FakeToken(text="a", lemma_="o", pos_="DET")

    assert builder.is_valid_token(noun) is True
    assert builder.is_valid_token(determiner) is False


def test_normalize_lemma_uses_lemma_when_available() -> None:
    builder = BrwacFrequencyBuilder()

    token = FakeToken(text="Cães", lemma_=" Cão ")

    assert builder.normalize_lemma(token) == "cão"


def test_normalize_lemma_falls_back_to_token_text() -> None:
    builder = BrwacFrequencyBuilder()

    token = FakeToken(text="Cães", lemma_="")

    assert builder.normalize_lemma(token) == "cães"


def test_build_frequency_entries_computes_fpm_and_zipf() -> None:
    builder = BrwacFrequencyBuilder()

    entries = builder.build_frequency_entries(
        counter=Counter(
            {
                "casa": 2,
                "menina": 1,
            }
        ),
        total_tokens=4,
    )

    assert entries[0].lemma == "casa"
    assert entries[0].count == 2
    assert entries[0].fpm == pytest.approx(500_000.0)
    assert entries[0].zipf == pytest.approx(math.log10(500_000.0 + 1.0))

    assert entries[1].lemma == "menina"
    assert entries[1].count == 1
    assert entries[1].fpm == pytest.approx(250_000.0)
    assert entries[1].zipf == pytest.approx(math.log10(250_000.0 + 1.0))


def test_save_csv_writes_frequency_entries(tmp_path: Path) -> None:
    output_path = tmp_path / "brwac_frequency.csv"

    entries = [
        LemmaFrequencyEntry(
            lemma="casa",
            count=2,
            fpm=500_000.0,
            zipf=5.69897087,
        ),
        LemmaFrequencyEntry(
            lemma="menina",
            count=1,
            fpm=250_000.0,
            zipf=5.39794101,
        ),
    ]

    builder = BrwacFrequencyBuilder()

    returned_path = builder.save_csv(entries=entries, output_path=output_path)

    assert returned_path == output_path

    with output_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == [
        {
            "lemma": "casa",
            "count": "2",
            "fpm": "500000.00000000",
            "zipf": "5.69897087",
        },
        {
            "lemma": "menina",
            "count": "1",
            "fpm": "250000.00000000",
            "zipf": "5.39794101",
        },
    ]


def test_count_lemmas_counts_valid_tokens_from_fake_nlp(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"

    write_gzip_text(
        input_path,
        "<s>\n" "A\n" "casa\n" "caiu\n" "<g/>\n" ".\n" "</s>\n",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            "A casa caiu.": [
                FakeToken(text="A", lemma_="o", pos_="DET"),
                FakeToken(text="casa", lemma_="casa", pos_="NOUN"),
                FakeToken(text="caiu", lemma_="cair", pos_="VERB"),
                FakeToken(
                    text=".",
                    lemma_=".",
                    pos_="PUNCT",
                    is_punct=True,
                    is_alpha=False,
                ),
            ]
        }
    )

    config = BrwacFrequencyBuilderConfig(batch_size=7)
    builder = BrwacFrequencyBuilder(config=config, nlp=fake_nlp)

    counter, total_tokens = builder.count_lemmas(input_path)

    assert counter == Counter(
        {
            "o": 1,
            "casa": 1,
            "cair": 1,
        }
    )
    assert total_tokens == 3
    assert fake_nlp.seen_sentences == ["A casa caiu."]
    assert fake_nlp.batch_sizes == [7]


def test_count_lemmas_filters_only_content_words_when_enabled(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"

    write_gzip_text(
        input_path,
        "<s>\n" "A\n" "casa\n" "caiu\n" "</s>\n",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            "A casa caiu": [
                FakeToken(text="A", lemma_="o", pos_="DET"),
                FakeToken(text="casa", lemma_="casa", pos_="NOUN"),
                FakeToken(text="caiu", lemma_="cair", pos_="VERB"),
            ]
        }
    )

    config = BrwacFrequencyBuilderConfig(only_content_words=True)
    builder = BrwacFrequencyBuilder(config=config, nlp=fake_nlp)

    counter, total_tokens = builder.count_lemmas(input_path)

    assert counter == Counter(
        {
            "casa": 1,
            "cair": 1,
        }
    )
    assert total_tokens == 2


def test_build_creates_frequency_csv(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"
    output_path = tmp_path / "brwac_frequency.csv"

    write_gzip_text(
        input_path,
        "<s>\n" "casa\n" "caiu\n" "</s>\n",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            "casa caiu": [
                FakeToken(text="casa", lemma_="casa", pos_="NOUN"),
                FakeToken(text="caiu", lemma_="cair", pos_="VERB"),
            ]
        }
    )

    builder = BrwacFrequencyBuilder(nlp=fake_nlp)

    returned_path = builder.build(
        input_path=input_path,
        output_path=output_path,
    )

    assert returned_path == output_path
    assert output_path.exists()

    with output_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == [
        {
            "lemma": "casa",
            "count": "1",
            "fpm": "500000.00000000",
            "zipf": f"{math.log10(500_000.0 + 1.0):.8f}",
        },
        {
            "lemma": "cair",
            "count": "1",
            "fpm": "500000.00000000",
            "zipf": f"{math.log10(500_000.0 + 1.0):.8f}",
        },
    ]


def test_build_raises_error_when_no_valid_tokens_are_processed(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert.gz"
    output_path = tmp_path / "brwac_frequency.csv"

    write_gzip_text(
        input_path,
        "<s>\n" ".\n" "</s>\n",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            ".": [
                FakeToken(
                    text=".",
                    lemma_=".",
                    pos_="PUNCT",
                    is_punct=True,
                    is_alpha=False,
                )
            ]
        }
    )

    builder = BrwacFrequencyBuilder(nlp=fake_nlp)

    with pytest.raises(ValueError, match="No valid tokens"):
        builder.build(
            input_path=input_path,
            output_path=output_path,
        )


def test_build_rejects_plain_vert_file_before_processing(tmp_path: Path) -> None:
    input_path = tmp_path / "brwac.vert"
    output_path = tmp_path / "brwac_frequency.csv"

    input_path.write_text(
        "<s>\n" "casa\n" "</s>\n",
        encoding="utf-8",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            "casa": [
                FakeToken(text="casa", lemma_="casa", pos_="NOUN"),
            ]
        }
    )

    builder = BrwacFrequencyBuilder(nlp=fake_nlp)

    with pytest.raises(ValueError, match="Expected a `.vert.gz` file"):
        builder.build(
            input_path=input_path,
            output_path=output_path,
        )

    assert fake_nlp.seen_sentences == []
    assert not output_path.exists()


def test_count_lemmas_rejects_plain_vert_file_before_loading_nlp(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "brwac.vert"
    input_path.write_text(
        "<s>\n" "casa\n" "</s>\n",
        encoding="utf-8",
    )

    fake_nlp = FakeNLP(
        docs_by_sentence={
            "casa": [
                FakeToken(text="casa", lemma_="casa", pos_="NOUN"),
            ]
        }
    )

    builder = BrwacFrequencyBuilder(nlp=fake_nlp)

    with pytest.raises(ValueError, match="Expected a `.vert.gz` file"):
        builder.count_lemmas(input_path)

    assert fake_nlp.seen_sentences == []


def test_get_nlp_lazily_loads_spacy_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_nlp = object()
    calls: list[tuple[str, list[str]]] = []

    def fake_spacy_load(model_name: str, disable: list[str]) -> object:
        calls.append((model_name, disable))
        return fake_nlp

    monkeypatch.setattr(module.spacy, "load", fake_spacy_load)

    config = BrwacFrequencyBuilderConfig(model_name="fake_model")
    builder = BrwacFrequencyBuilder(config=config)

    first_nlp = builder._get_nlp()
    second_nlp = builder._get_nlp()

    assert first_nlp is fake_nlp
    assert second_nlp is fake_nlp
    assert calls == [
        ("fake_model", ["parser", "ner"]),
    ]
