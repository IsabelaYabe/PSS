from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from LIA.src.Framework.processes.dataset.sentence_split_dataset_builder import (
    SentenceNormalizer,
    SentenceSplitDatasetBuilder,
    TsvSentenceExtractor,
)


class FakeSentenceExtractor:
    """Small in-memory extractor used to keep builder tests independent of real PDFs."""

    def __init__(self, sentences_by_file_name: dict[str, list[str]]) -> None:
        self.sentences_by_file_name = sentences_by_file_name

    def extract_sentences(self, input_file: Path) -> list[str]:
        return list(self.sentences_by_file_name.get(input_file.name, []))


COMPLEX_SENTENCES = [
    "A leitura daquele relatório exigiu atenção cuidadosa.",
    "A leitura daquele relatório exigiu atenção cuidadosa.",  # duplicate
    "Este texto aparece nos dois corpus.",  # cross-corpus overlap
    "O magistrado deferiu a liminar provisória.",
    "A hipótese demandava interpretação minuciosa dos dados.",
    "O relatório apresentou argumentos bastante sofisticados.",
    "Fragmento",  # invalid: too short
]

SIMPLE_SENTENCES = [
    "A menina leu o livro com calma.",
    "Este texto aparece nos dois corpus.",  # cross-corpus overlap
    "O cachorro correu pelo jardim.",
    "A criança abriu a porta devagar.",
    "O aluno escreveu uma carta simples.",
]


def make_builder(
    *,
    complex_sentences: list[str] | None = None,
    simple_sentences: list[str] | None = None,
    train_ratio: float = 0.50,
    validation_ratio: float = 0.25,
    test_ratio: float = 0.25,
    random_seed: int = 123,
) -> SentenceSplitDatasetBuilder:
    pdf_extractor = FakeSentenceExtractor(
        {"complex.pdf": complex_sentences or COMPLEX_SENTENCES}
    )
    delimited_extractor = FakeSentenceExtractor(
        {"simple.tsv": simple_sentences or SIMPLE_SENTENCES}
    )

    return SentenceSplitDatasetBuilder(
        pdf_extractor=pdf_extractor,
        delimited_extractor=delimited_extractor,
        normalizer=SentenceNormalizer(min_words=3, max_words=30),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )


def test_sentence_normalizer_cleans_text_and_filters_invalid_candidates() -> None:
    normalizer = SentenceNormalizer(min_words=2, max_words=6)

    assert normalizer.normalize("  Olá&nbsp; mundo   !  ") == "Olá mundo!"
    assert normalizer.normalize("<p>Esta é uma frase válida.</p>") == (
        "Esta é uma frase válida."
    )
    assert normalizer.normalize("Espere...... isso mudou.") == "Espere... isso mudou."

    normalized = normalizer.normalize_many(
        [
            "  Olá&nbsp; mundo   !  ",
            "<p>Esta é uma frase válida.</p>",
            "12345",
            "Oi",
            "!!! --- ///",
        ]
    )

    assert normalized == ["Olá mundo!", "Esta é uma frase válida."]


def test_tsv_sentence_extractor_reads_tsv_and_splits_text_column(tmp_path: Path) -> None:
    input_file = tmp_path / "sentences.tsv"
    input_file.write_text(
        "id\ttext\n"
        "1\tPrimeira frase válida. Segunda frase também válida! "
        "Terceira frase válida?\n",
        encoding="utf-8",
    )

    extractor = TsvSentenceExtractor(text_column="text")

    assert extractor.extract_sentences(input_file) == [
        "Primeira frase válida.",
        "Segunda frase também válida!",
        "Terceira frase válida?",
    ]


def test_tsv_sentence_extractor_reads_csv_and_handles_html_breaks(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "sentences.csv"
    input_file.write_text(
        'id,text\n1,"Primeira frase válida.<br>Segunda frase válida."\n',
        encoding="utf-8",
    )

    extractor = TsvSentenceExtractor(text_column="text")

    assert extractor.extract_sentences(input_file) == [
        "Primeira frase válida.",
        "Segunda frase válida.",
    ]


def test_tsv_sentence_extractor_rejects_missing_text_column(tmp_path: Path) -> None:
    input_file = tmp_path / "sentences.tsv"
    input_file.write_text("id\tbody\n1\tTexto válido aqui.\n", encoding="utf-8")

    extractor = TsvSentenceExtractor(text_column="text")

    with pytest.raises(ValueError, match="Column 'text' not found"):
        extractor.extract_sentences(input_file)


def test_tsv_sentence_extractor_rejects_unsupported_delimited_extension(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "sentences.json"
    extractor = TsvSentenceExtractor(text_column="text")

    with pytest.raises(ValueError, match="Unsupported delimited file extension"):
        extractor.extract_sentences(input_file)


def test_builder_builds_balanced_dataset_with_metadata_dedup_and_overlap_removal() -> None:
    builder = make_builder()

    dataset = builder.build(
        complex_corpus_files=[Path("complex.pdf")],
        simple_corpus_files=[Path("simple.tsv")],
    )

    records = dataset.all_records()
    sentences = [record.sentence for record in records]

    # After filtering, complex has 4 unique records and simple has 4 unique records.
    assert len(records) == 8
    assert Counter(record.corpus for record in records) == {"complex": 4, "simple": 4}

    # Duplicate inside the complex corpus is kept only once.
    assert sentences.count("A leitura daquele relatório exigiu atenção cuidadosa.") == 1

    # Same sentence appearing in both corpora is removed from both sides.
    assert "Este texto aparece nos dois corpus." not in sentences

    # Invalid short candidate is removed by SentenceNormalizer.
    assert "Fragmento" not in sentences

    # Metadata comes from the input path and from the corpus role.
    by_corpus = {record.corpus: record for record in records}
    assert by_corpus["complex"].source_type == "pdf"
    assert by_corpus["complex"].document_id == "complex.pdf"
    assert by_corpus["simple"].source_type == "tsv"
    assert by_corpus["simple"].document_id == "simple.tsv"

    # Splitting is done independently per corpus, then merged, so each split is balanced.
    assert len(dataset.train) == 4
    assert len(dataset.validation) == 2
    assert len(dataset.test) == 2
    assert Counter(record.corpus for record in dataset.train) == {
        "complex": 2,
        "simple": 2,
    }
    assert Counter(record.corpus for record in dataset.validation) == {
        "complex": 1,
        "simple": 1,
    }
    assert Counter(record.corpus for record in dataset.test) == {
        "complex": 1,
        "simple": 1,
    }

    assert {record.split for record in dataset.train} == {"train"}
    assert {record.split for record in dataset.validation} == {"validation"}
    assert {record.split for record in dataset.test} == {"test"}


def test_builder_accepts_backward_compatible_pdf_and_tsv_aliases() -> None:
    builder = make_builder()

    dataset = builder.build(
        pdf_files=[Path("complex.pdf")],
        tsv_files=[Path("simple.tsv")],
    )

    assert len(dataset.all_records()) == 8
    assert Counter(record.corpus for record in dataset.all_records()) == {
        "complex": 4,
        "simple": 4,
    }


def test_builder_accepts_legacy_tsv_extractor_constructor_argument() -> None:
    pdf_extractor = FakeSentenceExtractor({"complex.pdf": COMPLEX_SENTENCES})
    tsv_extractor = FakeSentenceExtractor({"simple.tsv": SIMPLE_SENTENCES})

    builder = SentenceSplitDatasetBuilder(
        pdf_extractor=pdf_extractor,
        tsv_extractor=tsv_extractor,
        normalizer=SentenceNormalizer(min_words=3, max_words=30),
        train_ratio=0.50,
        validation_ratio=0.25,
        test_ratio=0.25,
        random_seed=123,
    )

    dataset = builder.build(
        complex_corpus_files=[Path("complex.pdf")],
        simple_corpus_files=[Path("simple.tsv")],
    )

    assert len(dataset.all_records()) == 8


def test_builder_rejects_invalid_split_ratios() -> None:
    with pytest.raises(ValueError, match="should sum 1.0"):
        make_builder(train_ratio=0.70, validation_ratio=0.20, test_ratio=0.20)


def test_builder_rejects_missing_delimited_extractor() -> None:
    with pytest.raises(ValueError, match="delimited_extractor or tsv_extractor"):
        SentenceSplitDatasetBuilder(
            pdf_extractor=FakeSentenceExtractor({}),
            normalizer=SentenceNormalizer(min_words=3, max_words=30),
        )


def test_builder_rejects_missing_normalizer() -> None:
    with pytest.raises(ValueError, match="normalizer is required"):
        SentenceSplitDatasetBuilder(
            pdf_extractor=FakeSentenceExtractor({}),
            delimited_extractor=FakeSentenceExtractor({}),
        )


def test_builder_rejects_unsupported_corpus_file_extension() -> None:
    builder = make_builder()

    with pytest.raises(ValueError, match="Unsupported corpus file extension"):
        builder.build(
            complex_corpus_files=[Path("complex.docx")],
            simple_corpus_files=[Path("simple.tsv")],
        )


def test_builder_rejects_empty_corpora_after_overlap_removal() -> None:
    builder = make_builder(
        complex_sentences=["Mesma frase aparece nos dois lados."],
        simple_sentences=["Mesma frase aparece nos dois lados."],
    )

    with pytest.raises(ValueError, match="Both corpora must contain at least one"):
        builder.build(
            complex_corpus_files=[Path("complex.pdf")],
            simple_corpus_files=[Path("simple.tsv")],
        )


def test_dataset_save_txt_and_csv(tmp_path: Path) -> None:
    builder = make_builder()
    dataset = builder.build(
        complex_corpus_files=[Path("complex.pdf")],
        simple_corpus_files=[Path("simple.tsv")],
    )

    output_dir = tmp_path / "sentence_splits"
    txt_paths = dataset.save_txt(output_dir)
    csv_path = dataset.save_csv(output_dir / "sentence_splits.csv")

    assert {path.name for path in txt_paths} == {
        "train_sentences.txt",
        "validation_sentences.txt",
        "test_sentences.txt",
    }

    for split_name in ["train", "validation", "test"]:
        split_path = output_dir / f"{split_name}_sentences.txt"
        lines = split_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(getattr(dataset, split_name))

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(dataset.all_records())
    assert set(rows[0].keys()) == {
        "sentence",
        "source",
        "source_type",
        "document_id",
        "corpus",
        "split",
    }
    assert Counter(row["corpus"] for row in rows) == {"complex": 4, "simple": 4}
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
