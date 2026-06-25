from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.train_word_explainer.discriminator_dataset import (
    build_discriminator_examples,
    read_sentences,
    split_examples,
)


def test_read_sentences_ignores_empty_lines(tmp_path: Path):
    path = tmp_path / "sentences.txt"
    path.write_text("Uma frase.\n\nOutra frase.\n", encoding="utf-8")

    assert read_sentences(path) == ["Uma frase.", "Outra frase."]


def test_build_discriminator_examples_labels_simple_and_complex(tmp_path: Path):
    simple_path = tmp_path / "simple.txt"
    complex_path = tmp_path / "complex.txt"

    simple_path.write_text("Frase simples.\n", encoding="utf-8")
    complex_path.write_text("Frase complexa.\n", encoding="utf-8")

    examples = build_discriminator_examples(
        simple_path=simple_path,
        complex_path=complex_path,
        shuffle=False,
    )

    assert len(examples) == 2
    assert examples[0].sentence == "Frase simples."
    assert examples[0].label == "simple"
    assert examples[0].label_id == 0

    assert examples[1].sentence == "Frase complexa."
    assert examples[1].label == "complex"
    assert examples[1].label_id == 1


def test_build_discriminator_examples_requires_both_classes(tmp_path: Path):
    simple_path = tmp_path / "simple.txt"
    complex_path = tmp_path / "complex.txt"

    simple_path.write_text("Frase simples.\n", encoding="utf-8")
    complex_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No complex sentences"):
        build_discriminator_examples(
            simple_path=simple_path,
            complex_path=complex_path,
        )


def test_split_examples_creates_train_and_validation(tmp_path: Path):
    simple_path = tmp_path / "simple.txt"
    complex_path = tmp_path / "complex.txt"

    simple_path.write_text("S1.\nS2.\nS3.\n", encoding="utf-8")
    complex_path.write_text("C1.\nC2.\nC3.\n", encoding="utf-8")

    examples = build_discriminator_examples(
        simple_path=simple_path,
        complex_path=complex_path,
        shuffle=False,
    )

    train, validation = split_examples(
        examples=examples,
        validation_ratio=0.33,
        random_seed=42,
    )

    assert len(train) > 0
    assert len(validation) > 0
    assert len(train) + len(validation) == len(examples)
