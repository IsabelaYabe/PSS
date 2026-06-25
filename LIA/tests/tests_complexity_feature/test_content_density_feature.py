from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.complexity.complexity_feature import (
    ContentDensityFeature,
)
from LIA.src.Framework.processes.simplify import TextProcessor
from LIA.src.Framework.data_classes.Entities import MorphologyData


class FakeTextProcessor(TextProcessor):
    def __init__(self, morphology: MorphologyData) -> None:
        super().__init__()
        self.morphology = morphology
        self.received_texts: list[str] = []

    def analyze(self, text: str) -> MorphologyData:
        self.received_texts.append(text)
        return self.morphology

    def _extract_morphology(self, text: str) -> MorphologyData:
        return self.analyze(text)

    def process(self, batch_size: int = 1000) -> Path | list[Path]:
        raise NotImplementedError("FakeTextProcessor does not implement process().")


def test_name_returns_expected_metric_name() -> None:
    processor = FakeTextProcessor(
        morphology={
            "tokens": [],
            "pos_tags": [],
            "lemma": [],
            "tag": [],
            "deps": [],
            "verb_inflection": [],
        }
    )

    feature = ContentDensityFeature(text_processor=processor)

    assert feature.name == "content_density"


def test_extract_uses_text_processor_analyze() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", "", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(text_processor=processor)

    feature.extract("O menino leu o livro.")

    assert processor.received_texts == ["O menino leu o livro."]


def test_extract_returns_zero_when_there_are_no_content_words() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "a", "."],
        "pos_tags": ["DET", "DET", "PUNCT"],
        "lemma": ["o", "a", "."],
        "tag": ["TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep"],
        "verb_inflection": ["", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(text_processor=processor)

    assert feature.extract("O a.") == 0.0


def test_extract_calculates_content_density() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", "", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(
        text_processor=processor,
        max_density=3.0,
    )

    score = feature.extract("O menino leu o livro.")

    # Content words: menino, leu, livro = 3
    # Function words: O, o = 2
    # Density = 3 / 2 = 1.5
    # Normalized = 1.5 / 3.0 = 0.5
    assert score == pytest.approx(0.5)


def test_extract_ignores_punctuation() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", ".", "leu", "."],
        "pos_tags": ["DET", "NOUN", "PUNCT", "VERB", "PUNCT"],
        "lemma": ["o", "menino", ".", "ler", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "", "Number=Sing", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(
        text_processor=processor,
        max_density=3.0,
    )

    score = feature.extract("O menino. leu.")

    # Content words: menino, leu = 2
    # Function words: O = 1
    # Density = 2 / 1 = 2
    # Normalized = 2 / 3
    assert score == pytest.approx(2.0 / 3.0)


def test_extract_handles_sentence_without_function_words() -> None:
    morphology: MorphologyData = {
        "tokens": ["Menino", "leu", "livro", "."],
        "pos_tags": ["NOUN", "VERB", "NOUN", "PUNCT"],
        "lemma": ["menino", "ler", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "Number=Sing", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(
        text_processor=processor,
        max_density=3.0,
    )

    score = feature.extract("Menino leu livro.")

    # Content words: menino, leu, livro = 3
    # Function words: 0
    # safe_divide default = len(content_words) = 3
    # Density = 3
    # Normalized = 3 / 3 = 1
    assert score == pytest.approx(1.0)


def test_extract_clamps_score_when_density_is_above_max_density() -> None:
    morphology: MorphologyData = {
        "tokens": ["Menino", "leu", "livro", "difícil", "."],
        "pos_tags": ["NOUN", "VERB", "NOUN", "ADJ", "PUNCT"],
        "lemma": ["menino", "ler", "livro", "difícil", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "Number=Sing", "", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(
        text_processor=processor,
        max_density=2.0,
    )

    score = feature.extract("Menino leu livro difícil.")

    # Content words: 4
    # Function words: 0
    # Density default = 4
    # 4 / 2 = 2, but clamp should limit it to 1.0
    assert score == 1.0


def test_extract_with_custom_max_density_changes_normalization() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", "", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = ContentDensityFeature(
        text_processor=processor,
        max_density=6.0,
    )

    score = feature.extract("O menino leu o livro.")

    # Density = 3 / 2 = 1.5
    # Normalized = 1.5 / 6.0 = 0.25
    assert score == pytest.approx(0.25)
