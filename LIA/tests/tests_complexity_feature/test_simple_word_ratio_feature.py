from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.complexity.complexity_feature import (
    SimpleWordRatioFeature,
)
from LIA.src.Instance.processes.lexical.simple_word_lexicon import SimpleWordLexicon
from LIA.src.Framework.processes.simplify.text_processor import TextProcessor
from LIA.src.Framework.data_classes.Entities.text_unit_data import MorphologyData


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


def simple_lexicon(*words: str) -> SimpleWordLexicon:
    return SimpleWordLexicon(
        words=frozenset(SimpleWordLexicon.normalize(word) for word in words)
    )


def basic_morphology() -> MorphologyData:
    return {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", "", "", ""],
    }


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

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon(),
    )

    assert feature.name == "simple_word_ratio"


def test_extract_uses_text_processor_analyze() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino", "leu", "livro"),
    )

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

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("o", "a"),
    )

    assert feature.extract("O a.") == 0.0


def test_extract_returns_zero_complexity_when_all_content_words_are_simple() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino", "leu", "livro"),
    )

    score = feature.extract("O menino leu o livro.")

    assert score == 0.0


def test_extract_returns_one_complexity_when_no_content_words_are_simple() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("casa", "tempo"),
    )

    score = feature.extract("O menino leu o livro.")

    assert score == 1.0


def test_extract_calculates_partial_simple_word_ratio() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino", "livro"),
    )

    score = feature.extract("O menino leu o livro.")

    assert score == pytest.approx(1.0 / 3.0)


def test_extract_uses_simple_word_lexicon_normalization_for_case() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "Menino", "leu", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "PUNCT"],
        "lemma": ["o", "menino", "ler", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("MENINO", "LEU"),
    )

    score = feature.extract("O Menino leu.")

    assert score == 0.0


def test_extract_uses_simple_word_lexicon_normalization_for_accents() -> None:
    morphology: MorphologyData = {
        "tokens": ["A", "Árvore", "cresceu", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "PUNCT"],
        "lemma": ["o", "árvore", "crescer", "."],
        "tag": ["TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "Number=Sing", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("árvore", "cresceu"),
    )

    score = feature.extract("A Árvore cresceu.")

    assert score == 0.0


def test_extract_can_use_lemmas_instead_of_tokens() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino", "ler", "livro"),
        use_lemma=True,
    )

    score = feature.extract("O menino leu o livro.")

    assert score == 0.0


def test_extract_without_lemma_uses_surface_tokens() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino", "ler", "livro"),
        use_lemma=False,
    )

    score = feature.extract("O menino leu o livro.")

    assert score == pytest.approx(1.0 / 3.0)


def test_extract_ignores_punctuation() -> None:
    morphology: MorphologyData = {
        "tokens": ["O", "menino", ".", "leu", "!"],
        "pos_tags": ["DET", "NOUN", "PUNCT", "VERB", "PUNCT"],
        "lemma": ["o", "menino", ".", "ler", "!"],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "", "Number=Sing", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino"),
    )

    score = feature.extract("O menino. leu!")

    assert score == pytest.approx(0.5)


def test_extract_handles_missing_tokens_key() -> None:
    morphology: MorphologyData = {
        "pos_tags": [],
        "lemma": [],
        "tag": [],
        "deps": [],
        "verb_inflection": [],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = SimpleWordRatioFeature(
        text_processor=processor,
        simple_word_lexicon=simple_lexicon("menino"),
    )

    assert feature.extract("") == 0.0
