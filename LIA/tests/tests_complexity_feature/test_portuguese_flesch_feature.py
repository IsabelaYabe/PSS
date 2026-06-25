from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.complexity.complexity_feature import (
    PortugueseFleschFeature,
)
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


def expected_flesch_complexity(
    word_count: int,
    syllables_per_word: float,
) -> float:
    raw_flesch = 248.835 - 1.015 * word_count - 84.6 * syllables_per_word

    clamped_flesch = max(0.0, min(100.0, raw_flesch))

    return 1.0 - (clamped_flesch / 100.0)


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

    feature = PortugueseFleschFeature(text_processor=processor)

    assert feature.name == "portuguese_flesch"


def test_extract_uses_text_processor_analyze() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = PortugueseFleschFeature(text_processor=processor)

    feature.extract("O menino leu o livro.")

    assert processor.received_texts == ["O menino leu o livro."]


def test_extract_returns_zero_when_there_are_no_words() -> None:
    morphology: MorphologyData = {
        "tokens": ["."],
        "pos_tags": ["PUNCT"],
        "lemma": ["."],
        "tag": ["TAG"],
        "deps": ["dep"],
        "verb_inflection": [""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = PortugueseFleschFeature(text_processor=processor)

    assert feature.extract(".") == 0.0


def test_extract_calculates_portuguese_flesch_complexity() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())

    feature = PortugueseFleschFeature(text_processor=processor)

    score = feature.extract("O menino leu o livro.")
    # get_words ignores punctuation:
    # O, menino, leu, o, livro = 5 words
    #
    # Syllables with current heuristic:
    # O = 1
    # menino = 3
    # leu = 1
    # o = 1
    # livro = 2

    expected_score = expected_flesch_complexity(
        word_count=5,
        syllables_per_word=8.0 / 5.0,
    )

    assert score == pytest.approx(expected_score)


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

    feature = PortugueseFleschFeature(text_processor=processor)

    score = feature.extract("O menino. leu.")
    # Words: O, menino, leu = 3
    # Syllables: O=1, menino=3, leu=1

    expected_score = expected_flesch_complexity(
        word_count=3,
        syllables_per_word=5.0 / 3.0,
    )

    assert score == pytest.approx(expected_score)


def test_extract_clamps_flesch_above_100_before_inverting() -> None:
    morphology: MorphologyData = {
        "tokens": ["a"],
        "pos_tags": ["DET"],
        "lemma": ["a"],
        "tag": ["TAG"],
        "deps": ["dep"],
        "verb_inflection": [""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = PortugueseFleschFeature(text_processor=processor)

    score = feature.extract("a")

    # A single short word produces Flesch above 100.
    # The feature clamps it to 100 and returns 1 - 100/100 = 0.
    assert score == 0.0


def test_extract_clamps_flesch_below_zero_before_inverting() -> None:
    morphology: MorphologyData = {
        "tokens": [
            "papapapapapapapapapa",
            "tetetetetetetetetete",
            "riririririririririri",
            "lolololololololololo",
            "susususususususususu",
        ],
        "pos_tags": ["NOUN", "NOUN", "NOUN", "NOUN", "NOUN"],
        "lemma": [
            "papapapapapapapapapa",
            "tetetetetetetetetete",
            "riririririririririri",
            "lolololololololololo",
            "susususususususususu",
        ],
        "tag": ["TAG", "TAG", "TAG", "TAG", "TAG"],
        "deps": ["dep", "dep", "dep", "dep", "dep"],
        "verb_inflection": ["", "", "", "", ""],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = PortugueseFleschFeature(text_processor=processor)

    score = feature.extract(
        "papapapapapapapapapa "
        "tetetetetetetetetete "
        "riririririririririri "
        "lolololololololololo "
        "susususususususususu"
    )

    # The artificial words have many syllable groups.
    # This should push Flesch below 0.
    # The feature clamps it to 0 and returns 1 - 0/100 = 1.
    assert score == 1.0


def test_extract_handles_missing_tokens_key() -> None:
    morphology: MorphologyData = {
        "pos_tags": [],
        "lemma": [],
        "tag": [],
        "deps": [],
        "verb_inflection": [],
    }

    processor = FakeTextProcessor(morphology=morphology)

    feature = PortugueseFleschFeature(text_processor=processor)

    assert feature.extract("") == 0.0
