from __future__ import annotations

from pathlib import Path

from LIA.src.Framework.processes.complexity.complexity_feature import (
    MorphologyBasedFeature,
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


class ConcreteMorphologyFeature(MorphologyBasedFeature):
    @property
    def name(self) -> str:
        return "concrete_morphology_feature"

    def extract(self, sentence: str) -> float:
        morphology = self.analyze_sentence(sentence)
        return float(len(self.words(morphology)))


def basic_morphology() -> MorphologyData:
    return {
        "tokens": ["O", "menino", "leu", "o", "livro", "."],
        "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
        "lemma": ["o", "menino", "ler", "o", "livro", "."],
    }


def test_analyze_sentence_delegates_to_text_processor() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())
    feature = ConcreteMorphologyFeature(text_processor=processor)

    morphology = feature.analyze_sentence("O menino leu o livro.")

    assert morphology == basic_morphology()
    assert processor.received_texts == ["O menino leu o livro."]


def test_words_delegates_to_morphology_utils() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())
    feature = ConcreteMorphologyFeature(text_processor=processor)

    assert feature.words(basic_morphology()) == ["O", "menino", "leu", "o", "livro"]


def test_content_words_can_use_tokens_or_lemmas() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())
    feature = ConcreteMorphologyFeature(text_processor=processor)

    assert feature.content_words(basic_morphology()) == ["menino", "leu", "livro"]
    assert feature.content_words(basic_morphology(), use_lemma=True) == [
        "menino",
        "ler",
        "livro",
    ]


def test_function_words_delegates_to_morphology_utils() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())
    feature = ConcreteMorphologyFeature(text_processor=processor)

    assert feature.function_words(basic_morphology()) == ["o", "o"]


def test_normalize_word_and_count_syllables_helpers() -> None:
    processor = FakeTextProcessor(morphology=basic_morphology())
    feature = ConcreteMorphologyFeature(text_processor=processor)

    assert feature.normalize_word("  ÁRVORE ") == "árvore"
    assert feature.count_syllables_pt("menino") == 3
