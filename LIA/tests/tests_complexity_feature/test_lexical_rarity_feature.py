from __future__ import annotations

from pathlib import Path

import pytest

from LIA.src.Instance.processes.complexity.complexity_feature import (
    LexicalRarityFeature,
)
from LIA.src.Framework.processes.simplify.text_processor import TextProcessor
from LIA.src.Instance.processes.lexical import FrequencyLexicon
from LIA.src.Framework.data_classes.Entities.text_unit_data import MorphologyData


class FakeTextProcessor(TextProcessor):
    def __init__(self, morphology: MorphologyData) -> None:
        super().__init__()
        self.morphology = morphology

    def analyze(self, text: str) -> MorphologyData:
        return self.morphology

    def _extract_morphology(self, text: str) -> MorphologyData:
        return self.analyze(text)

    def process(self, batch_size: int = 1000) -> Path | list[Path]:
        raise NotImplementedError("FakeTextProcessor does not implement process().")


def test_extract_uses_lemma_frequency_and_returns_average_rarity() -> None:
    processor = FakeTextProcessor(
        morphology={
            "tokens": ["O", "menino", "leu", "o", "livro", "."],
            "pos_tags": ["DET", "NOUN", "VERB", "DET", "NOUN", "PUNCT"],
            "lemma": ["o", "menino", "ler", "o", "livro", "."],
        }
    )
    lexicon = FrequencyLexicon(
        frequencies={
            "menino": 6.0,
            "ler": 5.0,
            "livro": 4.0,
        }
    )

    feature = LexicalRarityFeature(
        text_processor=processor,
        frequency_lexicon=lexicon,
        min_zipf=0.0,
        max_zipf=7.0,
    )

    score = feature.extract("O menino leu o livro.")

    expected = ((1.0 - 6.0 / 7.0) + (1.0 - 5.0 / 7.0) + (1.0 - 4.0 / 7.0)) / 3
    assert score == pytest.approx(expected)


def test_extract_scores_unknown_content_words_as_high_complexity() -> None:
    processor = FakeTextProcessor(
        morphology={
            "tokens": ["vocabulissimo"],
            "pos_tags": ["NOUN"],
            "lemma": ["vocabulissimo"],
        }
    )
    lexicon = FrequencyLexicon(frequencies={}, unknown_frequency=0.0)
    feature = LexicalRarityFeature(
        text_processor=processor,
        frequency_lexicon=lexicon,
        unknown_word_score=1.0,
    )

    assert feature.extract("vocabulissimo") == 1.0


def test_extract_returns_zero_without_content_words() -> None:
    processor = FakeTextProcessor(
        morphology={
            "tokens": ["O", "."],
            "pos_tags": ["DET", "PUNCT"],
            "lemma": ["o", "."],
        }
    )
    lexicon = FrequencyLexicon(frequencies={})
    feature = LexicalRarityFeature(
        text_processor=processor,
        frequency_lexicon=lexicon,
    )

    assert feature.extract("O.") == 0.0
