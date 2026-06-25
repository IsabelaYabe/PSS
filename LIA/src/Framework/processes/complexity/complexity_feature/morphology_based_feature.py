from __future__ import annotations

from dataclasses import dataclass

from src.Framework.processes.simplify.text_processor import TextProcessor
from src.Framework.data_classes.entities.text_unit_data import MorphologyData

from .complexity_feature_extractor import ComplexityFeatureExtractor
from .morphology_complexity_utils import MorphologyComplexityUtils


@dataclass(frozen=True)
class MorphologyBasedFeature(ComplexityFeatureExtractor):
    text_processor: TextProcessor

    def analyze_sentence(self, sentence: str) -> MorphologyData:
        return self.text_processor.analyze(sentence)

    def normalize_word(self, word: str) -> str:
        return MorphologyComplexityUtils.normalize_word(word)

    def count_syllables_pt(self, word: str) -> int:
        return MorphologyComplexityUtils.count_syllables_pt(word)

    def words(self, morphology: MorphologyData) -> list[str]:
        return MorphologyComplexityUtils.get_words(morphology)

    def content_words(
        self,
        morphology: MorphologyData,
        use_lemma: bool = False,
    ) -> list[str]:
        return MorphologyComplexityUtils.get_content_words(
            morphology, use_lemma=use_lemma
        )

    def function_words(self, morphology: MorphologyData) -> list[str]:
        return MorphologyComplexityUtils.get_function_words(morphology)
