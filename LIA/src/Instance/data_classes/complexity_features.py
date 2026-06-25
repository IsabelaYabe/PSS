from __future__ import annotations

from dataclasses import dataclass, field

from src.Framework.processes.complexity.complexity_feature import MorphologyBasedFeature
from src.Instance.data_classes.lexical import FrequencyLexicon, SimpleWordLexicon
from src.Instance.data_classes.normalization_utils import NormalizationUtils


@dataclass(frozen=True)
class SimpleWordRatioFeature(MorphologyBasedFeature):
    simple_word_lexicon: SimpleWordLexicon = field(
        default_factory=lambda: SimpleWordLexicon(words=frozenset())
    )
    use_lemma: bool = False

    @property
    def name(self) -> str:
        return "simple_word_ratio"

    def extract(self, sentence: str) -> float:
        morphology = self.analyze_sentence(sentence)
        content_words = self.content_words(
            morphology,
            use_lemma=self.use_lemma,
        )

        if not content_words:
            return 0.0

        simple_count = sum(
            1 for word in content_words if self.simple_word_lexicon.contains(word)
        )

        simple_ratio = NormalizationUtils.safe_divide(simple_count, len(content_words))

        return 1.0 - simple_ratio


@dataclass(frozen=True)
class PortugueseFleschFeature(MorphologyBasedFeature):
    @property
    def name(self) -> str:
        return "portuguese_flesch"

    def extract(self, sentence: str) -> float:
        morphology = self.analyze_sentence(sentence)
        words = self.words(morphology)

        if not words:
            return 0.0

        total_syllables = sum(self.count_syllables_pt(word) for word in words)
        syllables_per_word = NormalizationUtils.safe_divide(total_syllables, len(words))

        flesch = 248.835 - 1.015 * len(words) - 84.6 * syllables_per_word

        flesch = NormalizationUtils.clamp(flesch, 0.0, 100.0)

        return 1.0 - (flesch / 100.0)


@dataclass(frozen=True)
class LexicalRarityFeature(MorphologyBasedFeature):
    frequency_lexicon: FrequencyLexicon
    min_zipf: float = 0.0
    max_zipf: float = 7.0
    unknown_word_score: float = 1.0

    @property
    def name(self) -> str:
        return "lexical_rarity_brwac"

    def extract(self, sentence: str) -> float:
        morphology = self.analyze_sentence(sentence)
        lemmas = self.content_words(morphology, use_lemma=True)

        if not lemmas:
            return 0.0

        rarity_scores: list[float] = []

        for lemma in lemmas:
            zipf = self.frequency_lexicon.get(lemma)

            if zipf == self.frequency_lexicon.unknown_frequency:
                rarity_scores.append(self.unknown_word_score)
                continue

            normalized_frequency = NormalizationUtils.min_max_normalize(
                value=zipf,
                min_value=self.min_zipf,
                max_value=self.max_zipf,
            )
            rarity_scores.append(1.0 - normalized_frequency)

        return sum(rarity_scores) / len(rarity_scores)


@dataclass(frozen=True)
class ContentDensityFeature(MorphologyBasedFeature):
    max_density: float = 3.0

    @property
    def name(self) -> str:
        return "content_density"

    def extract(self, sentence: str) -> float:
        morphology = self.analyze_sentence(sentence)

        content_words = self.content_words(morphology)
        function_words = self.function_words(morphology)

        if not content_words:
            return 0.0

        density = NormalizationUtils.safe_divide(
            len(content_words),
            len(function_words),
            default=float(len(content_words)),
        )

        return NormalizationUtils.clamp(density / self.max_density)
