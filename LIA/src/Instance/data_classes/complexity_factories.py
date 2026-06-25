from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.Framework.processes.complexity.complexity_feature.complexity_feature_extractor import (
    ComplexityFeatureExtractor,
)
from src.Framework.processes.simplify.text_processor import TextProcessor
from src.Instance.data_classes.lexical import FrequencyLexicon, SimpleWordLexicon

if TYPE_CHECKING:
    from src.Framework.data_classes.entities.complexity import ReaderProfile
    from src.Instance.processes.complexity.weighted_complexity_scorer import (
        WeightedComplexityScorer,
    )


@dataclass(frozen=True)
class DefaultFeatureExtractorsFactory:
    """
    Builds the default set of complexity feature extractors.
    """

    text_processor: TextProcessor
    lexical_dir: Path = Path("LIA/resources/lexical")

    def build(self) -> Sequence[ComplexityFeatureExtractor]:
        from src.Instance.processes.complexity.complexity_feature import (
            default_feature_extractors as runtime_module,
        )

        frequency_lexicon = runtime_module.FrequencyLexicon.from_csv(
            self.lexical_dir / "brwac_frequency.csv"
        )

        simple_word_lexicon = runtime_module.SimpleWordLexicon.from_txt(
            self.lexical_dir / "simple_words_biderman.txt"
        )

        return [
            runtime_module.PortugueseFleschFeature(text_processor=self.text_processor),
            runtime_module.ContentDensityFeature(text_processor=self.text_processor),
            runtime_module.LexicalRarityFeature(
                text_processor=self.text_processor,
                frequency_lexicon=frequency_lexicon,
            ),
            runtime_module.SimpleWordRatioFeature(
                text_processor=self.text_processor,
                simple_word_lexicon=simple_word_lexicon,
                use_lemma=True,
            ),
        ]


@dataclass(frozen=True)
class DefaultComplexityScorerFactory:
    """
    Builds the default weighted complexity scorer.
    """

    text_processor: TextProcessor
    reader_profile: "ReaderProfile | None" = None
    lexical_dir: Path = Path("resources/lexical")
    level_thresholds: tuple[float, float] | None = None

    def build(self) -> "WeightedComplexityScorer":
        from src.Instance.processes.complexity.reader_profiles import (
            DYSLEXIA_SUPPORT_PROFILE,
        )
        from src.Instance.processes.complexity.weighted_complexity_scorer import (
            WeightedComplexityScorer,
        )
        from src.Instance.processes.complexity import (
            default_complexity_scorer as runtime_module,
        )

        reader_profile = self.reader_profile or DYSLEXIA_SUPPORT_PROFILE

        feature_extractors = runtime_module.DefaultFeatureExtractorsFactory(
            text_processor=self.text_processor,
            lexical_dir=self.lexical_dir,
        ).build()

        return WeightedComplexityScorer(
            feature_extractors=feature_extractors,
            reader_profile=reader_profile,
            level_thresholds=self.level_thresholds,
        )


__all__ = [
    "DefaultComplexityScorerFactory",
    "DefaultFeatureExtractorsFactory",
    "FrequencyLexicon",
    "SimpleWordLexicon",
]
