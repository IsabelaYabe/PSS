from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from LIA.src.Instance.processes.complexity import default_complexity_scorer as module
from LIA.src.Framework.data_classes.Entities.complexity import ReaderProfile


@dataclass(frozen=True)
class FakeFeatureExtractor:
    name: str
    value: float = 0.0

    def extract(self, sentence: str) -> float:
        return self.value


class FakeDefaultFeatureExtractorsFactory:
    calls: list[dict[str, object]] = []
    features: list[FakeFeatureExtractor] = []

    def __init__(
        self,
        text_processor: object,
        lexical_dir: Path,
    ) -> None:
        self.text_processor = text_processor
        self.lexical_dir = lexical_dir

        self.calls.append(
            {
                "text_processor": text_processor,
                "lexical_dir": lexical_dir,
            }
        )

    def build(self) -> list[FakeFeatureExtractor]:
        return self.features


def test_default_complexity_scorer_factory_uses_dyslexia_support_profile_when_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_text_processor = object()
    lexical_dir = Path("fake/lexical")

    FakeDefaultFeatureExtractorsFactory.calls = []
    FakeDefaultFeatureExtractorsFactory.features = [
        FakeFeatureExtractor(name=name)
        for name in module.DYSLEXIA_SUPPORT_PROFILE.weights
    ]

    monkeypatch.setattr(
        module,
        "DefaultFeatureExtractorsFactory",
        FakeDefaultFeatureExtractorsFactory,
    )

    scorer = module.DefaultComplexityScorerFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=lexical_dir,
    ).build()

    assert isinstance(scorer, module.WeightedComplexityScorer)
    assert scorer.reader_profile is module.DYSLEXIA_SUPPORT_PROFILE

    assert FakeDefaultFeatureExtractorsFactory.calls == [
        {
            "text_processor": fake_text_processor,
            "lexical_dir": lexical_dir,
        }
    ]


def test_default_complexity_scorer_factory_uses_custom_reader_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_profile = ReaderProfile(
        name="custom_profile",
        weights={"feature_a": 1.0},
        simple_threshold=0.20,
        complex_threshold=0.80,
    )

    FakeDefaultFeatureExtractorsFactory.calls = []
    FakeDefaultFeatureExtractorsFactory.features = [
        FakeFeatureExtractor(name="feature_a", value=0.5),
    ]

    monkeypatch.setattr(
        module,
        "DefaultFeatureExtractorsFactory",
        FakeDefaultFeatureExtractorsFactory,
    )

    scorer = module.DefaultComplexityScorerFactory(
        text_processor=object(),  # type: ignore[arg-type]
        reader_profile=custom_profile,
        lexical_dir=Path("fake/lexical"),
    ).build()

    assert isinstance(scorer, module.WeightedComplexityScorer)
    assert scorer.reader_profile == custom_profile
    assert scorer.score("Frase de teste.") == pytest.approx(0.5)


def test_default_complexity_scorer_factory_passes_lexical_dir_to_feature_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_text_processor = object()
    lexical_dir = Path("custom/lexical")

    FakeDefaultFeatureExtractorsFactory.calls = []
    FakeDefaultFeatureExtractorsFactory.features = [
        FakeFeatureExtractor(name=name)
        for name in module.DYSLEXIA_SUPPORT_PROFILE.weights
    ]

    monkeypatch.setattr(
        module,
        "DefaultFeatureExtractorsFactory",
        FakeDefaultFeatureExtractorsFactory,
    )

    module.DefaultComplexityScorerFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=lexical_dir,
    ).build()

    assert FakeDefaultFeatureExtractorsFactory.calls[0]["lexical_dir"] == lexical_dir
