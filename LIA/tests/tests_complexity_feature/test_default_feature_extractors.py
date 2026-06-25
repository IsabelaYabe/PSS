from __future__ import annotations

from pathlib import Path
from typing import Any

from LIA.src.Instance.processes.complexity import (
    default_feature_extractors as module,
)


class FakeFrequencyLexicon:
    pass


class FakeSimpleWordLexicon:
    pass


def test_default_feature_extractors_factory_returns_expected_features(
    monkeypatch,
) -> None:
    lexical_dir = Path("fake/lexical")
    fake_text_processor = object()

    calls: dict[str, Any] = {}

    def fake_frequency_from_csv(path: Path) -> FakeFrequencyLexicon:
        calls["frequency_path"] = path
        return FakeFrequencyLexicon()

    def fake_simple_word_from_txt(path: Path) -> FakeSimpleWordLexicon:
        calls["simple_words_path"] = path
        return FakeSimpleWordLexicon()

    monkeypatch.setattr(
        module.FrequencyLexicon,
        "from_csv",
        fake_frequency_from_csv,
    )
    monkeypatch.setattr(
        module.SimpleWordLexicon,
        "from_txt",
        fake_simple_word_from_txt,
    )

    features = module.DefaultFeatureExtractorsFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=lexical_dir,
    ).build()

    assert [feature.name for feature in features] == [
        "portuguese_flesch",
        "content_density",
        "lexical_rarity_brwac",
        "simple_word_ratio",
    ]

    assert calls["frequency_path"] == lexical_dir / "brwac_frequency.csv"
    assert calls["simple_words_path"] == lexical_dir / "simple_words_biderman.txt"


def test_default_feature_extractors_factory_injects_same_text_processor(
    monkeypatch,
) -> None:
    fake_text_processor = object()

    monkeypatch.setattr(
        module.FrequencyLexicon,
        "from_csv",
        lambda path: FakeFrequencyLexicon(),
    )
    monkeypatch.setattr(
        module.SimpleWordLexicon,
        "from_txt",
        lambda path: FakeSimpleWordLexicon(),
    )

    features = module.DefaultFeatureExtractorsFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=Path("fake/lexical"),
    ).build()

    for feature in features:
        assert feature.text_processor is fake_text_processor


def test_default_feature_extractors_factory_injects_same_simple_word_lexicon(
    monkeypatch,
) -> None:
    fake_text_processor = object()
    fake_simple_word_lexicon = FakeSimpleWordLexicon()

    monkeypatch.setattr(
        module.FrequencyLexicon,
        "from_csv",
        lambda path: FakeFrequencyLexicon(),
    )
    monkeypatch.setattr(
        module.SimpleWordLexicon,
        "from_txt",
        lambda path: fake_simple_word_lexicon,
    )

    features = module.DefaultFeatureExtractorsFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=Path("fake/lexical"),
    ).build()

    simple_word_ratio_feature = features[3]

    assert simple_word_ratio_feature.name == "simple_word_ratio"

    assert simple_word_ratio_feature.simple_word_lexicon is fake_simple_word_lexicon


def test_default_feature_extractors_factory_injects_same_frequency_lexicon(
    monkeypatch,
) -> None:
    fake_text_processor = object()
    fake_frequency_lexicon = FakeFrequencyLexicon()

    monkeypatch.setattr(
        module.FrequencyLexicon,
        "from_csv",
        lambda path: fake_frequency_lexicon,
    )
    monkeypatch.setattr(
        module.SimpleWordLexicon,
        "from_txt",
        lambda path: FakeSimpleWordLexicon(),
    )

    features = module.DefaultFeatureExtractorsFactory(
        text_processor=fake_text_processor,  # type: ignore[arg-type]
        lexical_dir=Path("fake/lexical"),
    ).build()

    lexical_rarity_feature = features[2]

    assert lexical_rarity_feature.frequency_lexicon is fake_frequency_lexicon
