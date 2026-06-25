__all__ = [
    "BidermanSimpleWordsBuildResult",
    "BidermanSimpleWordsBuilderConfig",
    "BrwacFrequencyBuilderConfig",
    "ContentDensityFeature",
    "DefaultComplexityScorerFactory",
    "DefaultFeatureExtractorsFactory",
    "ExplanationResult",
    "FillingResult",
    "FillingSubstitution",
    "FrequencyLexicon",
    "LemmaFrequencyEntry",
    "LexicalRarityFeature",
    "PortugueseFleschFeature",
    "SimpleWordLexicon",
    "SimpleWordRatioFeature",
    "WordExplanation",
]

_EXPORT_MODULES = {
    "BidermanSimpleWordsBuildResult": "lexical_builders",
    "BidermanSimpleWordsBuilderConfig": "lexical_builders",
    "BrwacFrequencyBuilderConfig": "lexical_builders",
    "ContentDensityFeature": "complexity_features",
    "DefaultComplexityScorerFactory": "complexity_factories",
    "DefaultFeatureExtractorsFactory": "complexity_factories",
    "ExplanationResult": "word_explainer",
    "FillingResult": "word_explainer",
    "FillingSubstitution": "word_explainer",
    "FrequencyLexicon": "lexical",
    "LemmaFrequencyEntry": "lexical_builders",
    "LexicalRarityFeature": "complexity_features",
    "PortugueseFleschFeature": "complexity_features",
    "SimpleWordLexicon": "lexical",
    "SimpleWordRatioFeature": "complexity_features",
    "WordExplanation": "word_explainer",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)

    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value
