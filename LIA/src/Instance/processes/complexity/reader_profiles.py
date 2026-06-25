from __future__ import annotations

from src.Framework.data_classes.entities.complexity import ReaderProfile

# Threshold semantics in the new dataset architecture:
#   simple_threshold=0.30  -> bottom 30% by score are labeled SIMPLE.
#   complex_threshold=0.70 -> sentences above the 70th percentile are labeled COMPLEX.
DYSLEXIA_SUPPORT_PROFILE = ReaderProfile(
    name="dyslexia_support",
    weights={
        "portuguese_flesch": 0.40,
        "content_density": 0.30,
        "lexical_rarity_brwac": 0.10,
        "simple_word_ratio": 0.20,
    },
    simple_threshold=0.30,
    complex_threshold=0.70,
)
