from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})


@dataclass(frozen=True)
class BidermanSimpleWordsBuilderConfig:
    """
    Configuration for building simple word lists from Biderman's dictionary.
    """

    input_encoding: str = "utf-8"
    normalize_unicode_form: str = "NFC"


@dataclass(frozen=True)
class BidermanSimpleWordsBuildResult:
    """
    Result produced by the Biderman simple words builder.
    """

    simple_words: set[str] = field(default_factory=set)
    simple_expressions: set[str] = field(default_factory=set)

    @property
    def n_simple_words(self) -> int:
        return len(self.simple_words)

    @property
    def n_simple_expressions(self) -> int:
        return len(self.simple_expressions)


@dataclass(frozen=True)
class BrwacFrequencyBuilderConfig:
    """
    Configuration for building a lemma frequency dictionary from BrWaC.
    """

    model_name: str = "pt_core_news_lg"
    max_sentences: int | None = None
    batch_size: int = 100
    only_content_words: bool = False
    content_pos: frozenset[str] = DEFAULT_CONTENT_POS


@dataclass(frozen=True)
class LemmaFrequencyEntry:
    """
    Frequency information for one lemma.
    """

    lemma: str
    count: int
    fpm: float
    zipf: float
