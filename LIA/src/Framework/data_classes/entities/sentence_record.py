from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SplitName = Literal["train", "validation", "test"]
CorpusName = Literal["complex", "simple"]


@dataclass(frozen=True)
class SentenceRecord:
    sentence: str
    source: str
    source_type: str
    document_id: str
    corpus: CorpusName | None = None
    split: SplitName | None = None
