from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DiscriminatorLabel = Literal["simple", "complex"]

LABEL2ID: dict[DiscriminatorLabel, int] = {
    "simple": 0,
    "complex": 1,
}

ID2LABEL: dict[int, DiscriminatorLabel] = {
    0: "simple",
    1: "complex",
}


@dataclass(frozen=True)
class Discriminator:
    sentence: str
    label: DiscriminatorLabel

    @property
    def label_id(self) -> int:
        return LABEL2ID[self.label]
