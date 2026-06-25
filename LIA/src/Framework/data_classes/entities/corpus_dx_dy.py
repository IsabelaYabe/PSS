from __future__ import annotations

from dataclasses import dataclass, field

from .complexity import ComplexityResult


@dataclass(frozen=True)
class DxDyCorpus:
    """
    Stores the constructed Dx/Dy sentence corpus.

    Dx_pt contains difficult Portuguese sentences.
    Dy_pt contains easy Portuguese sentences.
    """

    dx_pt: list[str] = field(default_factory=list)
    dy_pt: list[str] = field(default_factory=list)

    discarded_from_complex_source: list[str] = field(default_factory=list)
    discarded_from_simple_source: list[str] = field(default_factory=list)

    complex_source_analyses: list[ComplexityResult] = field(default_factory=list)
    simple_source_analyses: list[ComplexityResult] = field(default_factory=list)
