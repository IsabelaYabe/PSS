from __future__ import annotations

import csv

from LIA.src.Framework.data_classes.Entities.complexity import (
    ComplexityLevel,
    ComplexityResult,
)
from LIA.src.Instance.scripts.build_dx_dy_corpus import save_analyses_csv


def test_save_analyses_csv_writes_empty_level_when_analysis_is_unlabeled(tmp_path):
    output_path = tmp_path / "analyses.csv"

    analyses = [
        ComplexityResult(
            sentence="Frase sem rótulo.",
            score=0.456789,
            level=None,
            feature_scores={"fake_feature": 0.25},
            reader_profile="test_profile",
        ),
        ComplexityResult(
            sentence="Frase simples.",
            score=0.123456,
            level=ComplexityLevel.SIMPLE,
            feature_scores={"fake_feature": 0.10},
            reader_profile="test_profile",
        ),
    ]

    save_analyses_csv(output_path, analyses)

    with output_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == [
        {
            "sentence": "Frase sem rótulo.",
            "score": "0.456789",
            "level": "",
            "reader_profile": "test_profile",
            "fake_feature": "0.250000",
        },
        {
            "sentence": "Frase simples.",
            "score": "0.123456",
            "level": "simple",
            "reader_profile": "test_profile",
            "fake_feature": "0.100000",
        },
    ]
