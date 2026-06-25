from __future__ import annotations

import json
from pathlib import Path

from src.Framework.processes.simplify.text_processor import TextProcessor
from src.Framework.processes.train_word_explainer.edit_predictor_data import (
    EditPredictorRecord,
)
from src.Instance.processes.train_word_explainer.edit_predictor_alignment import (
    align_complex_words_to_tokens,
)


class EditPredictorDatasetBuilder:
    """Builds token-level training data for the Edit Predictor.

    The builder receives raw pseudo-labels produced by a difficult-word labeler,
    tokenizes each sentence with the configured TextProcessor, aligns complex
    words to tokens, and writes a JSONL dataset with K/M labels.

    Args:
        text_processor: Text processor used to extract token-aligned morphology.
    """

    def __init__(self, text_processor: TextProcessor) -> None:
        self.text_processor = text_processor

    def build_from_pseudo_labels(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> list[EditPredictorRecord]:
        """Build an Edit Predictor dataset from raw pseudo-labels.

        Args:
            input_path: JSONL file with `sentence` and `complex_words`.
            output_path: JSONL file where token-level records will be saved.

        Returns:
            List of generated EditPredictorRecord objects.

        Raises:
            FileNotFoundError: If the input file does not exist.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Pseudo-label file not found: {input_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        records: list[EditPredictorRecord] = []

        with input_path.open("r", encoding="utf-8") as infile, output_path.open(
            "w",
            encoding="utf-8",
        ) as outfile:
            for line_number, line in enumerate(infile, start=1):
                line = line.strip()

                if not line:
                    continue

                row = json.loads(line)
                record = self._build_record_from_row(row, line_number)

                if record is None:
                    continue

                records.append(record)
                outfile.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        return records

    def _build_record_from_row(
        self,
        row: dict,
        line_number: int,
    ) -> EditPredictorRecord | None:
        """Build one token-level record from a pseudo-label row.

        Args:
            row: Parsed JSONL row.
            line_number: Source line number used for error messages.

        Returns:
            EditPredictorRecord, or None when the sentence has no valid tokens.

        Raises:
            ValueError: If the row does not contain a valid sentence.
        """
        sentence = str(row.get("sentence", "")).strip()

        if not sentence:
            raise ValueError(f"Missing sentence at pseudo-label line {line_number}.")

        complex_words = row.get("complex_words", [])

        if complex_words is None:
            complex_words = []

        if not isinstance(complex_words, list):
            raise ValueError(
                f"Field 'complex_words' must be a list at line {line_number}."
            )

        complex_words = [
            str(word).strip() for word in complex_words if str(word).strip()
        ]

        morphology = self.text_processor.analyze(sentence)
        self.text_processor._validate_morphology(morphology)

        tokens = list(morphology.get("tokens", []))

        if not tokens:
            return None

        labels = align_complex_words_to_tokens(
            tokens=tokens,
            complex_words=complex_words,
        )

        return EditPredictorRecord(
            sentence=sentence,
            tokens=tokens,
            labels=labels,
            complex_words=complex_words,
        )
