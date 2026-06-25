from __future__ import annotations

import json
from typing import Any

from src.Instance.data_classes.word_explainer import (
    FillingResult,
    FillingSubstitution,
)
from src.Framework.processes.shared.llm_model import TextLLM


class DifficultyAwareFiller:
    """LLM-based filler for masked difficult lexical spans.

    This component receives an original sentence and a masked sentence generated
    by the Edit Predictor. It asks an LLM to replace each [MASK] span with a
    simpler lexical expression while preserving the original meaning and
    syntactic structure.

    Args:
        llm: Concrete LLM adapter used to generate replacements.
    """

    def __init__(self, llm: TextLLM) -> None:
        self.llm = llm

    def fill(
        self,
        original_sentence: str,
        masked_sentence: str,
        mask_spans: list[dict[str, Any]],
    ) -> FillingResult:
        """Fill masked spans with simpler lexical replacements.

        Args:
            original_sentence: Original sentence before masking.
            masked_sentence: Sentence containing one or more [MASK] spans.
            mask_spans: Metadata for each collapsed mask span. Each span should
                contain at least `mask_index` and `original_text`.

        Returns:
            FillingResult with simplified sentence and substitutions.

        Raises:
            RuntimeError: If the LLM request fails.
            ValueError: If the LLM response is not a valid JSON object.
        """
        original_sentence = original_sentence.strip()
        masked_sentence = masked_sentence.strip()

        if not mask_spans:
            return FillingResult(
                original_sentence=original_sentence,
                masked_sentence=masked_sentence,
                simplified_sentence=original_sentence,
                substitutions=[],
            )

        response = self.llm.llm_request(
            self._build_prompt(
                original_sentence=original_sentence,
                masked_sentence=masked_sentence,
                mask_spans=mask_spans,
            )
        )

        if response.get("status") != "success":
            raise RuntimeError(
                "Difficulty-aware filling failed: "
                f"{response.get('inference_payload')}"
            )

        payload = response.get("inference_payload", "")
        data = self._parse_response_payload(payload)

        substitutions = self._extract_substitutions(
            data=data,
            mask_spans=mask_spans,
        )

        simplified_sentence = str(data.get("simplified_sentence", "")).strip()

        if not simplified_sentence:
            simplified_sentence = self._apply_substitutions(
                masked_sentence=masked_sentence,
                substitutions=substitutions,
            )

        if "[MASK]" in simplified_sentence:
            simplified_sentence = self._apply_substitutions(
                masked_sentence=masked_sentence,
                substitutions=substitutions,
            )

        return FillingResult(
            original_sentence=original_sentence,
            masked_sentence=masked_sentence,
            simplified_sentence=simplified_sentence,
            substitutions=substitutions,
        )

    def _build_prompt(
        self,
        original_sentence: str,
        masked_sentence: str,
        mask_spans: list[dict[str, Any]],
    ) -> str:
        """Build the difficulty-aware filling prompt.

        Args:
            original_sentence: Original sentence before masking.
            masked_sentence: Sentence with masked difficult spans.
            mask_spans: Metadata describing each masked span.

        Returns:
            Prompt string requesting a strict JSON object.
        """
        span_payload = [
            {
                "mask_index": int(span["mask_index"]),
                "original_text": str(span["original_text"]),
            }
            for span in mask_spans
        ]

        spans_json = json.dumps(
            span_payload,
            ensure_ascii=False,
            indent=2,
        )

        return (
            "Você é um sistema de simplificação lexical em português brasileiro.\n\n"
            "Sua tarefa é substituir apenas os trechos marcados como [MASK] por "
            "palavras ou expressões mais simples, preservando o sentido da frase "
            "original.\n\n"
            "Regras:\n"
            "1. Não reescreva a frase inteira livremente.\n"
            "2. Preserve a estrutura sintática sempre que possível.\n"
            "3. Não altere palavras que não estejam mascaradas.\n"
            "4. Não invente informações novas.\n"
            "5. Use português brasileiro simples e natural.\n"
            "6. Cada [MASK] corresponde a um trecho difícil listado em mask_spans.\n"
            "7. Retorne APENAS um objeto JSON válido.\n\n"
            f"Frase original:\n{original_sentence}\n\n"
            f"Frase mascarada:\n{masked_sentence}\n\n"
            f"Trechos mascarados:\n{spans_json}\n\n"
            "Formato obrigatório:\n"
            "{\n"
            '  "simplified_sentence": "frase final com os masks preenchidos",\n'
            '  "substitutions": [\n'
            "    {\n"
            '      "mask_index": 0,\n'
            '      "original_text": "texto difícil original",\n'
            '      "replacement": "substituição mais simples"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    @staticmethod
    def _parse_response_payload(payload: str) -> dict[str, Any]:
        """Parse the raw LLM response payload.

        Args:
            payload: Raw text returned by the LLM.

        Returns:
            Parsed JSON object.

        Raises:
            ValueError: If the payload is not a JSON object.
        """
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid filling JSON response: {payload}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got: {type(data)}")

        return data

    @staticmethod
    def _extract_substitutions(
        data: dict[str, Any],
        mask_spans: list[dict[str, Any]],
    ) -> list[FillingSubstitution]:
        """Extract substitutions from parsed LLM JSON.

        Args:
            data: Parsed LLM response.
            mask_spans: Original mask span metadata.

        Returns:
            List of FillingSubstitution objects.
        """
        raw_substitutions = data.get("substitutions", [])

        if not isinstance(raw_substitutions, list):
            raw_substitutions = []

        original_by_index = {
            int(span["mask_index"]): str(span["original_text"]) for span in mask_spans
        }

        substitutions: list[FillingSubstitution] = []

        for raw_substitution in raw_substitutions:
            if not isinstance(raw_substitution, dict):
                continue

            try:
                mask_index = int(raw_substitution.get("mask_index"))
            except (TypeError, ValueError):
                continue

            replacement = str(raw_substitution.get("replacement", "")).strip()

            if not replacement:
                continue

            original_text = str(
                raw_substitution.get(
                    "original_text",
                    original_by_index.get(mask_index, ""),
                )
            ).strip()

            substitutions.append(
                FillingSubstitution(
                    mask_index=mask_index,
                    original_text=original_text,
                    replacement=replacement,
                )
            )

        return sorted(substitutions, key=lambda item: item.mask_index)

    @staticmethod
    def _apply_substitutions(
        masked_sentence: str,
        substitutions: list[FillingSubstitution],
    ) -> str:
        """Apply substitutions sequentially to [MASK] spans.

        Args:
            masked_sentence: Sentence containing [MASK] markers.
            substitutions: Substitutions ordered by mask index.

        Returns:
            Sentence with [MASK] markers replaced.
        """
        simplified_sentence = masked_sentence

        for substitution in substitutions:
            simplified_sentence = simplified_sentence.replace(
                "[MASK]",
                substitution.replacement,
                1,
            )

        return simplified_sentence
