from __future__ import annotations

import json
from typing import Any

from src.Instance.data_classes.word_explainer import (
    ExplanationResult,
    WordExplanation,
)
from src.Framework.processes.shared.llm_model import TextLLM


class DifficultyAwareExplainer:
    """LLM-based explainer for difficult lexical spans.

    This component receives the original sentence and the difficult spans found
    by the Edit Predictor. It does not simplify or rewrite the sentence. It only
    explains the detected words or expressions using the sentence context.

    Args:
        llm: Concrete LLM adapter used to generate explanations.
    """

    def __init__(self, llm: TextLLM) -> None:
        self.llm = llm

    def explain(
        self,
        sentence: str,
        masked_sentence: str,
        mask_spans: list[dict[str, Any]],
    ) -> ExplanationResult:
        """Generate contextual explanations for detected difficult spans.

        Args:
            sentence: Original sentence.
            masked_sentence: Diagnostic sentence with [MASK] spans.
            mask_spans: Metadata for each difficult span. Each span should
                contain at least `mask_index` and `original_text`.

        Returns:
            ExplanationResult with one explanation per difficult span.

        Raises:
            RuntimeError: If the LLM request fails.
            ValueError: If the LLM response is not a valid JSON object.
        """
        sentence = sentence.strip()
        masked_sentence = masked_sentence.strip()

        if not mask_spans:
            return ExplanationResult(
                sentence=sentence,
                masked_sentence=masked_sentence,
                explanations=[],
            )

        response = self.llm.llm_request(
            self._build_prompt(
                sentence=sentence,
                masked_sentence=masked_sentence,
                mask_spans=mask_spans,
            )
        )

        if response.get("status") != "success":
            raise RuntimeError(
                "Difficulty-aware explanation failed: "
                f"{response.get('inference_payload')}"
            )

        payload = response.get("inference_payload", "")
        data = self._parse_response_payload(payload)

        explanations = self._extract_explanations(
            data=data,
            mask_spans=mask_spans,
        )

        return ExplanationResult(
            sentence=sentence,
            masked_sentence=masked_sentence,
            explanations=explanations,
        )

    def _build_prompt(
        self,
        sentence: str,
        masked_sentence: str,
        mask_spans: list[dict[str, Any]],
    ) -> str:
        """Build the contextual explanation prompt.

        Args:
            sentence: Original sentence.
            masked_sentence: Diagnostic masked sentence.
            mask_spans: Difficult span metadata.

        Returns:
            Prompt string requesting a strict JSON object.
        """
        span_payload = [
            {
                "mask_index": int(span["mask_index"]),
                "word": str(span["original_text"]),
            }
            for span in mask_spans
        ]

        spans_json = json.dumps(
            span_payload,
            ensure_ascii=False,
            indent=2,
        )

        return (
            "Você é um tutor de leitura em português brasileiro.\n\n"
            "Sua tarefa é explicar palavras ou expressões difíceis em uma frase.\n"
            "Você NÃO deve substituir as palavras na frase.\n"
            "Você NÃO deve simplificar nem reescrever a frase.\n"
            "Você deve apenas explicar o significado dos trechos indicados, "
            "usando o contexto da própria frase.\n\n"
            "Regras:\n"
            "1. Explique com linguagem simples e curta.\n"
            "2. Preserve a palavra original no campo 'word'.\n"
            "3. Não invente informações fora da frase.\n"
            "4. Não gere uma nova versão da frase.\n"
            "5. Retorne APENAS um objeto JSON válido.\n\n"
            f"Frase original:\n{sentence}\n\n"
            f"Frase diagnóstica com trechos difíceis mascarados:\n"
            f"{masked_sentence}\n\n"
            f"Trechos difíceis detectados:\n{spans_json}\n\n"
            "Formato obrigatório:\n"
            "{\n"
            '  "explanations": [\n'
            "    {\n"
            '      "mask_index": 0,\n'
            '      "word": "palavra ou expressão difícil",\n'
            '      "explanation": "explicação simples baseada no contexto"\n'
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
            raise ValueError(f"Invalid explanation JSON response: {payload}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got: {type(data)}")

        return data

    @staticmethod
    def _extract_explanations(
        data: dict[str, Any],
        mask_spans: list[dict[str, Any]],
    ) -> list[WordExplanation]:
        """Extract explanations from parsed LLM JSON.

        Args:
            data: Parsed LLM response.
            mask_spans: Original difficult span metadata.

        Returns:
            List of WordExplanation objects.
        """
        raw_explanations = data.get("explanations", [])

        if not isinstance(raw_explanations, list):
            raw_explanations = []

        word_by_index = {
            int(span["mask_index"]): str(span["original_text"]) for span in mask_spans
        }

        explanations: list[WordExplanation] = []

        for raw_explanation in raw_explanations:
            if not isinstance(raw_explanation, dict):
                continue

            try:
                mask_index = int(raw_explanation.get("mask_index"))
            except (TypeError, ValueError):
                continue

            word = str(
                raw_explanation.get(
                    "word",
                    word_by_index.get(mask_index, ""),
                )
            ).strip()

            explanation = str(raw_explanation.get("explanation", "")).strip()

            if not word or not explanation:
                continue

            explanations.append(
                WordExplanation(
                    mask_index=mask_index,
                    word=word,
                    explanation=explanation,
                )
            )

        return sorted(explanations, key=lambda item: item.mask_index)
