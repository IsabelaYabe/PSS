from __future__ import annotations

import json

from src.Framework.processes.shared.llm_model import TextLLM
from src.Framework.processes.train_word_explainer.difficult_word_labeler import (
    DifficultWordLabeler,
)
from src.Framework.processes.train_word_explainer.edit_predictor_data import (
    DifficultWordLabel,
)


class LLMDifficultWordLabeler(DifficultWordLabeler):
    """LLM-based difficult-word pseudo-labeler.

    This component asks an LLM to identify only lexical items that are difficult
    in a sentence. It does not request simplification or explanations.

    Args:
        llm: Concrete LLM adapter that performs the API request.
        max_words_per_sentence: Maximum number of difficult items accepted from
            the LLM response.
    """

    def __init__(
        self,
        llm: TextLLM,
        max_words_per_sentence: int = 12,
    ) -> None:
        self.llm = llm
        self.max_words_per_sentence = max_words_per_sentence

    def label_sentence(self, sentence: str) -> DifficultWordLabel:
        """Label difficult words in one sentence using the configured LLM.

        Args:
            sentence: Sentence to analyze.

        Returns:
            Difficult-word label with complex words returned by the LLM.

        Raises:
            RuntimeError: If the LLM request fails.
            ValueError: If the LLM response is not valid JSON.
        """
        sentence = sentence.strip()

        if not sentence:
            raise ValueError("Cannot label an empty sentence.")

        response = self.llm.llm_request(self._build_prompt(sentence))

        if response.get("status") != "success":
            raise RuntimeError(
                "LLM difficult-word labeling failed: "
                f"{response.get('inference_payload')}"
            )

        payload = response.get("inference_payload", "")
        data = self._parse_response_payload(payload)
        complex_words = self._extract_complex_words(data)

        return DifficultWordLabel(
            sentence=sentence,
            complex_words=complex_words[: self.max_words_per_sentence],
        )

    def _build_prompt(self, sentence: str) -> str:
        """Build the LLM prompt for difficult-word identification.

        Args:
            sentence: Sentence to analyze.

        Returns:
            Prompt string requesting a strict JSON response.
        """
        return (
            "Você é um anotador lexical para um sistema de simplificação lexical "
            "em português brasileiro.\n\n"
            "Sua tarefa é identificar palavras ou expressões lexicalmente difíceis "
            "na frase abaixo.\n\n"
            "Considere difícil:\n"
            "- palavra rara, literária, técnica, abstrata ou pouco comum;\n"
            "- palavra importante para entender a frase;\n"
            "- expressão cujo sentido não seja óbvio pelo uso cotidiano;\n"
            "- termo que um leitor iniciante poderia não entender.\n\n"
            "Regras:\n"
            "1. Não simplifique a frase.\n"
            "2. Não explique as palavras.\n"
            "3. Não inclua palavras muito comuns.\n"
            "4. Não inclua nomes próprios, exceto se forem essenciais.\n"
            "5. Preserve a forma textual como aparece na frase.\n"
            "6. Retorne APENAS um objeto JSON válido.\n\n"
            "Formato obrigatório:\n"
            '{ "complex_words": ["palavra1", "expressão difícil"] }\n\n'
            f"Frase:\n{sentence}"
        )

    @staticmethod
    def _parse_response_payload(payload: str) -> dict:
        """Parse the raw LLM response payload.

        Args:
            payload: Raw string returned by the LLM adapter.

        Returns:
            Parsed JSON object.

        Raises:
            ValueError: If the payload is not a JSON object.
        """
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid LLM JSON response: {payload}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from LLM, got: {type(data)}")

        return data

    @staticmethod
    def _extract_complex_words(data: dict) -> list[str]:
        """Extract and clean complex words from parsed LLM JSON.

        Args:
            data: Parsed JSON object.

        Returns:
            Cleaned list of complex words.
        """
        raw_words = data.get("complex_words", [])

        if raw_words is None:
            return []

        if not isinstance(raw_words, list):
            raise ValueError("LLM response field 'complex_words' must be a list.")

        return [str(word).strip() for word in raw_words if str(word).strip()]
