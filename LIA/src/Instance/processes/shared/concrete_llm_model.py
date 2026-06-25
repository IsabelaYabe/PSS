from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.Framework.data_classes.entities.text_unit_data import TextUnit
from src.Framework.processes.shared.llm_model import TextLLM
from src.Framework.utils import env_vars
from src.Framework.utils.logger import logger
from src.Instance.data_classes.phenomenon_keys import PhenomenonKey


class GroqLLM(TextLLM):
    """Concrete Groq implementation of the TextLLM contract.

    This class builds prompts for simplification and contextual word
    explanations, then sends them to a Groq chat completion model.

    Environment variables:
        MODEL_API_KEY: Groq API key.
        MODEL_NAME: Groq model name. Defaults to llama-3.3-70b-versatile.
        MODEL_TEMP: Sampling temperature. Defaults to 0.7.
        MODEL_MAX_TOKENS: Maximum output tokens. Defaults to 1024.
        MODEL_REASONING_EFFORT: Optional reasoning effort parameter. Only set
            this when the selected Groq model supports it.
    """

    ARRAY_JSON_MARKERS: tuple[str, ...] = (
        "array JSON",
        "array json",
        "lista JSON",
        "lista json",
    )

    def __init__(self) -> None:
        """Initialize the Groq LLM adapter and load local environment variables."""
        load_dotenv()

    def build_prompt_simplification(
        self,
        text_units: list[TextUnit],
        phenomenons: list,
    ) -> str:
        """Build a syntactic simplification prompt.

        The prompt asks the LLM to restructure each sentence according to the
        detected linguistic phenomena while preserving the input order.

        Args:
            text_units: Text units containing the original sentences.
            phenomenons: PhenomenonKey values or strings matching
                PhenomenonKey.value.

        Returns:
            Prompt string to be sent to the LLM.
        """
        instruction_lines: list[str] = []

        for phenomenon in phenomenons:
            phenomenon_key = self._resolve_phenomenon_key(phenomenon)

            if phenomenon_key is None:
                continue

            instruction_lines.append(f"- {phenomenon_key.linguistic_prompt}")

        phenomena_instructions = (
            "\n".join(instruction_lines)
            if instruction_lines
            else "Nenhum fenômeno linguístico específico detectado."
        )

        phrases = ":frase:".join(
            text_unit.original for text_unit in text_units if text_unit.original
        )

        return (
            "Você é um especialista em simplificação sintática do português.\n"
            "Sua tarefa é reestruturar as frases abaixo para remover os fenômenos "
            "linguísticos listados.\n\n"
            f"Diretrizes de Reestruturação:\n{phenomena_instructions}\n\n"
            f"Frases de Entrada (separadas pelo indicativo :frase:):\n[{phrases}]\n\n"
            "Regras de Saída:\n"
            "1. Retorne APENAS um objeto JSON válido.\n"
            '2. O objeto deve ter a chave "items".\n'
            '3. "items" deve ser uma lista.\n'
            '4. Cada item de "items" deve ser um objeto com a chave "frase".\n'
            "5. Mantenha a EXATA mesma ordem das frases de entrada.\n"
            '6. O número de itens em "items" DEVE ser igual ao número de frases de entrada.\n'
            "7. Não remova travessões, eles remetem a falas.\n\n"
            "Exemplo de Formato de Saída Esperado:\n"
            "{\n"
            '  "items": [\n'
            '    {"frase": "Frase 1 reestruturada"},\n'
            '    {"frase": "Frase 2 reestruturada"}\n'
            "  ]\n"
            "}"
        )

    def build_prompt_explanation(
        self,
        text_units: list[TextUnit],
        phenomenons: list,
    ) -> str:
        """Build a contextual word explanation prompt.

        The prompt asks the LLM to identify difficult words or expressions in
        the provided sentences and explain them using only the local context.

        Args:
            text_units: Text units containing the original sentences.
            phenomenons: Unused in this implementation. Kept for compatibility
                with the TextLLM contract.

        Returns:
            Prompt string to be sent to the LLM.
        """
        phrases: list[dict[str, Any]] = []

        for index, text_unit in enumerate(text_units):
            text = (text_unit.original or "").strip()

            if not text:
                continue

            phrases.append(
                {
                    "text_unit_id": str(text_unit.id),
                    "frase_index": index,
                    "frase": text,
                }
            )

        phrases_json = json.dumps(
            phrases,
            ensure_ascii=False,
            indent=2,
        )

        return (
            "Você é um tutor de leitura em português brasileiro.\n\n"
            "Sua tarefa é analisar as frases abaixo, identificar palavras ou "
            "expressões difíceis e explicar o significado delas com base no "
            "contexto da própria frase.\n\n"
            "Considere como difícil:\n"
            "- palavra rara, literária, abstrata ou pouco comum;\n"
            "- palavra importante para entender a frase;\n"
            "- expressão cujo sentido depende do contexto;\n"
            "- termo que um leitor iniciante poderia não entender.\n\n"
            "Não explique palavras muito comuns.\n"
            "Não explique nomes próprios, exceto se forem essenciais para entender a frase.\n"
            "Não invente informações fora do texto.\n"
            "Use explicações curtas, claras e simples.\n\n"
            f"Frases de entrada em JSON:\n{phrases_json}\n\n"
            "Regras de saída:\n"
            "1. Retorne APENAS um objeto JSON válido.\n"
            "2. O objeto deve ter a chave 'explanations'.\n"
            "3. 'explanations' deve ser uma lista.\n"
            "4. Cada explicação deve conter: text_unit_id, word e explanation.\n"
            "5. Use exatamente a palavra como ela aparece na frase.\n"
            "6. Se não houver palavras difíceis, retorne explanations como lista vazia.\n\n"
            "Formato obrigatório:\n"
            "{\n"
            '  "explanations": [\n'
            "    {\n"
            '      "text_unit_id": "id-da-frase",\n'
            '      "word": "palavra difícil",\n'
            '      "explanation": "explicação simples com base no contexto"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def llm_request(self, prompt: str) -> dict:
        """Send a prompt to Groq and return a normalized response dictionary.

        Args:
            prompt: Prompt string to send to the configured Groq model.

        Returns:
            Dictionary with:
                inference_payload: Raw model text response or error message.
                tokens_consumed: Total tokens reported by the provider, or an
                    approximate fallback.
                status: "success" or "error".
        """
        api_key = os.getenv(env_vars.ENV_MODEL_API_KEY)

        if not api_key:
            return self._error_response(
                f"Error: {env_vars.ENV_MODEL_API_KEY} not found in .env file"
            )

        try:
            client = Groq(api_key=api_key)
            request_kwargs = self._build_request_kwargs(prompt)

            completion = client.chat.completions.create(**request_kwargs)
            response_text = completion.choices[0].message.content or ""

            tokens_consumed = (
                completion.usage.total_tokens
                if completion.usage
                else len(response_text.split())
            )

            return {
                "inference_payload": response_text,
                "tokens_consumed": tokens_consumed,
                "status": "success",
            }

        except Exception as exc:
            logger.exception("GroqLLM request failed.")
            return self._error_response(f"Error: {str(exc)}")

    def _build_request_kwargs(self, prompt: str) -> dict[str, Any]:
        """Build keyword arguments for the Groq chat completion request.

        Args:
            prompt: Prompt string to send to the configured model.

        Returns:
            Dictionary accepted by `client.chat.completions.create`.
        """
        model = os.getenv(
            env_vars.ENV_MODEL_NAME,
            "llama-3.3-70b-versatile",
        )
        temperature = float(os.getenv(env_vars.ENV_MODEL_TEMP, "0.7"))
        max_tokens = int(os.getenv(env_vars.ENV_MODEL_MAX_TOKENS, "1024"))

        request_kwargs: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if self._should_force_json_object(prompt):
            request_kwargs["response_format"] = {"type": "json_object"}

        reasoning_effort = os.getenv("MODEL_REASONING_EFFORT", "").strip()

        if reasoning_effort:
            request_kwargs["reasoning_effort"] = reasoning_effort

        return request_kwargs

    @classmethod
    def _should_force_json_object(cls, prompt: str) -> bool:
        """Decide whether Groq JSON object mode should be enabled.

        JSON object mode is useful for prompts that ask for a JSON object.
        It should not be enabled for prompts that explicitly request a JSON
        array, because JSON object mode can reject or distort array outputs.

        Args:
            prompt: Prompt string that will be sent to the LLM.

        Returns:
            True when JSON object mode should be requested, otherwise False.
        """
        prompt_lower = prompt.casefold()

        return not any(
            marker.casefold() in prompt_lower for marker in cls.ARRAY_JSON_MARKERS
        )

    @staticmethod
    def _resolve_phenomenon_key(phenomenon: object) -> PhenomenonKey | None:
        """Resolve a raw phenomenon value into a PhenomenonKey.

        Args:
            phenomenon: PhenomenonKey instance or string matching
                PhenomenonKey.value.

        Returns:
            Matching PhenomenonKey, or None when the value cannot be resolved.
        """
        if isinstance(phenomenon, PhenomenonKey):
            return phenomenon

        if isinstance(phenomenon, str):
            return next(
                (key for key in PhenomenonKey if key.value == phenomenon),
                None,
            )

        return None

    @staticmethod
    def _error_response(message: str) -> dict:
        """Build a normalized error response.

        Args:
            message: Error message to expose to the caller.

        Returns:
            Error response dictionary with the standard LIA LLM fields.
        """
        return {
            "inference_payload": message,
            "tokens_consumed": 0,
            "status": "error",
        }
