import json
from abc import ABC, abstractmethod

# Framework / Project imports
from src.Framework.data_classes.entities.text_unit_data import MorphologyData, TextUnit


class TextLLM(ABC):
    """
    Abstract Base Class for LLM interaction logic over Text Units.
    """

    @abstractmethod
    def build_prompt_simplification(
        self, text_units: list[TextUnit], phenomenons: list
    ) -> str:
        """
        Abstract method to construct the instruction set/context window
        for the LLM. Must be implemented by the concrete instance.
        """
        pass

    @abstractmethod
    def build_prompt_explanation(
        self, text_units: list[TextUnit], phenomenons: list
    ) -> str:
        """
        Abstract method to construct the instruction set/context window
        for the LLM. Must be implemented by the concrete instance.
        """
        pass

    @abstractmethod
    def llm_request(self, prompt: str) -> dict:
        """
        Abstract method to handle the physical API connection / model inference.
        Must be implemented by the concrete instance.
        """
        pass
