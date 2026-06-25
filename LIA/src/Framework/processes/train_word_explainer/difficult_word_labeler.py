from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from src.Framework.processes.train_word_explainer.edit_predictor_data import (
    DifficultWordLabel,
)


class DifficultWordLabeler(ABC):
    """Abstract contract for difficult-word pseudo-label generation.

    Implementations receive complex sentences and return difficult lexical items
    that should be masked by the Edit Predictor.
    """

    @abstractmethod
    def label_sentence(self, sentence: str) -> DifficultWordLabel:
        """Label difficult words in one sentence.

        Args:
            sentence: Sentence to analyze.

        Returns:
            Difficult-word label containing the original sentence and the
            detected complex words.
        """
        raise NotImplementedError

    def label_many(self, sentences: Iterable[str]) -> list[DifficultWordLabel]:
        """Label difficult words in multiple sentences.

        Args:
            sentences: Sentences to analyze.

        Returns:
            List of difficult-word labels, preserving input order.
        """
        labels: list[DifficultWordLabel] = []

        for sentence in sentences:
            sentence = str(sentence).strip()

            if sentence:
                labels.append(self.label_sentence(sentence))

        return labels
