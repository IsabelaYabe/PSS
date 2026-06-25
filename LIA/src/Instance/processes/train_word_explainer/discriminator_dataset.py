from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.Framework.processes.train_word_explainer.discriminator_data import (
    Discriminator,
)


def read_sentences(path: str | Path) -> list[str]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Sentence file not found: {path}")

    sentences: list[str] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            sentence = line.strip()

            if sentence:
                sentences.append(sentence)

    return sentences


def build_discriminator_examples(
    simple_path: str | Path,
    complex_path: str | Path,
    shuffle: bool = True,
    random_seed: int = 42,
) -> list[Discriminator]:
    simple_sentences = read_sentences(simple_path)
    complex_sentences = read_sentences(complex_path)

    examples = [
        *(
            Discriminator(sentence=sentence, label="simple")
            for sentence in simple_sentences
        ),
        *(
            Discriminator(sentence=sentence, label="complex")
            for sentence in complex_sentences
        ),
    ]

    if not examples:
        raise ValueError("No discriminator examples found.")

    if not simple_sentences:
        raise ValueError(f"No simple sentences found in: {simple_path}")

    if not complex_sentences:
        raise ValueError(f"No complex sentences found in: {complex_path}")

    if shuffle:
        rng = random.Random(random_seed)
        rng.shuffle(examples)

    return examples


def split_examples(
    examples: list[Discriminator],
    validation_ratio: float = 0.10,
    random_seed: int = 42,
) -> tuple[list[Discriminator], list[Discriminator]]:
    if not 0.0 <= validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0.0 and 1.0.")

    examples = examples.copy()
    rng = random.Random(random_seed)
    rng.shuffle(examples)

    n_validation = int(len(examples) * validation_ratio)

    if n_validation == 0 and len(examples) >= 2:
        n_validation = 1

    validation = examples[:n_validation]
    train = examples[n_validation:]

    if not train:
        raise ValueError(
            "Training split is empty. Add more examples or reduce validation_ratio."
        )

    return train, validation


class BertDiscriminatorDataset(Dataset):
    def __init__(
        self,
        examples: Iterable[Discriminator],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length

        if not self.examples:
            raise ValueError("BertDiscriminatorDataset requires at least one example.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]

        encoding = self.tokenizer(
            example.sentence,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {key: value.squeeze(0) for key, value in encoding.items()}

        item["labels"] = torch.tensor(example.label_id, dtype=torch.long)

        return item
