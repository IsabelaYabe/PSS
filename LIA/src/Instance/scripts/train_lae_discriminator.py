from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.Framework.processes.train_word_explainer.discriminator_data import (
    ID2LABEL,
    LABEL2ID,
)
from src.Instance.processes.train_word_explainer.discriminator_dataset import (
    BertDiscriminatorDataset,
    build_discriminator_examples,
    split_examples,
)

DEFAULT_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
DEFAULT_OUTPUT_DIR = Path("resources/train_word_explainer/models/discriminator")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train BERT discriminator for simple/complex sentence classification."
    )

    parser.add_argument(
        "--simple-path",
        type=Path,
        required=True,
        help="TXT file with one simple sentence per line.",
    )

    parser.add_argument(
        "--complex-path",
        type=Path,
        required=True,
        help="TXT file with one complex sentence per line.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the trained discriminator will be saved.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
    )

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--random-seed", type=int, default=42)

    return parser.parse_args()


def evaluate(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    if len(dataloader.dataset) == 0:
        return 0.0

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}

            outputs = model(**batch)
            predictions = outputs.logits.argmax(dim=-1)

            correct += (predictions == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

    model.train()

    return correct / total if total else 0.0


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    examples = build_discriminator_examples(
        simple_path=args.simple_path,
        complex_path=args.complex_path,
        shuffle=True,
        random_seed=args.random_seed,
    )

    train_examples, validation_examples = split_examples(
        examples=examples,
        validation_ratio=args.validation_ratio,
        random_seed=args.random_seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        label2id=dict(LABEL2ID),
        id2label=dict(ID2LABEL),
    )

    model.to(device)

    train_dataset = BertDiscriminatorDataset(
        examples=train_examples,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    validation_dataset = BertDiscriminatorDataset(
        examples=validation_examples,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
        )

        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        mean_loss = total_loss / max(len(train_loader), 1)
        validation_accuracy = evaluate(
            model=model,
            dataloader=validation_loader,
            device=device,
        )

        print(
            f"epoch={epoch} "
            f"train_loss={mean_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved discriminator to: {args.output_dir}")


if __name__ == "__main__":
    main()
