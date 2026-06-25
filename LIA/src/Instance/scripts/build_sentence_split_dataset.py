from pathlib import Path

from src.Instance.processes.simplify.concrete_text_extractor import (
    PyMuPDFSentenceExtractor,
)
from src.Framework.processes.dataset.sentence_split_dataset_builder import (
    SentenceNormalizer,
    SentenceSplitDatasetBuilder,
    TsvSentenceExtractor,
)
from src.Framework.utils.logger import logger


def main() -> None:
    pdf_extractor = PyMuPDFSentenceExtractor()
    tsv_extractor = TsvSentenceExtractor(text_column="text")
    normalizer = SentenceNormalizer(min_words=3, max_words=120)

    builder = SentenceSplitDatasetBuilder(
        pdf_extractor=pdf_extractor,
        delimited_extractor=tsv_extractor,
        normalizer=normalizer,
        train_ratio=0.80,
        validation_ratio=0.10,
        test_ratio=0.10,
        random_seed=42,
    )

    dataset = builder.build(
        complex_corpus_files=[
            "LIA/resources/datasets/obra_completa_machado_de_assis.pdf",
        ],
        simple_corpus_files=[
            "LIA/resources/datasets/adapt2kids_metrics.tsv",
            "LIA/resources/datasets/adole-sendo_metrics.tsv",
            "LIA/resources/datasets/leg2kids_metrics.tsv",
        ],
    )

    output_dir = Path("LIA/resources/corpus/sentence_splits")

    dataset.save_txt(output_dir)
    dataset.save_csv(output_dir / "sentence_splits.csv")

    logger.info(f"Train: {len(dataset.train)}")
    logger.info(f"Validation: {len(dataset.validation)}")
    logger.info(f"Test: {len(dataset.test)}")
    logger.info(
        "Complex: "
        f"{sum(record.corpus == 'complex' for record in dataset.all_records())}"
    )
    logger.info(
        "Simple: "
        f"{sum(record.corpus == 'simple' for record in dataset.all_records())}"
    )
    logger.info(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
