from abc import ABC, abstractmethod
from src.Framework.utils.logger import logger
from src.Framework.utils import path
from src.Framework.data_classes.entities.text_unit_data import TextUnit, MorphologyData
import json


class TextProcessor(ABC):
    """
    Framework class for text processing.
    """

    def __init__(self) -> None:
        logger.debug("TextProcessor: initialized")

    @abstractmethod
    def _extract_morphology(self, text: str) -> dict:
        """Abstract internal hook intended to execute raw text morphology analysis.

        Must be subclassed and implemented by down-level instances using targeted NLP
        libraries (e.g., spaCy, Stanza) to map textual parts-of-speech and syntactic layout properties.

        Args:
            text: Raw character string segments requiring token features extraction.

        Returns:
            MorphologyData: A typed lexical dictionary mapping tags, lemmas, and dependencies.
        """
        pass

    def process(self, book_id: str, batch_size: int = 1000) -> None:
        """Processes a file containing text segments sequentially to extract morphology indices.

        Streams JSONL structural lines into the tracking loop, hydra-instantiates models,
        mutates structural NLP state tokens using the concrete `_extract_morphology`
        subclass framework hook, and safely writes updates to an isolated temporary file before
        swapping contents in place.

        Args:
            book_id: Unique identifying token string used to resolve local disk layouts.
            batch_size: Transactional boundary frequency determining log flushing intervals.

        Returns:
            Path: The validated local system path to the updated JSONL data asset.

        Raises:
            FileNotFoundError: If the resolved path for the resource ledger is invalid or missing.
            Exception: Re-raises critical I/O stream faults to halt execution loops.
        """
        file_path = path.generate_path(
            file_type=path.FileType.TEXT_UNIT, book_id=book_id
        )

        if not file_path.exists():
            raise FileNotFoundError(f"TextProcessor: Input file not found: {file_path}")

        temp_path = file_path.with_suffix(".tmp")

        logger.info(f"TextProcessor: Processing Text Units in-place: {file_path}")

        processed_count = 0
        error_count = 0

        try:
            with open(file_path, "r", encoding="utf-8") as infile, open(
                temp_path, "w", encoding="utf-8"
            ) as outfile:

                for line_num, line in enumerate(infile, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)

                        text_unit = TextUnit.from_dict(data)

                        morphology: MorphologyData = self._extract_morphology(
                            text_unit.original
                        )

                        text_unit.update_nlp_data(morphology=morphology)

                        outfile.write(
                            json.dumps(text_unit.to_dict(), ensure_ascii=False) + "\n"
                        )

                        processed_count += 1
                        if processed_count % batch_size == 0:
                            logger.info(
                                f"TextProcessor: Processed {processed_count} entries..."
                            )
                            outfile.flush()

                    except json.JSONDecodeError as json_err:
                        logger.error(
                            f"TextProcessor: JSON parse error at line reference {line_num}: {json_err}"
                        )
                        error_count += 1
                    except Exception as entity_err:
                        logger.exception(
                            f"TextProcessor: Failed processing text unit model on line {line_num}: {entity_err}"
                        )
                        error_count += 1

            if processed_count > 0 or error_count == 0:
                temp_path.replace(file_path)
                logger.info(
                    f"TextProcessor: Completed in-place modification: {processed_count} records updated, "
                    f"TextProcessor: {error_count} errors. Storage updated: {file_path}"
                )
            else:
                logger.warning(
                    "TextProcessor: No lines successfully tracked during execution. Aborting file replace to protect source content."
                )
                if temp_path.exists():
                    temp_path.unlink()

        except Exception as io_fault:
            logger.critical(
                f"TextProcessor: Pipeline execution stream aborted due to top-level I/O fault: {io_fault}"
            )
            if temp_path.exists():
                temp_path.unlink()
            raise io_fault

        return file_path
