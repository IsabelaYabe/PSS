import json
from pathlib import Path
from typing import Optional
from uuid import UUID

# Framework / Project imports
from src.Framework.data_classes.entities.text_unit_data import TextUnit
from src.Framework.data_classes.entities.book_data import Book
from src.Framework.utils import path
from src.Framework.utils.logger import logger


class DataManager:
    """
    Data assembly service engine responsible for fetching, building,
    and linking Book objects with their associated Text Units from storage.
    """

    def __init__(self) -> None:
        self.book_db_path = Path(path.BOOK_JSONL)

    def assemble_text_units(self, book_id: str | UUID) -> list[TextUnit]:
        """Scans flat storage ledgers to compile and sort text blocks for this book.

        Filters transaction logs matching this instance's ID, hydra-instantiates them,
        and ensures structural stability by sorting segments monotonically according to
        their ordering configurations.

        Returns:
            list[TextUnit]: A collection tracking ordered sentence-level structures.
            Returns an empty sequence if data stores cannot be verified or found.
        """
        target_id_str = str(book_id)
        logger.info(
            f"DataManager: Collecting text unit assets for book reference: {target_id_str}"
        )

        text_units: list[TextUnit] = []

        text_units_db_path = path.generate_path(
            file_type=path.FileType.TEXT_UNIT, book_id=book_id
        )
        if not text_units_db_path.exists():
            logger.warning(
                f"DataManager: Data repository file missing at {text_units_db_path}."
            )
            return text_units

        try:
            with open(text_units_db_path, "r", encoding="utf-8") as infile:
                for line in infile:
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line.strip())
                        unit = TextUnit.from_dict(data)

                        if "processed" in data:
                            unit.processed = data["processed"]
                        text_units.append(unit)

                    except Exception as parse_err:
                        logger.error(
                            f"DataManager: Skipping corrupt text unit block: {parse_err}"
                        )
                        continue

            text_units.sort(key=lambda u: (u.level_1, u.level_2))

            logger.info(
                f"DataManager: Successfully assembled {len(text_units)} ordered units for '{target_id_str}'."
            )
            return text_units

        except Exception as io_err:
            logger.critical(
                f"DataManager Critical: Failed loading text elements collection: {io_err}"
            )
            return []

    def get_book(self, book_id: str | UUID) -> Optional[Book]:
        """Queries for the book data by id to locate and instantiate a Book object from flat files.

        Streams through the main system ledger file located at `path.BOOK_JSONL` line by
        line to map matching identifiers without pulling the entire database into memory.

        Args:
            book_id: Unique identification string or UUID key to cross-reference.

        Returns:
            Optional[Book]: A populated model instance if a record matches on disk;
            otherwise returns None.
        """
        target_id_str = str(book_id)
        logger.info(
            f"DataManager: Scanning storage registry path {self.book_db_path} for Book Data ID: {target_id_str}"
        )

        if not self.book_db_path.parent.is_dir():
            logger.error(
                f"DataManager Error: Target database directory does not exist: {self.book_db_path.parent}"
            )
            return None

        try:
            with open(self.book_db_path, "r", encoding="utf-8") as infile:
                for line in infile:
                    if not line.strip():
                        continue

                    try:
                        book_payload = json.loads(line.strip())

                        if str(book_payload.get("id")) == target_id_str:
                            logger.info(
                                f"DataManager: Successfully matched book data row for ID {target_id_str}."
                            )

                            return Book.from_dict(book_payload)

                    except Exception as json_err:
                        logger.error(
                            f"DataManager: Skipping malformed ledger row in books database: {json_err}"
                        )
                        continue

        except Exception as file_err:
            logger.critical(
                f"DataManager Critical: Failed to execute operational read sequence on path {self.book_db_path}: {file_err}"
            )
            return None

        logger.warning(
            f"DataManager: Book payload matching ID {target_id_str} was not found inside storage ledger."
        )
        return None
