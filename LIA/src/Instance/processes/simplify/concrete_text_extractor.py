import re
import pypdf
import shutil
from pathlib import Path
import json

# Framework / Project imports
from src.Framework.data_classes.entities.text_unit_data import TextUnit
from src.Framework.utils import path
from src.Framework.utils.logger import logger
from src.Framework.processes.simplify.text_extractor import TextExtractor


class TextExtractor(TextExtractor):
    """Concrete text extraction engine that reads, normalizes, and segments PDF text.

    This extractor handles PDF page stream parsing, applies custom sanitization logic to
    collapse structural anomalies, identifies implicit paragraph transitions, and exports
    the resulting sequence of segmented text units to a JSONL schema layout.

    Attributes:
        db (Any): Inherited metadata jsonl data manager used to resolve book pathings.
        source_dir (Path/str): Inherited directory tracking input source assets.
        output_dir (Path): Inherited root folder destination for processed datasets.
        batch_size (int): Inherited chunk threshold size used when writing lines to disk.
    """

    def sanitize_raw_sentence(self, text: str) -> str:
        """Cleans extracted text by collapsing redundant whitespaces and newlines.
        Args:
            text: The raw string segment extracted from the PDF engine.

        Returns:
            A cleaned, stripped string with all whitespace variations collapsed to single spaces.
        """
        if not text:
            return ""

        sanitized = re.sub(r"[\s\t\n]+", " ", text)

        return sanitized.strip()

    def extract(
        self, book_id: str, start_page: int | None, end_page: int | None
    ) -> None:
        """Executes the extraction pipeline to convert a source PDF into text units.

        Fetches target book metadata to target file structures, safely parses bounded
        pages, sanitizes characters, processes paragraph layout boundaries, and writes the
        resulting structural entities into a tracking JSONL transaction file.

        Args:
            book_id: Unique identifier of the book to validation inside jsonl and pdf finding.
            start_page: Optional starting page index (1-indexed) for subset parsing.
            end_page: Optional ending page index (1-indexed) for subset parsing.

        Note:
            If a matching source database metadata entry or underlying PDF file
            cannot be verified on disk, execution terminates early without modifications.
            Stale existing target execution directories are automatically deleted to prevent
            data corruption.
        """
        logger.info(
            f"Starting extraction for book_id: {book_id} (Pages {start_page}-{end_page})"
        )

        book = self.db.get_book(book_id=book_id)
        if not book or not hasattr(book, "title"):
            logger.error(
                f"TextExtractor: Failed to find valid book metadata for book_id: {book_id}"
            )
            return

        try:
            pdf_file_path = Path(path.BOOK_SOURCE) / f"{book.title}.pdf"
            if not pdf_file_path.exists():
                logger.warning(
                    f"TextExtractor: No PDF file found for book '{book.title}' at path: {pdf_file_path}"
                )
                return
        except Exception as db_err:
            logger.error(
                f"TextExtractor: Error resolving book file paths via metadata storage: {db_err}"
            )
            return

        logger.info(
            f"TextExtractor: Reading and parsing PDF source: {pdf_file_path.name}"
        )
        raw_sentences = []

        try:
            with open(pdf_file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                total_pages = len(reader.pages)

                actual_start_page = 1 if start_page is None else start_page
                actual_end_page = total_pages if end_page is None else end_page

                actual_start = max(0, actual_start_page - 1)
                actual_end = min(total_pages, actual_end_page)

                if actual_start >= total_pages:
                    logger.warning(
                        f"TextExtractor: Skipping extraction: Start page {actual_start_page} exceeds total book pages ({total_pages})."
                    )
                    return

                for page_num in range(actual_start, actual_end):
                    try:
                        page_text = reader.pages[page_num].extract_text()
                        if not page_text:
                            continue
                        sanitized_page_text = self.sanitize_text(page_text)
                        page_sentences = self._split_into_sentences(sanitized_page_text)
                        raw_sentences.extend(page_sentences)
                    except Exception as page_err:
                        logger.error(
                            f"TextExtractor: Skipping corrupt text block on Page {page_num + 1}: {page_err}"
                        )
                        continue
        except Exception as pdf_err:
            logger.critical(
                f"TextExtractor: Failed to execute underlying PDF stream parse workflow: {pdf_err}"
            )
            return

        if not raw_sentences:
            logger.warning(
                f"TextExtractor: No valid text characters could be parsed out of book: {book_id}"
            )
            return

        logger.info(
            f"TextExtractor: Target storage folder validated for book directory: {self.source_dir}"
        )

        logger.info(
            f"TextExtractor: Streaming {len(raw_sentences)} sentences into master ledger file in batches of 1000..."
        )

        phrase_index = 0
        paragraph_index = 0
        total_sentences = len(raw_sentences)

        book_dir = self.output_dir / book_id
        output_file_path = book_dir / path.TEXT_UNIT_JSONL_NAME

        if book_dir.exists():
            logger.info(
                f"TextExtractor: Stale directory detected for book {book_id}. Wiping contents to start fresh..."
            )
            try:
                shutil.rmtree(book_dir)
            except Exception as clean_err:
                logger.error(
                    f"TextExtractor: Failed to clear directory structure: {clean_err}"
                )
                # Fallback: attempt to overwrite file directly if tree removal gets locked by OS
                if output_file_path.exists():
                    output_file_path.unlink()

        book_dir.mkdir(parents=True, exist_ok=True)
        output_dir = self.output_dir / book_id / path.TEXT_UNIT_JSONL_NAME
        for i in range(0, total_sentences, self.batch_size):
            batch_slice = raw_sentences[i : i + self.batch_size]
            try:
                with open(output_dir, "a", encoding="utf-8") as outfile:
                    for sentence in batch_slice:
                        try:
                            # Condition 1: The current sentence contains a newline
                            # Condition 2: We are not at the very first phrase (phrase_index > 0)
                            # Condition 3: The PREVIOUS sentence was NOT just 1 or 2 chars long (e.g., "Dr.")
                            is_new_paragraph = False

                            if "\n" in sentence and phrase_index > 0:
                                parts = sentence.split("\n")
                                if len(parts) > 1:
                                    preceding_text = parts[0].strip()
                                    # If preceding text is longer than 2 chars, it's a real paragraph break
                                    if len(preceding_text) > 2:
                                        is_new_paragraph = True
                                    else:
                                        # It's likely an abbreviation like "Dr.\nEvaristo"
                                        pass

                            if is_new_paragraph:
                                paragraph_index += 1

                            text_unit = TextUnit.new(
                                book_id=book_id,
                                original=self.sanitize_raw_sentence(sentence),
                                level_1=phrase_index,
                                level_2=paragraph_index,
                            )

                            outfile.write(
                                json.dumps(text_unit.to_dict(), ensure_ascii=False)
                                + "\n"
                            )
                            phrase_index += 1
                        except Exception as entity_err:
                            logger.error(
                                f"TextExtractor: Skipping index {phrase_index}: {entity_err}"
                            )
                            continue

                logger.info(
                    f"TextExtractor: Processed batch slice ({phrase_index}/{total_sentences})."
                )

            except Exception as file_io_err:
                logger.critical(f"TextExtractor - CRITICAL ERROR: {file_io_err}")
                return

        logger.info(
            f"TextExtractor: Extraction Pipeline Complete. Appended {phrase_index} new text Entities to storage."
        )
