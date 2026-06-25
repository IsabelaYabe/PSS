from __future__ import annotations

import re
from pathlib import Path

import pymupdf

<<<<<<<< HEAD:LIA/src_old/processes/text_preprocessing/pymupdf_sentence_extractor.py
from pdf_sentence_extractor import PDFSentenceExtractor
from shared.utils.logger import logger
from shared import path
from spacy_text_processor import SpacyTextProcessor
========
from .pdf_sentence_extractor import PDFSentenceExtractor
from LIA.src.shared.utils.logger import logger
from .spacy_text_processor import SpacyTextProcessor

>>>>>>>> complex-word-identification:pymupdf_sentence_extractor.py

class PyMuPDFSentenceExtractor(PDFSentenceExtractor):
    """
    PyMuPD-based implementation of PDFSentenceExtractor.

    This extractor reads selectable text from PDF files using PyMuPDF, normalizes layout-based line breaks, preserves headings, protects abbreviations, and splits text blocks into sentences.

    Class Attributes:
        ABBREVIATIONS: List of abbreviations protected during sentence segmentation to avoid incorrect sentence splits.
        DOT_PLACEHOLDER: Temporary token used to replace dots in abbreviations during before sentence segmentation.

    Notes:
        This implementation assumes the PDF contains selectable text. Scanned PDFs may
        require OCR (Optical Character Recognition) before text extraction.
    """

    ABBREVIATIONS = [
        "Sr.",
        "Sra.",
        "Srta.",
        "Dr.",
        "Dra.",
        "Prof.",
        "Profa.",
        "D.",
        "S.",
        "V.",
        "Exa.",
        "etc.",
        "p.ex.",
        "cap.",
        "vol.",
        "n.º",
    ]

    DOT_PLACEHOLDER = "§DOT§"

    def _extract_sentences_from_valid_pdf(self, input_pdf: Path) -> list[str]:
        """
        Extracts sentences from a validated PDF file.

        Args:
            input_pdf: Path to the validated PDF file.

        Returns:
            List of extracted sentences.
        """
        logger.debug(f"Starting PyMuPDF sentence extraction from: {input_pdf}")

        raw_text: str = self.__extract_raw_text_from_pdf(input_pdf)
        if not raw_text.strip():
            logger.warning(f"No text extracted from PDF: {input_pdf}.")
            return []

        blocks: list[str] = self.__normalize_pdf_linebreaks(raw_text)

        sentences: list[str] = []

        for block in blocks:
            sentences.extend(self.__split_into_sentences(block))

        logger.info(f"Extracted {len(sentences)} sentences from PDF: {input_pdf}")

        return sentences

    def __extract_raw_text_from_pdf(self, input_pdf: Path) -> str:
        """
        Extract raw text from a PDF file using PyMuPDF.

        Args:
          input_pdf: Path to the validated PDF file.

        Returns:
          Raw text extracted from the PDF.
        """
        logger.debug(f"Extracting raw text with PyMuPDF from: {input_pdf}")
        pages: list[str] = []

        with pymupdf.open(input_pdf) as doc:
            logger.debug(f"Opened PDF: {input_pdf} with {doc.page_count} pages.")

            for page in doc:
                blocks: list[tuple] = page.get_text("blocks")
                blocks: list[tuple] = sorted(
                    blocks, key=lambda block: (block[1], block[0])
                )

                logger.debug(
                    f"Page {page.number + 1}: Extracted {len(blocks)} text blocks."
                )

                page_text_parts: list[str] = []

                for block in blocks:
                    block_text: str = block[4].strip()

                    if block_text:
                        page_text_parts.append(block_text)

                pages.append("\n".join(page_text_parts))

        raw_text: str = "\n".join(pages)

        logger.debug(
            f"Finished raw text extraction from {input_pdf}. Characters extracted: {len(raw_text)}"
        )

        return raw_text

    @staticmethod
    def __clean_line(line: str) -> str:
        """
        Replace multiple whitespace characters with a single space and trims leading/trailing whitespace.

        Args:
            line: The line of text to clean.
        Returns:
            The cleaned line of text.
        """
        return re.sub(r"\s+", " ", line.strip())

    def __is_heading(self, line: str, line_number: int) -> bool:
        """
        Checks whether a line should be treated as a heading.

        This method identifies lines that likely represent document titles, chapter titles, section names, or other structural markers extracted from a PDF. It is used to prevent headings from being merged with regular paragraph text during line break normalization.

        A line is considered a heading when it matches one of these conditions:
        - it appears near the beginning of the text, is short, and does not end with sentence punctuation;
        - it starts with common structural terms, such as "CAPÍTULO", "LIVRO", "PARTE", "ATO", or "CENA";
        - it is short, mostly written in uppercase letters, and does not end with sentence punctuation.

        Args:
            line: Text line extracted from the PDF.
            line_number: Position of the line in the extracted text, starting at 1.

        Returns:
            True if the line is likely a heading; otherwise, False.
        """
        character_limit: int = 80
        uppercase_threshold: float = 0.75
        line: str = line.strip()

        if not line:
            return False

        if (
            line_number <= 2
            and len(line) <= character_limit
            and not re.search(r"[.!?;:,]$", line)
        ):
            return True

        if re.match(
            r"^(CAP[IÍ]TULO|LIVRO|PARTE|ATO|CENA)\b",
            line,
            flags=re.IGNORECASE,
        ):
            return True

        letters: list[str] = [char for char in line if char.isalpha()]

        if letters:
            uppercase_ratio: float = sum(char.isupper() for char in letters) / len(
                letters
            )

            if (
                len(line) <= character_limit
                and uppercase_ratio >= uppercase_threshold
                and not re.search(r"[.!?;:,]$", line)
            ):
                return True

        return False

    def __normalize_pdf_linebreaks(self, text: str) -> list[str]:
        """
        Normalizes PDF line breaks and reconstructs text blocks.

        PDF text extraction often inserts line breaks based on the visual layout of the page, even when a sentence or paragraph has not ended. This method removes those artificial breaks by joining consecutive lines into coherent text blocks.

        It also preserves headings as independent blocks and fixes words split across lines with a trailing hyphen.

        Args:
            text: Raw text extracted from a PDF.

        Returns:
            A list of normalized text blocks. Each block is either a heading or a reconstructed paragraph-like text segment.
        """
        text: str = text.replace("\r\n", "\n").replace("\r", "\n")

        lines: list[str] = text.split("\n")
        blocks: list[str] = []
        current: str = ""

        for index, raw_line in enumerate(lines, start=1):
            line: str = self.__clean_line(raw_line)

            if not line:
                continue

            if self.__is_heading(line, index):
                if current:
                    blocks.append(current.strip())
                    current = ""

                blocks.append(line)
                continue

            if current.endswith("-"):
                current: str = current[:-1] + line
            elif current:
                current: str = current + " " + line
            else:
                current: str = line

        if current:
            blocks.append(current.strip())

        return blocks

    def __protect_abbreviations(self, text: str) -> str:
        """
        Protect common abbreviations by replacing dots with a placeholder before sentence splitting. This prevents incorrect sentence splits on abbreviations like "Dr." or "Prof.".

        Args:
            text: The text in which you need to protect the abbreviations.

        Returns:
            The text with abbreviations protected.
        """
        for abbreviation in sorted(self.ABBREVIATIONS, key=len, reverse=True):
            protected: str = abbreviation.replace(".", self.DOT_PLACEHOLDER)
            text: str = text.replace(abbreviation, protected)

        return text

    def __restore_abbreviations(self, text: str) -> str:
        """
        Restore the original abbreviations by replacing the placeholder back to dots after sentence splitting.

        Args:
            text: The text in which you need to restore the abbreviations.
        Returns:
            The text with abbreviations restored.
        """
        return text.replace(self.DOT_PLACEHOLDER, ".")

    def __split_into_sentences(self, block: str) -> list[str]:
        """
        Splits a normalized text block into sentences.

        This method receives a text block already processed by the line break normalization step. If the block is identified as a heading, it is returned unchanged as a single item.

        Before splitting, known abbreviations are temporarily protected so their periods are not mistaken for sentence boundaries. After segmentation, the abbreviations are restored.

        Args:
            block: Normalized text block to be segmented.

        Returns:
            A list of sentences extracted from the block.
        """
        if self.__is_heading(block, 1):
            return [block]

        text: str = self.__protect_abbreviations(block)

        text: str = re.sub(
            r'([.!?…]+["”»\']?)\s+(?=[A-ZÁÉÍÓÚÀÂÊÔÃÕÇ0-9"“—])',
            r"\1\n",
            text,
        )

        text: str = self.__restore_abbreviations(text)

        return [sentence.strip() for sentence in text.split("\n") if sentence.strip()]


if __name__ == "__main__":
    tale = "mariana"
<<<<<<<< HEAD:LIA/src_old/processes/text_preprocessing/pymupdf_sentence_extractor.py
    input_pdf = f"ma_{tale}.pdf"
    
    extractor = PyMuPDFSentenceExtractor()
    bk_id = '0592d2c6-daad-403b-ba1f-19082f4ef956'
    try:
        output_path = extractor.extract(
            input_pdf=input_pdf,
            book_id=bk_id,
        )
        logger.info(f"Output cut data saved to: {output_path}")
========
    input_pdf = base_dir / "cut" / f"ma_{tale}.pdf"

    output_filename = f"cut_data"

    extractor = PyMuPDFSentenceExtractor(output_dir=base_dir)
    bk_id = "0592d2c6-daad-403b-ba1f-19082f4ef956"
    try:
        output_path = extractor.extract(
            input_pdf=input_pdf,
            output_filename=output_filename,
            output_dir="../data/",
            book_id=bk_id,
        )
        logger.info(f"Output text units saved to: {output_path}")

        text_unit_path = "../data/text_unit_data.jsonl"
        morphology_tagger = SpacyTextProcessor(output_path)
        output_morph = morphology_tagger.process(
            output_path=text_unit_path, input_path=output_path
        )
        logger.info(f"Morphology updated in path: {output_path}")
>>>>>>>> complex-word-identification:pymupdf_sentence_extractor.py

    except Exception as error:
        logger.error(f"Error extracting sentences: {error}")
