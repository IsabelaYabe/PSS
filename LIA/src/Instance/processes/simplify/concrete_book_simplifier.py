import requests
import os
import json
import re
from uuid import UUID
from typing import Optional
from collections import defaultdict

# ReportLab modules for writing styled PDF records
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# Framework
from src.Framework.utils import path, env_vars
from src.Framework.utils.logger import logger
from src.Framework.utils.jsonl_manager import DataManager
from src.Framework.processes.simplify.book_simplifier import BookSimplifier
from src.Framework.processes.simplify.text_simplifier import TextSimplifier
from src.Framework.data_classes.entities.explanation_data import ExplanationUnit

# Instance related imports
from src.Instance.processes.simplify.concrete_text_extractor import TextExtractor
from src.Instance.processes.simplify.concrete_text_processor import TextProcessor


class PDFBookSimplifier(BookSimplifier):
    """Asynchronous engine orchestrating PDF text ingestion, transformation, and compilation.

    This class coordinates the end-to-end pipeline of extracting raw text from a PDF book,
    processing the text structure, running linguistic simplification via an LLM, appending
    definitions/explanations for complex vocabulary, and compiling the final accessible PDF
    using typography tailored for readability (e.g., OpenDyslexic font).

    Attributes:
        extractor (TextExtractor): Component responsible for pulling raw text from source files.
        processor (TextProcessor): Component that sanitizes and structures raw text segments into pre-processed text_units.
        simplifier (TextSimplifier): Component executing text simplification and linguistic phenomenom detection.
        output_dir (Path): Target directory where compiled PDFs are saved.
        db (DataManager): jsonl data abstraction used to manage text units.
    """

    def __init__(
        self,
        extractor: TextExtractor,
        processor: TextProcessor,
        simplifier: TextSimplifier,
    ) -> None:
        super().__init__()
        self.extractor = extractor
        self.processor = processor
        self.simplifier = simplifier
        self.output_dir = path.BOOK_OUTPUT
        self.db = DataManager()

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(
                f"BookSimplifier: Could not establish target output folder destination: {e}"
            )

    async def simplify_book(
        self,
        book_id: str,
        start_page: int | None = None,
        end_page: int | None = None,
        title: str | None = None,
    ) -> None:
        """Asynchronously runs pipeline engines linearly ensuring execution fencing.

        Coordinates extraction, structural processing, LLM-enhanced linguistic simplification,
        vocabulary explanation collection, and final PDF generation sequentially.

        Args:
            book_id: Unique identifier of the book to validation inside jsonl and pdf finding.
            start_page: Optional starting page boundary for partial processing.
            end_page: Optional ending page boundary for partial processing.
            title: Optional custom title for the generated output PDF artifact.

        Note:
            Any exceptions raised during pipeline steps are caught, logged as CRITICAL.
        """
        logger.info(
            f"BookSimplifier: Initializing Async Simplification Workflow Suite for book: {book_id}"
        )

        try:
            logger.info("BookSimplifier: [Step 1/4] Launching Text Extract Task...")
            self.extractor.extract(
                book_id=book_id, start_page=start_page, end_page=end_page
            )

            logger.info("BookSimplifier: [Step 2/5] Launching Text Processing Task...")
            self.processor.process(book_id=book_id)

            logger.info(
                "BookSimplifier: [Step 3/5] Dispatching Linguistic Phenomenom Detection and LLM Simplifier Pipeline Interchanges..."
            )
            self.simplifier.simplify_text_units(book_id=book_id)

            logger.info(
                "BookSimplifier: [Step 4/5] Dispatching Word Explanation Pipeline Interchanges..."
            )
            self.simplifier.get_word_explanations(book_id=book_id)

            logger.info(
                "BookSimplifier: [Step 5/5] Packaging and compiling finalized structural artifact..."
            )
            self.export_simplified_version(book_id=book_id, title=title)

            logger.info(
                f"BookSimplifier: Async pipeline processing sequence completed successfully for target '{book_id}'."
            )

        except Exception as pipeline_fault:
            logger.critical(
                f"BookSimplifier: Pipeline execution suite aborted unexpectedly during runtime: {pipeline_fault}"
            )

    def get_styling(self):
        """Loads the core ReportLab sample stylesheet so components have base parents.

        Returns:
            StyleSheet: A ReportLab stylesheet collection holding base layout definitions.
        """
        logger.info("BookSimplifier: Applying typography definitions.")
        return getSampleStyleSheet()

    def ensure_open_dyslexic_font(self) -> str:
        """Downloads the OpenDyslexic Regular TTF if not present locally.

        Attempts to fetch the font from a remote URL defined in environment variables
        and writes it to the designated font path asset destination.

        Returns:
            The local string path to the downloaded font file if successful,
            or None if the download failed.
        """
        font_path = path.FONT_PATH

        font_url = os.getenv(env_vars.ENV_FONT_URL)

        if not os.path.exists(font_path):
            logger.info(f"OpenDyslexic font not found. Downloading from {font_url}...")
            try:
                response = requests.get(font_url, timeout=15)
                response.raise_for_status()
                with open(font_path, "wb") as f:
                    f.write(response.content)
                logger.info("Successfully downloaded OpenDyslexic-Regular.ttf")
            except Exception as e:
                logger.error(f"Failed to download OpenDyslexic font: {e}")
                return None

        return font_path

    def export_simplified_version(
        self, book_id: UUID, title: Optional[str] = None
    ) -> None:
        """Compiles processed text and explanations into a formatted PDF.

        Reads saved lexical explanation records from disk, dynamically registers
        and injects high-readability fonts, embeds inline styled definitions via HTML-like
        markup tags, and builds a standard letter-sized layout template.

        Args:
            book_id: Unique identifier of the book to validation inside jsonl and pdf finding.
            title: Optional custom name used to dynamically title the generated PDF file.
        """
        filename = f"{title}.pdf" if title else "simplified.pdf"
        export_path = self.output_dir / filename

        logger.info(
            f"BookSimplifier: Compiling document payload target destination: {export_path}"
        )

        explanation_file_path = path.generate_path(
            file_type=path.FileType.EXPLANATION, book_id=book_id
        )
        explanations_index = defaultdict(list)
        if explanation_file_path.exists():
            try:
                with open(explanation_file_path, "r", encoding="utf-8") as exp_file:
                    for line in exp_file:
                        if not line.strip():
                            continue

                        exp_obj = ExplanationUnit.from_dict(json.loads(line.strip()))

                        lookup_key = str(exp_obj.text_unit_id).strip()
                        explanations_index[lookup_key].append(exp_obj)

            except Exception as err:
                logger.error(
                    f"BookSimplifier: Failed to load explanation entries: {err}"
                )

        try:
            doc = SimpleDocTemplate(
                str(export_path),
                pagesize=letter,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=72,
            )

            base_styles = self.get_styling()

            font_path = self.ensure_open_dyslexic_font()
            registered_font_name = "Helvetica"

            if font_path:
                try:
                    if "OpenDyslexic" not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont("OpenDyslexic", font_path))
                    registered_font_name = "OpenDyslexic"
                    logger.info("Successfully registered OpenDyslexic font.")
                except Exception as e:
                    logger.warning(
                        f"Could not register OpenDyslexic font: {e}. Falling back to Helvetica."
                    )

            styling = ParagraphStyle(
                "DyslexiaFriendly",
                parent=base_styles["Normal"],
                fontName=registered_font_name,
                fontSize=14,
                leading=24,
                charSpace=1.0,
                alignment=0,  # Left-aligned
            )

            text_units = self.db.assemble_text_units(book_id)
            story = []
            for item in text_units:
                clean_paragraph_text = item.processed or item.original or ""

                if not clean_paragraph_text.strip():
                    continue

                tu_id_str = str(item.id)
                paragraph_explanations = []

                if tu_id_str in explanations_index:
                    for exp in explanations_index[tu_id_str]:
                        target_word = exp.word
                        escaped_word = re.escape(target_word)

                        markup_replacement = (
                            f'<font color="#1A567B"><u>' rf"\g<0>" f"</u></font>"
                        )

                        try:
                            if re.search(
                                r"\b" + escaped_word + r"\b",
                                clean_paragraph_text,
                                flags=re.IGNORECASE,
                            ):
                                clean_paragraph_text = re.sub(
                                    r"\b" + escaped_word + r"\b",
                                    markup_replacement,
                                    clean_paragraph_text,
                                    flags=re.IGNORECASE,
                                )
                                paragraph_explanations.append(
                                    f"<b>{target_word}:</b> {exp.explanation}"
                                )
                        except Exception as match_err:
                            logger.error(
                                f"Regex matching error on word '{target_word}': {match_err}"
                            )

                story.append(Paragraph(clean_paragraph_text, styling))

                if paragraph_explanations:
                    note_styling = styling.clone("NoteStyle")
                    note_styling.fontSize = styling.fontSize - 2
                    note_styling.leading = note_styling.fontSize + 4
                    note_styling.textColor = "#555555"  # Gray color

                    note_text = "<i>* " + " | ".join(paragraph_explanations) + "</i>"
                    story.append(Spacer(1, 4))  # Small gap
                    story.append(Paragraph(note_text, note_styling))

                story.append(Spacer(1, 16))

            doc.build(story)
            logger.info(f"BookSimplifier: PDF saved to {export_path}")

        except Exception as export_fault:
            logger.error(
                f"BookSimplifier: Failed compile output distribution execution step: {export_fault}"
            )
