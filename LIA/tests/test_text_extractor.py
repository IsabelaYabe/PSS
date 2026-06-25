import os
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.Instance.processes.simplify.concrete_text_extractor import TextExtractor
from src.Framework.data_classes.entities.text_unit_data import TextUnit

# Determine reliable baseline directories relative to this file
TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
DATA_DIR = PROJECT_ROOT / "tests" / "data"

class TestTextExtractor:

    @pytest.fixture
    def extractor(self, mocker):
        """
        Initializes the text extractor while safely overriding framework path 
        globals to direct input and output targets to 'LIA/tests/data'.
        """
        # Patch the framework's global path configuration object
        try:
            mock_path = mocker.patch("src.Framework.utils.path")
        except ModuleNotFoundError:
            mock_path = mocker.patch("LIA.src.Framework.utils.path")
            
        # Enforce execution parameters onto the local test data directories
        mock_path.BOOK_SOURCE = DATA_DIR
        mock_path.JSONL_DIR = DATA_DIR
        mock_path.BOOK_JSONL_NAME = "book_data.jsonl"
        mock_path.TEXT_UNIT_JSONL_NAME = "text_unit_data.jsonl"

        ext = TextExtractor()
        
        # Stub the database manager component to isolate PDF reading 
        # from real JSONL ledger book lookups
        mock_book = MagicMock()
        mock_book.title = "Test Book"
        ext.db = MagicMock()
        ext.db.get_book.return_value = mock_book
        
        return ext

    def test_sanitize_text_base_behavior(self, extractor):
        """Tests the foundational string collapsing logic from the Base ABC."""
        raw_text = "  Isso    é   um  \n teste \t de  espaçamento.  "
        result = extractor.sanitize_text(raw_text)
        assert result == "Isso é um teste de espaçamento."

    def test_split_into_sentences(self, extractor):
        """Tests paragraph segmentation logic matching sentence boundaries."""
        raw_paragraph = "Olá Mundo! Esta é a primeira frase? Sim, Sr. Evaristo."
        result = extractor._split_into_sentences(raw_paragraph)
        
        assert len(result) == 3
        assert result[0] == "Olá Mundo!"
        assert result[1] == "Esta é a primeira frase?"

    def test_sanitize_raw_sentence_concrete_behavior(self, extractor):
        """Tests the regular expression substitution pattern in the concrete subclass."""
        raw_sentence = "Linha1\nLinha2\t\tCom     Abas"
        result = extractor.sanitize_raw_sentence(raw_sentence)
        assert result == "Linha1 Linha2 Com Abas"

    def test_extract_from_physical_pdf(self, extractor):
        """
        Integration test: Processes the real 'test.pdf' file and verifies 
        that parsed output records land cleanly inside 'LIA/tests/data/<book_id>/'.
        """
        book_id = "test-execution-uuid"
        start_page = 1
        end_page = 2
        
        # Verify our input PDF resource actually exists before starting
        target_pdf = DATA_DIR / f"{book_id}.pdf"
        default_pdf = DATA_DIR / "test.pdf"
        
        if not default_pdf.exists():
            pytest.fail(f"Missing essential testing asset at: {default_pdf.resolve()}")

        if not target_pdf.exists():
            import shutil
            shutil.copy(default_pdf, target_pdf)

        try:
            extractor.extract(book_id=book_id, start_page=start_page, end_page=end_page)
            
            # The extractor creates files inside: output_dir / book_id / TEXT_UNIT_JSONL_NAME
            expected_output_path = DATA_DIR / book_id / "text_unit_data.jsonl"
            
            assert expected_output_path.exists(), "The extractor did not generate the output file!"
            
            with open(expected_output_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            assert len(lines) > 0, "The output file is empty!"
            
            # Ensure the first record is a valid TextUnit
            first_record = json.loads(lines[0])
            assert "original" in first_record
            assert first_record["book_id"] == book_id

        finally:
            if target_pdf.exists():
                os.remove(target_pdf)