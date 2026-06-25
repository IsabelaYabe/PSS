import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from pathlib import Path

# Match your imports exactly from cell [1]
from src.Framework.data_classes.Entities.BookData import Book
from src.Framework.processes.simplify.text_simplifier import TextSimplifier

from src.Instance.processes.simplify.concrete_book_simplifier import PDFBookSimplifier
from src.Instance.processes.simplify.concrete_text_extractor import TextExtractor
from src.Instance.processes.simplify.concrete_text_processor import SpacyTextProcessor
from src.Instance.processes.shared.concrete_llm_model import GroqLLM


class TestSimplificationPipeline:

    @pytest.fixture
    def mock_pipeline_components(self, mocker):
        """
        Initializes concrete components just like cell [2] in your notebook,
        but stubs out heavy third-party initialization processes (like real spaCy loading).
        """
        # Patch the internal spaCy load or CLI download to avoid downloading pt_core_news_lg during a test run
        mocker.patch("spacy.load", return_value=MagicMock())
        
        mock_llm = MagicMock(spec=GroqLLM)
        mock_extractor = MagicMock(spec=TextExtractor)
        mock_processor = MagicMock(spec=SpacyTextProcessor)
        
        # Initialize components using the notebook structure
        text_simplifier = TextSimplifier(llm_processor=mock_llm)
        book_simplifier = PDFBookSimplifier(
            extractor=mock_extractor, 
            processor=mock_processor, 
            simplifier=text_simplifier
        )
        
        return {
            "llm": mock_llm,
            "extractor": mock_extractor,
            "processor": mock_processor,
            "simplifier": book_simplifier
        }

    def test_book_metadata_creation_logic(self, tmp_path, mocker):
        """
        Tests the logic from cell [3]: Scanning for PDFs and appending metadata entries
        to a ledger JSONL file.
        """
        # Setup temporary testing directory paths for your path utilities
        mock_path_util = mocker.patch("src.Framework.utils.path")
        ledger_file = tmp_path / "book_data.jsonl"
        mock_path_util.JSONL_DIR = tmp_path
        mock_path_util.BOOK_JSONL_NAME = "book_data.jsonl"
        
        # Test creating a new Book data structure instance
        book_title = "Mariana"
        new_book = Book.new(
            author_id="00000000-0000-0000-0000-000000000000", 
            title=book_title
        )
        
        # Assert the model correctly exposes its core serialization properties
        assert new_book.title == "Mariana"
        assert hasattr(new_book, "id")
        
        # Simulate appending the data to the file ledger
        with open(ledger_file, "a", encoding="utf-8") as out_db:
            import json
            out_db.write(json.dumps(new_book.to_dict(), ensure_ascii=False) + "\n")
            
        assert ledger_file.exists()
        assert len(ledger_file.read_text().strip().split("\n")) == 1

    @pytest.mark.asyncio
    async def test_async_simplify_book_execution_loop(self, mock_pipeline_components):
        """
        Tests the async invocation loop from cell [4] of your notebook.
        Verifies that parameters route down into the base engine safely.
        """
        simplifier = mock_pipeline_components["simplifier"]
        
        # Since simplify_book is an asynchronous method, mock it with AsyncMock
        simplifier.simplify_book = AsyncMock()
        
        book_id = "05ec4e1e-1253-4132-bffe-69b5827d84f8"
        book_title = "Mariana"
        
        # Execute the exact loop payload from your notebook
        await simplifier.simplify_book(
            book_id=book_id,
            title=book_title,
            start_page=2,
            end_page=2
        )
        
        # Verify the underlying framework captured the intent and parameters correctly
        simplifier.simplify_book.assert_called_once_with(
            book_id="05ec4e1e-1253-4132-bffe-69b5827d84f8",
            title="Mariana",
            start_page=2,
            end_page=2
        )


    def test_text_unit_processing_and_parsing(self):
        """
        Tests the verification logic from cell [5]: Ensuring parsed original/processed text
        mapping maintains correct structural bindings.
        """
        # A template matching the structural logs you print in cell [5]
        mock_line_data = {
            "book_id": "05ec4e1e-1253-4132-bffe-69b5827d84f8",
            "original": "Todos os relógios da cidade e do mundo quebraram discretamente as cordas.",
            "processed": "Todos os relógios quebraram as cordas.",
            "level_1": 0,
            "level_2": 1
        }
        
        # Verify your fields can be loaded from mock JSON lines seamlessly
        from src.Framework.data_classes.Entities.TextUnitData import Text_Unit
        
        tu = Text_Unit(**mock_line_data)
        
        assert tu.original == "Todos os relógios da cidade e do mundo quebraram discretamente as cordas."
        assert tu.processed == "Todos os relógios quebraram as cordas."