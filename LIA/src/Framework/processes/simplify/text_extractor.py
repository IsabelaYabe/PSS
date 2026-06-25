import re
from abc import ABC, abstractmethod
from src.Framework.utils import path
from src.Framework.utils.jsonl_manager import DataManager

class TextExtractor(ABC):
    """
    Abstract Base Class for extracting and processing text from PDFs.
    Defines the extraction skeleton while leaving serialization/sanitization open.
    """

    def __init__(self) -> None:
        self.db = DataManager() 
        self.source_dir = path.BOOK_SOURCE
        self.output_dir = path.JSONL_DIR
        self.batch_size = 1000

    def sanitize_text(self, text: str) -> str:
        """
        Cleans extracted text by stripping excess whitespace, collapsing broken
        newlines, and normalizing layout structures.
        """
        if not text:
            return ""
        
        sanitized = re.sub(r"\s+", " ", text)
        
        return sanitized.strip()

    def _split_into_sentences(self, text: str) -> list[str]:
        """
        Segments raw text blocks into individual sentences.
        """
        if not text:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]
    
    @abstractmethod
    def sanitize_raw_sentence(self, text: str) -> str:
        pass

    @abstractmethod
    def extract(self, book_id: str, start_page: int | None, end_page: int | None) -> None:
        pass
