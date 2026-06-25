import json
from abc import ABC, abstractmethod


class BookSimplifier(ABC):
    """Abstract Base Class outlining structural workflows for whole-book simplification execution.

    Acts as the orchestration layer for processing larger literary assets. Subclasses
    are responsible for coordinating asynchronous text analysis pipelines, managing typography
    and styling configurations, and exporting processed output artifacts to storage engines.
    """

    @abstractmethod
    async def simplify_book(
        self,
        book_id: str,
        start_page: int,
        end_page: int,
        phenomenons: list,
        title: str | None = None,
    ) -> None:
        """Abstract contract orchestrating the book processing pipeline end-to-end.

        Implementations must handle pulling structural data, passing tokens to LLM engines
        concurrently, tracking mutation metadata, and writing interim data checkpoints.

        Args:
            book_id: Unique string identifier corresponding to the target source book.
            start_page: Boundary index tracking the starting page slice of the operation.
            end_page: Boundary index tracking the ending page slice of the operation.
            phenomenons: A list of flagged linguistic features or syntax structures
                targeted for rewriting.
            title: Optional custom project name or alternative title for the
                generated output document.
        """
        pass

    @abstractmethod
    def get_styling(self) -> list[dict]:
        """Abstract contract handling typographical and look-and-feel style mutations.

        Defines aesthetic constraints, document layout parameters, CSS templates, or
        rich-text formatting styles used to visually separate the text.

        Returns:
            list[dict]: A list of configuration dictionaries mapping component
            elements to their target styles.
        """

        pass

    @abstractmethod
    def export_simplified_version(
        self, styled_elements: list, title: str | None = None
    ) -> None:
        """Abstract contract managing structural engine export file workflows.

        Handles compiling processed textual payloads and structural formatting dictionaries
        into physical output files (e.g., PDF, JSONL, EPUB) and saving them to disk.

        Args:
            styled_elements: A collection containing text payloads matched with formatting nodes.
            title: Optional custom string to name the resulting export file.
        """
        pass
