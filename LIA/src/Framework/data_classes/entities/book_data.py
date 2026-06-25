from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import UUID, uuid4

# Framework / Project imports
from src.Framework.utils import path
from src.Framework.utils.logger import logger
from src.Framework.data_classes.entities.text_unit_data import TextUnit


class Book:
    """Domain data model representing a book and its historical metadata records.

    Manages baseline identifiers, setting information (such as year and country),
    and exposes factory methods to query or stream associated `TextUnit` sequence fragments
    directly out of local storage configurations.

    Attributes:
        id (UUID): Unique internal identification entity key tracking this book.
        author_id (UUID): Relational tracking key mapping back to an author record.
        title (str): Plaintext primary title or naming property of the work.
        summary (Optional[str]): Optional narrative description or synopsis summary.
        context (Optional[str]): Optional societal or historical context narrative notes.
        year_set (Optional[int]): Optional calendar year in which the story takes place.
        country_set (Optional[str]): Optional country or geographic region setting info.
        created_at (datetime): Timezone-aware UTC timestamp tracking database creation.
        updated_at (datetime): Timezone-aware UTC timestamp tracking last modification.
    """

    def __init__(
        self,
        id: UUID,
        author_id: UUID,
        created_at: datetime,
        updated_at: datetime,
        title: str,
        summary: Optional[str] = None,
        context: Optional[str] = None,
        year_set: Optional[int] = None,
        country_set: Optional[str] = None,
    ):
        """Internal initializer. Use factory methods below for instantiation."""
        self.id = id
        self.author_id = author_id
        self.title = title
        self.summary = summary
        self.context = context
        self.year_set = year_set
        self.country_set = country_set
        self.created_at = created_at
        self.updated_at = updated_at

    # ==========================================
    #  CONSTRUCTOR 1: Parse existing JSON data
    # ==========================================
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Book:
        return cls(
            id=UUID(str(data["id"])),
            author_id=UUID(str(data["author_id"])),
            title=data["title"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            summary=data.get("summary"),
            context=data.get("context"),
            year_set=data.get("year_set"),
            country_set=data.get("country_set"),
        )

    # ==========================================
    #  CONSTRUCTOR 2: Create a brand new Book
    # ==========================================
    @classmethod
    def new(
        cls,
        author_id: UUID,
        title: str,
        summary: Optional[str] = None,
        context: Optional[str] = None,
        year_set: Optional[int] = None,
        country_set: Optional[str] = None,
    ) -> Book:
        """Factory constructor for initializing a brand new tracking Book entity.

        Automatically builds a randomized verification UUID key and sets synchronous,
        timezone-aware UTC generation timestamps.

        Args:
            author_id: Unique identifying key mapping back to a validated creator.
            title: Plaintext official title of the newly created book.
            summary: Optional core narrative description or conceptual summary.
            context: Optional analytical background background data notes.
            year_set: Optional timeline marker mapping historical dates.
            country_set: Optional localized country layout location string.

        Returns:
            Book: A fresh, ready-to-persist domain tracking model.
        """
        now = datetime.now(timezone.utc)
        return cls(
            id=uuid4(),
            author_id=author_id,
            title=title,
            created_at=now,
            updated_at=now,
            summary=summary,
            context=context,
            year_set=year_set,
            country_set=country_set,
        )

    # ==========================================
    #  BASIC FUNCTIONS
    # ==========================================
    def update_metadata(
        self,
        summary: Optional[str] = None,
        context: Optional[str] = None,
        year_set: Optional[int] = None,
        country_set: Optional[str] = None,
    ) -> None:
        """Safely mutates optional contextual properties and triggers system updating logs.

        Validates parameters to guarantee that unprovided fields (left as None)
        are not modified or blanked out inadvertently.

        Args:
            summary: Optional plaintext paragraph content updating the narrative summary.
            context: Optional analytical background background text updates.
            year_set: Optional updated narrative tracking timeline calendar integer year.
            country_set: Optional geographic localized country string descriptor.
        """
        if summary is not None:
            self.summary = summary
        if context is not None:
            self.context = context
        if year_set is not None:
            self.year_set = year_set
        if country_set is not None:
            self.country_set = country_set
        self.touch()

    def touch(self) -> None:
        """Refresh the updated_at timestamp without modifying other fields."""
        self.updated_at = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the instance to a JSON-compatible dictionary."""
        return {
            "id": str(self.id),
            "author_id": str(self.author_id),
            "title": self.title,
            "summary": self.summary,
            "context": self.context,
            "year_set": self.year_set,
            "country_set": self.country_set,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    def __repr__(self) -> str:
        return (
            f"Book(id={self.id!r}, author_id={self.author_id!r}, "
            f"summary={self.summary!r}, context={self.context!r}, "
            f"title={self.title!r}, "
            f"year_set={self.year_set!r}, country_set={self.country_set!r}, "
            f"created_at={self.created_at!r}, updated_at={self.updated_at!r})"
        )

    def __str__(self) -> str:
        return f"Book({self.id}, Author: {self.author_id})"
