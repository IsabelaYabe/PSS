from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Dict, Any
from uuid import UUID, uuid4


class Author:
    def __init__(
        self,
        id: UUID,
        author_name: str,
        created_at: datetime,
        updated_at: datetime,
        year_born: Optional[int] = None,
        country_born: Optional[str] = None,
    ):
        self.id = id
        self.author_name = author_name
        self.created_at = created_at
        self.updated_at = updated_at
        self.year_born = year_born
        self.country_born = country_born

    # ==========================================
    #  CONSTRUCTOR 1: Parse existing JSON data
    # ==========================================
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Author:
        """Factory constructor for referencing/parsing existing data from JSON."""
        return cls(
            id=UUID(data["id"]),
            author_name=data["author_name"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            year_born=data.get("year_born"),
            country_born=data.get("country_born"),
        )

    # ==========================================
    #  CONSTRUCTOR 2: Create a brand new Author
    # ==========================================
    @classmethod
    def new(
        cls,
        author_name: str,
        year_born: Optional[int] = None,
        country_born: Optional[str] = None,
    ) -> Author:
        """Factory constructor for creating a new Author instance."""
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid4()),
            author_name=author_name,
            created_at=str(now),
            updated_at=str(now),
            year_born=year_born,
            country_born=country_born,
        )

    # ==========================================
    #  BASIC FUNCTIONS
    # ==========================================
    def update_birth_info(
        self, year_born: Optional[int] = None, country_born: Optional[str] = None
    ) -> None:
        """Safely update optional birth fields and auto-refresh updated_at."""
        if year_born is not None:
            self.year_born = year_born
        if country_born is not None:
            self.country_born = country_born
        self.touch()

    def touch(self) -> None:
        """Refresh the updated_at timestamp without modifying other fields."""
        self.updated_at = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the instance to a JSON-compatible dictionary."""
        return {
            "id": str(self.id),
            "author_name": self.author_name,
            "year_born": self.year_born,
            "country_born": self.country_born,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    def __repr__(self) -> str:
        return (
            f"Author(id={self.id!r}, author_name={self.author_name!r}, "
            f"year_born={self.year_born!r}, country_born={self.country_born!r}, "
            f"created_at={self.created_at!r}, updated_at={self.updated_at!r})"
        )

    def __str__(self) -> str:
        return f"Author({self.id}, Name: {self.author_name})"
