from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Dict, Any, TypedDict
from uuid import UUID, uuid4


class MorphologyData(TypedDict, total=False):
    """Linguistic features matrix structure extracted during pipeline NLP passes.

    Maintains sequential, positionally aligned feature arrays representing individual
    token metrics captured from a parsed phrase or sentence string.

    Attributes:
        pos_tags: Coarse-grained Universal Dependencies part-of-speech labels.
        lemma: Base dictionary forms or canonical stems of the target words.
        tag: Fine-grained, language-specific morphological or grammatical tags.
        deps: Syntactic dependency relations linking back to their structural heads.
        verb_inflection: Extracted morphology parameters explicitly isolating verbal
            and auxiliary tense, mood, or voice attributes.
    """

    pos_tags: list[str]
    lemma: list[str]
    tag: list[str]
    deps: list[str]
    verb_inflection: list[str]


class TextUnit:
    """Core domain model representing a bounded structural slice of text from a book.

    Acts as the primary ledger unit for NLP processing pipelines. It manages relational
    metadata linking back to parent books, positions indexing within source documents,
    downstream embeddings vectors, and deep syntax morphology data maps.

    Attributes:
        id (UUID): Unique internal identification key assigned to this tracking node.
        book_id (UUID): Relational link mapping directly back to the parent book document.
        original (str): Raw string content extracted during text parsing stages.
        level_1 (int): Positional structural index tracking phrase/sentence sequencing.
        level_2 (int): Positional structural index tracking block/paragraph transitions.
        created_at (datetime): Timezone-aware UTC timestamp marking initial recording.
        updated_at (datetime): Timezone-aware UTC timestamp tracking last modification.
        processed (Optional[str]): Simplified, normalized, or token-stripped representation.
        embeddings (Optional[list[float]]): Vector array tracking semantics placement spaces.
        morphology (Optional[MorphologyData]): Token-aligned syntax profile mapping data.
    """

    def __init__(
        self,
        id: UUID,
        book_id: UUID,
        original: str,
        level_1: int,
        level_2: int,
        created_at: datetime,
        updated_at: datetime,
        processed: Optional[str] = None,
        embeddings: Optional[list[float]] = None,
        morphology: Optional[MorphologyData] = None,
    ):
        """Internal initializer. Use factory methods below for instantiation."""
        self.id = id
        self.book_id = book_id
        self.original = original
        self.level_1 = level_1
        self.level_2 = level_2
        self.processed = processed
        self.embeddings = embeddings
        self.morphology = morphology
        self.created_at = created_at
        self.updated_at = updated_at

    # ==========================================
    # CONSTRUCTOR 1: Parse existing JSON/data
    # ==========================================
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TextUnit:
        """Factory constructor for referencing/parsing existing data from JSON."""
        return cls(
            id=UUID(str(data["id"])),
            book_id=UUID(str(data["book_id"])),
            original=data["original"],
            level_1=int(data["level_1"]),
            level_2=int(data["level_2"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            processed=data.get("processed"),
            embeddings=data.get("embeddings"),
            morphology=data.get("morphology"),
        )

    # ==========================================
    # CONSTRUCTOR 2: Create a new TextUnit
    # ==========================================
    @classmethod
    def new(
        cls,
        book_id: UUID,
        original: str,
        level_1: int,
        level_2: int,
        processed: Optional[str] = None,
        embeddings: Optional[list[float]] = None,
        morphology: Optional[MorphologyData] = None,
    ) -> "TextUnit":
        """Factory constructor for generating a clean, unlogged TextUnit entry tracking row.

        Automatically generates tracking identifiers and initializes baseline UTC
        timestamps while managing implicit conversion of string UUID fields.

        Args:
            book_id: Unique relational key identifying the origin document context.
            original: Extracted plaintext character contents.
            level_1: Structural position tracker identifying the exact sentence order.
            level_2: Structural position tracker identifying paragraph groupings.
            processed: Optional clean or normalized alternative tracking text.
            embeddings: Optional dense vector float arrays for downstream search applications.
            morphology: Optional positional part-of-speech extraction dictionaries.

        Returns:
            TextUnit: A fresh, timestamped domain instance configured for tracking.
        """
        now = datetime.now(timezone.utc)
        return cls(
            id=uuid4() if isinstance(book_id, str) else uuid4(),
            book_id=UUID(str(book_id)) if isinstance(book_id, str) else book_id,
            original=original,
            level_1=level_1,
            level_2=level_2,
            created_at=now,
            updated_at=now,
            processed=processed,
            embeddings=embeddings,
            morphology=morphology,
        )

    # ==========================================
    #  BASIC FUNCTIONS
    # ==========================================
    def update_nlp_data(
        self,
        processed: Optional[str] = None,
        embeddings: Optional[list[float]] = None,
        morphology: Optional[MorphologyData] = None,
    ) -> None:
        """Safely mutates pipeline metadata parameters and auto-refreshes updating flags.

        Updates only the parameters explicitly provided (non-None entries) to avoid
        clobbering alternative properties that have already been derived.

        Args:
            processed: Enhanced or cleaned variation of the baseline source text.
            embeddings: Dense context representation arrays generated by modeling blocks.
            morphology: Typed lexical dictionary mapping grammar and dependency properties.
        """
        if processed is not None:
            self.processed = processed
        if embeddings is not None:
            self.embeddings = embeddings
        if morphology is not None:
            self.morphology = morphology
        self.touch()

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes current instance settings into a database-safe dictionary structure.

        Ensures complex properties (like UUID objects and timezone-aware datetimes)
        are stringified into primitive structural alternatives suitable for JSON encoding.

        Returns:
            A string-keyed dictionary matching serialization ledger specs.
        """
        return {
            "id": str(self.id),
            "book_id": str(self.book_id),
            "original": self.original,
            "level_1": self.level_1,
            "level_2": self.level_2,
            "processed": self.processed,
            "embeddings": self.embeddings,
            "morphology": self.morphology,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    def __repr__(self) -> str:
        return (
            f"TextUnit(id={self.id!r}, book_id={self.book_id!r}, original={self.original!r}, "
            f"level_1={self.level_1!r}, level_2={self.level_2!r}, processed={self.processed!r}, "
            f"created_at={self.created_at!r}, updated_at={self.updated_at!r})"
        )

    def __str__(self) -> str:
        return f"TextUnit({self.id}, Book: {self.book_id}, L1: {self.level_1}, L2: {self.level_2})"
