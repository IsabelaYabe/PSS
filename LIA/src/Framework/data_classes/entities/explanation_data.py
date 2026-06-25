from __future__ import annotations

from datetime import datetime
from typing import Dict, Any
from uuid import UUID, uuid4


class ExplanationUnit:
    def __init__(
        self,
        id: UUID,
        text_unit_id: UUID,
        word: str,
        explanation: str,
        created_at: datetime,
    ):
        self.id = id
        self.text_unit_id = text_unit_id
        self.word = word.strip()
        self.explanation = explanation.strip()
        self.created_at = created_at

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExplanationUnit:
        """Factory constructor for parsing JSONL lines."""
        return cls(
            id=UUID(data["id"]) if "id" in data else uuid4(),
            text_unit_id=UUID(data["text_unit_id"]),
            word=data["word"],
            explanation=data["explanation"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "text_unit_id": str(self.text_unit_id),
            "word": self.word,
            "explanation": self.explanation,
            "created_at": self.created_at.isoformat(),
        }
