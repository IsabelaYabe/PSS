from pathlib import Path
from enum import Enum
from uuid import UUID

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
_BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent

_FRAMEWORK_DIR = _SRC_DIR / "Framework"
_INSTANCE_DIR = _SRC_DIR / "Instance"
_ENV_PATH = _BASE_DIR / ".env"

FONT_FILE_NAME = "OpenDyslexic3-Regular.ttf"

DATA_DIR = _INSTANCE_DIR / "data"
JSONL_DIR = DATA_DIR / "jsonl"
BOOK_SOURCE = DATA_DIR / "pdf_source"
BOOK_OUTPUT = DATA_DIR / "pdf_output"
CUT_DIR = DATA_DIR / "cut"
FONT_PATH = DATA_DIR / FONT_FILE_NAME

BOOK_JSONL_NAME = "book_data.jsonl"
LINGUISTIC_P_JSONL_NAME = "linguistic_phenomenon.jsonl"
TEXT_UNIT_JSONL_NAME = "text_unit_data.jsonl"
EXPLANATION_JSONL_NAME = "explanation_data.jsonl"

BOOK_JSONL = JSONL_DIR / BOOK_JSONL_NAME


class FileType(Enum):
    TEXT_UNIT = TEXT_UNIT_JSONL_NAME
    EXPLANATION = EXPLANATION_JSONL_NAME
    PHENOMENON = LINGUISTIC_P_JSONL_NAME
    BOOK = BOOK_JSONL_NAME


def generate_path(file_type: FileType, book_id: str | UUID) -> Path:
    return JSONL_DIR / str(book_id) / file_type.value


def ensure_data_dirs() -> None:
    JSONL_DIR.mkdir(parents=True, exist_ok=True)
    CUT_DIR.mkdir(parents=True, exist_ok=True)
    BOOK_SOURCE.mkdir(parents=True, exist_ok=True)
    BOOK_OUTPUT.mkdir(parents=True, exist_ok=True)
