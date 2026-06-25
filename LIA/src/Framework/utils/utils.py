from pathlib import Path
from Framework.utils.logger import logger
from Framework.utils import path


def validate_input_pdf(
    input_pdf: str | Path,
    input_path: Path | None = None,
) -> Path:
    """
    Validates and resolves the input PDF path.

    Args:
        input_pdf: Filename or path to the PDF file.
        input_path: Optional base directory to prepend to `input_pdf`.
            If None, uses the default from globals.path.DATA_DIR.

    Returns:
        The resolved, validated Path to the PDF file.

    Raises:
        FileNotFoundError: If the resolved PDF does not exist.
        ValueError: If the file is not a PDF.
    """

    input_pdf = Path(input_pdf)

    if input_pdf.is_absolute():
        resolved_path = input_pdf
    elif input_path is not None:
        resolved_path = Path(input_path) / input_pdf
    else:
        resolved_path = path.DATA_DIR / path.BOOK_SOURCE / input_pdf

    if not resolved_path.exists():
        raise FileNotFoundError(f"Input PDF does not exist: {resolved_path}")

    if resolved_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input file is not a PDF: {resolved_path}")

    logger.debug(f"Validated input PDF: {resolved_path}")
    return resolved_path
