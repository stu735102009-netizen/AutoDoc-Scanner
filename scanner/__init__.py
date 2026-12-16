"""Document scanner core package."""

from scanner.exceptions import (
    CorruptedImageError,
    DocumentNotFoundError,
    DocumentScanError,
    ErrorReport,
    InvalidEditParametersError,
    OCREngineError,
    PDFExportError,
    StorageError,
    TranslationError,
    UnsupportedImageError,
)

__all__ = [
    "CorruptedImageError",
    "DocumentNotFoundError",
    "DocumentScanError",
    "ErrorReport",
    "InvalidEditParametersError",
    "OCREngineError",
    "PDFExportError",
    "StorageError",
    "TranslationError",
    "UnsupportedImageError",
]
