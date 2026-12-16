"""Custom exceptions and structured error/diagnostic reports for the document scanner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DocumentScanError(Exception):
    """Base exception for all document scanner errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "SCAN_ERROR",
        details: str = "",
        suggestion: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details
        self.suggestion = suggestion

    def to_report(self) -> ErrorReport:
        """Convert this exception into a structured ErrorReport."""
        return ErrorReport(
            code=self.code,
            title=self.message,
            details=self.details or str(self),
            suggestion=self.suggestion,
        )


class UnsupportedImageError(DocumentScanError):
    """Raised when an uploaded/input file has an unsupported format."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="UNSUPPORTED_IMAGE",
            details=details,
            suggestion=suggestion
            or "Hãy sử dụng ảnh định dạng JPG, PNG, BMP, TIFF, WebP hoặc HEIC.",
        )


class CorruptedImageError(DocumentScanError):
    """Raised when an image file is empty, truncated, or cannot be decoded."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="CORRUPTED_IMAGE",
            details=details,
            suggestion=suggestion
            or "Kiểm tra lại tệp ảnh gốc hoặc chụp/tải lại ảnh khác không bị hỏng.",
        )


class DocumentNotFoundError(DocumentScanError):
    """Raised when automatic detection fails to locate a valid document boundary."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="DOCUMENT_NOT_FOUND",
            details=details,
            suggestion=suggestion
            or "Chụp tài liệu trên nền tương phản rõ ràng hơn hoặc tự kéo 4 góc thủ công trên ảnh.",
        )


class InvalidEditParametersError(DocumentScanError):
    """Raised when image editing parameters (crop, angle, etc.) are invalid."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="INVALID_EDIT_PARAMS",
            details=details,
            suggestion=suggestion or "Kiểm tra lại thông số cắt, xoay hoặc vùng chọn hợp lệ.",
        )


class OCREngineError(DocumentScanError):
    """Raised when Tesseract OCR fails or is unavailable."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="OCR_ERROR",
            details=details,
            suggestion=suggestion
            or "Kiểm tra cài đặt Tesseract-OCR và gói ngôn ngữ (vie, eng) trong hệ thống.",
        )


class PDFExportError(DocumentScanError):
    """Raised when converting scanned document images to PDF fails."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="PDF_EXPORT_ERROR",
            details=details,
            suggestion=suggestion
            or "Kiểm tra danh sách trang quét, dung lượng ổ đĩa và quyền ghi thư mục đích.",
        )


class StorageError(DocumentScanError):
    """Raised when saving, reading, or deleting files in the storage directory fails."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="STORAGE_ERROR",
            details=details,
            suggestion=suggestion
            or "Kiểm tra đường dẫn thư mục lưu trữ và quyền đọc/ghi của ứng dụng.",
        )


class TranslationError(DocumentScanError):
    """Raised when translating OCR text to another language fails."""

    def __init__(self, message: str, *, details: str = "", suggestion: str = "") -> None:
        super().__init__(
            message,
            code="TRANSLATION_ERROR",
            details=details,
            suggestion=suggestion
            or "Kiểm tra kết nối Internet hoặc thử rút gọn đoạn văn bản cần dịch.",
        )


@dataclass(slots=True)
class ErrorReport:
    """Structured error/warning report displayed in the UI and written to logs."""

    code: str
    title: str
    details: str = ""
    suggestion: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def format_text(self) -> str:
        """Format the report as readable multi-line text."""
        parts = [f"[{self.code}] {self.title}"]
        if self.details:
            parts.append(f"Chi tiết: {self.details}")
        if self.suggestion:
            parts.append(f"Hướng khắc phục: {self.suggestion}")
        return "\n".join(parts)
