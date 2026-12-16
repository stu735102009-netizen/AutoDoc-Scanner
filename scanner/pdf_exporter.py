"""Convert scanned document images to single-page or multi-page PDF documents."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from reportlab.lib.pagesizes import A4, LETTER, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from scanner.exceptions import PDFExportError
from scanner.image_io import encode_image_bytes
from scanner.ocr_engine import OCRResult

PageSizeMode = Literal["fit", "A4", "Letter"]

_UNICODE_FONT_NAME = "ScannerUnicodeFont"
_FONT_SEARCH_PATHS: tuple[str, ...] = (
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


@dataclass(slots=True)
class PDFExportReport:
    """Summary returned after a successful PDF conversion."""

    pdf_bytes: bytes
    page_count: int
    size_bytes: int
    page_size_mode: PageSizeMode
    searchable: bool
    output_path: Path | None = None


def _register_unicode_font() -> str:
    """Register a Unicode TTF font if available so Vietnamese invisible OCR text embeds cleanly."""
    if _UNICODE_FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return _UNICODE_FONT_NAME
    for candidate in _FONT_SEARCH_PATHS:
        if Path(candidate).is_file():
            try:
                pdfmetrics.registerFont(TTFont(_UNICODE_FONT_NAME, candidate))
                return _UNICODE_FONT_NAME
            except Exception:
                continue
    return "Helvetica"


def _resolve_page_dimensions(
    img_w: int,
    img_h: int,
    mode: PageSizeMode,
    dpi: float = 150.0,
) -> tuple[float, float]:
    """Compute PDF page (width_pt, height_pt) for the given image and page size mode."""
    if mode == "fit":
        # Convert pixels to PDF points (72 pt/inch) at target DPI, clamped to sensible viewer bounds.
        scale = 72.0 / max(72.0, dpi)
        pw = max(144.0, img_w * scale)
        ph = max(144.0, img_h * scale)
        return pw, ph

    base = A4 if mode == "A4" else LETTER if mode == "Letter" else None
    if base is None:
        raise PDFExportError(
            f"Kích thước trang PDF '{mode}' không được hỗ trợ.",
            details="Chỉ hỗ trợ 'fit', 'A4', hoặc 'Letter'.",
        )
    return landscape(base) if img_w > img_h else base


def _draw_invisible_ocr_layer(
    pdf_canvas: canvas.Canvas,
    ocr_result: OCRResult,
    draw_x: float,
    draw_y: float,
    draw_w: float,
    draw_h: float,
    font_name: str,
) -> None:
    """Draw OCR words as an invisible searchable text layer aligned under the scanned page image."""
    if not ocr_result.words or ocr_result.source_width <= 0 or ocr_result.source_height <= 0:
        return

    sx = draw_w / float(ocr_result.source_width)
    sy = draw_h / float(ocr_result.source_height)

    for word in ocr_result.words:
        text_val = word.text
        if font_name == "Helvetica":
            # Built-in Type1 Helvetica only accepts Latin-1.
            text_val = text_val.encode("latin-1", "ignore").decode("latin-1")
        if not text_val:
            continue

        x_pt = draw_x + word.left * sx
        # PDF origin is bottom-left, image origin is top-left.
        word_h_pt = max(6.0, word.height * sy)
        y_pt = draw_y + draw_h - ((word.top + word.height) * sy)
        font_size = max(5.0, min(72.0, word_h_pt * 0.88))

        text_obj = pdf_canvas.beginText(x_pt, y_pt)
        text_obj.setTextRenderMode(3)  # Invisible text (searchable & selectable)
        text_obj.setFont(font_name, font_size)
        text_obj.textOut(text_val)
        pdf_canvas.drawText(text_obj)


def export_images_to_pdf(
    images_bgr: Sequence[np.ndarray],
    *,
    page_size: PageSizeMode = "A4",
    margin_pt: float = 18.0,
    jpeg_quality: int = 90,
    title: str = "Tài liệu đã quét",
    ocr_results: Sequence[OCRResult | None] | None = None,
    output_path: str | Path | None = None,
) -> PDFExportReport:
    """Convert one or more BGR scanned document images into a single PDF document."""
    if not images_bgr:
        raise PDFExportError(
            "Không có trang tài liệu nào để chuyển sang PDF.",
            details="Danh sách trang đầu vào đang trống.",
            suggestion="Hãy quét ít nhất một trang tài liệu trước khi xuất PDF.",
        )

    if margin_pt < 0 or margin_pt > 120:
        raise PDFExportError(
            "Lề trang PDF không hợp lệ.",
            details=f"Lề hiện tại: {margin_pt} pt (cho phép 0..120 pt).",
        )

    if ocr_results is not None and len(ocr_results) != len(images_bgr):
        raise PDFExportError(
            "Số lượng kết quả OCR không khớp với số trang ảnh.",
            details=f"Số ảnh: {len(images_bgr)}, số OCR: {len(ocr_results)}.",
        )

    buffer = io.BytesIO()
    font_name = _register_unicode_font()
    has_searchable_layer = False

    try:
        c = canvas.Canvas(buffer)
        c.setTitle(title)
        c.setAuthor("AutoDoc Scanner")

        for idx, bgr in enumerate(images_bgr):
            if bgr is None or bgr.size == 0 or bgr.ndim < 2:
                raise PDFExportError(
                    f"Trang thứ {idx + 1} có dữ liệu ảnh không hợp lệ.",
                    details="Ảnh rỗng hoặc thiếu chiều dữ liệu.",
                )

            img_h, img_w = bgr.shape[:2]
            page_w, page_h = _resolve_page_dimensions(img_w, img_h, page_size)
            c.setPageSize((page_w, page_h))

            eff_margin = 0.0 if page_size == "fit" else min(margin_pt, page_w * 0.15, page_h * 0.15)
            avail_w = max(10.0, page_w - 2.0 * eff_margin)
            avail_h = max(10.0, page_h - 2.0 * eff_margin)

            scale = min(avail_w / float(img_w), avail_h / float(img_h))
            draw_w = img_w * scale
            draw_h = img_h * scale
            draw_x = (page_w - draw_w) / 2.0
            draw_y = (page_h - draw_h) / 2.0

            jpg_bytes = encode_image_bytes(bgr, ext=".jpg", quality=jpeg_quality)
            reader = ImageReader(io.BytesIO(jpg_bytes))

            if ocr_results is not None and ocr_results[idx] is not None:
                ocr_res = ocr_results[idx]
                assert ocr_res is not None
                if ocr_res.words:
                    _draw_invisible_ocr_layer(c, ocr_res, draw_x, draw_y, draw_w, draw_h, font_name)
                    has_searchable_layer = True

            c.drawImage(reader, draw_x, draw_y, width=draw_w, height=draw_h, preserveAspectRatio=True)
            c.showPage()

        c.save()
    except PDFExportError:
        raise
    except Exception as exc:
        raise PDFExportError(
            "Không thể tạo tệp PDF từ các trang đã quét.",
            details=str(exc),
        ) from exc

    pdf_bytes = buffer.getvalue()
    if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes) < 100:
        raise PDFExportError(
            "Tệp PDF được tạo không hợp lệ.",
            details=f"Kích thước dữ liệu: {len(pdf_bytes)} bytes.",
        )

    saved_path: Path | None = None
    if output_path is not None:
        try:
            saved_path = Path(output_path)
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path.write_bytes(pdf_bytes)
        except Exception as exc:
            raise PDFExportError(
                f"Không thể ghi tệp PDF xuống '{output_path}'.",
                details=str(exc),
            ) from exc

    return PDFExportReport(
        pdf_bytes=pdf_bytes,
        page_count=len(images_bgr),
        size_bytes=len(pdf_bytes),
        page_size_mode=page_size,
        searchable=has_searchable_layer,
        output_path=saved_path,
    )
