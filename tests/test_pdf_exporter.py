"""Tests for single-page, multi-page, and searchable PDF conversion."""

from __future__ import annotations

import numpy as np
import pytest

from scanner.exceptions import PDFExportError
from scanner.ocr_engine import OCRResult, OCRWord
from scanner.pdf_exporter import export_images_to_pdf
from scanner.samples import make_synthetic_page


@pytest.mark.parametrize("page_size", ["fit", "A4", "Letter"])
def test_export_multipage_pdf(page_size: str, tmp_path) -> None:
    p1 = make_synthetic_page(500, 700, title="PAGE ONE")
    p2 = make_synthetic_page(700, 500, title="PAGE TWO LANDSCAPE")
    out_file = tmp_path / f"doc_{page_size}.pdf"

    ocr1 = OCRResult(
        text="PAGE ONE",
        language="eng",
        mean_confidence=92.0,
        word_count=2,
        char_count=8,
        words=[
            OCRWord(text="PAGE", left=60, top=60, width=80, height=30, confidence=95.0),
            OCRWord(text="ONE", left=150, top=60, width=60, height=30, confidence=90.0),
        ],
        source_width=500,
        source_height=700,
    )

    report = export_images_to_pdf(
        [p1, p2],
        page_size=page_size,  # type: ignore[arg-type]
        ocr_results=[ocr1, None],
        output_path=out_file,
    )
    assert report.page_count == 2
    assert report.searchable is True
    assert report.pdf_bytes.startswith(b"%PDF-")
    assert out_file.exists() and out_file.stat().st_size == report.size_bytes


def test_export_pdf_validation_errors() -> None:
    with pytest.raises(PDFExportError):
        export_images_to_pdf([])

    page = make_synthetic_page(300, 400)
    with pytest.raises(PDFExportError):
        export_images_to_pdf([page], margin_pt=500.0)

    with pytest.raises(PDFExportError):
        export_images_to_pdf([page], ocr_results=[])

    with pytest.raises(PDFExportError):
        export_images_to_pdf([np.array([], dtype=np.uint8)])
