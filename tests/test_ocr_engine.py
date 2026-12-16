"""Tests for Tesseract OCR integration and error handling."""

from __future__ import annotations

import numpy as np
import pytest

from scanner.exceptions import OCREngineError
from scanner.ocr_engine import find_tesseract_cmd, get_available_languages, run_ocr
from scanner.samples import make_synthetic_page


def test_tesseract_detection_and_error_on_bad_path() -> None:
    with pytest.raises(OCREngineError):
        get_available_languages(r"C:\nonexistent_tesseract_dir\tesseract.exe")


@pytest.mark.skipif(find_tesseract_cmd() is None, reason="Tesseract-OCR not installed in environment")
def test_run_ocr_recognizes_text_and_validates_language() -> None:
    page = make_synthetic_page(900, 1200)
    langs = get_available_languages()
    lang = "vie+eng" if ("vie" in langs and "eng" in langs) else langs[0]

    res = run_ocr(page, lang=lang, enhance=True, draw_boxes=True)
    assert res.word_count >= 15
    assert res.mean_confidence >= 70.0
    assert "2026" in res.text or "APPROVED" in res.text or "INV" in res.text
    assert res.annotated_bgr is not None
    assert res.annotated_bgr.shape == page.shape

    with pytest.raises(OCREngineError):
        run_ocr(page, lang="zzz_nonexistent_lang")

    with pytest.raises(OCREngineError):
        run_ocr(np.array([], dtype=np.uint8), lang=lang)


@pytest.mark.skipif(find_tesseract_cmd() is None, reason="Tesseract-OCR not installed in environment")
def test_run_ocr_auto_orients_rotated_page() -> None:
    import cv2

    page = make_synthetic_page(900, 1200)
    rotated = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    langs = get_available_languages()
    lang = "vie+eng" if ("vie" in langs and "eng" in langs) else langs[0]

    res = run_ocr(rotated, lang=lang, enhance=True, auto_orient=True, draw_boxes=True)
    assert res.word_count >= 12
    assert res.applied_rotation_deg in (90, 180, 270)
    assert "APPROVED" in res.text or "2026" in res.text or "Document" in res.text
