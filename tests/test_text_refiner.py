"""Tests for automatic smart post-OCR text refinement."""

from __future__ import annotations

import unicodedata

from scanner.text_refiner import refine_ocr_text


def test_refine_ocr_text_fixes_vietnamese_glitches_and_preserves_latex() -> None:
    raw_nfd = unicodedata.normalize(
        "NFD",
        "KỲ THỊ TUYỂN SINH LỚP 10 THPT - MON TOÁN\n"
        "Bai I (2,0 điêm)\n"
        "2) Chứng ñ minh _ $B = \\frac{1 2\\sqrt{x}}{\\sqrt{x}+ 2} , $ .\n"
        "1) Giải - hệ phuong trinh $\\frac{1 2}{y+2} = 5$",
    )
    rep = refine_ocr_text(raw_nfd, lang_hint="vie+eng", reflow_paragraphs=False)
    assert unicodedata.is_normalized("NFC", rep.refined_text)
    assert "KỲ THI TUYỂN SINH LỚP 10 THPT - MÔN TOÁN" in rep.refined_text
    assert "Bài I (2,0 điểm)" in rep.refined_text
    assert "2) Chứng minh $B = \\frac{12\\sqrt{x}}{\\sqrt{x}+ 2},$." in rep.refined_text
    assert "1) Giải hệ phương trình $\\frac{12}{y+2} = 5$" in rep.refined_text
    assert rep.changes_count >= 3
    assert len(rep.applied_fixes) >= 2


def test_refine_ocr_text_reflows_paragraphs_safely() -> None:
    raw = (
        "Bài II (2,0 điểm)\n"
        "Một ô tô và một xe máy cùng khởi\n"
        "hành từ địa điểm A đến địa-\n"
        "điểm B.\n"
        "$$x^2 + y^2 = 4$$"
    )
    rep = refine_ocr_text(raw, lang_hint="vie+eng", reflow_paragraphs=True)
    lines = rep.refined_text.splitlines()
    assert lines[0] == "Bài II (2,0 điểm)"
    assert "cùng khởi hành từ địa" in lines[1]
    assert lines[-1] == "$$x^2 + y^2 = 4$$"


def test_refine_ocr_text_does_not_corrupt_english_only_text() -> None:
    eng = "Invoice ID: INV-2026 | Mon, Dec 25\nStatus: APPROVED FOR ARCHIVING."
    rep = refine_ocr_text(eng, lang_hint="eng", reflow_paragraphs=False)
    assert rep.refined_text == eng
