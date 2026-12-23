"""Tests for Tesseract OCR integration and error handling."""

from __future__ import annotations

import numpy as np
import pytest

from scanner.exceptions import OCREngineError
from scanner.ocr_engine import (
    _clean_latex_output,
    _has_repetition_loop,
    analyze_text_lines,
    count_words_in_line,
    find_tesseract_cmd,
    get_available_languages,
    run_ocr,
)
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


def test_handwriting_ocr_mode_runs_rapidocr() -> None:
    page = make_synthetic_page(900, 1200)
    res = run_ocr(page, ocr_mode="handwriting", enhance=True, draw_boxes=True)
    assert res.ocr_mode == "handwriting"
    assert ("VietOCR" in res.engine_detail) or ("RapidOCR" in res.engine_detail)
    assert res.word_count >= 5
    assert res.annotated_bgr is not None


def test_math_ocr_mode_recognizes_latex_formula() -> None:
    import io
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(3.2, 1.0), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, r"$\int_0^1 x^2 dx = \frac{1}{3}$", fontsize=26, ha="center", va="center", color="black")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    res = run_ocr(bgr, ocr_mode="math", enhance=False, draw_boxes=True)
    assert res.ocr_mode == "math"
    assert ("PP-FormulaNet-L" in res.engine_detail) or ("Pix2Text-MFR" in res.engine_detail)
    assert r"\int" in res.text
    assert r"\frac" in res.text


def test_clean_latex_output_and_repetition_guard() -> None:
    assert _has_repetition_loop([10, 20, 99, 99, 99, 99, 99]) is True
    assert _has_repetition_loop([10, 20, 30, 40, 50]) is False
    garbage = ["\\begin", "{", "aligned", "}", "{", "}", "&", "{", "}"] + ["\\qquad"] * 20
    assert _clean_latex_output(garbage) == ""
    valid = ["\\begin", "{", "array", "}", "{", "rl", "}", "x", "=", "1", "\\\\", "\\quad", "&", "{}", "\\end", "{", "array", "}"]
    cleaned = _clean_latex_output(valid)
    assert "x=1" in cleaned.replace(" ", "")
    assert "\\end{array}" in cleaned


def test_standard_ocr_avoids_false_180_flip_on_blank_or_low_conf_image() -> None:
    img = np.full((500, 700, 3), 245, dtype=np.uint8)
    # Sparse strokes yielding < 5 words / low conf should not trigger fake 180 flip.
    import cv2

    cv2.line(img, (80, 120), (220, 130), (30, 30, 30), 2)
    res = run_ocr(img, lang="eng", enhance=False, auto_orient=True, draw_boxes=False)
    assert res.applied_rotation_deg == 0


def test_count_words_in_line_and_analyze_text_lines() -> None:
    assert count_words_in_line("Bài I (2,0 điểm)", "text") == 4
    assert count_words_in_line(r"Cho biểu thức $A = \frac{3\sqrt{x}}{\sqrt{x}+2}$ với $x \geq 0$.", "mixed") == 6
    assert count_words_in_line(r"$$\frac{1}{2} + \frac{1}{3}$$", "math") == 1
    assert count_words_in_line("你好世界", "text") == 4

    sample_txt = "Bài I (2,0 điểm)\nCho $x = 9$\n\n$$y = x^2$$"
    lines = analyze_text_lines(sample_txt, default_conf=90.0)
    assert len(lines) == 3
    assert lines[0].kind == "text" and lines[0].word_count == 4
    assert lines[1].kind == "mixed" and lines[1].word_count == 2
    assert lines[2].kind == "math" and lines[2].word_count == 1


@pytest.mark.skipif(find_tesseract_cmd() is None, reason="Tesseract-OCR not installed in environment")
def test_auto_hybrid_ocr_combines_printed_text_and_math() -> None:
    import io
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.5, 4.5), dpi=180)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.text(6, 80, "Bài I (2,0 điểm)", fontsize=13, fontweight="bold")
    ax.text(6, 56, r"Tính giá trị biểu thức $A = \frac{3\sqrt{x}}{\sqrt{x}+2}$ khi x = 9.", fontsize=12)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)

    bgr = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    res = run_ocr(bgr, lang="vie+eng", ocr_mode="auto", enhance=True, auto_orient=False, draw_boxes=True)
    assert res.ocr_mode == "auto"
    assert len(res.lines) >= 2
    assert any("Bài" in ln.text or "diem" in ln.text or "điểm" in ln.text for ln in res.lines)
    assert r"\frac" in res.text
    assert res.word_count >= 5
    assert all(ln.word_count >= 1 for ln in res.lines)
