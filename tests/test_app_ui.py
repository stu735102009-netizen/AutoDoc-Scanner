"""Streamlit AppTest integration tests across all multipage views."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from scanner.translator import TranslationResult

ENTRYPOINT = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_all_pages_render_without_exceptions() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
    assert not at.exception

    for page_path in ("app_pages/archive.py", "app_pages/diagnostics.py", "app_pages/guide.py", "app_pages/scan.py"):
        at.switch_page(page_path).run()
        assert not at.exception, f"Page {page_path} raised: {at.exception}"


def test_scan_page_with_sample_and_pdf_generation() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
    assert not at.exception

    # Switch input mode to sample images
    at.segmented_control(key="input_source_mode").set_value("Ảnh mẫu").run()
    assert not at.exception
    assert at.session_state["scan_loaded"] is not None
    assert at.session_state["scan_detection"].found is True

    # Run quick OCR from preview strip (defaults to auto hybrid mode)
    at.button(key="quick_ocr_btn").click().run()
    assert not at.exception
    assert at.session_state["scan_ocr_result"] is not None
    assert at.session_state["scan_ocr_result"].word_count >= 10
    assert len(at.session_state["scan_ocr_result"].lines) >= 3
    assert at.session_state["studio_step"] == "3. OCR & Dịch"
    assert len(at.dataframe) >= 1  # Line-by-line word counter table rendered

    # Switch OCR mode across auto, standard, handwriting, and math cleanly without errors
    at.segmented_control(key="ocr_mode").set_value("standard").run()
    assert not at.exception
    at.segmented_control(key="ocr_mode").set_value("handwriting").run()
    assert not at.exception
    at.segmented_control(key="ocr_mode").set_value("math").run()
    assert not at.exception
    at.segmented_control(key="ocr_mode").set_value("auto").run()
    assert not at.exception

    # Translate scanned text (mock external GoogleTranslator network call)
    mock_tr = TranslationResult(
        translated_text="Translated sample text",
        source_lang="auto",
        target_lang="en",
        chunk_count=1,
        char_count=22,
    )
    with patch("scanner.translator.translate_text", return_value=mock_tr):
        at.button(key="run_translate_btn").click().run()
    assert not at.exception
    assert at.session_state["scan_translated_text"] == "Translated sample text"

    # Switch to PDF export step and generate PDF
    at.segmented_control(key="studio_step").set_value("4. Xuất PDF & Lưu").run()
    at.button(key="generate_pdf_btn").click().run()
    assert not at.exception
    assert at.session_state["last_pdf_report"] is not None
    assert at.session_state["last_pdf_report"].page_count == 1
    assert at.session_state["last_pdf_report"].pdf_bytes.startswith(b"%PDF-")


def test_diagnostics_page_runs_benchmark() -> None:
    at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
    at.switch_page("app_pages/diagnostics.py").run()
    at.button(key="run_benchmark_btn").click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    assert len(df) == 6
    assert (df["Kết quả"] == "ĐẠT").all()
