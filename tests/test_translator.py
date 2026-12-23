"""Tests for multi-language document text translation and chunking."""

from __future__ import annotations

import unicodedata
from unittest.mock import patch

import pytest

from scanner.exceptions import TranslationError
from scanner.translator import chunk_text, guess_source_language, reconstruct_ocr_paragraphs, translate_text


class _FakeTranslator:
    def __init__(self, source: str, target: str) -> None:
        self.source = source
        self.target = target

    def translate(self, text: str) -> str:
        return f"[{self.target}] {text}"


def test_reconstruct_ocr_paragraphs_normalizes_nfc_and_merges_soft_wraps() -> None:
    nfd = unicodedata.normalize("NFD", "Đây là một câu dài\nbị ngắt dòng bởi OCR.\n\n1. Mục thứ nhất\n2. Mục thứ hai")
    rebuilt = reconstruct_ocr_paragraphs(nfd)
    assert unicodedata.is_normalized("NFC", rebuilt)
    assert "Đây là một câu dài bị ngắt dòng bởi OCR." in rebuilt
    assert "1. Mục thứ nhất\n2. Mục thứ hai" in rebuilt


def test_chunk_text_splits_long_documents_on_newlines() -> None:
    text = "\n".join([f"Dong van ban so {i}: Noi dung tai lieu." for i in range(60)])
    chunks = chunk_text(text, max_chars=250)
    assert len(chunks) > 1
    assert all(len(c) <= 250 for c in chunks)
    assert "\n".join(chunks) == text


def test_translate_text_with_mock_and_error_cases() -> None:
    res = translate_text(
        "Xin chào\nĐây là tài liệu",
        source_lang="vi",
        target_lang="en",
        translator_factory=lambda s, t: _FakeTranslator(s, t),
    )
    assert res.translated_text.startswith("[en]")
    assert res.target_lang == "en"
    assert res.chunk_count == 1

    same = translate_text("Hello world", source_lang="en", target_lang="en")
    assert same.translated_text == "Hello world"

    with pytest.raises(TranslationError):
        translate_text("   ", target_lang="en")

    with pytest.raises(TranslationError):
        translate_text("Hello", target_lang="invalid_lang")


def test_guess_source_language_and_mymemory_fallback() -> None:
    assert guess_source_language("你好世界") == "zh-CN"
    assert guess_source_language("こんにちは世界") == "ja"
    assert guess_source_language("안녕하세요") == "ko"
    assert guess_source_language("Xin chào Việt Nam") == "vi"
    assert guess_source_language("Hello world") == "en"

    with patch("scanner.translator._translate_via_gtx", side_effect=RuntimeError("rate limited")), \
         patch("scanner.translator.GoogleTranslator") as mock_gt, \
         patch("scanner.translator.MyMemoryTranslator") as mock_mm:
        mock_gt.return_value.translate.side_effect = RuntimeError("429 too many requests")
        mock_mm.return_value.translate.return_value = "こんにちは"
        res = translate_text("Xin chào", source_lang="auto", target_lang="ja")
        assert res.translated_text == "こんにちは"
        assert res.backend_used == "MyMemoryTranslator"


def test_translate_preserves_latex_math_and_structured_headings() -> None:
    mixed = "Bài I (2,0 điểm)\nCho biểu thức $A = \\frac{3\\sqrt{x}}{\\sqrt{x}+2}$ khi $x = 9$.\n$$y = x^2 + 1$$"
    rebuilt = reconstruct_ocr_paragraphs(mixed)
    # Headings and standalone display math must remain on separate lines
    assert len(rebuilt.splitlines()) == 3

    # LaTeX commands inside prose must not confuse Vietnamese detection
    assert guess_source_language(r"Tính giá trị $\frac{3\sqrt{x}}{\sqrt{x}+2}$") == "vi"

    seen_payloads: list[str] = []

    class _EchoTranslator:
        def __init__(self, s: str, t: str) -> None:
            pass

        def translate(self, txt: str) -> str:
            seen_payloads.append(txt)
            return txt.replace("Cho biểu thức", "Given expression").replace("khi", "when")

    res = translate_text(
        mixed,
        source_lang="vi",
        target_lang="en",
        preserve_math=True,
        translator_factory=lambda s, t: _EchoTranslator(s, t),
    )
    assert seen_payloads and "\\frac" not in seen_payloads[0]
    assert r"$A = \frac{3\sqrt{x}}{\sqrt{x}+2}$" in res.translated_text
    assert r"$$y = x^2 + 1$$" in res.translated_text
    assert "Given expression" in res.translated_text
