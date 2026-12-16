"""Tests for multi-language document text translation and chunking."""

from __future__ import annotations

import pytest

from scanner.exceptions import TranslationError
from scanner.translator import chunk_text, translate_text


class _FakeTranslator:
    def __init__(self, source: str, target: str) -> None:
        self.source = source
        self.target = target

    def translate(self, text: str) -> str:
        return f"[{self.target}] {text}"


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
