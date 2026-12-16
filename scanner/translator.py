"""Multi-language text translation for scanned OCR documents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from deep_translator import GoogleTranslator

from scanner.exceptions import TranslationError

SOURCE_LANGUAGES: dict[str, str] = {
    "auto": "Tự động phát hiện",
    "vi": "Tiếng Việt",
    "en": "Tiếng Anh",
    "ja": "Tiếng Nhật",
    "ko": "Tiếng Hàn",
    "zh-CN": "Tiếng Trung (Giản thể)",
    "zh-TW": "Tiếng Trung (Phồn thể)",
    "fr": "Tiếng Pháp",
    "de": "Tiếng Đức",
    "es": "Tiếng Tây Ban Nha",
    "th": "Tiếng Thái",
    "ru": "Tiếng Nga",
}

TARGET_LANGUAGES: dict[str, str] = {k: v for k, v in SOURCE_LANGUAGES.items() if k != "auto"}


@dataclass(slots=True)
class TranslationResult:
    """Structured translation output with source/target metadata."""

    translated_text: str
    source_lang: str
    target_lang: str
    chunk_count: int
    char_count: int


def chunk_text(text: str, max_chars: int = 4000) -> list[str]:
    """Split long OCR text along paragraph/line boundaries so translation preserves formatting."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in cleaned.splitlines():
        # Handle unusually long single lines by slicing safely on word boundaries.
        if len(line) > max_chars:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            start = 0
            while start < len(line):
                end = min(len(line), start + max_chars)
                if end < len(line):
                    space_idx = line.rfind(" ", start, end)
                    if space_idx > start + max_chars // 2:
                        end = space_idx + 1
                chunks.append(line[start:end].strip())
                start = end
            continue

        added_len = len(line) + (1 if current_lines else 0)
        if current_len + added_len > max_chars:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added_len

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def translate_text(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "vi",
    translator_factory: Callable[[str, str], object] | None = None,
) -> TranslationResult:
    """Translate OCR text into target_lang using GoogleTranslator with chunking and error reporting."""
    if not text or not text.strip():
        raise TranslationError(
            "Không có văn bản để dịch.",
            details="Ô văn bản OCR đang trống.",
            suggestion="Hãy chạy Nhận diện chữ (OCR) hoặc nhập văn bản trước khi dịch.",
        )

    if source_lang not in SOURCE_LANGUAGES:
        raise TranslationError(
            f"Ngôn ngữ nguồn '{source_lang}' không được hỗ trợ.",
            details=f"Hỗ trợ: {', '.join(SOURCE_LANGUAGES.keys())}.",
        )
    if target_lang not in TARGET_LANGUAGES:
        raise TranslationError(
            f"Ngôn ngữ đích '{target_lang}' không được hỗ trợ.",
            details=f"Hỗ trợ: {', '.join(TARGET_LANGUAGES.keys())}.",
        )

    if source_lang != "auto" and source_lang == target_lang:
        cleaned = text.strip()
        return TranslationResult(
            translated_text=cleaned,
            source_lang=source_lang,
            target_lang=target_lang,
            chunk_count=1,
            char_count=len(cleaned),
        )

    chunks = chunk_text(text, max_chars=4000)
    factory = translator_factory or (lambda s, t: GoogleTranslator(source=s, target=t))

    translated_parts: list[str] = []
    try:
        translator = factory(source_lang, target_lang)
        for part in chunks:
            out = translator.translate(part)  # type: ignore[attr-defined]
            if out is None:
                raise TranslationError("Dịch vụ dịch trả về kết quả rỗng.")
            translated_parts.append(str(out).strip())
    except TranslationError:
        raise
    except Exception as exc:
        raise TranslationError(
            "Không thể dịch văn bản sang ngôn ngữ đã chọn.",
            details=str(exc),
            suggestion="Kiểm tra kết nối Internet hoặc thử lại sau vài giây nếu dịch vụ bị giới hạn tần suất.",
        ) from exc

    joined = "\n".join(translated_parts).strip()
    return TranslationResult(
        translated_text=joined,
        source_lang=source_lang,
        target_lang=target_lang,
        chunk_count=len(chunks),
        char_count=len(joined),
    )
