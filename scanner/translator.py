"""Multi-language text translation with LaTeX preservation, GTX API, caching, retry backoff, and fallbacks."""

from __future__ import annotations

from collections import OrderedDict
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Callable

import requests
from deep_translator import GoogleTranslator, MyMemoryTranslator

from scanner.exceptions import TranslationError

_HTTP_SESSION = requests.Session()
_CACHE_LOCK = threading.Lock()
_TRANSLATION_CACHE: OrderedDict[tuple[str, str, str, bool], TranslationResult] = OrderedDict()
_MAX_CACHE_ENTRIES = 128

_HEADING_LINE_RE = re.compile(
    r"^\s*(?:Bài\s+[IVX0-9]+|Câu\s+[0-9]+|Phần\s+[IVX0-9]+|Chương\s+[IVX0-9]+|Môn\s+thi:|Ngày\s+thi:|ĐỀ\s+CHÍNH\s+THỨC)",
    re.IGNORECASE,
)
_DISPLAY_OR_LIST_RE = re.compile(
    r"^\s*(?:[-*•●▪◦]|\d+[.)]|[a-zA-ZĐÂĂÊÔƠƯ][.)])"
)
_STANDALONE_MATH_LINE_RE = re.compile(r"^\s*(?:\$\$.*\$\$|\\begin\{|\\\[).*$")
_PROTECT_MATH_RE = re.compile(
    r"\$\$.+?\$\$"
    r"|\\\[.+?\\\]"
    r"|\\\(.+?\\\)"
    r"|\\begin\{([a-zA-Z*]+)\}.*?\\end\{\1\}"
    r"|\$(?!\s*[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?(?:\s|$))[^$\n]+?\$",
    re.DOTALL,
)

SOURCE_LANGUAGES: dict[str, str] = {
    "auto": "Tự động phát hiện",
    "vi": "Tiếng Việt",
    "en": "Tiếng Anh",
    "zh-CN": "Tiếng Trung (Giản thể)",
    "zh-TW": "Tiếng Trung (Phồn thể)",
    "ja": "Tiếng Nhật",
    "ko": "Tiếng Hàn",
    "fr": "Tiếng Pháp",
    "de": "Tiếng Đức",
    "es": "Tiếng Tây Ban Nha",
    "th": "Tiếng Thái",
    "ru": "Tiếng Nga",
}

TARGET_LANGUAGES: dict[str, str] = {k: v for k, v in SOURCE_LANGUAGES.items() if k != "auto"}

_MYMEMORY_LANG_MAP: dict[str, str] = {
    "vi": "vi-VN",
    "en": "en-US",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh-CN": "zh-CN",
    "zh-TW": "zh-TW",
    "fr": "fr-FR",
    "de": "de-DE",
    "es": "es-ES",
    "th": "th-TH",
    "ru": "ru-RU",
}

_VI_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]"
)


@dataclass(slots=True)
class TranslationResult:
    """Structured translation output with source/target metadata."""

    translated_text: str
    source_lang: str
    target_lang: str
    chunk_count: int
    char_count: int
    backend_used: str = "GoogleGTX"
    normalized_source_text: str = ""


def _protect_math_segments(text: str) -> tuple[str, list[str]]:
    """Replace LaTeX/math spans with opaque tokens so translators do not alter formulas."""
    saved: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f" XMATH{idx:03d}X "

    protected = _PROTECT_MATH_RE.sub(_repl, text)
    protected = re.sub(r" {2,}", " ", protected)
    return protected, saved


def _restore_math_segments(text: str, saved: list[str]) -> str:
    """Restore protected LaTeX/math spans cleanly after translation."""
    restored = text
    for idx, original in enumerate(saved):
        pattern = re.compile(rf"\s*XMATH\s*0*{idx}\s*X\s*", re.IGNORECASE)
        # Keep surrounding single spacing neat for inline math
        restored = pattern.sub(lambda _: f" {original} ", restored)
    restored = re.sub(r"[ \t]{2,}", " ", restored)
    restored = re.sub(r" *\n *", "\n", restored)
    return restored.strip()


def guess_source_language(text: str) -> str:
    """Heuristically identify script/language (ignoring LaTeX commands) for MyMemory fallback."""
    prose = _PROTECT_MATH_RE.sub(" ", text)
    prose = re.sub(r"\\[a-zA-Z]+", " ", prose)
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", prose):
        return "ko"
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", prose):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", prose):
        return "zh-CN"
    if re.search(r"[\u0e00-\u0e7f]", prose):
        return "th"
    if re.search(r"[\u0400-\u04ff]", prose):
        return "ru"
    if _VI_DIACRITICS_RE.search(prose):
        return "vi"
    return "en"


def reconstruct_ocr_paragraphs(text: str) -> str:
    """Normalize to NFC and merge soft line wraps from OCR while keeping headings, bullets, and math blocks."""
    nfc = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not nfc:
        return ""

    lines = nfc.splitlines()
    paragraphs: list[str] = []
    buffer: list[str] = []

    def _flush() -> None:
        if buffer:
            paragraphs.append(" ".join(buffer))
            buffer.clear()

    for raw_line in lines:
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            _flush()
            continue

        if _STANDALONE_MATH_LINE_RE.match(line) or _HEADING_LINE_RE.match(line):
            _flush()
            paragraphs.append(line)
            continue

        if _DISPLAY_OR_LIST_RE.match(line):
            _flush()
            buffer.append(line)
            continue

        if not buffer:
            buffer.append(line)
            continue

        prev = buffer[-1]
        if (
            prev.endswith((".", "!", "?", ":", ";", "…", "$$"))
            or (len(prev) < 44 and prev.isupper())
            or _STANDALONE_MATH_LINE_RE.match(prev)
        ):
            _flush()
            buffer.append(line)
        else:
            buffer.append(line)

    _flush()
    return "\n".join(paragraphs)


def chunk_text(text: str, max_chars: int = 3500) -> list[str]:
    """Split long OCR text along paragraph/line boundaries so translation preserves formatting."""
    cleaned = unicodedata.normalize("NFC", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in cleaned.splitlines():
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


def _translate_via_gtx(chunk: str, source_lang: str, target_lang: str) -> str:
    """Call Google Translate JSON endpoints (GTX primary + dict-chrome-ex secondary) via persistent Session."""
    endpoints = (
        ("https://translate.googleapis.com/translate_a/single", "gtx"),
        ("https://clients5.google.com/translate_a/single", "dict-chrome-ex"),
    )
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    last_exc: Exception | None = None
    for url, client_name in endpoints:
        try:
            resp = _HTTP_SESSION.post(
                url,
                params={
                    "client": client_name,
                    "sl": source_lang,
                    "tl": target_lang,
                    "dt": "t",
                },
                data={"q": chunk},
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("sentences"), list):
                out = "".join(str(s.get("trans", "")) for s in payload["sentences"] if isinstance(s, dict)).strip()
            elif isinstance(payload, list) and payload and isinstance(payload[0], list):
                segments = [str(seg[0]) for seg in payload[0] if isinstance(seg, list) and seg and seg[0] is not None]
                out = "".join(segments).strip()
            else:
                raise ValueError("Unexpected GTX response format")
            if not out:
                raise ValueError("Empty GTX translation")
            return out
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _translate_chunk_with_fallback(
    chunk: str,
    source_lang: str,
    target_lang: str,
    factory: Callable[[str, str], object] | None,
) -> tuple[str, str]:
    """Translate a single chunk with exponential backoff (GTX primary -> GoogleTranslator -> MyMemory fallback)."""
    if factory is not None:
        translator = factory(source_lang, target_lang)
        out = translator.translate(chunk)  # type: ignore[attr-defined]
        if out is None:
            raise TranslationError("Dịch vụ dịch trả về kết quả rỗng.")
        return str(out).strip(), type(translator).__name__

    last_exc: Exception | None = None

    # Tier 1: Google JSON API (GTX + dict-chrome-ex) with exponential backoff on rate limits
    for attempt in range(3):
        try:
            return _translate_via_gtx(chunk, source_lang, target_lang), "GoogleGTX"
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.55 * (2**attempt))

    # Tier 2: deep_translator GoogleTranslator
    try:
        gt = GoogleTranslator(source=source_lang, target=target_lang)
        out = gt.translate(chunk)
        if out is not None and str(out).strip():
            return str(out).strip(), "GoogleTranslator"
    except Exception as exc:
        last_exc = exc

    # Tier 3: MyMemoryTranslator (auto-detect script when source_lang=='auto', split <= 450 chars)
    resolved_src = guess_source_language(chunk) if source_lang == "auto" else source_lang
    mm_src = _MYMEMORY_LANG_MAP.get(resolved_src)
    mm_tgt = _MYMEMORY_LANG_MAP.get(target_lang)
    if mm_src and mm_tgt and mm_src != mm_tgt:
        try:
            sub_chunks = chunk_text(chunk, max_chars=450)
            mm = MyMemoryTranslator(source=mm_src, target=mm_tgt)
            parts: list[str] = []
            for idx, sc in enumerate(sub_chunks):
                if idx > 0:
                    time.sleep(0.25)
                res = mm.translate(sc)
                if res is None or not str(res).strip():
                    raise ValueError("Empty MyMemory response")
                parts.append(str(res).strip())
            return "\n".join(parts), "MyMemoryTranslator"
        except Exception as exc:
            last_exc = exc

    raise TranslationError(
        "Không thể dịch văn bản sang ngôn ngữ đã chọn.",
        details=str(last_exc) if last_exc else "Các dịch vụ dịch không phản hồi.",
        suggestion="Kiểm tra kết nối Internet hoặc chờ vài giây rồi thử lại nếu bị giới hạn tần suất (429).",
    )


def translate_text(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "vi",
    merge_broken_lines: bool = True,
    preserve_math: bool = True,
    translator_factory: Callable[[str, str], object] | None = None,
) -> TranslationResult:
    """Translate OCR text into target_lang with LaTeX preservation, caching, paragraph reconstruction, and fallback."""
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

    prepared = reconstruct_ocr_paragraphs(text) if merge_broken_lines else unicodedata.normalize("NFC", text).strip()

    if source_lang != "auto" and source_lang == target_lang:
        return TranslationResult(
            translated_text=prepared,
            source_lang=source_lang,
            target_lang=target_lang,
            chunk_count=1,
            char_count=len(prepared),
            backend_used="Direct (Same Language)",
            normalized_source_text=prepared,
        )

    cache_key = (prepared, source_lang, target_lang, preserve_math)
    if translator_factory is None:
        with _CACHE_LOCK:
            cached = _TRANSLATION_CACHE.get(cache_key)
            if cached is not None:
                _TRANSLATION_CACHE.move_to_end(cache_key)
                return cached

    work_text, saved_math = _protect_math_segments(prepared) if preserve_math else (prepared, [])

    # If text consists purely of math formulas with zero prose words, return verbatim cleanly.
    prose_check = re.sub(r"XMATH\d+X|\s+", "", work_text)
    if saved_math and not any(ch.isalpha() for ch in prose_check):
        return TranslationResult(
            translated_text=prepared,
            source_lang=source_lang,
            target_lang=target_lang,
            chunk_count=1,
            char_count=len(prepared),
            backend_used="Direct (Math Preserved)",
            normalized_source_text=prepared,
        )

    chunks = chunk_text(work_text, max_chars=1600)
    translated_parts: list[str] = []
    backend_used = "GoogleGTX"
    try:
        for idx, part in enumerate(chunks):
            if idx > 0 and translator_factory is None:
                time.sleep(0.35)
            out_text, used = _translate_chunk_with_fallback(part, source_lang, target_lang, translator_factory)
            backend_used = used
            translated_parts.append(out_text)
    except TranslationError:
        raise
    except Exception as exc:
        raise TranslationError(
            "Không thể dịch văn bản sang ngôn ngữ đã chọn.",
            details=str(exc),
            suggestion="Kiểm tra kết nối Internet hoặc chờ vài giây rồi thử lại.",
        ) from exc

    joined_raw = "\n".join(translated_parts).strip()
    if saved_math:
        joined_raw = _restore_math_segments(joined_raw, saved_math)
    joined = unicodedata.normalize("NFC", joined_raw)

    result = TranslationResult(
        translated_text=joined,
        source_lang=source_lang,
        target_lang=target_lang,
        chunk_count=len(chunks),
        char_count=len(joined),
        backend_used=backend_used,
        normalized_source_text=prepared,
    )
    if translator_factory is None:
        with _CACHE_LOCK:
            _TRANSLATION_CACHE[cache_key] = result
            if len(_TRANSLATION_CACHE) > _MAX_CACHE_ENTRIES:
                _TRANSLATION_CACHE.popitem(last=False)
    return result
