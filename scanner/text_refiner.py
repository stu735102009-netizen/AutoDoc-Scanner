"""Smart post-OCR text refinement: glitch removal, Vietnamese diacritic fixes, LaTeX cleanup, and spacing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_MATH_BLOCK_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\[.+?\\\]|\\\(.+?\\\)", re.DOTALL)
_VI_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]"
)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

# Unambiguous context-free / high-precision OCR typos in Vietnamese documents (lowercase -> canonical).
_VI_EXACT_OCR_FIXES: dict[str, str] = {
    "điêm": "điểm",
    "diểm": "điểm",
    "điếm": "điểm",
    "điên": "điền",
    "phưong": "phương",
    "phươnq": "phương",
    "trinh": "trình",
    "giải": "giải",
    "giai": "giải",
    "chứng": "chứng",
    "chung": "chứng",
    "minh": "minh",
    "biểu": "biểu",
    "biêu": "biểu",
    "bieu": "biểu",
    "thức": "thức",
    "thuc": "thức",
    "thỏa": "thỏa",
    "mãn": "mãn",
    "nguyên": "nguyên",
    "dương": "dương",
    "tuyển": "tuyển",
    "tuyên": "tuyển",
    "chính": "chính",
    "thời": "thời",
    "gian": "gian",
    "đường": "đường",
    "đoạn": "đoạn",
    "thẳng": "thẳng",
    "vuông": "vuông",
    "góc": "góc",
    "tam": "tam",
    "giác": "giác",
    "nội": "nội",
    "tiếp": "tiếp",
    "giá": "giá",
    "trị": "trị",
    "hệ": "hệ",
    "nhỏ": "nhỏ",
    "nhất": "nhất",
    "lớn": "lớn",
    "bằng": "bằng",
    "tìm": "tìm",
    "tính": "tính",
}

# Only applied when token lacks accents inside a Vietnamese-context document (`bai`->`bài` only on headings, etc.)
_VI_SAFE_ACCENTLESS: dict[str, str] = {
    "diem": "điểm",
    "phuong": "phương",
    "bieu": "biểu",
    "thuc": "thức",
    "nguyen": "nguyên",
    "duong": "dương",
    "tuyen": "tuyển",
    "chinh": "chính",
    "thang": "thẳng",
    "vuong": "vuông",
    "giac": "giác",
    "thoa": "thỏa",
    "quang": "quãng",
    "duoi": "dưới",
    "nguoi": "người",
    "lieu": "liệu",
    "hoan": "hoàn",
    "thanh": "thành",
    "kiem": "kiểm",
    "giao": "giao",
    "dinh": "định",
    "tinh": "tính",
    "toan": "toán",
}

_HEADING_PREFIX_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b([Bb])ai\s+([IVX0-9]+)\b"), r"\1ài \2"),
    (re.compile(r"\bBAI\s+([IVX0-9]+)\b"), r"BÀI \1"),
    (re.compile(r"\b([Cc])au\s+([0-9]+)\b"), r"\1âu \2"),
    (re.compile(r"\bCAU\s+([0-9]+)\b"), r"CÂU \1"),
    (re.compile(r"\b([Pp])han\s+([IVX0-9]+)\b"), r"\1hần \2"),
    (re.compile(r"\b([Cc])huong\s+([IVX0-9]+)\b"), r"\1hương \2"),
    (re.compile(r"\bK[YỲ]\s+TH[IỊ]\b"), "KỲ THI"),
    (re.compile(r"\bM[OÔ]N\s+TO[AÁ]N\b"), "MÔN TOÁN"),
    (re.compile(r"\b([Mm])on\s+thi:"), r"\1ôn thi:"),
    (re.compile(r"\b([Nn])gay\s+thi:"), r"\1gày thi:"),
    (re.compile(r"\b([Nn])am\s+h[oọ]c\b"), r"\1ăm học"),
    (re.compile(r"\b([Tt])h[oờ]i\s+gian\s+lam\s+b[aà]i\b"), r"\1hời gian làm bài"),
)

_NON_VI_FOREIGN_NOISE_RE = re.compile(r"\s+[ñç¿¡ßæøå]\s+")
_ISOLATED_GLITCH_SYM_RE = re.compile(r"(?<=\s)[_~¦`´¨⁄]+(?=\s)")
_STRAY_HYPHEN_PROSE_RE = re.compile(
    r"(?<=[a-zà-ỹA-ZÀ-Ỹ])\s+[-–—]\s+(?=[a-zà-ỹ]{2,}\b)"
)
_REFLOW_HEADING_OR_MATH_RE = re.compile(
    r"^\s*(?:Bài\s+[IVX0-9]+|Câu\s+[0-9]+|Phần\s+[IVX0-9]+|Chương\s+[IVX0-9]+|\$\$|\\\[)",
    re.IGNORECASE,
)
_STANDALONE_OR_REFLOW_LIST_RE = re.compile(
    r"^\s*(?:[-*•●▪◦]|\d+[.)]|[a-zA-ZĐÂĂÊÔƠƯ][.)])"
)


@dataclass(slots=True)
class RefinementReport:
    """Result of automatic smart text refinement."""

    refined_text: str
    changes_count: int
    applied_fixes: list[str] = field(default_factory=list)


def _match_case(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template and template[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _clean_latex_fragment(math_block: str) -> str:
    """Fix common BPE spacing artifacts inside LaTeX ($...$ / $$...$$), e.g. '1 2' -> '12', '9 0' -> '90'."""
    if math_block.startswith("$$") and math_block.endswith("$$"):
        delim_l, delim_r, inner = "$$", "$$", math_block[2:-2]
    elif math_block.startswith("$") and math_block.endswith("$"):
        delim_l, delim_r, inner = "$", "$", math_block[1:-1]
    else:
        return math_block

    cleaned = inner.strip()
    # Merge spaces splitting consecutive digits (e.g. "1 2" -> "12", "9 0^{\circ}" -> "90^{\circ}")
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = re.sub(r"(?<=\d)\s+(?=\d)", "", cleaned)
    # Strip spaces inside braces / before closing punctuation
    cleaned = re.sub(r"\{\s+", "{", cleaned)
    cleaned = re.sub(r"\s+\}", "}", cleaned)
    cleaned = re.sub(r"(?:\s*\\[,;:!])+\s*$", "", cleaned).strip()
    return f"{delim_l}{cleaned}{delim_r}" if cleaned else ""


def _fix_line_prose(line: str, *, vi_context: bool) -> tuple[str, set[str]]:
    """Refine a single line of prose while protecting embedded LaTeX blocks verbatim."""
    fixes: set[str] = set()
    protected: list[str] = []

    def _stash_math(match: re.Match[str]) -> str:
        raw_math = match.group(0)
        fixed_math = _clean_latex_fragment(raw_math)
        if fixed_math != raw_math:
            fixes.add("Chuẩn hóa số & khoảng trắng trong công thức LaTeX")
        idx = len(protected)
        protected.append(fixed_math)
        return f" __XMATH_{idx}__ "

    work = _MATH_BLOCK_RE.sub(_stash_math, line)

    # 1) Clean OCR border/punctuation noise outside math
    orig_work = work
    work = _NON_VI_FOREIGN_NOISE_RE.sub(" ", work)
    work = _ISOLATED_GLITCH_SYM_RE.sub(" ", work)
    work = _STRAY_HYPHEN_PROSE_RE.sub(" ", work)
    # Strip stray leading/trailing non-math underscore/tilde artifacts on word boundaries
    work = re.sub(r"\s+[_.]{1,2}\s+(?=__XMATH_)", " ", work)
    work = re.sub(r"(?<=__XMATH_)\s+_\s+", " ", work)
    # Common CJK-noise vs Latin cleanups
    if not _CJK_RE.search(work):
        # Fix tight punctuation spacing
        work = re.sub(r"[ \t]+", " ", work).strip()
        work = re.sub(r"\s+([,.;:?!%])", r"\1", work)
        work = re.sub(r"\(\s+", "(", work)
        work = re.sub(r"\s+\)", ")", work)
        # Ensure clean space after comma/period when followed by a word (keep decimals like 2,5 or 9.5 intact!)
        work = re.sub(r"([,;:])(?=[A-Za-zÀ-ỹ(])", r"\1 ", work)
        work = re.sub(r"([.?!])(?=[A-ZÀ-Ỹ(])", r"\1 ", work)
    if work != orig_work:
        fixes.add("Làm sạch ký tự nhiễu & dấu câu")

    # 2) Vietnamese structural headings & unambiguous OCR dictionary corrections
    if vi_context:
        before_vi = work
        for pat, rep in _HEADING_PREFIX_FIXES:
            work = pat.sub(rep, work)

        def _fix_vi_word(match: re.Match[str]) -> str:
            tok = match.group(0)
            low = tok.lower()
            if low in _VI_EXACT_OCR_FIXES and low != _VI_EXACT_OCR_FIXES[low]:
                return _match_case(tok, _VI_EXACT_OCR_FIXES[low])
            if low in _VI_SAFE_ACCENTLESS:
                return _match_case(tok, _VI_SAFE_ACCENTLESS[low])
            return tok

        work = re.sub(r"\b[A-Za-zÀ-ỹ]{3,16}\b", _fix_vi_word, work)
        if work != before_vi:
            fixes.add("Khôi phục dấu tiếng Việt cho từ lỗi OCR")

    # 3) Restore protected math blocks cleanly
    for idx, m_str in enumerate(protected):
        token_re = re.compile(rf"\s*__XMATH_{idx}__\s*")
        work = token_re.sub(lambda _, val=m_str: f" {val} " if val else " ", work)

    work = re.sub(r"[ \t]{2,}", " ", work).strip()
    work = re.sub(r"\s+([,.;:?!])", r"\1", work)
    return work, fixes


def _reflow_soft_wraps(lines: list[str]) -> tuple[list[str], bool]:
    """Merge broken soft-wrapped OCR lines into clean paragraphs while keeping headings, lists, and math blocks."""
    out: list[str] = []
    buf: list[str] = []
    changed = False

    def _flush() -> None:
        if buf:
            if len(buf) > 1:
                nonlocal changed
                changed = True
            merged = ""
            for part in buf:
                if not merged:
                    merged = part
                elif merged.endswith("-") and len(merged) >= 3 and merged[-2].isalpha() and part[:1].islower():
                    merged = merged[:-1] + part
                else:
                    merged = f"{merged} {part}"
            out.append(merged)
            buf.clear()

    for line in lines:
        if not line:
            _flush()
            continue
        if _REFLOW_HEADING_OR_MATH_RE.match(line):
            _flush()
            out.append(line)
            continue
        if _STANDALONE_OR_REFLOW_LIST_RE.match(line):
            _flush()
            buf.append(line)
            continue
        if not buf:
            buf.append(line)
            continue
        prev = buf[-1]
        if prev.endswith((".", "!", "?", ":", ";", "…", "$$")) or (len(prev) < 42 and prev.isupper()):
            _flush()
            buf.append(line)
        else:
            buf.append(line)

    _flush()
    return out, changed


def refine_ocr_text(
    text: str,
    *,
    lang_hint: str = "vie+eng",
    reflow_paragraphs: bool = False,
) -> RefinementReport:
    """Apply smart post-OCR text refinement: Unicode NFC, glitch cleanup, Vietnamese fixes, and LaTeX formatting."""
    if not text or not text.strip():
        return RefinementReport(refined_text="", changes_count=0, applied_fixes=[])

    nfc = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    vi_context = ("vie" in lang_hint.lower()) or bool(_VI_DIACRITICS_RE.search(nfc))

    fixes_accum: set[str] = set()
    if nfc != text:
        fixes_accum.add("Chuẩn hóa bảng mã tiếng Việt Unicode NFC")

    refined_lines: list[str] = []
    changes = 0
    for raw_line in nfc.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if refined_lines and refined_lines[-1] != "":
                refined_lines.append("")
            continue
        fixed_line, line_fixes = _fix_line_prose(stripped, vi_context=vi_context)
        if fixed_line != stripped:
            changes += 1
        fixes_accum.update(line_fixes)
        if fixed_line:
            refined_lines.append(fixed_line)

    while refined_lines and refined_lines[-1] == "":
        refined_lines.pop()

    if reflow_paragraphs and refined_lines:
        refined_lines, did_reflow = _reflow_soft_wraps(refined_lines)
        if did_reflow:
            changes += 1
            fixes_accum.add("Ghép dòng bị ngắt quãng thành đoạn văn mạch lạc")

    final_text = "\n".join(refined_lines).strip()
    if not fixes_accum and final_text != text.strip():
        fixes_accum.add("Chuẩn hóa định dạng văn bản")
    if final_text != text.strip() and changes == 0:
        changes = 1

    return RefinementReport(
        refined_text=final_text,
        changes_count=changes,
        applied_fixes=sorted(fixes_accum),
    )
