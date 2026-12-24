"""Multi-engine OCR: Tesseract 5 (Printed + CJK/Vie), RapidOCR (Handwriting), and Pix2Text-MFR (Math LaTeX)."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pytesseract
from PIL import Image

from scanner.editor import (
    SAUVOLA_AVAILABLE,
    _remove_shadows_division,
    estimate_skew_angle,
    rotate_90,
    rotate_angle,
)
from scanner.exceptions import OCREngineError
from scanner.text_refiner import refine_ocr_text

OCRMode = Literal["auto", "standard", "handwriting", "math"]
LineKind = Literal["text", "handwriting", "math", "mixed"]

OCR_MODE_LABELS: dict[OCRMode, str] = {
    "auto": "Tự động cả trang (Chữ in + Toán LaTeX + Viết tay)",
    "standard": "Văn bản in (Việt/Anh/Trung/Nhật/Hàn)",
    "handwriting": "Chữ viết tay (VietOCR + RapidOCR)",
    "math": "Công thức Toán học (LaTeX)",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_TESSDATA_DIR = PROJECT_ROOT / "models" / "tessdata"
LOCAL_MATH_MODEL_DIR = PROJECT_ROOT / "models" / "pix2text-mfr"
LOCAL_PP_FORMULANET_DIR = PROJECT_ROOT / "models" / "pp-formulanet-l"
LOCAL_VIETOCR_DIR = PROJECT_ROOT / "models" / "vietocr"

COMMON_TESSERACT_PATHS: tuple[str, ...] = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
)

_RAPIDOCR_LOCK = threading.Lock()
_RAPIDOCR_INSTANCE: object | None = None

_VIETOCR_LOCK = threading.Lock()
_VIETOCR_PREDICTOR: object | None = None
_VIETOCR_UNAVAILABLE: bool = False

_MATH_LOCK = threading.Lock()
_MATH_BUNDLE: tuple[object, object, dict[int, str], set[int]] | None = None

_PP_FORMULANET_LOCK = threading.Lock()
_PP_FORMULANET_BUNDLE: tuple[object, object, dict[int, str], set[int], list[str]] | None = None


@dataclass(slots=True)
class OCRWord:
    """Single recognized word/line with bounding box and confidence."""

    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float
    kind: LineKind = "text"


@dataclass(slots=True)
class OCRLine:
    """Single recognized document line with type, word count, character count, and confidence."""

    line_number: int
    text: str
    kind: LineKind
    word_count: int
    char_count: int
    confidence: float
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class OCRResult:
    """Structured OCR output with metrics and optional bounding-box visualization."""

    text: str
    language: str
    mean_confidence: float
    word_count: int
    char_count: int
    words: list[OCRWord] = field(default_factory=list)
    lines: list[OCRLine] = field(default_factory=list)
    annotated_bgr: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    source_width: int = 0
    source_height: int = 0
    applied_rotation_deg: int = 0
    engine_detail: str = "Tesseract 5 (NFC)"
    ocr_mode: OCRMode = "standard"
    refine_notes: list[str] = field(default_factory=list)


_INLINE_LATEX_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\[.+?\\\]|\\\(.+?\\\)")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def count_words_in_line(text: str, kind: LineKind = "text") -> int:
    """Count meaningful words/tokens in a single line (supports Vietnamese, Latin, CJK, and inline LaTeX)."""
    cleaned = unicodedata.normalize("NFC", text).strip()
    if not cleaned:
        return 0
    if kind == "math" and (cleaned.startswith("$$") or cleaned.startswith("\\") or "=" in cleaned) and not re.search(
        r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
        cleaned,
    ):
        # Pure standalone formula counts as 1 formula unit if wrapped/LaTeX-heavy, or token count for plain expressions.
        if "\\" in cleaned or "$" in cleaned:
            return 1

    math_matches = _INLINE_LATEX_RE.findall(cleaned)
    prose_only = _INLINE_LATEX_RE.sub(" ", cleaned)
    cjk_count = len(_CJK_CHAR_RE.findall(prose_only))
    prose_no_cjk = _CJK_CHAR_RE.sub(" ", prose_only)

    latin_words = 0
    for tok in prose_no_cjk.split():
        if any(ch.isalnum() for ch in tok):
            latin_words += 1

    return latin_words + cjk_count + len(math_matches)


def analyze_text_lines(text: str, default_conf: float = 0.0) -> list[OCRLine]:
    """Build OCRLine breakdown directly from plain or mixed Markdown/LaTeX text."""
    nfc = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
    result: list[OCRLine] = []
    line_idx = 0
    for raw_line in nfc.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        line_idx += 1
        has_math = bool(_INLINE_LATEX_RE.search(stripped) or stripped.startswith("\\"))
        prose_part = _INLINE_LATEX_RE.sub("", stripped).strip()
        if has_math and any(ch.isalpha() for ch in prose_part):
            kind: LineKind = "mixed"
        elif has_math:
            kind = "math"
        else:
            kind = "text"
        result.append(
            OCRLine(
                line_number=line_idx,
                text=stripped,
                kind=kind,
                word_count=count_words_in_line(stripped, kind),
                char_count=len(stripped),
                confidence=round(default_conf, 1),
            )
        )
    return result


def find_tesseract_cmd(explicit_path: str | None = None) -> str | None:
    """Locate the Tesseract executable path from explicit arg, env, PATH, or standard folders."""
    if explicit_path:
        explicit = Path(explicit_path)
        return str(explicit) if explicit.is_file() else None

    candidates: list[str] = []
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        candidates.append(which_cmd)
    candidates.extend(COMMON_TESSERACT_PATHS)

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))
    return None


def configure_tesseract(explicit_path: str | None = None) -> str:
    """Ensure pytesseract points to a valid Tesseract binary or raise OCREngineError."""
    cmd = find_tesseract_cmd(explicit_path)
    if not cmd:
        raise OCREngineError(
            "Không tìm thấy phần mềm Tesseract-OCR trên hệ thống.",
            details="Không tìm thấy tesseract.exe trong PATH hoặc thư mục cài đặt mặc định.",
            suggestion=(
                "Cài đặt Tesseract-OCR (https://github.com/UB-Mannheim/tesseract/wiki) "
                "hoặc nhập đường dẫn tesseract.exe trong phần Cài đặt OCR."
            ),
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def _get_local_tessdata_langs() -> list[str]:
    if not LOCAL_TESSDATA_DIR.is_dir():
        return []
    return sorted(p.stem for p in LOCAL_TESSDATA_DIR.glob("*.traineddata") if p.stem != "osd")


def get_available_languages(explicit_path: str | None = None) -> list[str]:
    """Return available Tesseract language codes from system tessdata and local models/tessdata."""
    configure_tesseract(explicit_path)
    try:
        sys_langs = pytesseract.get_languages(config="")
    except Exception as exc:
        raise OCREngineError(
            "Không thể truy vấn danh sách ngôn ngữ từ Tesseract-OCR.",
            details=str(exc),
        ) from exc

    merged = set(lang for lang in sys_langs if lang != "osd")
    merged.update(_get_local_tessdata_langs())
    return sorted(merged)


def _resolve_tessdata_dir_flag(lang: str) -> str:
    """Return --tessdata-dir flag pointing to models/tessdata only when a local-only language (jpn/kor) is requested."""
    requested = [part.strip() for part in lang.split("+") if part.strip()]
    local_langs = set(_get_local_tessdata_langs())
    if not LOCAL_TESSDATA_DIR.is_dir() or not requested:
        return ""
    try:
        sys_langs = set(pytesseract.get_languages(config=""))
    except Exception:
        sys_langs = set()
    needs_local = any(code not in sys_langs and code in local_langs for code in requested)
    if needs_local and all(code in local_langs for code in requested):
        return f"--tessdata-dir {LOCAL_TESSDATA_DIR.as_posix()}"
    return ""


def _smooth_background_norm(gray: np.ndarray) -> np.ndarray:
    """Normalize uneven illumination quickly via 0.25x background estimate while keeping thin math bars crisp."""
    h, w = gray.shape[:2]
    norm_u8 = _remove_shadows_division(gray, suppress_creases=False)
    sample = norm_u8[::4, ::4] if min(h, w) >= 200 else norm_u8
    lo = float(np.percentile(sample, 1.0))
    hi = float(np.percentile(sample, 93.0))
    if hi > lo + 12.0:
        stretched = np.clip((norm_u8.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        return stretched
    return norm_u8


def prepare_for_ocr(
    bgr: np.ndarray,
    *,
    enhance: bool = True,
    binarize: bool = False,
    use_sauvola: bool = False,
    pad_px: int = 24,
) -> tuple[np.ndarray, float, int]:
    """Prepare scanned image for Tesseract OCR."""
    h, w = bgr.shape[:2]
    scale = 1.0
    working = bgr

    if w < 1400:
        scale = min(2.5, 1600.0 / max(1.0, float(w)))
        working = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    elif max(w, h) > 2200:
        scale = 2000.0 / float(max(w, h))
        working = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working.copy()

    if enhance:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
        gray = _smooth_background_norm(gray)

    if use_sauvola and SAUVOLA_AVAILABLE:
        from skimage.filters import threshold_sauvola

        win_size = max(15, (min(gray.shape[:2]) // 28) | 1)
        if win_size % 2 == 0:
            win_size += 1
        thresh_map = threshold_sauvola(gray, window_size=win_size, k=0.20)
        gray = ((gray.astype(np.float32) > thresh_map).astype(np.uint8)) * 255
    elif binarize:
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if pad_px > 0:
        gray = cv2.copyMakeBorder(gray, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=255)

    return gray, scale, pad_px


def _validate_language_string(lang: str, available: list[str]) -> None:
    requested = [part.strip() for part in lang.split("+") if part.strip()]
    if not requested:
        raise OCREngineError("Chưa chọn ngôn ngữ nhận diện OCR.")
    missing = [code for code in requested if code not in available]
    if missing:
        raise OCREngineError(
            f"Thiếu gói ngôn ngữ Tesseract: {', '.join(missing)}.",
            details=f"Ngôn ngữ hiện có: {', '.join(available) if available else 'không có'}.",
            suggestion="Cài đặt thêm dữ liệu ngôn ngữ (.traineddata) vào thư mục tessdata hoặc chọn ngôn ngữ khác.",
        )


def _detect_osd_rotation(bgr: np.ndarray) -> tuple[int, float]:
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        gh, gw = gray.shape[:2]
        if max(gh, gw) > 1800:
            scale = 1600.0 / float(max(gh, gw))
            gray = cv2.resize(gray, (max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))), interpolation=cv2.INTER_AREA)
        osd_raw = pytesseract.image_to_osd(gray, config="--psm 0", timeout=8)
        match = re.search(r"Rotate:\s*(\d+)", osd_raw)
        conf_match = re.search(r"Orientation confidence:\s*([0-9.]+)", osd_raw)
        if match:
            rot = int(match.group(1)) % 360
            conf = float(conf_match.group(1)) if conf_match else 0.0
            if rot in (90, 180, 270) and conf >= 4.0:
                return rot, conf
    except Exception:
        return 0, 0.0
    return 0, 0.0


def _single_ocr_pass(
    bgr: np.ndarray,
    *,
    lang: str,
    psm: int,
    enhance: bool,
    binarize: bool,
    use_sauvola: bool = False,
) -> tuple[str, list[OCRWord], float]:
    src_h, src_w = bgr.shape[:2]
    ocr_input, scale, pad_px = prepare_for_ocr(
        bgr, enhance=enhance, binarize=binarize, use_sauvola=use_sauvola
    )
    tessdata_flag = _resolve_tessdata_dir_flag(lang)
    config = f"--oem 3 --psm {int(psm)} -c preserve_interword_spaces=1 {tessdata_flag}".strip()

    try:
        # Single Tesseract call retrieves both word boxes/confidences AND line structure (2x faster).
        data = pytesseract.image_to_data(
            ocr_input,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=30,
        )
    except pytesseract.TesseractError as exc:
        raise OCREngineError(
            "Quá trình nhận diện văn bản OCR gặp lỗi.",
            details=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise OCREngineError(
            "Quá trình nhận diện OCR mất quá nhiều thời gian (timeout).",
            details=str(exc),
            suggestion="Hãy thử cắt gọn vùng tài liệu hoặc giảm độ phân giải ảnh trước khi OCR.",
        ) from exc
    except Exception as exc:
        raise OCREngineError(
            "Lỗi không mong muốn khi chạy Tesseract OCR.",
            details=str(exc),
        ) from exc

    words: list[OCRWord] = []
    confs: list[float] = []
    line_tokens: dict[tuple[int, int, int], list[str]] = {}
    n_items = len(data.get("text", []))
    blocks = data.get("block_num", [1] * n_items)
    pars = data.get("par_num", [1] * n_items)
    lines = data.get("line_num", [1] * n_items)

    for i in range(n_items):
        raw_word = unicodedata.normalize("NFC", str(data["text"][i]).strip())
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not raw_word or conf < 0:
            continue
        left = int(np.clip(round((data["left"][i] - pad_px) / scale), 0, max(0, src_w - 1)))
        top = int(np.clip(round((data["top"][i] - pad_px) / scale), 0, max(0, src_h - 1)))
        width = max(1, int(round(data["width"][i] / scale)))
        height = max(1, int(round(data["height"][i] / scale)))
        words.append(
            OCRWord(
                text=raw_word,
                left=left,
                top=top,
                width=width,
                height=height,
                confidence=conf,
            )
        )
        confs.append(conf)
        lkey = (int(blocks[i]), int(pars[i]), int(lines[i]))
        line_tokens.setdefault(lkey, []).append(raw_word)

    reconstructed_lines = [" ".join(toks) for toks in line_tokens.values() if toks]
    mean_conf = float(np.mean(confs)) if confs else 0.0
    normalized_text = unicodedata.normalize("NFC", "\n".join(reconstructed_lines).strip())
    return normalized_text, words, mean_conf


def _score_ocr_quality(words: list[OCRWord], mean_conf: float) -> float:
    alnum_words = [w for w in words if any(ch.isalnum() for ch in w.text)]
    if not alnum_words:
        return 0.0
    return mean_conf + min(30.0, len(alnum_words) * 0.6)


def _draw_word_boxes(bgr: np.ndarray, words: list[OCRWord]) -> np.ndarray:
    annotated = bgr.copy()
    src_h, src_w = annotated.shape[:2]
    thickness = max(1, min(src_w, src_h) // 450)
    for w_item in words:
        if w_item.kind == "math":
            color = (180, 60, 220)  # Magenta-violet in BGR
        elif w_item.kind == "handwriting":
            color = (235, 130, 30)  # Blue in BGR
        else:
            color = (34, 197, 94) if w_item.confidence >= 70.0 else (245, 158, 11)
        cv2.rectangle(
            annotated,
            (w_item.left, w_item.top),
            (w_item.left + w_item.width, w_item.top + w_item.height),
            color,
            thickness,
        )
    return annotated


def _build_lines_from_words(words: list[OCRWord], text_fallback: str = "") -> list[OCRLine]:
    """Group positioned OCRWord items into horizontal reading lines with per-line word counts."""
    if not words:
        return analyze_text_lines(text_fallback)

    valid_hs = [w.height for w in words if 6 <= w.height <= 120]
    med_h = float(np.median(valid_hs)) if valid_hs else 20.0
    row_tol = max(10.0, med_h * 0.62)

    sorted_words = sorted(words, key=lambda w: (w.top + 0.5 * w.height, w.left))
    rows: list[list[OCRWord]] = []
    for item in sorted_words:
        cy = item.top + 0.5 * item.height
        placed = False
        for row in reversed(rows[-4:]):
            r_cy = float(np.mean([w.top + 0.5 * w.height for w in row]))
            r_top = min(w.top for w in row)
            r_bot = max(w.top + w.height for w in row)
            if abs(cy - r_cy) <= row_tol or (item.kind == "math" and not (item.top > r_bot or item.top + item.height < r_top)):
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    rows.sort(key=lambda r: min(w.top for w in r))
    lines: list[OCRLine] = []
    for idx, row in enumerate(rows, start=1):
        row.sort(key=lambda w: w.left)
        line_text = " ".join(w.text for w in row if w.text.strip()).strip()
        if not line_text:
            continue
        kinds = {w.kind for w in row}
        if kinds == {"math"}:
            kind: LineKind = "math"
        elif "math" in kinds and len(kinds) > 1:
            kind = "mixed"
        elif kinds == {"handwriting"}:
            kind = "handwriting"
        else:
            kind = "text"

        x1 = min(w.left for w in row)
        y1 = min(w.top for w in row)
        x2 = max(w.left + w.width for w in row)
        y2 = max(w.top + w.height for w in row)
        mean_c = float(np.mean([w.confidence for w in row]))
        lines.append(
            OCRLine(
                line_number=idx,
                text=line_text,
                kind=kind,
                word_count=count_words_in_line(line_text, kind),
                char_count=len(line_text),
                confidence=round(mean_c, 1),
                left=x1,
                top=y1,
                width=max(1, x2 - x1),
                height=max(1, y2 - y1),
            )
        )
    return lines


# ---------------------------------------------------------------------------
# Handwriting OCR (DBNet / Lined-Paper Line Grouping + VietOCR + RapidOCR)
# ---------------------------------------------------------------------------
def _get_rapidocr():
    global _RAPIDOCR_INSTANCE
    if _RAPIDOCR_INSTANCE is not None:
        return _RAPIDOCR_INSTANCE
    with _RAPIDOCR_LOCK:
        if _RAPIDOCR_INSTANCE is not None:
            return _RAPIDOCR_INSTANCE
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPIDOCR_INSTANCE = RapidOCR()
            return _RAPIDOCR_INSTANCE
        except Exception as exc:
            raise OCREngineError(
                "Không thể khởi tạo mô-đun nhận diện chữ viết tay RapidOCR.",
                details=str(exc),
                suggestion="Kiểm tra cài đặt thư viện `rapidocr_onnxruntime` trong môi trường ảo.",
            ) from exc


def _get_vietocr():
    """Load offline VietOCR (vgg_transformer) from models/vietocr/ if installed."""
    global _VIETOCR_PREDICTOR, _VIETOCR_UNAVAILABLE
    if _VIETOCR_PREDICTOR is not None:
        return _VIETOCR_PREDICTOR
    if _VIETOCR_UNAVAILABLE:
        return None
    with _VIETOCR_LOCK:
        if _VIETOCR_PREDICTOR is not None:
            return _VIETOCR_PREDICTOR
        if _VIETOCR_UNAVAILABLE:
            return None
        try:
            import yaml
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor

            cfg_path = LOCAL_VIETOCR_DIR / "vgg_transformer.yml"
            weights_path = LOCAL_VIETOCR_DIR / "vgg_transformer.pth"
            if cfg_path.is_file() and weights_path.is_file():
                cfg = Cfg(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
                cfg["weights"] = str(weights_path.resolve())
            else:
                cfg = Cfg.load_config_from_name("vgg_transformer")
            cfg["device"] = "cpu"
            cfg["cnn"]["pretrained"] = False
            _VIETOCR_PREDICTOR = Predictor(cfg)
            return _VIETOCR_PREDICTOR
        except Exception:
            _VIETOCR_UNAVAILABLE = True
            return None


def _merge_boxes_into_lines(boxes: list[tuple[int, int, int, int]], img_w: int) -> list[tuple[int, int, int, int]]:
    """Merge word/phrase boxes sitting on the same horizontal text line into full-line crops."""
    if not boxes:
        return []
    # Sort top-to-bottom then left-to-right
    sorted_boxes = sorted(boxes, key=lambda b: ((b[1] + b[3]) * 0.5, b[0]))
    lines: list[list[tuple[int, int, int, int]]] = []

    for box in sorted_boxes:
        bx1, by1, bx2, by2 = box
        b_cy = 0.5 * (by1 + by2)
        b_h = max(1, by2 - by1)
        placed = False
        for line in lines:
            # Compare against current line vertical center & height
            ly1 = min(it[1] for it in line)
            ly2 = max(it[3] for it in line)
            l_cy = 0.5 * (ly1 + ly2)
            l_h = max(1, ly2 - ly1)
            if abs(b_cy - l_cy) <= max(b_h, l_h) * 0.55:
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    merged: list[tuple[int, int, int, int]] = []
    max_x_gap = max(40, int(img_w * 0.14))
    for line in lines:
        line.sort(key=lambda b: b[0])
        cur_x1, cur_y1, cur_x2, cur_y2 = line[0]
        for bx1, by1, bx2, by2 in line[1:]:
            if (bx1 - cur_x2) <= max_x_gap:
                cur_x1 = min(cur_x1, bx1)
                cur_y1 = min(cur_y1, by1)
                cur_x2 = max(cur_x2, bx2)
                cur_y2 = max(cur_y2, by2)
            else:
                merged.append((cur_x1, cur_y1, cur_x2, cur_y2))
                cur_x1, cur_y1, cur_x2, cur_y2 = bx1, by1, bx2, by2
        merged.append((cur_x1, cur_y1, cur_x2, cur_y2))

    merged.sort(key=lambda b: (b[1], b[0]))
    return merged


def _segment_handwritten_lines_morph(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect handwritten lines on lined/unlined paper by suppressing horizontal rules first."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    block_sz = max(21, (min(h, w) // 28) | 1)
    if block_sz % 2 == 0:
        block_sz += 1
    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 13
    )

    # Remove long horizontal notebook rules without touching short pen strokes.
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 9), 1))
    horiz_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_k)
    ink = cv2.subtract(inv, horiz_lines)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Purely horizontal dilation joins letters into words/lines without merging stacked rows.
    dil_w = max(22, w // 32)
    dil = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 1)), iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= max(24, w // 45) and 12 <= bh <= h * 0.22:
            raw_boxes.append((x, y, x + bw, y + bh))

    return _merge_boxes_into_lines(raw_boxes, w)


def run_handwriting_ocr(
    bgr: np.ndarray,
    *,
    enhance: bool = True,
    draw_boxes: bool = True,
) -> OCRResult:
    """Recognize handwritten Vietnamese/English notes using DBNet + Lined-Paper Segmentation + VietOCR/RapidOCR."""
    if bgr is None or bgr.size == 0:
        raise OCREngineError("Ảnh đầu vào cho nhận diện chữ viết tay bị trống.")

    src_h, src_w = bgr.shape[:2]
    working = bgr
    if enhance:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
        norm = _smooth_background_norm(gray)
        working = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

    rapid_engine = _get_rapidocr()
    vietocr_pred = _get_vietocr()

    try:
        rapid_raw, _ = rapid_engine(working)
    except Exception as exc:
        raise OCREngineError(
            "Lỗi khi phát hiện vùng chữ viết tay.",
            details=str(exc),
        ) from exc

    # Collect DBNet boxes; if sparse (e.g. dense cursive lined paper), supplement with morphological line boxes.
    db_boxes: list[tuple[int, int, int, int]] = []
    rapid_fallback_map: dict[tuple[int, int, int, int], tuple[str, float]] = {}
    if rapid_raw:
        for item in rapid_raw:
            box, text_val, conf_val = item[0], str(item[1]).strip(), float(item[2]) * 100.0
            pts = np.asarray(box, dtype=np.float32)
            x1 = int(np.clip(np.min(pts[:, 0]), 0, max(0, src_w - 1)))
            y1 = int(np.clip(np.min(pts[:, 1]), 0, max(0, src_h - 1)))
            x2 = int(np.clip(np.max(pts[:, 0]), x1 + 1, src_w))
            y2 = int(np.clip(np.max(pts[:, 1]), y1 + 1, src_h))
            b_tuple = (x1, y1, x2, y2)
            db_boxes.append(b_tuple)
            if text_val:
                rapid_fallback_map[b_tuple] = (unicodedata.normalize("NFC", text_val), conf_val)

    use_morph = len(db_boxes) < 4
    line_boxes = _segment_handwritten_lines_morph(working) if use_morph else _merge_boxes_into_lines(db_boxes, src_w)
    if not line_boxes and db_boxes:
        line_boxes = db_boxes

    words: list[OCRWord] = []
    confs: list[float] = []
    lines_out: list[str] = []
    used_vietocr = False

    if vietocr_pred is not None and line_boxes:
        used_vietocr = True
        for x1, y1, x2, y2 in line_boxes:
            px1 = max(0, x1 - 6)
            py1 = max(0, y1 - 6)
            px2 = min(src_w, x2 + 6)
            py2 = min(src_h, y2 + 6)
            crop_rgb = cv2.cvtColor(working[py1:py2, px1:px2], cv2.COLOR_BGR2RGB)
            crop_pad = cv2.copyMakeBorder(crop_rgb, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            v_text, v_prob = vietocr_pred.predict(Image.fromarray(crop_pad), return_prob=True)  # type: ignore[attr-defined]
            v_text = unicodedata.normalize("NFC", str(v_text).strip())
            v_conf = float(v_prob) * 100.0 if v_prob is not None else 0.0
            if not v_text or v_conf < 22.0:
                continue
            words.append(
                OCRWord(
                    text=v_text,
                    left=x1,
                    top=y1,
                    width=max(1, x2 - x1),
                    height=max(1, y2 - y1),
                    confidence=round(v_conf, 1),
                    kind="handwriting",
                )
            )
            confs.append(v_conf)
            lines_out.append(v_text)
    elif rapid_fallback_map:
        sorted_items = sorted(rapid_fallback_map.items(), key=lambda kv: (round(kv[0][1] / 18.0), kv[0][0]))
        for (x1, y1, x2, y2), (txt, conf_v) in sorted_items:
            words.append(
                OCRWord(
                    text=txt,
                    left=x1,
                    top=y1,
                    width=max(1, x2 - x1),
                    height=max(1, y2 - y1),
                    confidence=round(conf_v, 1),
                    kind="handwriting",
                )
            )
            confs.append(conf_v)
            lines_out.append(txt)

    joined_text = "\n".join(lines_out).strip()
    mean_conf = float(np.mean(confs)) if confs else 0.0

    warnings: list[str] = []
    if not joined_text:
        warnings.append(
            "Không phát hiện được dòng chữ viết tay nào. Hãy chụp rõ nét hơn, đủ sáng hoặc cắt sát vùng chữ viết."
        )
    elif mean_conf < 60.0:
        warnings.append(
            f"Độ tin cậy nhận diện chữ viết tay ở mức trung bình ({mean_conf:.1f}%). Với giấy kẻ ngang, hãy giữ ảnh thẳng đứng và đủ sáng."
        )

    engine_name = (
        "VietOCR (vgg_transformer + Lined Segmentation)"
        if used_vietocr
        else "RapidOCR (Chữ viết tay ONNX)"
    )
    built_lines = _build_lines_from_words(words, joined_text)
    annotated = _draw_word_boxes(bgr, words) if draw_boxes else None
    return OCRResult(
        text=joined_text,
        language="handwriting",
        mean_confidence=round(mean_conf, 1),
        word_count=sum(ln.word_count for ln in built_lines) if built_lines else 0,
        char_count=len(joined_text),
        words=words,
        lines=built_lines,
        annotated_bgr=annotated,
        warnings=warnings,
        source_width=src_w,
        source_height=src_h,
        applied_rotation_deg=0,
        engine_detail=engine_name,
        ocr_mode="handwriting",
    )


# ---------------------------------------------------------------------------
# Math Formula OCR -> LaTeX (Pix2Text-MFR ONNX)
# ---------------------------------------------------------------------------
def _get_math_ocr_bundle() -> tuple[object, object, dict[int, str], set[int]]:
    global _MATH_BUNDLE
    if _MATH_BUNDLE is not None:
        return _MATH_BUNDLE

    with _MATH_LOCK:
        if _MATH_BUNDLE is not None:
            return _MATH_BUNDLE
        try:
            import onnxruntime as ort

            model_dir = LOCAL_MATH_MODEL_DIR
            if not (model_dir / "encoder_model.onnx").is_file() or not (model_dir / "decoder_model.onnx").is_file():
                from huggingface_hub import snapshot_download

                model_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    "breezedeus/pix2text-mfr",
                    local_dir=str(model_dir),
                    allow_patterns=[
                        "config.json",
                        "preprocessor_config.json",
                        "generation_config.json",
                        "tokenizer.json",
                        "encoder_model.onnx",
                        "decoder_model.onnx",
                    ],
                )

            tok_data = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
            vocab = tok_data["model"]["vocab"]
            id_to_tok = (
                {int(v): k for k, v in vocab.items()}
                if isinstance(vocab, dict)
                else {i: item[0] for i, item in enumerate(vocab)}
            )
            specials = {int(t["id"]) for t in tok_data.get("added_tokens", [])}
            specials.update({0, 1, 2, 3, 4})

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            enc = ort.InferenceSession(str(model_dir / "encoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            dec = ort.InferenceSession(str(model_dir / "decoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            _MATH_BUNDLE = (enc, dec, id_to_tok, specials)
            return _MATH_BUNDLE
        except Exception as exc:
            raise OCREngineError(
                "Không thể tải hoặc khởi chạy mô hình nhận dạng công thức toán học (Pix2Text-MFR ONNX).",
                details=str(exc),
                suggestion="Kiểm tra thư mục `models/pix2text-mfr/` và thư viện `onnxruntime`.",
            ) from exc


def _clean_latex_output(tokens: list[str]) -> str:
    """Decode ByteLevel BPE tokens into clean, balanced LaTeX string."""
    raw = "".join(tokens).replace("Ġ", " ").strip()
    raw = re.sub(r"\s+", " ", raw)
    raw = re.sub(r"\\\s+([a-zA-Z]+)", r"\\\1", raw)
    raw = re.sub(r"\s*([_^])\s*", r"\1", raw)
    raw = re.sub(r"\s*\{\s*", "{", raw)
    raw = re.sub(r"\s*\}\s*", "}", raw)

    # Remove degenerate repeated \qquad / \quad spacer runs from encoder-decoder loops.
    raw = re.sub(r"(?:\s*\\q?quad\b){3,}", "", raw).strip()
    # Strip trailing empty array/aligned rows like `\\ {\quad} & {{}}`
    raw = re.sub(r"(?:\\\\\s*(?:\{?\s*(?:\\q?quad)?\s*\}?\s*&?\s*)*)+(?=\\end\{|$)", "", raw).strip()

    # If \begin{env} was truncated before \end{env}, strip empty wrapper or close it cleanly.
    for env in ("aligned", "array", "align", "gather", "cases"):
        b_tag = f"\\begin{{{env}}}"
        e_tag = f"\\end{{{env}}}"
        if b_tag in raw and e_tag not in raw:
            if raw.startswith(b_tag):
                raw = raw[len(b_tag) :].lstrip("{}& ").strip()
            else:
                raw = f"{raw} {e_tag}"

    # Strip trailing thin spacing tokens or dangling backslash (e.g. `\, \, \`) before closing math delimiters.
    raw = re.sub(r"(?:\s*\\[,;:!])+\s*\\?\s*$", "", raw).strip()
    raw = re.sub(r"\\+\s*$", "", raw).strip()

    # Reject pure punctuation/whitespace/brace placeholders with no real symbols.
    meaningful = re.sub(r"[\s{}&\\]|\\q?quad|\\begin\{[^}]+\}|\\end\{[^}]+\}", "", raw)
    if not meaningful:
        return ""
    return raw.strip()


def _has_repetition_loop(ids: list[int]) -> bool:
    """Detect repetitive autoregressive decoding loops (same token >=5x or short n-gram >=4x)."""
    if len(ids) >= 5 and len(set(ids[-5:])) == 1:
        return True
    for pat_len in (2, 3, 4):
        if len(ids) >= pat_len * 4:
            pat = ids[-pat_len:]
            if all(ids[len(ids) - pat_len * (k + 1) : len(ids) - pat_len * k] == pat for k in range(1, 4)):
                return True
    return False


def _crop_ink_margin(bgr: np.ndarray, pad: int = 12) -> np.ndarray:
    """Trim wide blank margins around formula ink so resizing preserves crisp glyph detail."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    # Use adaptive threshold relative to paper brightness to avoid cropping onto shadows.
    thresh_val = min(235, max(160, int(np.percentile(gray, 25)) + 50))
    ys, xs = np.where(gray < thresh_val)
    if len(xs) < 12:
        return bgr
    h, w = bgr.shape[:2]
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return bgr
    return bgr[y1:y2, x1:x2]


def _split_math_line_bands(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Split stacked equations only when separated by wide pure-white horizontal gaps (preserves fractions)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_sums = inv.sum(axis=1) > 0

    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, has_ink in enumerate(row_sums):
        if has_ink and not in_band:
            in_band = True
            start = y
        elif not has_ink and in_band:
            in_band = False
            bands.append((start, y))
    if in_band:
        bands.append((start, h))

    if len(bands) <= 1:
        return [(0, 0, w, h)]

    # Merge bands whose vertical gap is small (e.g. numerator/denominator or integral limits).
    min_gap = max(24, int(h * 0.08))
    merged: list[tuple[int, int]] = [bands[0]]
    for y1, y2 in bands[1:]:
        prev_y1, prev_y2 = merged[-1]
        if (y1 - prev_y2) < min_gap:
            merged[-1] = (prev_y1, y2)
        else:
            merged.append((y1, y2))

    # Only split when there are 2..6 distinct equation lines.
    if not (2 <= len(merged) <= 6):
        return [(0, 0, w, h)]

    pad = 12
    return [(0, max(0, y1 - pad), w, min(h, y2 + pad)) for y1, y2 in merged]


def _infer_single_math_latex(bgr: np.ndarray, *, max_steps: int = 96) -> tuple[str, float]:
    """Run Pix2Text-MFR ONNX encoder-decoder on one formula crop."""
    enc, dec, id_to_tok, specials = _get_math_ocr_bundle()
    cropped = _crop_ink_margin(bgr)
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB) if cropped.ndim == 3 else cv2.cvtColor(cropped, cv2.COLOR_GRAY2RGB)
    pil = Image.fromarray(rgb).resize((384, 384), Image.Resampling.BICUBIC)
    arr = (np.asarray(pil, dtype=np.float32) / 255.0 - 0.5) / 0.5
    pixel_values = np.transpose(arr, (2, 0, 1))[None, ...]

    enc_out = enc.run(None, {"pixel_values": pixel_values})[0]  # type: ignore[attr-defined]
    ids = [2]
    probs: list[float] = []
    for _ in range(max_steps):
        logits = dec.run(  # type: ignore[attr-defined]
            None,
            {"input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": enc_out},
        )[0]
        step_logits = logits[0, -1, :]
        exp_l = np.exp(step_logits - np.max(step_logits))
        softmax = exp_l / np.sum(exp_l)
        next_id = int(np.argmax(step_logits))
        if next_id == 2:
            break
        probs.append(float(softmax[next_id]) * 100.0)
        ids.append(next_id)
        if _has_repetition_loop(ids[1:]):
            ids = ids[:-4]
            break

    tokens = [id_to_tok.get(i, "") for i in ids[1:] if i not in specials]
    latex = _clean_latex_output(tokens)
    conf = float(np.mean(probs)) if (probs and latex) else 0.0
    return latex, conf


def _get_pp_formulanet_bundle() -> tuple[object, object, dict[int, str], set[int], list[str]]:
    """Load PP-FormulaNet-L ONNX encoder, merged KV-cache decoder, and tokenizer."""
    global _PP_FORMULANET_BUNDLE
    if _PP_FORMULANET_BUNDLE is not None:
        return _PP_FORMULANET_BUNDLE

    with _PP_FORMULANET_LOCK:
        if _PP_FORMULANET_BUNDLE is not None:
            return _PP_FORMULANET_BUNDLE
        try:
            import onnxruntime as ort

            model_dir = LOCAL_PP_FORMULANET_DIR
            if not (model_dir / "encoder.onnx").is_file() or not (model_dir / "decoder_model_merged.onnx").is_file():
                from huggingface_hub import snapshot_download

                model_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    "ningpp/PP-FormulaNet-L-ONNX",
                    local_dir=str(model_dir),
                    allow_patterns=[
                        "config.json",
                        "processor_config.json",
                        "generation_config.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "encoder.onnx",
                        "decoder_model_merged.onnx",
                    ],
                )

            tok_data = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
            vocab = tok_data["model"]["vocab"]
            id_to_tok = (
                {int(v): k for k, v in vocab.items()}
                if isinstance(vocab, dict)
                else {i: item[0] for i, item in enumerate(vocab)}
            )
            specials = {int(t["id"]) for t in tok_data.get("added_tokens", [])}
            specials.update({0, 1, 2})

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            enc = ort.InferenceSession(str(model_dir / "encoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            dec = ort.InferenceSession(str(model_dir / "decoder_model_merged.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            past_names = [inp.name for inp in dec.get_inputs() if inp.name.startswith("past_")]
            _PP_FORMULANET_BUNDLE = (enc, dec, id_to_tok, specials, past_names)
            return _PP_FORMULANET_BUNDLE
        except Exception as exc:
            raise OCREngineError(
                "Không thể tải hoặc khởi chạy mô hình PP-FormulaNet-L ONNX.",
                details=str(exc),
                suggestion="Kiểm tra thư mục `models/pp-formulanet-l/` và thư viện `onnxruntime`.",
            ) from exc


def _infer_single_pp_formulanet_latex(bgr: np.ndarray) -> tuple[str, float]:
    """Run PP-FormulaNet-L ONNX with crop_margin + thumbnail + pad preprocessing and loop guard."""
    enc, dec, id_to_tok, specials, past_names = _get_pp_formulanet_bundle()
    cropped = _crop_ink_margin(bgr)
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB) if cropped.ndim == 3 else cv2.cvtColor(cropped, cv2.COLOR_GRAY2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail((768, 768), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (768, 768), (255, 255, 255))
    canvas.paste(pil, (0, 0))

    mean = np.array([0.7931, 0.7931, 0.7931], dtype=np.float32)
    std = np.array([0.1738, 0.1738, 0.1738], dtype=np.float32)
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - mean) / std
    pv = np.transpose(arr, (2, 0, 1))[None, ...]

    enc_out = enc.run(None, {"pv": pv})[0]  # type: ignore[attr-defined]
    past_kv: dict[str, np.ndarray] = {
        name: np.zeros((1, 16, 0, 32), dtype=np.float32) for name in past_names
    }
    cur_ids = np.array([[2]], dtype=np.int64)
    generated_ids: list[int] = []

    for _ in range(220):
        feed: dict[str, np.ndarray] = {"ids": cur_ids, "enc": enc_out, **past_kv}
        outputs = dec.run(None, feed)  # type: ignore[attr-defined]
        tok_out = outputs[0]
        next_id = int(tok_out[0, -1, 0]) if tok_out.ndim == 3 else int(tok_out[0, -1])
        if next_id == 2:
            break
        generated_ids.append(next_id)
        if _has_repetition_loop(generated_ids):
            generated_ids = generated_ids[:-4]
            break
        cur_ids = np.array([[next_id]], dtype=np.int64)
        for idx, name in enumerate(past_names):
            past_kv[name] = outputs[idx + 1]

    tokens = [id_to_tok.get(i, "") for i in generated_ids if i not in specials]
    latex = _clean_latex_output(tokens)
    conf = 88.0 if latex else 0.0
    return latex, conf


def run_math_ocr(
    bgr: np.ndarray,
    *,
    enhance: bool = True,
    draw_boxes: bool = True,
    math_engine: Literal["pp-formulanet", "pix2text"] = "pp-formulanet",
) -> OCRResult:
    """Recognize mathematical formulas into LaTeX using PP-FormulaNet-L or Pix2Text-MFR ONNX."""
    if bgr is None or bgr.size == 0:
        raise OCREngineError("Ảnh đầu vào cho nhận dạng công thức toán bị trống.")

    src_h, src_w = bgr.shape[:2]
    working = bgr
    if enhance:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
        norm = _smooth_background_norm(gray)
        working = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

    bands = _split_math_line_bands(working)
    formulas: list[str] = []
    words: list[OCRWord] = []
    confs: list[float] = []

    for x1, y1, x2, y2 in bands:
        crop = working[y1:y2, x1:x2]
        if math_engine == "pix2text":
            latex, conf = _infer_single_math_latex(crop)
        else:
            latex, conf = _infer_single_pp_formulanet_latex(crop)
            # Fall back to Pix2Text-MFR if PP-FormulaNet-L yields empty/degenerate output.
            if not latex:
                latex, conf = _infer_single_math_latex(crop)
        if latex:
            formulas.append(latex)
            confs.append(conf)
            words.append(
                OCRWord(
                    text=latex,
                    left=x1,
                    top=y1,
                    width=max(1, x2 - x1),
                    height=max(1, y2 - y1),
                    confidence=round(conf, 1),
                    kind="math",
                )
            )

    joined_latex = "\n".join(formulas).strip()
    mean_conf = float(np.mean(confs)) if confs else 0.0
    warnings: list[str] = []
    if not joined_latex:
        warnings.append(
            "Không nhận diện được công thức toán nào. Hãy cắt sát riêng vùng chứa công thức rồi thử lại."
        )

    built_lines = _build_lines_from_words(words, joined_latex)
    annotated = _draw_word_boxes(bgr, words) if draw_boxes else None
    return OCRResult(
        text=joined_latex,
        language="math-latex",
        mean_confidence=round(mean_conf, 1),
        word_count=len(formulas),
        char_count=len(joined_latex),
        words=words,
        lines=built_lines,
        annotated_bgr=annotated,
        warnings=warnings,
        source_width=src_w,
        source_height=src_h,
        applied_rotation_deg=0,
        engine_detail=(
            "Pix2Text-MFR (ONNX LaTeX)"
            if math_engine == "pix2text"
            else "PP-FormulaNet-L (PaddleOCR 3.x ONNX)"
        ),
        ocr_mode="math",
    )


# ---------------------------------------------------------------------------
# Hybrid Full-Page OCR (Auto: Printed Text + Math LaTeX + Handwriting)
# ---------------------------------------------------------------------------
_PROSE_HINT_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]"
    r"|^[A-Za-zÀ-ỹ]{4,}$"
)
_INLINE_MATH_ADJ_RE = re.compile(r"^(?:[A-Za-z](?:_[0-9a-zA-Z]+)?|[=<>+\-±×÷≤≥≠≈(),.;\[\]{}0-9]+)$")


def _build_binary_ink_mask(gray: np.ndarray) -> np.ndarray:
    """Create crisp foreground ink mask (255 = ink, 0 = paper) preserving thin 1px fraction bars."""
    block_sz = max(21, (min(gray.shape[:2]) // 32) | 1)
    if block_sz % 2 == 0:
        block_sz += 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 14
    )


def _estimate_median_char_height(stats: np.ndarray, img_h: int) -> float:
    """Estimate typical character stroke height from connected components."""
    heights: list[int] = []
    min_h = max(6, int(img_h * 0.005))
    max_h = max(48, int(img_h * 0.06))
    for i in range(1, len(stats)):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        carea = int(stats[i, cv2.CC_STAT_AREA])
        if min_h <= ch <= max_h and 2 <= cw <= max_h * 2 and carea >= 10:
            heights.append(ch)
    if not heights:
        return max(16.0, img_h * 0.018)
    return float(np.clip(np.median(heights), 12.0, max(32.0, img_h * 0.045)))


def _find_illustration_boxes(
    ink: np.ndarray,
    stats: np.ndarray,
    med_h: float,
) -> list[tuple[int, int, int, int]]:
    """Detect dense photos/diagrams/illustrations so they are not misread as equations."""
    img_h, img_w = ink.shape[:2]
    ill_boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, len(stats)):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        carea = int(stats[i, cv2.CC_STAT_AREA])
        # Skip page-wide borders (very wide or tall thin lines), keep dense square-ish photo blobs
        if cw > img_w * 0.85 or ch > img_h * 0.85:
            continue
        area_box = max(1, cw * ch)
        fill = carea / float(area_box)
        if cw >= max(75, med_h * 3.0) and ch >= max(75, med_h * 3.0) and (fill >= 0.24 or carea >= 5000):
            ill_boxes.append((x, y, x + cw, y + ch))
    return ill_boxes


def _box_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 0) -> bool:
    return not (
        a[2] + pad < b[0]
        or b[2] + pad < a[0]
        or a[3] + pad < b[1]
        or b[3] + pad < a[1]
    )


def _expand_ink_bounds(
    clean_ink: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    pad_x: int = 3,
    pad_y: int = 3,
) -> tuple[int, int, int, int]:
    """Tighten or slightly expand a seed ROI around actual foreground ink pixels."""
    h, w = clean_ink.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    roi = clean_ink[cy1:cy2, cx1:cx2]
    ys, xs = np.where(roi > 0)
    if len(xs) == 0:
        return cx1, cy1, cx2, cy2
    return (
        max(0, cx1 + int(xs.min()) - pad_x),
        max(0, cy1 + int(ys.min()) - pad_y),
        min(w, cx1 + int(xs.max()) + 1 + pad_x),
        min(h, cy1 + int(ys.max()) + 1 + pad_y),
    )


def _overlaps_strong_prose(
    box: tuple[int, int, int, int],
    words: list[OCRWord],
) -> bool:
    """Return True if a candidate box overlaps a high-confidence natural prose word."""
    for w_item in words:
        if w_item.confidence < 72.0:
            continue
        letters = re.sub(r"[^A-Za-zÀ-ỹ]", "", w_item.text)
        if len(letters) < 3 and not _PROSE_HINT_RE.search(w_item.text):
            continue
        w_box = (w_item.left, w_item.top, w_item.left + w_item.width, w_item.top + w_item.height)
        if _box_overlaps(box, w_box):
            return True
    return False


def _find_math_regions(
    ink: np.ndarray,
    words: list[OCRWord],
    med_h: float,
    ill_boxes: list[tuple[int, int, int, int]],
    stats: np.ndarray | None = None,
) -> list[tuple[int, int, int, int]]:
    """Detect 2D mathematical expression crops (fractions, systems with braces) cleanly."""
    img_h, img_w = ink.shape[:2]
    clean_ink = ink.copy()

    if stats is None:
        _, _, stats, _ = cv2.connectedComponentsWithStats(clean_ink, connectivity=8)

    # Suppress page border dividers and photo illustrations from math detection.
    for i in range(1, len(stats)):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if cw > img_w * 0.65 or ch > img_h * 0.65:
            clean_ink[y : y + ch, x : x + cw] = 0
    for ix1, iy1, ix2, iy2 in ill_boxes:
        clean_ink[iy1:iy2, ix1:ix2] = 0

    seeds: list[tuple[int, int, int, int]] = []

    for i in range(1, len(stats)):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        carea = int(stats[i, cv2.CC_STAT_AREA])
        if cw > img_w * 0.65 or ch > img_h * 0.65:
            continue
        box_area = max(1, cw * ch)

        if (
            ch <= max(6, int(med_h * 0.36))
            and max(18, int(med_h * 0.90)) <= cw <= int(img_w * 0.28)
            and (cw / max(1.0, float(ch))) >= 2.8
            and (carea / float(box_area)) >= 0.45
        ):
            bar_box = (x, y, x + cw, y + ch)
            if _overlaps_strong_prose(bar_box, words):
                continue
            reach_y = max(16, int(med_h * 1.95))
            x_lo = max(0, x - 4)
            x_hi = min(img_w, x + cw + 4)
            above = clean_ink[max(0, y - reach_y) : max(0, y - 1), x_lo:x_hi]
            below = clean_ink[min(img_h, y + ch + 1) : min(img_h, y + ch + reach_y), x_lo:x_hi]
            above_ink = int(np.count_nonzero(above))
            below_ink = int(np.count_nonzero(below))
            if above_ink >= 10 and below_ink >= 10:
                y_ays, _ = np.where(above > 0)
                y_bys, _ = np.where(below > 0)
                top_y = max(0, y - reach_y) + int(y_ays.min())
                bot_y = min(img_h, y + ch + 1) + int(y_bys.max()) + 1
                cand_box = _expand_ink_bounds(clean_ink, x_lo - 6, top_y - 3, x_hi + 6, bot_y + 3)
                if not _overlaps_strong_prose(cand_box, words):
                    seeds.append(cand_box)
                continue

        # 2) Tall brace `{` / integral / bracket for systems of equations
        if (
            max(34, int(med_h * 2.05)) <= ch <= int(img_h * 0.24)
            and cw <= max(64, int(med_h * 3.2))
            and carea >= 25
        ):
            if _overlaps_strong_prose((x, y, x + cw, y + ch), words):
                continue
            right_reach = min(img_w, x + cw + int(img_w * 0.42))
            roi_right = clean_ink[max(0, y - 10) : min(img_h, y + ch + 10), x + cw : right_reach]
            if roi_right.size > 0:
                col_has = np.count_nonzero(roi_right, axis=0) > 0
                gap_limit = max(64, int(med_h * 3.6))
                run_zero = 0
                end_rel = roi_right.shape[1]
                seen_ink = False
                for col_idx, has_px in enumerate(col_has):
                    if has_px:
                        seen_ink = True
                        run_zero = 0
                    elif seen_ink:
                        run_zero += 1
                        if run_zero >= gap_limit:
                            end_rel = max(1, col_idx - gap_limit + 1)
                            break
                if seen_ink:
                    sub_roi = roi_right[:, :end_rel]
                    row_active = np.count_nonzero(sub_roi, axis=1) > 2
                    if int(np.count_nonzero(row_active)) >= int(ch * 0.40):
                        seeds.append(
                            _expand_ink_bounds(
                                clean_ink,
                                x - 6,
                                y - 8,
                                x + cw + end_rel + 6,
                                y + ch + 8,
                            )
                        )
                        continue

    if not seeds:
        return []

    # Merge seeds on the same horizontal visual line whose gap is small (e.g. A = frac1 - frac2)
    seeds.sort(key=lambda b: (b[1], b[0]))
    changed = True
    boxes = list(seeds)
    max_gap_x = max(48, int(med_h * 3.0))
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        for box in boxes:
            bx1, by1, bx2, by2 = box
            placed = False
            for idx, (mx1, my1, mx2, my2) in enumerate(merged):
                ov_y = min(by2, my2) - max(by1, my1)
                min_h_pair = max(1, min(by2 - by1, my2 - my1))
                gap_x = max(mx1 - bx2, bx1 - mx2)
                if ov_y >= min_h_pair * 0.28 and gap_x <= max_gap_x:
                    merged[idx] = (min(mx1, bx1), min(my1, by1), max(mx2, bx2), max(my2, by2))
                    placed = True
                    changed = True
                    break
            if not placed:
                merged.append(box)
        boxes = merged

    # Gently absorb immediately adjacent math tokens (like "A =", "B =", "+", "-") from Tesseract words
    expanded: list[tuple[int, int, int, int]] = []
    reach_tok_x = max(36, int(med_h * 2.2))
    for bx1, by1, bx2, by2 in boxes:
        nx1, ny1, nx2, ny2 = bx1, by1, bx2, by2
        for _ in range(3):
            grew = False
            for w_item in words:
                wx1, wy1 = w_item.left, w_item.top
                wx2, wy2 = wx1 + w_item.width, wy1 + w_item.height
                if min(ny2, wy2) - max(ny1, wy1) <= 0:
                    continue
                if _PROSE_HINT_RE.search(w_item.text):
                    continue
                if not _INLINE_MATH_ADJ_RE.match(w_item.text):
                    continue
                dist_left = nx1 - wx2
                dist_right = wx1 - nx2
                if (0 <= dist_left <= reach_tok_x) or (0 <= dist_right <= reach_tok_x):
                    new_nx1 = min(nx1, wx1 - 4)
                    new_ny1 = min(ny1, wy1 - 3)
                    new_nx2 = max(nx2, wx2 + 4)
                    new_ny2 = max(ny2, wy2 + 3)
                    if (new_nx1, new_ny1, new_nx2, new_ny2) != (nx1, ny1, nx2, ny2):
                        nx1, ny1, nx2, ny2 = new_nx1, new_ny1, new_nx2, new_ny2
                        grew = True
            if not grew:
                break

        # Reject huge malformed regions or illustration overlaps
        nx1 = max(0, nx1)
        ny1 = max(0, ny1)
        nx2 = min(img_w, nx2)
        ny2 = min(img_h, ny2)
        if (nx2 - nx1) > img_w * 0.90 and (ny2 - ny1) > img_h * 0.30:
            continue
        if any(_box_overlaps((nx1, ny1, nx2, ny2), ill) for ill in ill_boxes):
            continue
        expanded.append((nx1, ny1, nx2, ny2))

    expanded.sort(key=lambda b: (round(b[1] / max(12.0, med_h)), b[0]))
    return expanded[:8]


def _infer_math_crop_best(
    crop_bgr: np.ndarray,
    *,
    math_engine: Literal["pp-formulanet", "pix2text"] = "pp-formulanet",
    is_tall_multiline: bool = False,
) -> tuple[str, float]:
    """Run fast Pix2Text-MFR on inline formulas and PP-FormulaNet-L on tall multi-line systems."""
    if math_engine == "pix2text" or not is_tall_multiline:
        latex, conf = _infer_single_math_latex(crop_bgr)
        if not latex and math_engine != "pix2text":
            latex, conf = _infer_single_pp_formulanet_latex(crop_bgr)
        return latex, conf

    latex, conf = _infer_single_pp_formulanet_latex(crop_bgr)
    if not latex:
        latex, conf = _infer_single_math_latex(crop_bgr)
    return latex, conf


def _count_quality_prose_words(words: list[OCRWord]) -> int:
    return sum(
        1
        for w in words
        if w.confidence >= 60.0 and len(re.sub(r"[^A-Za-zÀ-ỹ]", "", w.text)) >= 3
    )


def run_auto_ocr(
    bgr: np.ndarray,
    *,
    lang: str = "vie+eng",
    psm: int = 3,
    enhance: bool = True,
    auto_orient: bool = True,
    tesseract_path: str | None = None,
    draw_boxes: bool = True,
    math_engine: Literal["pp-formulanet", "pix2text"] = "pp-formulanet",
) -> OCRResult:
    """Automatically combine Printed OCR (Tesseract), Math LaTeX (PP-FormulaNet-L), and Handwriting (VietOCR)."""
    if bgr is None or bgr.size == 0:
        raise OCREngineError("Ảnh đầu vào cho OCR bị trống.")

    available = get_available_languages(tesseract_path)
    _validate_language_string(lang, available)

    working_bgr = bgr
    applied_rot = 0

    best_text, best_words, best_conf = _single_ocr_pass(
        working_bgr, lang=lang, psm=psm, enhance=enhance, binarize=False
    )
    best_score = _score_ocr_quality(best_words, best_conf)
    best_bgr = working_bgr

    if auto_orient:
        osd_rot, osd_conf = _detect_osd_rotation(working_bgr)
        if osd_rot in (90, 180, 270):
            cand_osd = rotate_90(working_bgr, osd_rot // 90)
            o_text, o_words, o_conf = _single_ocr_pass(
                cand_osd, lang=lang, psm=psm, enhance=enhance, binarize=False
            )
            o_score = _score_ocr_quality(o_words, o_conf)
            if o_score > best_score + 6.0 or (osd_conf >= 5.0 and o_score >= best_score - 2.0):
                best_text, best_words, best_conf, best_score = o_text, o_words, o_conf, o_score
                working_bgr = cand_osd
                best_bgr = cand_osd
                applied_rot = osd_rot

    if enhance and (best_conf < 85.0 or len(best_words) < 8):
        try:
            skew = estimate_skew_angle(working_bgr)
            if 0.8 <= abs(skew) <= 12.0:
                deskewed = rotate_angle(working_bgr, skew, expand=True)
                d_text, d_words, d_conf = _single_ocr_pass(
                    deskewed, lang=lang, psm=psm, enhance=enhance, binarize=False
                )
                d_score = _score_ocr_quality(d_words, d_conf)
                if d_score >= best_score:
                    best_text, best_words, best_conf, best_score = d_text, d_words, d_conf, d_score
                    working_bgr = deskewed
                    best_bgr = deskewed
        except Exception:
            pass

    if enhance and (best_conf < 70.0 or len(best_words) < 6):
        candidates: list[tuple[int, bool, bool]] = []
        if psm != 6:
            candidates.append((6, False, False))
        if SAUVOLA_AVAILABLE:
            candidates.append((6, False, True))
        candidates.append((psm, True, False))
        for c_psm, c_bin, c_sauv in candidates:
            c_text, c_words, c_conf = _single_ocr_pass(
                working_bgr, lang=lang, psm=c_psm, enhance=True, binarize=c_bin, use_sauvola=c_sauv
            )
            c_score = _score_ocr_quality(c_words, c_conf)
            if c_score > best_score:
                best_text, best_words, best_conf, best_score = c_text, c_words, c_conf, c_score
                if c_conf >= 78.0 and len(c_words) >= 8:
                    break

    src_h, src_w = best_bgr.shape[:2]
    gray = cv2.cvtColor(best_bgr, cv2.COLOR_BGR2GRAY) if best_bgr.ndim == 3 else best_bgr.copy()
    norm_gray = _smooth_background_norm(gray) if enhance else gray
    ink = _build_binary_ink_mask(norm_gray)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    med_h = _estimate_median_char_height(stats, src_h)
    ill_boxes = _find_illustration_boxes(ink, stats, med_h)
    math_boxes = _find_math_regions(ink, best_words, med_h, ill_boxes, stats=stats)

    prose_good = _count_quality_prose_words(best_words)

    # 1) Pure isolated math formula crop (short crop with math symbols and almost no prose)
    if (src_h <= 260 and math_boxes and prose_good < 4) or (
        len(math_boxes) >= 1 and prose_good < 3 and len(best_words) < 12
    ):
        math_res = run_math_ocr(best_bgr, enhance=enhance, draw_boxes=draw_boxes, math_engine=math_engine)
        if math_res.text:
            math_res.ocr_mode = "auto"
            math_res.applied_rotation_deg = applied_rot
            math_res.engine_detail = f"Auto -> {math_res.engine_detail}"
            return math_res

    # 2) Full-page Handwriting route strictly when Tesseract cannot read printed prose and no 2D math exists
    if not math_boxes and best_conf < 46.0 and prose_good < 4:
        try:
            hw_res = run_handwriting_ocr(best_bgr, enhance=enhance, draw_boxes=draw_boxes)
            if hw_res.text and (hw_res.mean_confidence >= max(46.0, best_conf + 6.0)):
                hw_res.ocr_mode = "auto"
                hw_res.applied_rotation_deg = applied_rot
                hw_res.engine_detail = f"Auto -> {hw_res.engine_detail}"
                return hw_res
        except OCREngineError:
            pass

    # 3) Mixed Full-Page Fusion: Fast Pix2Text-MFR on inline formulas (time-budgeted at 7.5s so noisy pages never hang)
    working_norm_bgr = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
    kept_words: list[OCRWord] = []
    processed_math_boxes: list[tuple[int, int, int, int]] = []
    math_words: list[OCRWord] = []
    used_math_models: set[str] = set()
    math_deadline = time.perf_counter() + 7.5

    for mx1, my1, mx2, my2 in math_boxes:
        if processed_math_boxes and time.perf_counter() > math_deadline:
            break
        crop = working_norm_bgr[my1:my2, mx1:mx2]
        padded = cv2.copyMakeBorder(crop, 12, 12, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        is_tall = (my2 - my1) >= max(85, int(med_h * 4.2))
        if math_engine == "pix2text" or not is_tall:
            latex, m_conf = _infer_single_math_latex(padded, max_steps=85)
            model_tag = "Pix2Text-MFR"
        else:
            # Prefer fast Pix2Text-MFR first if budget is tight; use PP-FormulaNet-L only if budget allows.
            if time.perf_counter() + 4.0 < math_deadline:
                latex, m_conf = _infer_single_pp_formulanet_latex(padded)
                model_tag = "PP-FormulaNet-L"
            else:
                latex, m_conf = _infer_single_math_latex(padded, max_steps=85)
                model_tag = "Pix2Text-MFR"
            if not latex:
                latex, m_conf = _infer_single_math_latex(padded, max_steps=85)
                model_tag = "Pix2Text-MFR"
        if not latex:
            continue
        used_math_models.add(model_tag)
        processed_math_boxes.append((mx1, my1, mx2, my2))
        math_words.append(
            OCRWord(
                text=latex,
                left=mx1,
                top=my1,
                width=max(1, mx2 - mx1),
                height=max(1, my2 - my1),
                confidence=round(m_conf, 1),
                kind="math",
            )
        )

    for w_item in best_words:
        w_box = (w_item.left, w_item.top, w_item.left + w_item.width, w_item.top + w_item.height)
        if any(_box_overlaps(w_box, ill, pad=2) for ill in ill_boxes):
            continue
        cx = w_item.left + 0.5 * w_item.width
        cy = w_item.top + 0.5 * w_item.height
        inside_math = False
        near_math = False
        for mx1, my1, mx2, my2 in processed_math_boxes:
            if (mx1 - 8) <= cx <= (mx2 + 8) and (my1 - 6) <= cy <= (my2 + 6):
                inside_math = True
                break
            if (mx1 - 24) <= cx <= (mx2 + 24) and (my1 - 6) <= cy <= (my2 + 6):
                near_math = True
        if inside_math:
            continue
        if near_math and (w_item.confidence < 45.0 or (len(w_item.text) == 1 and not w_item.text.isalnum())):
            continue
        kept_words.append(w_item)

    for mw in math_words:
        my1, my2 = mw.top, mw.top + mw.height
        has_inline_prose = any(not (w.top + w.height < my1 or w.top > my2) for w in kept_words)
        mw.text = f"${mw.text}$" if has_inline_prose else f"$${mw.text}$$"

    fused_words = kept_words + math_words
    built_lines = _build_lines_from_words(fused_words)

    # 4) Selective Per-Line Handwriting Rescue ONLY on sparse/illegible pages (never stalls clean printed pages)
    weak_candidates = [
        ln
        for ln in built_lines
        if ln.kind == "text" and ln.confidence < 42.0 and ln.width >= 40 and 12 <= ln.height <= 140
    ]
    viet_pred = _get_vietocr() if (weak_candidates and len(weak_candidates) <= 4 and prose_good < 12) else None
    if viet_pred is not None and built_lines:
        rescued_lines: list[OCRLine] = []
        updated_words_map: dict[int, OCRWord] = {}
        for ln in built_lines:
            if ln.kind == "text" and ln.confidence < 48.0 and ln.width >= 40 and 12 <= ln.height <= 140:
                px1 = max(0, ln.left - 6)
                py1 = max(0, ln.top - 6)
                px2 = min(src_w, ln.left + ln.width + 6)
                py2 = min(src_h, ln.top + ln.height + 6)
                crop_rgb = cv2.cvtColor(working_norm_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2RGB)
                crop_pad = cv2.copyMakeBorder(crop_rgb, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                try:
                    v_text, v_prob = viet_pred.predict(Image.fromarray(crop_pad), return_prob=True)  # type: ignore[attr-defined]
                    v_text = unicodedata.normalize("NFC", str(v_text).strip())
                    v_conf = float(v_prob) * 100.0 if v_prob is not None else 0.0
                except Exception:
                    v_text, v_conf = "", 0.0

                if v_text and v_conf >= 70.0 and v_conf >= ln.confidence + 16.0:
                    w_cnt = count_words_in_line(v_text, "handwriting")
                    rescued_lines.append(
                        OCRLine(
                            line_number=ln.line_number,
                            text=v_text,
                            kind="handwriting",
                            word_count=w_cnt,
                            char_count=len(v_text),
                            confidence=round(v_conf, 1),
                            left=ln.left,
                            top=ln.top,
                            width=ln.width,
                            height=ln.height,
                        )
                    )
                    updated_words_map[ln.line_number] = OCRWord(
                        text=v_text,
                        left=ln.left,
                        top=ln.top,
                        width=ln.width,
                        height=ln.height,
                        confidence=round(v_conf, 1),
                        kind="handwriting",
                    )
                    continue
            rescued_lines.append(ln)
        built_lines = rescued_lines
        if updated_words_map:
            kept_words = [
                w for w in kept_words
                if not any(
                    _box_overlaps((w.left, w.top, w.left + w.width, w.top + w.height), (uw.left, uw.top, uw.left + uw.width, uw.top + uw.height))
                    for uw in updated_words_map.values()
                )
            ]
            fused_words = kept_words + math_words + list(updated_words_map.values())

    final_text = "\n".join(ln.text for ln in built_lines).strip() if built_lines else best_text
    if not built_lines:
        built_lines = analyze_text_lines(final_text, best_conf)

    total_words = sum(ln.word_count for ln in built_lines) if built_lines else len(fused_words)
    mean_conf = float(np.mean([ln.confidence for ln in built_lines])) if built_lines else best_conf

    used_parts: list[str] = ["Tesseract 5"]
    if math_words:
        models_str = " / ".join(sorted(used_math_models)) if used_math_models else "Math LaTeX"
        used_parts.append(f"{models_str} ({len(math_words)} công thức)")
    if any(ln.kind == "handwriting" for ln in built_lines):
        used_parts.append("VietOCR")
    engine_detail = f"Auto Hybrid ({' + '.join(used_parts)})"

    warnings: list[str] = []
    if applied_rot:
        warnings.append(f"Hệ thống đã tự động xoay ảnh {applied_rot}° theo chiều chữ để nhận diện chính xác hơn.")
    if not final_text:
        warnings.append("Không nhận diện được nội dung nào. Hãy kiểm tra ảnh đầu vào hoặc thử cắt sát vùng chữ.")

    annotated = _draw_word_boxes(best_bgr, fused_words) if draw_boxes else None
    return OCRResult(
        text=final_text,
        language=lang,
        mean_confidence=round(mean_conf, 1),
        word_count=total_words,
        char_count=len(final_text),
        words=fused_words,
        lines=built_lines,
        annotated_bgr=annotated,
        warnings=warnings,
        source_width=src_w,
        source_height=src_h,
        applied_rotation_deg=applied_rot,
        engine_detail=engine_detail,
        ocr_mode="auto",
    )


def _apply_smart_refinement(
    result: OCRResult,
    *,
    lang_hint: str,
    reflow_paragraphs: bool = False,
) -> OCRResult:
    """Apply smart post-OCR text refinement to an OCRResult and keep line/word metrics synced."""
    if not result.text or not result.text.strip():
        return result
    report = refine_ocr_text(
        result.text,
        lang_hint=lang_hint,
        reflow_paragraphs=reflow_paragraphs,
    )
    if not report.refined_text:
        return result
    updated_lines = analyze_text_lines(report.refined_text, default_conf=result.mean_confidence)
    # Keep per-line original kind/confidence when line count matches cleanly
    if len(updated_lines) == len(result.lines):
        for orig_ln, new_ln in zip(result.lines, updated_lines):
            new_ln.kind = orig_ln.kind
            new_ln.confidence = orig_ln.confidence
            new_ln.left = orig_ln.left
            new_ln.top = orig_ln.top
            new_ln.width = orig_ln.width
            new_ln.height = orig_ln.height
    result.text = report.refined_text
    result.char_count = len(report.refined_text)
    result.lines = updated_lines
    if updated_lines:
        result.word_count = sum(ln.word_count for ln in updated_lines)
    result.refine_notes = report.applied_fixes
    return result


# ---------------------------------------------------------------------------
# Unified OCR entry point
# ---------------------------------------------------------------------------
def run_ocr(
    bgr: np.ndarray,
    *,
    lang: str = "vie+eng",
    psm: int = 3,
    enhance: bool = True,
    auto_orient: bool = True,
    ocr_mode: OCRMode = "standard",
    tesseract_path: str | None = None,
    draw_boxes: bool = True,
    math_engine: Literal["pp-formulanet", "pix2text"] = "pp-formulanet",
    auto_refine: bool = True,
) -> OCRResult:
    """Run OCR in 'auto' (Hybrid), 'standard' (Tesseract), 'handwriting' (VietOCR/RapidOCR), or 'math' (LaTeX)."""
    if bgr is None or bgr.size == 0:
        raise OCREngineError("Ảnh đầu vào cho OCR bị trống.")

    if ocr_mode == "auto":
        res = run_auto_ocr(
            bgr,
            lang=lang,
            psm=psm,
            enhance=enhance,
            auto_orient=auto_orient,
            tesseract_path=tesseract_path,
            draw_boxes=draw_boxes,
            math_engine=math_engine,
        )
        return _apply_smart_refinement(res, lang_hint=lang) if auto_refine else res

    if ocr_mode == "handwriting":
        res = run_handwriting_ocr(bgr, enhance=enhance, draw_boxes=draw_boxes)
        return _apply_smart_refinement(res, lang_hint="vie") if auto_refine else res

    if ocr_mode == "math":
        return run_math_ocr(bgr, enhance=enhance, draw_boxes=draw_boxes, math_engine=math_engine)

    available = get_available_languages(tesseract_path)
    _validate_language_string(lang, available)

    working_bgr = bgr
    applied_rot = 0

    best_text, best_words, best_conf = _single_ocr_pass(
        working_bgr, lang=lang, psm=psm, enhance=enhance, binarize=False
    )
    best_score = _score_ocr_quality(best_words, best_conf)
    best_bgr = working_bgr
    engine_detail = f"Tesseract 5 (Grayscale + PSM {psm} + NFC)"

    # Only adopt OSD rotation when OSD is strongly confident (>= 5.0) without hurting quality, or clearly improves score.
    if auto_orient:
        osd_rot, osd_conf = _detect_osd_rotation(working_bgr)
        if osd_rot in (90, 180, 270):
            cand_osd = rotate_90(working_bgr, osd_rot // 90)
            o_text, o_words, o_conf = _single_ocr_pass(
                cand_osd, lang=lang, psm=psm, enhance=enhance, binarize=False
            )
            o_score = _score_ocr_quality(o_words, o_conf)
            if o_score > best_score + 6.0 or (osd_conf >= 5.0 and o_score >= best_score - 2.0):
                best_text, best_words, best_conf, best_score = o_text, o_words, o_conf, o_score
                working_bgr = cand_osd
                best_bgr = cand_osd
                applied_rot = osd_rot

    if enhance and (best_conf < 85.0 or len(best_words) < 8):
        try:
            skew = estimate_skew_angle(working_bgr)
            if 0.8 <= abs(skew) <= 12.0:
                deskewed = rotate_angle(working_bgr, skew, expand=True)
                d_text, d_words, d_conf = _single_ocr_pass(
                    deskewed, lang=lang, psm=psm, enhance=enhance, binarize=False
                )
                d_score = _score_ocr_quality(d_words, d_conf)
                if d_score >= best_score:
                    best_text, best_words, best_conf, best_score = d_text, d_words, d_conf, d_score
                    working_bgr = deskewed
                    best_bgr = deskewed
        except Exception:
            pass

    if enhance and (best_conf < 70.0 or len(best_words) < 6):
        candidates_to_try: list[tuple[int, bool, bool, str]] = []
        if psm != 6:
            candidates_to_try.append((6, False, False, "Tesseract 5 (Grayscale + PSM 6 + NFC)"))
        if SAUVOLA_AVAILABLE:
            candidates_to_try.append((6, False, True, "Tesseract 5 (Sauvola + PSM 6 + NFC)"))
        candidates_to_try.append((psm, True, False, f"Tesseract 5 (Otsu + PSM {psm} + NFC)"))

        for c_psm, c_bin, c_sauv, c_label in candidates_to_try:
            c_text, c_words, c_conf = _single_ocr_pass(
                working_bgr, lang=lang, psm=c_psm, enhance=True, binarize=c_bin, use_sauvola=c_sauv
            )
            c_score = _score_ocr_quality(c_words, c_conf)
            if c_score > best_score:
                best_text, best_words, best_conf, best_score = c_text, c_words, c_conf, c_score
                engine_detail = c_label
                if c_conf >= 78.0 and len(c_words) >= 8:
                    break

    # Only brute-force 90/270/180 when 0° truly failed (<5 words or <28% conf) and a rotated view reads cleanly.
    if auto_orient and applied_rot == 0 and (best_conf < 28.0 or len(best_words) < 5):
        for steps in (1, 3, 2):  # 90 CW, 270 CW, 180
            cand_bgr = rotate_90(bgr, steps)
            c_text, c_words, c_conf = _single_ocr_pass(
                cand_bgr, lang=lang, psm=psm, enhance=enhance, binarize=False
            )
            c_score = _score_ocr_quality(c_words, c_conf)
            if c_conf >= 62.0 and c_score > best_score + 18.0:
                best_text, best_words, best_conf, best_score = c_text, c_words, c_conf, c_score
                best_bgr = cand_bgr
                applied_rot = (steps * 90) % 360
                engine_detail = f"Tesseract 5 (Auto-Rotated {applied_rot}° + NFC)"

    src_h, src_w = best_bgr.shape[:2]
    warnings: list[str] = []
    if applied_rot:
        warnings.append(f"Hệ thống đã tự động xoay ảnh {applied_rot}° theo chiều chữ để nhận diện chính xác hơn.")
    if not best_text:
        warnings.append(
            "Không nhận diện được văn bản nào. Hãy thử xoay đúng chiều chữ, chọn đúng ngôn ngữ hoặc chuyển sang chế độ 'Chữ viết tay'."
        )
    elif best_conf < 60.0:
        warnings.append(
            f"Độ tin cậy OCR trung bình thấp ({best_conf:.1f}%). Nếu là chữ viết tay hoặc công thức toán, hãy đổi chế độ OCR tương ứng."
        )

    built_lines = _build_lines_from_words(best_words, best_text)
    annotated = _draw_word_boxes(best_bgr, best_words) if draw_boxes else None

    out_res = OCRResult(
        text=best_text,
        language=lang,
        mean_confidence=round(best_conf, 1),
        word_count=sum(ln.word_count for ln in built_lines) if built_lines else len(best_words),
        char_count=len(best_text),
        words=best_words,
        lines=built_lines,
        annotated_bgr=annotated,
        warnings=warnings,
        source_width=src_w,
        source_height=src_h,
        applied_rotation_deg=applied_rot,
        engine_detail=engine_detail,
        ocr_mode="standard",
    )
    return _apply_smart_refinement(out_res, lang_hint=lang) if auto_refine else out_res
