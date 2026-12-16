"""Tesseract OCR wrapper with diacritic-preserving preprocessing, auto-orientation, and multi-pass retry."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from scanner.editor import estimate_skew_angle, rotate_90, rotate_angle
from scanner.exceptions import OCREngineError

COMMON_TESSERACT_PATHS: tuple[str, ...] = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
)


@dataclass(slots=True)
class OCRWord:
    """Single recognized word with bounding box and confidence."""

    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float


@dataclass(slots=True)
class OCRResult:
    """Structured OCR output with metrics and optional bounding-box visualization."""

    text: str
    language: str
    mean_confidence: float
    word_count: int
    char_count: int
    words: list[OCRWord] = field(default_factory=list)
    annotated_bgr: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    source_width: int = 0
    source_height: int = 0
    applied_rotation_deg: int = 0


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


def get_available_languages(explicit_path: str | None = None) -> list[str]:
    """Return available Tesseract language codes (excluding 'osd')."""
    configure_tesseract(explicit_path)
    try:
        langs = pytesseract.get_languages(config="")
    except Exception as exc:
        raise OCREngineError(
            "Không thể truy vấn danh sách ngôn ngữ từ Tesseract-OCR.",
            details=str(exc),
        ) from exc
    return sorted(lang for lang in langs if lang != "osd")


def _smooth_background_norm(gray: np.ndarray) -> np.ndarray:
    """Normalize uneven illumination gently while keeping Vietnamese diacritics sharp."""
    h, w = gray.shape[:2]
    morph_k = max(9, (min(h, w) // 75) | 1)
    closed = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    )
    sigma = max(18.0, min(h, w) / 14.0)
    bg = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0
    norm_u8 = np.clip(norm, 0, 255).astype(np.uint8)

    lo = float(np.percentile(norm_u8, 1.0))
    hi = float(np.percentile(norm_u8, 93.0))
    if hi > lo + 12.0:
        stretched = np.clip((norm_u8.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        return stretched
    return norm_u8


def prepare_for_ocr(
    bgr: np.ndarray,
    *,
    enhance: bool = True,
    binarize: bool = False,
    pad_px: int = 24,
) -> tuple[np.ndarray, float, int]:
    """Prepare scanned image for Tesseract OCR.

    Returns (processed_gray, scale_factor, pad_px).
    """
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
    elif max(w, h) > 2600:
        scale = 2400.0 / float(max(w, h))
        working = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working.copy()

    if enhance:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
        gray = _smooth_background_norm(gray)

    if binarize:
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if pad_px > 0:
        gray = cv2.copyMakeBorder(gray, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=255)

    return gray, scale, pad_px


def _validate_language_string(lang: str, available: list[str]) -> None:
    """Validate requested Tesseract language string (e.g. 'vie+eng') against installed packs."""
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


def _detect_osd_rotation(bgr: np.ndarray) -> int:
    """Use Tesseract OSD to detect 90/180/270 degree orientation; return CW rotation needed."""
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        osd_raw = pytesseract.image_to_osd(gray, config="--psm 0", timeout=8)
        match = re.search(r"Rotate:\s*(\d+)", osd_raw)
        conf_match = re.search(r"Orientation confidence:\s*([0-9.]+)", osd_raw)
        if match:
            rot = int(match.group(1)) % 360
            conf = float(conf_match.group(1)) if conf_match else 0.0
            if rot in (90, 180, 270) and conf >= 1.5:
                return rot
    except Exception:
        return 0
    return 0


def _single_ocr_pass(
    bgr: np.ndarray,
    *,
    lang: str,
    psm: int,
    enhance: bool,
    binarize: bool,
) -> tuple[str, list[OCRWord], float]:
    """Execute one Tesseract pass and map coordinates back to input `bgr` pixel coordinates."""
    src_h, src_w = bgr.shape[:2]
    ocr_input, scale, pad_px = prepare_for_ocr(bgr, enhance=enhance, binarize=binarize)
    config = f"--oem 3 --psm {int(psm)} -c preserve_interword_spaces=1"

    try:
        text = pytesseract.image_to_string(ocr_input, lang=lang, config=config, timeout=30)
        data = pytesseract.image_to_data(
            ocr_input,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=30,
        )
    except RuntimeError as exc:
        raise OCREngineError(
            "Quá trình nhận diện OCR mất quá nhiều thời gian (timeout).",
            details=str(exc),
            suggestion="Hãy thử cắt gọn vùng tài liệu hoặc giảm độ phân giải ảnh trước khi OCR.",
        ) from exc
    except pytesseract.TesseractError as exc:
        raise OCREngineError(
            "Quá trình nhận diện văn bản OCR gặp lỗi.",
            details=str(exc),
        ) from exc
    except Exception as exc:
        raise OCREngineError(
            "Lỗi không mong muốn khi chạy Tesseract OCR.",
            details=str(exc),
        ) from exc

    words: list[OCRWord] = []
    confs: list[float] = []
    n_items = len(data.get("text", []))
    for i in range(n_items):
        raw_word = str(data["text"][i]).strip()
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

    mean_conf = float(np.mean(confs)) if confs else 0.0
    return text.strip(), words, mean_conf


def _score_ocr_quality(words: list[OCRWord], mean_conf: float) -> float:
    """Heuristic quality score combining confidence and number of meaningful alphanumeric words."""
    alnum_words = [w for w in words if any(ch.isalnum() for ch in w.text)]
    if not alnum_words:
        return 0.0
    return mean_conf + min(30.0, len(alnum_words) * 0.6)


def run_ocr(
    bgr: np.ndarray,
    *,
    lang: str = "vie+eng",
    psm: int = 3,
    enhance: bool = True,
    auto_orient: bool = True,
    tesseract_path: str | None = None,
    draw_boxes: bool = True,
) -> OCRResult:
    """Run Tesseract OCR with smart preprocessing, optional auto-orientation, and low-confidence retry."""
    if bgr is None or bgr.size == 0:
        raise OCREngineError("Ảnh đầu vào cho OCR bị trống.")

    available = get_available_languages(tesseract_path)
    _validate_language_string(lang, available)

    working_bgr = bgr
    applied_rot = 0

    if auto_orient:
        osd_rot = _detect_osd_rotation(working_bgr)
        if osd_rot in (90, 180, 270):
            working_bgr = rotate_90(working_bgr, osd_rot // 90)
            applied_rot = osd_rot

    if enhance:
        try:
            skew = estimate_skew_angle(working_bgr)
            if 0.6 <= abs(skew) <= 12.0:
                working_bgr = rotate_angle(working_bgr, skew, expand=True)
        except Exception:
            pass

    best_text, best_words, best_conf = _single_ocr_pass(
        working_bgr, lang=lang, psm=psm, enhance=enhance, binarize=False
    )
    best_score = _score_ocr_quality(best_words, best_conf)
    best_bgr = working_bgr

    if enhance and (best_conf < 65.0 or len(best_words) < 4):
        bin_text, bin_words, bin_conf = _single_ocr_pass(
            working_bgr, lang=lang, psm=psm, enhance=True, binarize=True
        )
        bin_score = _score_ocr_quality(bin_words, bin_conf)
        if bin_score > best_score:
            best_text, best_words, best_conf, best_score = bin_text, bin_words, bin_conf, bin_score

    if auto_orient and applied_rot == 0 and (best_conf < 50.0 or len(best_words) < 3):
        for steps in (1, 3, 2):  # 90 CW, 270 CW, 180
            cand_bgr = rotate_90(bgr, steps)
            c_text, c_words, c_conf = _single_ocr_pass(
                cand_bgr, lang=lang, psm=psm, enhance=enhance, binarize=False
            )
            c_score = _score_ocr_quality(c_words, c_conf)
            if c_score > best_score + 8.0:
                best_text, best_words, best_conf, best_score = c_text, c_words, c_conf, c_score
                best_bgr = cand_bgr
                applied_rot = (steps * 90) % 360

    src_h, src_w = best_bgr.shape[:2]
    warnings: list[str] = []
    if applied_rot:
        warnings.append(f"Hệ thống đã tự động xoay ảnh {applied_rot}° theo chiều chữ để nhận diện chính xác hơn.")
    if not best_text:
        warnings.append(
            "Không nhận diện được văn bản nào. Hãy thử xoay đúng chiều chữ hoặc chuyển sang chế độ 'Màu gốc' / 'Quét tài liệu (Khử bóng)'."
        )
    elif best_conf < 60.0:
        warnings.append(
            f"Độ tin cậy OCR trung bình thấp ({best_conf:.1f}%). Hãy kiểm tra độ nét, ánh sáng hoặc chọn đúng ngôn ngữ tài liệu."
        )

    annotated: np.ndarray | None = None
    if draw_boxes:
        annotated = best_bgr.copy()
        for w_item in best_words:
            color = (34, 197, 94) if w_item.confidence >= 70.0 else (245, 158, 11)
            cv2.rectangle(
                annotated,
                (w_item.left, w_item.top),
                (w_item.left + w_item.width, w_item.top + w_item.height),
                color,
                max(1, min(src_w, src_h) // 450),
            )

    return OCRResult(
        text=best_text,
        language=lang,
        mean_confidence=round(best_conf, 1),
        word_count=len(best_words),
        char_count=len(best_text),
        words=best_words,
        annotated_bgr=annotated,
        warnings=warnings,
        source_width=src_w,
        source_height=src_h,
        applied_rotation_deg=applied_rot,
    )
