"""Image editing tools: rotation, deskew, cropping, brightness/contrast, sharpness, and scan modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from scanner.exceptions import InvalidEditParametersError

try:
    from skimage.filters import threshold_sauvola

    SAUVOLA_AVAILABLE = True
except ImportError:  # pragma: no cover
    SAUVOLA_AVAILABLE = False

ScanMode = Literal["original", "enhance_color", "grayscale", "magic_bw", "adaptive_bw", "sauvola_bw"]

SCAN_MODE_LABELS: dict[ScanMode, str] = {
    "original": "Màu gốc",
    "enhance_color": "Tăng cường màu",
    "grayscale": "Thang xám",
    "magic_bw": "Quét tài liệu (Khử bóng)",
    "adaptive_bw": "Trắng đen sắc nét (OCR)",
    "sauvola_bw": "Đen trắng Sauvola (Giấy cũ/Nét mảnh)",
}


@dataclass(slots=True)
class EditConfig:
    """Configuration for non-destructive document editing pipeline."""

    rotate_90_steps: int = 0  # 0..3 clockwise 90-degree increments
    fine_angle_deg: float = 0.0  # -45.0 .. +45.0 (positive = counter-clockwise)
    crop_left_pct: float = 0.0  # 0.0 .. 45.0
    crop_right_pct: float = 0.0  # 0.0 .. 45.0
    crop_top_pct: float = 0.0  # 0.0 .. 45.0
    crop_bottom_pct: float = 0.0  # 0.0 .. 45.0
    brightness: int = 0  # -100 .. +100
    contrast: float = 1.0  # 0.3 .. 2.5
    sharpness: float = 0.0  # 0.0 .. 2.0
    scan_mode: ScanMode = "original"


def rotate_90(bgr: np.ndarray, steps_cw: int) -> np.ndarray:
    """Rotate image clockwise by multiples of 90 degrees."""
    steps = steps_cw % 4
    if steps == 0:
        return bgr.copy()
    if steps == 1:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if steps == 2:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rotate_angle(
    bgr: np.ndarray,
    angle_deg: float,
    *,
    expand: bool = True,
    border_value: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Rotate image by an arbitrary angle (degrees, positive = counter-clockwise)."""
    if abs(angle_deg) < 1e-3:
        return bgr.copy()
    if abs(angle_deg) > 180.0:
        raise InvalidEditParametersError(
            "Góc xoay vượt quá phạm vi cho phép (-180° đến 180°).",
            details=f"Giá trị nhận được: {angle_deg}°.",
        )

    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    if expand:
        cos_v = abs(mat[0, 0])
        sin_v = abs(mat[0, 1])
        new_w = max(1, int(round(h * sin_v + w * cos_v)))
        new_h = max(1, int(round(h * cos_v + w * sin_v)))
        mat[0, 2] += (new_w / 2.0) - cx
        mat[1, 2] += (new_h / 2.0) - cy
    else:
        new_w, new_h = w, h

    return cv2.warpAffine(
        bgr,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def estimate_skew_angle(bgr: np.ndarray) -> float:
    """Estimate small skew angle (degrees in [-15, 15]) of text lines in a scanned page."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Invert so dark text becomes foreground, then horizontally dilate to connect characters into lines.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    edges = cv2.Canny(dilated, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=max(40, bgr.shape[1] // 6),
        maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dx) < 1e-3:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        if -15.0 <= ang <= 15.0:
            angles.append(ang)

    if not angles:
        return 0.0

    # Positive median slope in image coords (y down) means line tilts down to the right,
    # so we rotate by +median_angle (CCW in OpenCV) to level it.
    return round(float(np.median(angles)), 2)


def crop_box(bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Crop image to pixel bounding box [x1:x2, y1:y2] with validation."""
    h, w = bgr.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        raise InvalidEditParametersError(
            "Vùng cắt ảnh không hợp lệ.",
            details=f"Tọa độ ({x1}, {y1}) -> ({x2}, {y2}) không hợp lệ với ảnh {w}x{h}px.",
        )
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        raise InvalidEditParametersError(
            "Vùng cắt quá nhỏ (tối thiểu 16x16 px).",
            details=f"Kích thước vùng cắt: {x2 - x1}x{y2 - y1}px.",
        )
    return bgr[y1:y2, x1:x2].copy()


def crop_margins_percent(
    bgr: np.ndarray,
    *,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
) -> np.ndarray:
    """Crop margins from each edge using percentages (0..45%)."""
    if (left_pct + right_pct) >= 95.0 or (top_pct + bottom_pct) >= 95.0:
        raise InvalidEditParametersError(
            "Tổng tỷ lệ cắt đối diện phải nhỏ hơn 95%.",
            details=f"Trái+Phải={left_pct + right_pct:.1f}%, Trên+Dưới={top_pct + bottom_pct:.1f}%.",
        )
    if min(left_pct, right_pct, top_pct, bottom_pct) < 0.0:
        raise InvalidEditParametersError("Tỷ lệ cắt không được âm.")

    if left_pct == 0.0 and right_pct == 0.0 and top_pct == 0.0 and bottom_pct == 0.0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    x1 = int(round(w * (left_pct / 100.0)))
    x2 = int(round(w * (1.0 - right_pct / 100.0)))
    y1 = int(round(h * (top_pct / 100.0)))
    y2 = int(round(h * (1.0 - bottom_pct / 100.0)))
    return crop_box(bgr, x1, y1, x2, y2)


def adjust_brightness_contrast(
    bgr: np.ndarray,
    *,
    brightness: int = 0,
    contrast: float = 1.0,
    sharpness: float = 0.0,
) -> np.ndarray:
    """Adjust brightness (-100..+100), contrast (0.3..2.5), and unsharp-mask sharpness (0..2)."""
    out = bgr.astype(np.float32)

    if contrast != 1.0 or brightness != 0:
        # Center contrast around 128 so contrast adjustment does not heavily darken midtones.
        out = (out - 128.0) * float(contrast) + 128.0 + float(brightness)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if sharpness > 0.01:
        blurred = cv2.GaussianBlur(out_u8, (0, 0), sigmaX=1.2)
        out_u8 = cv2.addWeighted(out_u8, 1.0 + float(sharpness), blurred, -float(sharpness), 0)

    return out_u8


def _remove_shadows_division(channel: np.ndarray) -> np.ndarray:
    """Normalize uneven illumination cleanly without creating dark halos around bold headings."""
    h, w = channel.shape[:2]
    # Small morphological closing suppresses text strokes, then large Gaussian blur estimates smooth paper illumination.
    morph_k = max(9, (min(h, w) // 75) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
    sigma = max(18.0, min(h, w) / 14.0)
    background = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = (channel.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0)) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def apply_scan_mode(bgr: np.ndarray, mode: ScanMode) -> np.ndarray:
    """Apply document enhancement preset to a BGR image."""
    if mode == "original":
        return bgr.copy()

    if mode == "enhance_color":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_norm = _remove_shadows_division(l_ch)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_norm)
        merged = cv2.merge([l_enh, a_ch, b_ch])
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        return cv2.addWeighted(enhanced, 1.25, blurred, -0.25, 0)

    if mode == "grayscale":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if mode == "magic_bw":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm = _remove_shadows_division(gray)
        # Soft white-point/black-point stretch for crisp clean paper look while keeping subtle shading.
        lo = float(np.percentile(norm, 2))
        hi = float(np.percentile(norm, 92))
        if hi > lo + 5.0:
            stretched = np.clip((norm.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            stretched = norm
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    if mode == "adaptive_bw":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm = _remove_shadows_division(gray)
        denoised = cv2.GaussianBlur(norm, (3, 3), 0)
        block_size = max(15, (min(gray.shape[:2]) // 32) | 1)
        if block_size % 2 == 0:
            block_size += 1
        binary = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            11,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    if mode == "sauvola_bw":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm = _remove_shadows_division(gray)
        win_size = max(15, (min(gray.shape[:2]) // 28) | 1)
        if win_size % 2 == 0:
            win_size += 1
        if SAUVOLA_AVAILABLE:
            thresh_map = threshold_sauvola(norm, window_size=win_size, k=0.22)
            binary = ((norm.astype(np.float32) > thresh_map).astype(np.uint8)) * 255
        else:
            binary = cv2.adaptiveThreshold(
                norm, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, win_size, 10
            )
        # Mild morphological opening removes isolated pepper noise without breaking thin diacritics.
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    raise InvalidEditParametersError(
        f"Chế độ xử lý '{mode}' không hợp lệ.",
        details=f"Các chế độ hỗ trợ: {', '.join(SCAN_MODE_LABELS.keys())}.",
    )


def apply_edit_pipeline(bgr: np.ndarray, config: EditConfig) -> np.ndarray:
    """Apply the complete non-destructive edit pipeline to a cropped document image."""
    if bgr is None or bgr.size == 0:
        raise InvalidEditParametersError("Ảnh đầu vào để chỉnh sửa bị trống.")

    out = rotate_90(bgr, config.rotate_90_steps)
    out = rotate_angle(out, config.fine_angle_deg, expand=True)
    out = crop_margins_percent(
        out,
        left_pct=config.crop_left_pct,
        right_pct=config.crop_right_pct,
        top_pct=config.crop_top_pct,
        bottom_pct=config.crop_bottom_pct,
    )
    out = apply_scan_mode(out, config.scan_mode)
    out = adjust_brightness_contrast(
        out,
        brightness=config.brightness,
        contrast=config.contrast,
        sharpness=config.sharpness,
    )
    return out
