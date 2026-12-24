"""Image editing tools: rotation, deskew, cropping, brightness/contrast, sharpness, and scan modes."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import threading
from typing import Literal

import cv2
import numpy as np

from scanner.exceptions import InvalidEditParametersError

SAUVOLA_AVAILABLE = importlib.util.find_spec("skimage.filters") is not None
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_UVDOC_DIR = _PROJECT_ROOT / "models" / "uvdoc"
_UVDOC_LOCK = threading.Lock()
_UVDOC_SESSION: tuple[object, str] | None = None
_UVDOC_FAILED: bool = False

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
    flatten_wrinkles: bool = False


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


def _remove_shadows_division(channel: np.ndarray, *, suppress_creases: bool = True) -> np.ndarray:
    """Normalize uneven illumination and smooth wrinkle creases without halos around text."""
    h, w = channel.shape[:2]
    if min(h, w) >= 160:
        sw = max(32, w // 4)
        sh = max(32, h // 4)
        small = cv2.resize(channel, (sw, sh), interpolation=cv2.INTER_AREA)
        morph_k = max(5, (min(sh, sw) // 26) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        sigma = max(4.5, min(sh, sw) / 18.0)
        bg_small = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma, sigmaY=sigma)
        background = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        morph_k = max(9, (min(h, w) // 75) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
        sigma = max(14.0, min(h, w) / 18.0)
        background = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma, sigmaY=sigma)

    normalized = (channel.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0)) * 255.0
    norm_u8 = np.clip(normalized, 0, 255).astype(np.uint8)

    if suppress_creases and min(h, w) >= 240:
        # Tighter 0.5x background pass removes narrow paper wrinkle shadows while sparing text strokes.
        hw2 = max(48, w // 2)
        hh2 = max(48, h // 2)
        half = cv2.resize(norm_u8, (hw2, hh2), interpolation=cv2.INTER_AREA)
        mk2 = max(5, (min(hh2, hw2) // 56) | 1)
        if mk2 % 2 == 0:
            mk2 += 1
        closed2 = cv2.morphologyEx(half, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk2, mk2)))
        bg2_small = cv2.medianBlur(closed2, 5)
        bg2_small = cv2.GaussianBlur(bg2_small, (0, 0), sigmaX=3.5, sigmaY=3.5)
        bg2 = cv2.resize(bg2_small, (w, h), interpolation=cv2.INTER_LINEAR)
        flat = (norm_u8.astype(np.float32) / np.maximum(bg2.astype(np.float32), 1.0)) * 255.0
        return np.clip(flat, 0, 255).astype(np.uint8)

    return norm_u8


def _crisp_document_tone(gray_norm: np.ndarray, *, white_pct: float = 78.0, black_pct: float = 1.5) -> np.ndarray:
    """Suppress paper grain, stretch white-paper floor to ~255, and sharpen text ink cleanly."""
    h, w = gray_norm.shape[:2]
    denoised = cv2.bilateralFilter(gray_norm, d=5, sigmaColor=16, sigmaSpace=16) if min(h, w) >= 120 else gray_norm
    sample = denoised[::4, ::4] if min(h, w) >= 200 else denoised
    lo = float(np.percentile(sample, black_pct))
    hi = float(np.percentile(sample, white_pct))
    if hi <= lo + 8.0:
        return denoised
    scaled = np.clip((denoised.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    # Smooth tone curve deepens dark ink strokes while keeping bright paper pure white
    curved = np.power(scaled, 1.20) * 255.0
    out = np.clip(curved, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=0.85)
    return cv2.addWeighted(out, 1.40, blurred, -0.40, 0)


def _get_uvdoc_session() -> tuple[object, str] | None:
    """Lazily load UVDoc neural grid unwarping ONNX model (~30 MB, CPU-fast)."""
    global _UVDOC_SESSION, _UVDOC_FAILED
    if _UVDOC_SESSION is not None:
        return _UVDOC_SESSION
    if _UVDOC_FAILED:
        return None
    with _UVDOC_LOCK:
        if _UVDOC_SESSION is not None:
            return _UVDOC_SESSION
        if _UVDOC_FAILED:
            return None
        try:
            import onnxruntime as ort

            model_path = LOCAL_UVDOC_DIR / "UVDoc_grid.onnx"
            data_path = LOCAL_UVDOC_DIR / "UVDoc_grid.onnx.data"
            if not model_path.is_file() or not data_path.is_file():
                from huggingface_hub import snapshot_download

                LOCAL_UVDOC_DIR.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    "fredcallagan/uvdoc-grid-onnx",
                    local_dir=str(LOCAL_UVDOC_DIR),
                    allow_patterns=["config.json", "UVDoc_grid.onnx", "UVDoc_grid.onnx.data"],
                )
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            _UVDOC_SESSION = (sess, in_name)
            return _UVDOC_SESSION
        except Exception:
            _UVDOC_FAILED = True
            return None


def _ai_uvdoc_unwarp(bgr: np.ndarray) -> np.ndarray | None:
    """Run UVDoc ONNX 2D neural mesh unwarping (flattens 3D curves, folds, and corner curls)."""
    bundle = _get_uvdoc_session()
    if bundle is None:
        return None
    sess, in_name = bundle
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (496, 720), interpolation=cv2.INTER_AREA)
    inp = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    grid = sess.run(None, {in_name: inp})[0]  # type: ignore[attr-defined]
    g2d = np.transpose(grid[0], (1, 2, 0))
    gu = cv2.resize(g2d, (w, h), interpolation=cv2.INTER_CUBIC)
    map_x = np.clip(((gu[..., 0] + 1.0) * 0.5) * (w - 1), 0.0, float(w - 1)).astype(np.float32)
    map_y = np.clip(((gu[..., 1] + 1.0) * 0.5) * (h - 1), 0.0, float(h - 1)).astype(np.float32)
    return cv2.remap(bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _dewarp_text_lines(bgr: np.ndarray) -> np.ndarray:
    """Fine geometric straightening of residual wavy horizontal text baselines."""
    if bgr is None or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if min(h, w) < 120:
        return bgr.copy()

    scale = min(1.0, 1000.0 / float(max(h, w)))
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY) if small_bgr.ndim == 3 else small_bgr
    clean = _remove_shadows_division(gray, suppress_creases=False)

    block_sz = max(17, (min(sh, sw) // 30) | 1)
    if block_sz % 2 == 0:
        block_sz += 1
    inv = cv2.adaptiveThreshold(clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 14)

    # Strip large outer page-border frames and long vertical lines so row dilation never fuses all rows.
    raw_n, raw_lbl, raw_st, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for j in range(1, raw_n):
        rx = int(raw_st[j, cv2.CC_STAT_LEFT])
        ry = int(raw_st[j, cv2.CC_STAT_TOP])
        rw = int(raw_st[j, cv2.CC_STAT_WIDTH])
        rh = int(raw_st[j, cv2.CC_STAT_HEIGHT])
        if (rw > sw * 0.65 and rh > sh * 0.45) or (rh > sh * 0.25 and rw <= max(14, int(sw * 0.03))):
            inv[ry : ry + rh, rx : rx + rw][raw_lbl[ry : ry + rh, rx : rx + rw] == j] = 0

    dil_w = max(22, sw // 20)
    bands = cv2.dilate(inv, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 3)), iterations=1)
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bands, connectivity=8)

    xs_grid = np.linspace(0, sw - 1, 22, dtype=np.int32)
    curves: list[tuple[float, np.ndarray]] = []  # (y_target, dy_per_col[sw])
    all_x = np.arange(sw, dtype=np.float32)

    for i in range(1, num_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < max(55, int(sw * 0.14)) or bh < 5 or bh > max(72, int(sh * 0.10)):
            continue

        pts_x: list[float] = []
        pts_y: list[float] = []
        y_lo = max(0, by - 5)
        y_hi = min(sh, by + bh + 5)
        slice_half_w = max(6, bw // 30)

        for gx in xs_grid:
            if gx < bx + 4 or gx > bx + bw - 4:
                continue
            x0 = max(bx, int(gx) - slice_half_w)
            x1 = min(bx + bw, int(gx) + slice_half_w + 1)
            patch = inv[y_lo:y_hi, x0:x1]
            ys_ink, _ = np.where(patch > 0)
            if len(ys_ink) < 4:
                continue
            pts_x.append(float(gx))
            pts_y.append(float(y_lo) + float(np.median(ys_ink)))

        if len(pts_x) < 5:
            continue
        arr_x = np.asarray(pts_x, dtype=np.float32)
        arr_y = np.asarray(pts_y, dtype=np.float32)
        y_target = float(np.median(arr_y))
        dy_pts = arr_y - y_target

        max_amp = float(np.max(np.abs(dy_pts)))
        if max_amp > sh * 0.08 or max_amp < 1.5:
            continue
        if len(dy_pts) >= 2 and float(np.max(np.abs(np.diff(dy_pts)))) > max(16.0, sh * 0.032):
            continue

        # Smooth measured curve across columns with edge tapering
        raw_curve = np.interp(all_x, arr_x, dy_pts, left=float(dy_pts[0]) * 0.7, right=float(dy_pts[-1]) * 0.7)
        smooth_k = max(9, (sw // 14) | 1)
        smooth_curve = cv2.GaussianBlur(raw_curve.reshape(1, -1), (smooth_k, 1), 0).ravel()
        curves.append((y_target, smooth_curve.astype(np.float32)))

    if len(curves) < 2:
        return bgr.copy()

    max_observed = max(float(np.max(np.abs(c[1]))) for c in curves)
    if max_observed < 2.0:
        return bgr.copy()

    # Sort anchor rows and interpolate displacement vertically between top (0) and bottom (sh - 1).
    curves.sort(key=lambda item: item[0])
    anchor_y = np.array([0.0] + [c[0] for c in curves] + [float(sh - 1)], dtype=np.float32)
    anchor_dy = np.vstack(
        [np.zeros((1, sw), dtype=np.float32)] + [c[1].reshape(1, -1) for c in curves] + [np.zeros((1, sw), dtype=np.float32)]
    )

    disp_small = np.zeros((sh, sw), dtype=np.float32)
    y_all = np.arange(sh, dtype=np.float32)
    for k in range(len(anchor_y) - 1):
        y0, y1 = anchor_y[k], anchor_y[k + 1]
        if y1 <= y0:
            continue
        mask = (y_all >= y0) & (y_all <= y1)
        if not np.any(mask):
            continue
        t = ((y_all[mask] - y0) / (y1 - y0))[:, None]
        disp_small[mask, :] = anchor_dy[k : k + 1, :] * (1.0 - t) + anchor_dy[k + 1 : k + 2, :] * t

    disp_small = cv2.GaussianBlur(disp_small, (0, 0), sigmaX=max(8.0, sw / 45.0), sigmaY=max(6.0, sh / 55.0))
    disp_full = cv2.resize(disp_small / float(scale), (w, h), interpolation=cv2.INTER_LINEAR)

    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_y_warped = np.clip(map_y + disp_full, 0.0, float(h - 1)).astype(np.float32)
    return cv2.remap(bgr, map_x, map_y_warped, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def dewarp_wrinkled_document(bgr: np.ndarray, *, use_ai: bool = True) -> np.ndarray:
    """Flatten wrinkled, curled, or wavy document pages using AI UVDoc mesh + fine baseline straightening."""
    if bgr is None or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if min(h, w) < 120:
        return bgr.copy()

    working = bgr
    if use_ai:
        ai_out = _ai_uvdoc_unwarp(working)
        if ai_out is not None:
            working = ai_out
    return _dewarp_text_lines(working)


def apply_scan_mode(bgr: np.ndarray, mode: ScanMode) -> np.ndarray:
    """Apply crisp document enhancement preset to a BGR image."""
    if mode == "original":
        return bgr.copy()

    if mode == "enhance_color":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_norm = _remove_shadows_division(l_ch, suppress_creases=True)
        l_crisp = _crisp_document_tone(l_norm, white_pct=80.0, black_pct=1.2)
        # Preserve vibrant ink colors while cleaning gray paper fringes
        a_boost = np.clip(128.0 + (a_ch.astype(np.float32) - 128.0) * 1.12, 0, 255).astype(np.uint8)
        b_boost = np.clip(128.0 + (b_ch.astype(np.float32) - 128.0) * 1.12, 0, 255).astype(np.uint8)
        merged = cv2.merge([l_crisp, a_boost, b_boost])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    if mode == "grayscale":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if mode == "magic_bw":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm = _remove_shadows_division(gray, suppress_creases=True)
        crisp = _crisp_document_tone(norm, white_pct=76.0, black_pct=1.8)
        return cv2.cvtColor(crisp, cv2.COLOR_GRAY2BGR)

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
            from skimage.filters import threshold_sauvola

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
    if config.flatten_wrinkles:
        out = dewarp_wrinkled_document(out)
    out = apply_scan_mode(out, config.scan_mode)
    out = adjust_brightness_contrast(
        out,
        brightness=config.brightness,
        contrast=config.contrast,
        sharpness=config.sharpness,
    )
    return out
