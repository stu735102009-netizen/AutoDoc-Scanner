"""Automatic document boundary detection and perspective warp."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from scanner.exceptions import DocumentNotFoundError, InvalidEditParametersError

_DOCALIGNER_LOCK = threading.Lock()
_DOCALIGNER_MODEL: object | None = None
_DOCALIGNER_INIT_ERROR: str | None = None


def _get_docaligner_model() -> object | None:
    """Lazily load DocAligner (lcnet100 ONNX) with safe fallback if unavailable on host."""
    global _DOCALIGNER_MODEL, _DOCALIGNER_INIT_ERROR
    if _DOCALIGNER_MODEL is not None:
        return _DOCALIGNER_MODEL
    if _DOCALIGNER_INIT_ERROR is not None:
        return None

    with _DOCALIGNER_LOCK:
        if _DOCALIGNER_MODEL is not None:
            return _DOCALIGNER_MODEL
        if _DOCALIGNER_INIT_ERROR is not None:
            return None
        try:
            # capybara imports TurboJPEG() at module load; stub it if native turbojpeg.dll is missing on Windows.
            try:
                import turbojpeg

                try:
                    turbojpeg.TurboJPEG()
                except RuntimeError:
                    class _StubTurboJPEG:
                        def __init__(self, *args: object, **kwargs: object) -> None:
                            pass

                    turbojpeg.TurboJPEG = _StubTurboJPEG  # type: ignore[misc]
            except ImportError:
                pass

            import docaligner

            _DOCALIGNER_MODEL = docaligner.DocAligner(
                model_type=docaligner.ModelType.heatmap,
                model_cfg="lcnet100",
            )
            return _DOCALIGNER_MODEL
        except Exception as exc:
            _DOCALIGNER_INIT_ERROR = str(exc)
            return None


@dataclass(slots=True)
class DetectionResult:
    """Result of automatic document boundary detection."""

    found: bool
    corners: np.ndarray  # shape (4, 2), float32 ordered TL, TR, BR, BL in original image coords
    confidence: float  # 0.0 .. 1.0
    strategy: str
    area_ratio: float
    message: str
    warnings: list[str] = field(default_factory=list)
    debug_edges: np.ndarray | None = None
    debug_overlay: np.ndarray | None = None


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    # Centroid-angle sort guarantees non-self-intersecting cyclic order,
    # then we rotate so top-left (smallest x+y) comes first in clockwise order.
    center = pts_arr.mean(axis=0)
    angles = np.arctan2(pts_arr[:, 1] - center[1], pts_arr[:, 0] - center[0])
    # In image coords (y down), increasing angle goes clockwise:
    # TL (-3pi/4), TR (-pi/4), BR (pi/4), BL (3pi/4).
    cyclic = pts_arr[np.argsort(angles)]

    # Rotate cyclic list so index 0 is the corner closest to top-left (min x + y).
    tl_idx = int(np.argmin(cyclic.sum(axis=1)))
    ordered = np.roll(cyclic, -tl_idx, axis=0)

    # Ensure clockwise orientation (TL -> TR -> BR -> BL) via signed shoelace area.
    x = ordered[:, 0]
    y = ordered[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        # Swap TR and BL to restore clockwise order while keeping TL at index 0.
        ordered = ordered[[0, 3, 2, 1]]

    return ordered.astype(np.float32)


def default_inset_corners(width: int, height: int, margin_ratio: float = 0.04) -> np.ndarray:
    """Return a clean fallback 4-corner rectangle slightly inset from image borders."""
    dx = max(2.0, width * margin_ratio)
    dy = max(2.0, height * margin_ratio)
    return np.array(
        [
            [dx, dy],
            [width - dx - 1, dy],
            [width - dx - 1, height - dy - 1],
            [dx, height - dy - 1],
        ],
        dtype=np.float32,
    )


def _quad_angles_degrees(quad: np.ndarray) -> list[float]:
    """Compute the 4 interior angles (degrees) of an ordered quadrilateral."""
    angles: list[float] = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-5 or n2 < 1e-5:
            angles.append(0.0)
            continue
        cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_theta))))
    return angles


def _edge_gradient_support(grad_mag: np.ndarray, quad: np.ndarray, samples_per_edge: int = 32) -> float:
    """Measure average normalized gradient magnitude along the 4 edges of a quad."""
    h, w = grad_mag.shape[:2]
    hits = 0
    total = 0
    # Use local max in a 5x5 neighborhood to allow minor polygonal approximation offset.
    dilated = cv2.dilate(grad_mag, np.ones((5, 5), np.uint8))
    threshold = max(22.0, float(np.percentile(dilated, 80)) * 0.65)

    for i in range(4):
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        ts = np.linspace(0.05, 0.95, samples_per_edge)
        for t in ts:
            x = int(np.clip(round(p1[0] * (1.0 - t) + p2[0] * t), 0, w - 1))
            y = int(np.clip(round(p1[1] * (1.0 - t) + p2[1] * t), 0, h - 1))
            total += 1
            if dilated[y, x] >= threshold:
                hits += 1

    return hits / max(1, total)


def _touches_border_count(quad: np.ndarray, w: int, h: int, margin: float = 3.0) -> int:
    """Count how many corners lie almost directly on the outer frame of the image."""
    count = 0
    for x, y in quad:
        if x <= margin or y <= margin or x >= w - 1 - margin or y >= h - 1 - margin:
            count += 1
    return count


def _exterior_edge_ratio(grad_mag: np.ndarray, quad: np.ndarray) -> float:
    """Estimate fraction of strong edge/text pixels that lie clearly outside the candidate quad."""
    h, w = grad_mag.shape[:2]
    mask_in = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask_in, quad.astype(np.int32), 255)
    # Ignore a small margin (4% of min dim) around the quad boundary so paper edges don't count as outside text.
    k = max(5, (min(h, w) // 35) | 1)
    mask_excl = cv2.dilate(mask_in, np.ones((k, k), np.uint8)) == 0
    strong_thresh = max(28.0, float(np.percentile(grad_mag, 88)))
    strong = grad_mag >= strong_thresh
    total_strong = int(np.count_nonzero(strong))
    if total_strong < 20:
        return 0.0
    outside_strong = int(np.count_nonzero(strong & mask_excl))
    return outside_strong / float(total_strong)


def _complete_3pt_quad(pts3: np.ndarray, img_w: int, img_h: int) -> np.ndarray | None:
    """Reconstruct the missing 4th corner from 3 corners via parallelogram completion."""
    if pts3.shape != (3, 2):
        return None
    best_quad: np.ndarray | None = None
    best_err = float("inf")
    for pivot_idx in range(3):
        a = pts3[pivot_idx]
        others = [pts3[i] for i in range(3) if i != pivot_idx]
        p4 = others[0] + others[1] - a
        cand = order_points(np.vstack([pts3, p4[None, :]]))
        if not cv2.isContourConvex(cand.astype(np.int32)):
            continue
        angles = _quad_angles_degrees(cand)
        angle_err = float(np.mean([abs(ang - 90.0) for ang in angles]))
        oob = (
            max(0.0, -float(p4[0]))
            + max(0.0, float(p4[0]) - (img_w - 1))
            + max(0.0, -float(p4[1]))
            + max(0.0, float(p4[1]) - (img_h - 1))
        )
        err = angle_err + 0.15 * oob
        if oob <= max(img_w, img_h) * 0.15 and err < best_err:
            best_err = err
            best_quad = cand
    if best_quad is None:
        return None
    best_quad[:, 0] = np.clip(best_quad[:, 0], 0, img_w - 1)
    best_quad[:, 1] = np.clip(best_quad[:, 1], 0, img_h - 1)
    return order_points(best_quad)


def _score_quad_candidate(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    grad_mag: np.ndarray,
    rectangularity: float = 1.0,
) -> tuple[float, float, bool]:
    """Validate and score a candidate quadrilateral. Returns (score, area_ratio, is_valid)."""
    ordered = order_points(quad)
    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(ordered))
    area_ratio = area / max(1.0, img_area)

    if area_ratio < 0.20 or area_ratio > 0.992:
        return 0.0, area_ratio, False

    if not cv2.isContourConvex(ordered.astype(np.int32)):
        return 0.0, area_ratio, False

    # Reject trivial full-frame border rectangles only if they touch all 4 edges with weak gradient support.
    if area_ratio > 0.975 and _touches_border_count(ordered, img_w, img_h) >= 4:
        return 0.0, area_ratio, False

    angles = _quad_angles_degrees(ordered)
    if min(angles) < 35.0 or max(angles) > 145.0:
        return 0.0, area_ratio, False

    # Check opposite side lengths aren't wildly degenerate.
    edges = [float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])) for i in range(4)]
    if min(edges) < min(img_w, img_h) * 0.16:
        return 0.0, area_ratio, False

    opp1 = min(edges[0], edges[2]) / max(1.0, max(edges[0], edges[2]))
    opp2 = min(edges[1], edges[3]) / max(1.0, max(edges[1], edges[3]))
    if min(opp1, opp2) < 0.35:
        return 0.0, area_ratio, False

    edge_support = _edge_gradient_support(grad_mag, ordered)
    if edge_support < 0.35:
        return 0.0, area_ratio, False

    ext_ratio = _exterior_edge_ratio(grad_mag, ordered)
    # Heavily penalize small interior boxes (e.g. tables/headers) when lots of text/edges lie outside.
    exterior_penalty = 1.0
    if area_ratio < 0.55 and ext_ratio > 0.32:
        exterior_penalty = max(0.35, 1.0 - 1.15 * (ext_ratio - 0.30))

    angle_quality = 1.0 - min(1.0, float(np.mean([abs(a - 90.0) for a in angles])) / 45.0)
    score = (
        0.44 * min(1.0, area_ratio / 0.72)
        + 0.34 * edge_support
        + 0.14 * angle_quality
        + 0.08 * float(np.clip(rectangularity, 0.0, 1.0))
    ) * exterior_penalty
    return float(np.clip(score, 0.0, 1.0)), area_ratio, True


def _extract_quads_from_binary(
    binary_img: np.ndarray,
    img_w: int,
    img_h: int,
    grad_mag: np.ndarray,
    strategy_name: str,
    *,
    external_only: bool = False,
) -> list[tuple[float, float, np.ndarray, str]]:
    """Find and score candidate 4-corner polygons from an edge/binary map."""
    retr_mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_LIST
    contours, _ = cv2.findContours(binary_img, retr_mode, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
    candidates: list[tuple[float, float, np.ndarray, str]] = []

    for cnt in contours:
        cnt_area = float(cv2.contourArea(cnt))
        if cnt_area < img_w * img_h * 0.18:
            continue

        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        if peri <= 0:
            continue

        quad_found: np.ndarray | None = None
        for eps_factor in (0.015, 0.02, 0.03, 0.045, 0.06, 0.08):
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
            if len(approx) == 4:
                quad_found = approx.reshape(4, 2).astype(np.float32)
                break

        hull_area = max(1.0, float(cv2.contourArea(hull)))
        rect = cv2.minAreaRect(hull)
        rect_area = max(1.0, float(rect[1][0] * rect[1][1]))
        rectangularity = min(1.0, hull_area / rect_area)

        if quad_found is None and rectangularity >= 0.80:
            box = cv2.boxPoints(rect).astype(np.float32)
            # Clip box within image bounds.
            box[:, 0] = np.clip(box[:, 0], 0, img_w - 1)
            box[:, 1] = np.clip(box[:, 1], 0, img_h - 1)
            quad_found = box

        if quad_found is None:
            continue

        score, area_ratio, is_valid = _score_quad_candidate(
            quad_found,
            img_w,
            img_h,
            grad_mag,
            rectangularity=rectangularity,
        )
        if is_valid:
            candidates.append((score, area_ratio, order_points(quad_found), strategy_name))

    return candidates


def _line_intersection(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> tuple[float, float] | None:
    """Compute intersection point (x, y) of two infinite lines defined by (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def _fit_quad_from_hough_lines(
    edges: np.ndarray,
    img_w: int,
    img_h: int,
    grad_mag: np.ndarray,
) -> list[tuple[float, float, np.ndarray, str]]:
    """Reconstruct a 4-corner quad from dominant orthogonal paper edges even when corners are occluded."""
    min_len = max(30, int(min(img_w, img_h) * 0.18))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(40, int(min(img_w, img_h) * 0.12)),
        minLineLength=min_len,
        maxLineGap=max(18, int(min(img_w, img_h) * 0.06)),
    )
    if lines is None or len(lines) < 4:
        return []

    cx, cy = img_w / 2.0, img_h / 2.0
    segs: list[tuple[float, float, float, float, float, float]] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_len:
            continue
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180.0
        segs.append((float(x1), float(y1), float(x2), float(y2), ang, length))

    if len(segs) < 4:
        return []

    # Bucket segments into near-horizontal vs near-vertical relative to the longest segment's angle.
    ref_ang = max(segs, key=lambda s: s[5])[4]
    group_a: list[tuple[float, float, float, float, float, float]] = []
    group_b: list[tuple[float, float, float, float, float, float]] = []
    for s in segs:
        diff = abs(((s[4] - ref_ang + 90.0) % 180.0) - 90.0)
        if diff <= 25.0:
            group_a.append(s)
        elif abs(diff - 90.0) <= 25.0:
            group_b.append(s)

    if len(group_a) < 2 or len(group_b) < 2:
        return []

    def _signed_offset(seg: tuple[float, float, float, float, float, float]) -> float:
        x1, y1, x2, y2, _, _ = seg
        dx, dy = x2 - x1, y2 - y1
        norm = max(1e-6, float(np.hypot(dx, dy)))
        # Signed distance of segment from image center
        return ((x1 - cx) * (-dy) + (y1 - cy) * dx) / norm

    # Pick top/bottom outermost strong segments on opposite sides of center in each group.
    a_pos = [s for s in group_a if _signed_offset(s) > min(img_w, img_h) * 0.08]
    a_neg = [s for s in group_a if _signed_offset(s) < -min(img_w, img_h) * 0.08]
    b_pos = [s for s in group_b if _signed_offset(s) > min(img_w, img_h) * 0.08]
    b_neg = [s for s in group_b if _signed_offset(s) < -min(img_w, img_h) * 0.08]

    if not (a_pos and a_neg and b_pos and b_neg):
        return []

    candidates: list[tuple[float, float, np.ndarray, str]] = []
    # Prefer segments that are both long and close to the outer perimeter (avoids interior table rules).
    best_a1 = max(a_pos, key=lambda s: s[5] + 1.4 * abs(_signed_offset(s)))[:4]
    best_a2 = max(a_neg, key=lambda s: s[5] + 1.4 * abs(_signed_offset(s)))[:4]
    best_b1 = max(b_pos, key=lambda s: s[5] + 1.4 * abs(_signed_offset(s)))[:4]
    best_b2 = max(b_neg, key=lambda s: s[5] + 1.4 * abs(_signed_offset(s)))[:4]

    pts_raw = [
        _line_intersection(best_a1, best_b1),
        _line_intersection(best_a1, best_b2),
        _line_intersection(best_a2, best_b2),
        _line_intersection(best_a2, best_b1),
    ]
    if any(p is None for p in pts_raw):
        return []

    quad = np.array(pts_raw, dtype=np.float32)
    # Allow minor extrapolation near edges, reject wild off-canvas intersections.
    if np.any(quad[:, 0] < -img_w * 0.08) or np.any(quad[:, 0] > img_w * 1.08):
        return []
    if np.any(quad[:, 1] < -img_h * 0.08) or np.any(quad[:, 1] > img_h * 1.08):
        return []

    quad[:, 0] = np.clip(quad[:, 0], 0, img_w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, img_h - 1)

    score, area_ratio, is_valid = _score_quad_candidate(quad, img_w, img_h, grad_mag, rectangularity=0.95)
    if is_valid:
        candidates.append((score, area_ratio, order_points(quad), "Hough Line Intersection"))
    return candidates


def _refine_corners_subpix(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Snap quad vertices gently to nearby strong corners in grayscale."""
    try:
        pts = corners.reshape(-1, 1, 2).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.05)
        refined = cv2.cornerSubPix(gray, pts, (7, 7), (-1, -1), criteria).reshape(4, 2)
        # Keep refined corners only if each moved <= 6px (prevents drifting onto interior text).
        shifts = np.linalg.norm(refined - corners, axis=1)
        if float(np.max(shifts)) <= 6.0:
            return order_points(refined)
    except Exception:
        pass
    return corners


def _snap_quad_edges_to_gradients(
    grad_mag: np.ndarray,
    gray: np.ndarray,
    quad: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Refine predicted quad vertices by fitting lines along true strong paper boundary gradients."""
    ordered = order_points(quad)
    base_support = _edge_gradient_support(grad_mag, ordered)
    grad_thresh = max(18.0, float(np.percentile(grad_mag, 85)) * 0.45)
    search_rad = max(5, min(11, min(img_w, img_h) // 85))

    fitted_lines: list[tuple[float, float, float, float] | None] = []
    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        edge_vec = p2 - p1
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 20.0:
            fitted_lines.append(None)
            continue
        normal = np.array([-edge_vec[1], edge_vec[0]], dtype=np.float32) / edge_len
        pts_fit: list[tuple[float, float]] = []
        for t in np.linspace(0.14, 0.86, 24):
            base_pt = p1 * (1.0 - float(t)) + p2 * float(t)
            best_val = -1.0
            best_pt: tuple[float, float] | None = None
            for d in range(-search_rad, search_rad + 1):
                sx = int(round(float(base_pt[0] + normal[0] * d)))
                sy = int(round(float(base_pt[1] + normal[1] * d)))
                if 0 <= sx < img_w and 0 <= sy < img_h:
                    val = float(grad_mag[sy, sx])
                    if val > best_val:
                        best_val = val
                        best_pt = (float(sx), float(sy))
            if best_pt is not None and best_val >= grad_thresh:
                pts_fit.append(best_pt)

        if len(pts_fit) < 10:
            fitted_lines.append(None)
            continue
        vx, vy, x0, y0 = cv2.fitLine(np.asarray(pts_fit, dtype=np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        fitted_lines.append((float(x0 - vx * 500.0), float(y0 - vy * 500.0), float(x0 + vx * 500.0), float(y0 + vy * 500.0)))

    if all(ln is not None for ln in fitted_lines):
        # Intersect consecutive lines (top, right, bottom, left) -> corners [TL, TR, BR, BL]
        inter_pts: list[tuple[float, float] | None] = []
        for i in range(4):
            l_prev = fitted_lines[(i - 1) % 4]
            l_curr = fitted_lines[i]
            assert l_prev is not None and l_curr is not None
            inter_pts.append(_line_intersection(l_prev, l_curr))
        if all(pt is not None for pt in inter_pts):
            cand = order_points(np.asarray(inter_pts, dtype=np.float32))
            cand[:, 0] = np.clip(cand[:, 0], 0, img_w - 1)
            cand[:, 1] = np.clip(cand[:, 1], 0, img_h - 1)
            shifts = np.linalg.norm(cand - ordered, axis=1)
            orig_area = max(1.0, float(cv2.contourArea(ordered)))
            new_area = float(cv2.contourArea(cand))
            if (
                float(np.max(shifts)) <= 14.0
                and cv2.isContourConvex(cand.astype(np.int32))
                and new_area >= orig_area * 0.85
                and _edge_gradient_support(grad_mag, cand) >= base_support - 0.02
            ):
                return _refine_corners_subpix(gray, cand)

    return _refine_corners_subpix(gray, ordered)


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Compute Canny edges using image median intensity."""
    med = float(np.median(gray))
    lower = int(max(10, (1.0 - sigma) * med))
    upper = int(min(255, max(lower + 30, (1.0 + sigma) * med)))
    return cv2.Canny(gray, lower, upper)


def _draw_debug_overlay(bgr: np.ndarray, corners: np.ndarray, found: bool) -> np.ndarray:
    """Draw detected polygon and numbered corners onto a copy of the image."""
    overlay = bgr.copy()
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    color = (34, 197, 94) if found else (245, 158, 11)  # Green if found, Amber if fallback
    thickness = max(2, int(round(min(bgr.shape[:2]) / 220)))

    cv2.polylines(overlay, [pts], True, color, thickness, lineType=cv2.LINE_AA)
    labels = ["TL", "TR", "BR", "BL"]
    radius = max(6, thickness * 3)
    font_scale = max(0.5, min(bgr.shape[:2]) / 900.0)
    for idx, (x, y) in enumerate(corners):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(overlay, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), radius, (255, 255, 255), max(1, thickness // 2), lineType=cv2.LINE_AA)
        cv2.putText(
            overlay,
            labels[idx],
            (cx + radius + 4, cy + radius),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness // 2 + 1),
            cv2.LINE_AA,
        )
    return overlay


def _validate_docaligner_quad(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    grad_mag: np.ndarray,
) -> tuple[float, float, np.ndarray, bool]:
    """Validate DocAligner predicted 4 corners geometrically and compute confidence score."""
    if quad.shape != (4, 2):
        return 0.0, 0.0, quad, False

    ordered = order_points(quad)
    ordered[:, 0] = np.clip(ordered[:, 0], 0, img_w - 1)
    ordered[:, 1] = np.clip(ordered[:, 1], 0, img_h - 1)

    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(ordered))
    area_ratio = area / max(1.0, img_area)
    if area_ratio < 0.18 or area_ratio > 0.995:
        return 0.0, area_ratio, ordered, False

    if not cv2.isContourConvex(ordered.astype(np.int32)):
        return 0.0, area_ratio, ordered, False

    angles = _quad_angles_degrees(ordered)
    if min(angles) < 30.0 or max(angles) > 150.0:
        return 0.0, area_ratio, ordered, False

    edges = [float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])) for i in range(4)]
    if min(edges) < min(img_w, img_h) * 0.10:
        return 0.0, area_ratio, ordered, False

    opp1 = min(edges[0], edges[2]) / max(1.0, max(edges[0], edges[2]))
    opp2 = min(edges[1], edges[3]) / max(1.0, max(edges[1], edges[3]))
    if min(opp1, opp2) < 0.30:
        return 0.0, area_ratio, ordered, False

    edge_support = _edge_gradient_support(grad_mag, ordered)
    angle_quality = 1.0 - min(1.0, float(np.mean([abs(a - 90.0) for a in angles])) / 45.0)
    confidence = float(np.clip(0.70 + 0.18 * edge_support + 0.12 * angle_quality, 0.72, 0.98))
    return confidence, area_ratio, ordered, True


def detect_document_corners(
    bgr: np.ndarray,
    *,
    working_max_dim: int = 800,
    return_debug: bool = True,
    use_deep_learning: bool = True,
) -> DetectionResult:
    """Automatically detect a 4-corner document boundary using DocAligner ONNX + OpenCV cascade fallback."""
    if bgr is None or bgr.size == 0 or bgr.ndim < 2:
        raise InvalidEditParametersError(
            "Ảnh đầu vào không hợp lệ để phát hiện tài liệu.",
            details="Mảng ảnh rỗng hoặc thiếu chiều dữ liệu.",
        )

    orig_h, orig_w = bgr.shape[:2]
    scale = 1.0
    if max(orig_h, orig_w) > working_max_dim:
        scale = working_max_dim / float(max(orig_h, orig_w))
        work_w = max(32, int(round(orig_w * scale)))
        work_h = max(32, int(round(orig_h * scale)))
        work = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work = bgr.copy()
        work_h, work_w = work.shape[:2]

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # Check if image is almost uniform / blank before running edge detectors.
    if float(np.std(gray)) < 4.5:
        fallback = default_inset_corners(orig_w, orig_h)
        return DetectionResult(
            found=False,
            corners=fallback,
            confidence=0.0,
            strategy="none",
            area_ratio=0.0,
            message="Không thể phát hiện tài liệu: ảnh có độ tương phản quá thấp hoặc gần như đồng nhất.",
            warnings=[
                "Độ lệch chuẩn độ sáng quá thấp (< 4.5). Hãy chụp tài liệu dưới ánh sáng rõ hơn trên nền tương phản."
            ],
            debug_edges=np.zeros((work_h, work_w), dtype=np.uint8) if return_debug else None,
            debug_overlay=_draw_debug_overlay(bgr, fallback, False) if return_debug else None,
        )

    # Low-light boost before edge & gradient analysis so dark photos retain page boundaries.
    work_for_edges = work
    gray_for_edges = gray
    if float(np.mean(gray)) < 85.0:
        gamma = 0.55
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        work_for_edges = cv2.LUT(work, lut)
        gray_for_edges = cv2.cvtColor(work_for_edges, cv2.COLOR_BGR2GRAY)

    # Shared gradient magnitude map used to validate candidate contour edges.
    blurred_for_grad = cv2.GaussianBlur(gray_for_edges, (5, 5), 0)
    gx = cv2.Sobel(blurred_for_grad, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred_for_grad, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def _compute_edges_canny() -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray_for_edges)
        bilateral = cv2.bilateralFilter(enhanced_gray, d=9, sigmaColor=65, sigmaSpace=65)
        e = _auto_canny(bilateral)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        return cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=1)

    # Tier 1: DocAligner (lcnet100 ONNX) — run fast raw pass first; only run padded pass if needed.
    if use_deep_learning:
        dl_model = _get_docaligner_model()
        if dl_model is not None:
            try:
                dl_candidates: list[tuple[np.ndarray, str]] = []
                dl_poly = dl_model(work_for_edges)  # type: ignore[operator]
                if isinstance(dl_poly, np.ndarray):
                    if dl_poly.shape == (4, 2):
                        dl_candidates.append((dl_poly, "DocAligner (lcnet100 ONNX)"))
                    elif dl_poly.shape == (3, 2):
                        comp = _complete_3pt_quad(dl_poly, work_w, work_h)
                        if comp is not None:
                            dl_candidates.append((comp, "DocAligner (lcnet100 + 3-pt)"))

                def _score_dl_candidates(
                    candidates: list[tuple[np.ndarray, str]],
                    current_best: tuple[float, float, np.ndarray, str, float] | None,
                ) -> tuple[float, float, np.ndarray, str, float] | None:
                    for cand_poly, cand_strat in candidates:
                        dl_conf, dl_area, dl_ordered, dl_ok = _validate_docaligner_quad(
                            cand_poly, work_w, work_h, grad_mag
                        )
                        if not dl_ok:
                            continue
                        ext_ratio = _exterior_edge_ratio(grad_mag, dl_ordered)
                        if dl_area < 0.50 and ext_ratio > 0.35:
                            continue
                        cand_score = dl_conf + 0.45 * dl_area - 0.50 * ext_ratio
                        if current_best is None:
                            current_best = (dl_conf, dl_area, dl_ordered, cand_strat, ext_ratio)
                        else:
                            best_score_val = current_best[0] + 0.45 * current_best[1] - 0.50 * current_best[4]
                            if cand_score > best_score_val:
                                current_best = (dl_conf, dl_area, dl_ordered, cand_strat, ext_ratio)
                    return current_best

                best_dl = _score_dl_candidates(dl_candidates, None)

                # Run padded pass if raw pass missed, is borderline, touches frame borders, or leaves exterior text out.
                if (
                    best_dl is None
                    or best_dl[0] < 0.80
                    or (best_dl[1] < 0.78 and _touches_border_count(best_dl[2], work_w, work_h) >= 1)
                    or (best_dl[1] < 0.55 and best_dl[4] > 0.08)
                ):
                    pad_px = max(24, int(round(max(work_h, work_w) * 0.14)))
                    padded_work = cv2.copyMakeBorder(
                        work_for_edges, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=(36, 36, 36)
                    )
                    dl_pad = dl_model(padded_work)  # type: ignore[operator]
                    pad_candidates: list[tuple[np.ndarray, str]] = []
                    if isinstance(dl_pad, np.ndarray):
                        if dl_pad.shape == (4, 2):
                            pad_candidates.append((dl_pad - float(pad_px), "DocAligner (lcnet100 + Padded)"))
                        elif dl_pad.shape == (3, 2):
                            comp_p = _complete_3pt_quad(dl_pad - float(pad_px), work_w, work_h)
                            if comp_p is not None:
                                pad_candidates.append((comp_p, "DocAligner (lcnet100 + Padded 3-pt)"))

                    best_dl = _score_dl_candidates(pad_candidates, best_dl)

                if best_dl is not None:
                    dl_conf, dl_area, dl_ordered, dl_strat, _ = best_dl
                    snapped = _snap_quad_edges_to_gradients(grad_mag, blurred_for_grad, dl_ordered, work_w, work_h)
                    orig_corners = order_points(snapped / scale)
                    orig_corners[:, 0] = np.clip(orig_corners[:, 0], 0, orig_w - 1)
                    orig_corners[:, 1] = np.clip(orig_corners[:, 1], 0, orig_h - 1)
                    return DetectionResult(
                        found=True,
                        corners=orig_corners,
                        confidence=round(dl_conf, 3),
                        strategy=dl_strat,
                        area_ratio=round(dl_area, 3),
                        message=f"Đã phát hiện tài liệu ({dl_strat}, độ tin cậy {dl_conf * 100:.0f}%).",
                        warnings=[],
                        debug_edges=_compute_edges_canny() if return_debug else None,
                        debug_overlay=_draw_debug_overlay(bgr, orig_corners, True) if return_debug else None,
                    )
            except Exception:
                pass

    edges_canny = _compute_edges_canny()

    # Tier 2: Multi-strategy OpenCV cascade fallback
    all_candidates: list[tuple[float, float, np.ndarray, str]] = []

    # Strategy 1: CLAHE + Bilateral Filter + Auto Canny + Morphological Close
    all_candidates.extend(
        _extract_quads_from_binary(edges_canny, work_w, work_h, grad_mag, "CLAHE + Bilateral + Canny")
    )

    # Strategy 2: Illumination-normalized Otsu / Morphological background division
    bg_ksize = max(31, (min(work_h, work_w) // 10) | 1)
    bg_est = cv2.morphologyEx(
        gray_for_edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_ksize, bg_ksize))
    )
    norm_gray = np.clip(
        (gray_for_edges.astype(np.float32) / np.maximum(bg_est.astype(np.float32), 1.0)) * 255.0, 0, 255
    ).astype(np.uint8)
    blur_norm = cv2.GaussianBlur(norm_gray, (5, 5), 0)
    _, otsu_bin = cv2.threshold(blur_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_bin = cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    otsu_bin = cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    all_candidates.extend(
        _extract_quads_from_binary(otsu_bin, work_w, work_h, grad_mag, "Shadow-Normalized Otsu", external_only=True)
    )

    # Strategy 3: Multi-channel (LAB L + Saturation + Value) Canny fusion
    lab = cv2.cvtColor(work_for_edges, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(work_for_edges, cv2.COLOR_BGR2HSV)
    fused_edges = np.zeros((work_h, work_w), dtype=np.uint8)
    for ch in (lab[:, :, 0], lab[:, :, 1], lab[:, :, 2], hsv[:, :, 1]):
        ch_blur = cv2.GaussianBlur(ch, (5, 5), 0)
        ch_edge = cv2.Canny(ch_blur, 35, 115)
        fused_edges = cv2.bitwise_or(fused_edges, ch_edge)
    fused_edges = cv2.morphologyEx(fused_edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    all_candidates.extend(
        _extract_quads_from_binary(fused_edges, work_w, work_h, grad_mag, "Multi-Channel LAB/HSV Canny")
    )

    # Strategy 4: Adaptive threshold on blurred gray
    adaptive = cv2.adaptiveThreshold(
        blurred_for_grad, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5
    )
    adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    all_candidates.extend(
        _extract_quads_from_binary(adaptive, work_w, work_h, grad_mag, "Adaptive Threshold", external_only=True)
    )

    # Strategy 5: Outer-border LAB color contrast segmentation
    border_strip = max(4, min(work_h, work_w) // 24)
    border_pixels = np.concatenate(
        [
            lab[:border_strip, :, :].reshape(-1, 3),
            lab[-border_strip:, :, :].reshape(-1, 3),
            lab[:, :border_strip, :].reshape(-1, 3),
            lab[:, -border_strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels.astype(np.float32), axis=0)
    lab_dist = np.linalg.norm(lab.astype(np.float32) - bg_lab[None, None, :], axis=2)
    lab_dist_u8 = np.clip(lab_dist * (255.0 / max(1.0, float(np.percentile(lab_dist, 98)))), 0, 255).astype(
        np.uint8
    )
    lab_blur = cv2.GaussianBlur(lab_dist_u8, (7, 7), 0)
    _, lab_bin = cv2.threshold(lab_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lab_bin = cv2.morphologyEx(lab_bin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    all_candidates.extend(
        _extract_quads_from_binary(lab_bin, work_w, work_h, grad_mag, "Border-LAB Contrast", external_only=True)
    )

    # Strategy 6: Hough line intersection (handles occluded corners or broken Canny edges)
    all_candidates.extend(_fit_quad_from_hough_lines(fused_edges, work_w, work_h, grad_mag))

    # Close-up / open-book full-page safeguard: if most borders & interior show bright paper with sharp text
    # and no full-document closed polygon was found, keep the main page (trimming any dark book-spine gutter/edge).
    best_cand = max(all_candidates, key=lambda item: item[0]) if all_candidates else None
    border_edges = (
        gray[:border_strip, :],
        gray[-border_strip:, :],
        gray[:, :border_strip],
        gray[:, -border_strip:],
    )
    border_medians = [float(np.median(edge)) for edge in border_edges]
    pooled_border_median = float(np.median(np.concatenate([edge.ravel() for edge in border_edges])))
    bright_border_count = sum(med >= 140.0 for med in border_medians)
    is_closeup_paper = (
        (pooled_border_median >= 135.0 or bright_border_count >= 2)
        and float(np.percentile(gray, 70)) >= 145.0
        and float(np.std(gray)) >= 16.0
        and float(np.percentile(grad_mag, 90)) >= 28.0
    )
    if is_closeup_paper and (best_cand is None or (best_cand[1] < 0.45 and best_cand[0] < 0.65)):
        body_luma = float(np.percentile(gray, 75))
        k_c = max(5, (work_w // 60) | 1)
        col_mean = np.convolve(np.mean(gray, axis=0), np.ones(k_c) / k_c, mode="same")
        x0 = max(2, int(round(work_w * 0.008)))
        x1 = work_w - 1 - x0
        y0 = max(2, int(round(work_h * 0.008)))
        y1 = work_h - 1 - y0

        # Trim past a left book-spine dark valley or dark left desk margin if clearly present.
        left_lim = max(x0 + 1, int(round(work_w * 0.32)))
        left_slice = col_mean[int(round(work_w * 0.04)) : left_lim]
        if left_slice.size > 0 and float(np.min(left_slice)) < min(115.0, 0.58 * body_luma):
            valley_x = int(round(work_w * 0.04)) + int(np.argmin(left_slice))
            post = np.where(col_mean[valley_x : int(round(work_w * 0.45))] >= 0.72 * body_luma)[0]
            if post.size > 0:
                x0 = max(x0, valley_x + int(post[0]))
        elif float(col_mean[0]) < 0.60 * body_luma:
            post = np.where(col_mean[: int(round(work_w * 0.30))] >= 0.72 * body_luma)[0]
            if post.size > 0:
                x0 = max(x0, int(post[0]))

        # Trim past a right book-spine dark valley or dark right desk margin if clearly present.
        right_start = int(round(work_w * 0.68))
        right_slice = col_mean[right_start : int(round(work_w * 0.96))]
        if right_slice.size > 0 and float(np.min(right_slice)) < min(115.0, 0.58 * body_luma):
            valley_x = right_start + int(np.argmin(right_slice))
            pre = np.where(col_mean[int(round(work_w * 0.55)) : valley_x] >= 0.72 * body_luma)[0]
            if pre.size > 0:
                x1 = min(x1, int(round(work_w * 0.55)) + int(pre[-1]))
        elif float(col_mean[-1]) < 0.65 * body_luma:
            pre = np.where(col_mean[int(round(work_w * 0.68)) :] >= 0.72 * body_luma)[0]
            if pre.size > 0:
                x1 = min(x1, int(round(work_w * 0.68)) + int(pre[-1]))

        if ((x1 - x0) * (y1 - y0)) / max(1.0, float(work_w * work_h)) >= 0.50:
            closeup_work = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
            full_corners = order_points(closeup_work / scale)
            full_corners[:, 0] = np.clip(full_corners[:, 0], 0, orig_w - 1)
            full_corners[:, 1] = np.clip(full_corners[:, 1], 0, orig_h - 1)
            area_r = float((x1 - x0) * (y1 - y0)) / max(1.0, float(work_w * work_h))
        else:
            full_corners = default_inset_corners(orig_w, orig_h, margin_ratio=0.008)
            area_r = 0.968

        return DetectionResult(
            found=True,
            corners=full_corners,
            confidence=0.76,
            strategy="Full-Page Close-up",
            area_ratio=round(area_r, 3),
            message="Tài liệu chụp cận toàn trang — tự động căn khung theo mép trang giấy chính.",
            warnings=[],
            debug_edges=edges_canny if return_debug else None,
            debug_overlay=_draw_debug_overlay(bgr, full_corners, True) if return_debug else None,
        )

    filtered_candidates: list[tuple[float, float, np.ndarray, str]] = []
    for cand_item in all_candidates:
        c_quad = cand_item[2]
        m_in = np.zeros((work_h, work_w), dtype=np.uint8)
        cv2.fillPoly(m_in, [np.round(c_quad).astype(np.int32)], 255)
        m_er = cv2.erode(m_in, np.ones((11, 11), np.uint8), iterations=1)
        m_dil = cv2.dilate(m_in, np.ones((19, 19), np.uint8), iterations=1)
        m_out = cv2.subtract(m_dil, cv2.dilate(m_in, np.ones((5, 5), np.uint8)))
        in_pts, out_pts = m_er > 0, m_out > 0
        if in_pts.any() and out_pts.any():
            med_diff = abs(float(np.median(gray_for_edges[in_pts])) - float(np.median(gray_for_edges[out_pts])))
            color_diff = float(
                np.linalg.norm(
                    np.median(work_for_edges[in_pts], axis=0) - np.median(work_for_edges[out_pts], axis=0)
                )
            )
            ink_frac = float(np.mean(grad_mag[in_pts] >= 55.0))
            if (med_diff < 22.0 and ink_frac < 0.035) or (med_diff < 8.0 and color_diff < 12.0):
                continue
        filtered_candidates.append(cand_item)
    all_candidates = filtered_candidates

    if not all_candidates:
        fallback = default_inset_corners(orig_w, orig_h)
        return DetectionResult(
            found=False,
            corners=fallback,
            confidence=0.0,
            strategy="fallback_inset",
            area_ratio=0.85,
            message="Không phát hiện được đường viền 4 cạnh của tài liệu.",
            warnings=[
                "Các cạnh tài liệu không đủ rõ hoặc bị che khuất/lẫn với nền.",
                "Đã đặt khung chọn dự phòng; bạn có thể kéo chỉnh 4 góc thủ công trên ảnh.",
            ],
            debug_edges=edges_canny if return_debug else None,
            debug_overlay=_draw_debug_overlay(bgr, fallback, False) if return_debug else None,
        )

    best_score, best_area_ratio, best_quad_work, best_strategy = max(all_candidates, key=lambda item: item[0])
    refined_work = _snap_quad_edges_to_gradients(grad_mag, blurred_for_grad, best_quad_work, work_w, work_h)
    orig_corners = order_points(refined_work / scale)
    orig_corners[:, 0] = np.clip(orig_corners[:, 0], 0, orig_w - 1)
    orig_corners[:, 1] = np.clip(orig_corners[:, 1], 0, orig_h - 1)

    warnings: list[str] = []
    if best_score < 0.55:
        warnings.append(
            "Độ tin cậy phát hiện ở mức trung bình — hãy kiểm tra lại 4 góc trước khi cắt."
        )

    return DetectionResult(
        found=True,
        corners=orig_corners,
        confidence=round(best_score, 3),
        strategy=best_strategy,
        area_ratio=round(best_area_ratio, 3),
        message=f"Đã phát hiện tài liệu ({best_strategy}, độ tin cậy {best_score * 100:.0f}%).",
        warnings=warnings,
        debug_edges=edges_canny if return_debug else None,
        debug_overlay=_draw_debug_overlay(bgr, orig_corners, True) if return_debug else None,
    )


def _estimate_perspective_aspect_dims(
    rect: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[int, int]:
    """Recover upright document (width, height) accounting for steep keystone foreshortening (White/Zhang)."""
    tl, tr, br, bl = rect
    w_bot = float(np.linalg.norm(br - bl))
    w_top = float(np.linalg.norm(tr - tl))
    h_right = float(np.linalg.norm(tr - br))
    h_left = float(np.linalg.norm(tl - bl))

    raw_w = max(1.0, max(w_bot, w_top))
    raw_h = max(1.0, max(h_right, h_left))

    # Only compensate foreshortening when perspective keystone asymmetry is noticeable.
    w_sym = min(w_top, w_bot) / max(1.0, max(w_top, w_bot))
    h_sym = min(h_left, h_right) / max(1.0, max(h_left, h_right))
    if min(w_sym, h_sym) >= 0.90:
        return int(round(raw_w)), int(round(raw_h))

    # Camera principal point estimate at image center; homogeneous corners (u - cx, v - cy, 1).
    # Zhang & He (2007) convention: m1=TL, m2=TR (width edge), m3=BL (height edge), m4=BR (opposite diagonal).
    u0, v0 = img_w * 0.5, img_h * 0.5
    m1 = np.array([float(tl[0] - u0), float(tl[1] - v0), 1.0], dtype=np.float64)
    m2 = np.array([float(tr[0] - u0), float(tr[1] - v0), 1.0], dtype=np.float64)
    m3 = np.array([float(bl[0] - u0), float(bl[1] - v0), 1.0], dtype=np.float64)
    m4 = np.array([float(br[0] - u0), float(br[1] - v0), 1.0], dtype=np.float64)

    try:
        k2 = float(np.dot(np.cross(m1, m4), m3) / (np.dot(np.cross(m2, m4), m3) + 1e-9))
        k3 = float(np.dot(np.cross(m1, m4), m2) / (np.dot(np.cross(m3, m4), m2) + 1e-9))

        n2 = k2 * m2 - m1
        n3 = k3 * m3 - m1

        denom_f = -(n2[0] * n3[0] + n2[1] * n3[1])
        f_sq = float(max(img_w, img_h) * 1.05) ** 2
        if abs(n2[2] * n3[2]) > 1e-8:
            solved_f_sq = denom_f / (n2[2] * n3[2])
            if 100.0 <= solved_f_sq <= float(max(img_w, img_h) * 8) ** 2:
                f_sq = solved_f_sq
        ratio_sq = (
            (n2[0] ** 2 + n2[1] ** 2 + f_sq * (n2[2] ** 2))
            / max(1e-9, n3[0] ** 2 + n3[1] ** 2 + f_sq * (n3[2] ** 2))
        )
        if ratio_sq > 0.0:
            est_wh = float(np.sqrt(ratio_sq))  # width / height
            raw_wh = raw_w / raw_h
            est_wh = float(np.clip(est_wh, raw_wh * 0.50, raw_wh * 1.80))
            if est_wh < 1.0:
                return int(round(raw_h * est_wh)), int(round(raw_h))
            return int(round(raw_w)), int(round(raw_w / est_wh))
    except Exception:
        pass

    return int(round(raw_w)), int(round(raw_h))


def four_point_transform(bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp a 4-corner quadrilateral region of an image into a top-down rectangle."""
    if bgr is None or bgr.size == 0:
        raise InvalidEditParametersError("Không thể cắt phối cảnh vì ảnh đầu vào trống.")

    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2):
        raise InvalidEditParametersError(
            "Tọa độ 4 góc không hợp lệ.",
            details=f"Cần mảng kích thước (4, 2), nhận được {pts.shape}.",
        )

    rect = order_points(pts)
    max_width, max_height = _estimate_perspective_aspect_dims(rect, bgr.shape[1], bgr.shape[0])

    if max_width < 20 or max_height < 20:
        raise DocumentNotFoundError(
            "Vùng tài liệu sau khi cắt quá nhỏ.",
            details=f"Kích thước tính toán: {max_width}x{max_height}px (tối thiểu 20x20px).",
            suggestion="Mở rộng khoảng cách giữa 4 góc trên ảnh gốc.",
        )

    quad_area = float(cv2.contourArea(rect))
    if quad_area < 400.0 or (max(max_width, max_height) / max(1, min(max_width, max_height))) > 25.0:
        raise InvalidEditParametersError(
            "4 điểm góc tạo thành vùng chọn bị méo hoặc thẳng hàng.",
            details=f"Diện tích vùng chọn: {quad_area:.0f}px², kích thước: {max_width}x{max_height}px.",
            suggestion="Hãy kéo tách 4 điểm góc thành hình tứ giác rõ ràng bao quanh trang tài liệu.",
        )

    # Cap output dimensions to keep downstream editing, OCR, and PDF fast & safe.
    max_warp_dim = 2600
    if max(max_width, max_height) > max_warp_dim:
        scale = max_warp_dim / float(max(max_width, max_height))
        max_width = max(20, int(round(max_width * scale)))
        max_height = max(20, int(round(max_height * scale)))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        bgr,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped
