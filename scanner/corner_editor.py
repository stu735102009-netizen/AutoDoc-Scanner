"""Interactive 4-corner polygon selector using Streamlit Custom Components v2 (CCv2)."""

from __future__ import annotations

import base64
from typing import Callable

import cv2
import numpy as np
import streamlit as st

from scanner.detector import order_points

_CORNER_HTML = """
<div class="scanner-wrap">
  <div class="scanner-toolbar">
    <span class="scanner-hint">Kéo 4 điểm góc (TL, TR, BR, BL) để chỉnh vùng tài liệu</span>
    <span class="scanner-coords" id="coordsText"></span>
  </div>
  <div class="canvas-holder">
    <canvas id="cornerCanvas"></canvas>
  </div>
</div>
"""

_CORNER_CSS = """
.scanner-wrap {
  font-family: var(--st-font, system-ui, sans-serif);
  color: var(--st-text-color, #111827);
  background: var(--st-secondary-background-color, #f4f6fa);
  border: 1px solid var(--st-border-color, #d1d5db);
  border-radius: var(--st-base-radius, 8px);
  padding: 8px;
  user-select: none;
}
.scanner-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  margin-bottom: 6px;
  flex-wrap: wrap;
}
.scanner-hint {
  opacity: 0.85;
}
.scanner-coords {
  font-family: var(--st-code-font, monospace);
  font-size: 11px;
  opacity: 0.75;
}
.canvas-holder {
  display: flex;
  justify-content: center;
  align-items: center;
  width: 100%;
  overflow: hidden;
}
#cornerCanvas {
  max-width: 100%;
  height: auto;
  display: block;
  border-radius: 4px;
  touch-action: none;
  cursor: crosshair;
}
"""

_CORNER_JS = """
const instances = new WeakMap();

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const canvas = parentElement.querySelector("#cornerCanvas");
  const coordsText = parentElement.querySelector("#coordsText");
  if (!canvas) return;

  let state = instances.get(parentElement);
  if (!state) {
    state = {
      img: new Image(),
      imageUrl: "",
      corners: [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
      draggingIdx: -1,
      hoverIdx: -1,
      found: true,
      imgW: 1,
      imgH: 1,
    };
    instances.set(parentElement, state);
  }

  const labels = ["TL", "TR", "BR", "BL"];

  function draw() {
    const ctx = canvas.getContext("2d");
    if (!ctx || !state.img.complete || state.img.naturalWidth === 0) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(state.img, 0, 0, w, h);

    const pts = state.corners.map(([nx, ny]) => [nx * w, ny * h]);

    // Dim outside polygon gently
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.36)";
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 3; i >= 0; i--) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
    ctx.closePath();
    ctx.fill("evenodd");
    ctx.restore();

    const host = parentElement.host ?? parentElement;
    const primaryCss = getComputedStyle(host).getPropertyValue("--st-primary-color").trim() || "#db2777";
    const strokeColor = state.found ? primaryCss : "#f59e0b";
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.stroke();

    pts.forEach(([px, py], idx) => {
      const active = idx === state.draggingIdx || idx === state.hoverIdx;
      const r = active ? 11 : 8;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#be185d" : strokeColor;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      ctx.font = "bold 11px sans-serif";
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "rgba(0,0,0,0.65)";
      ctx.lineWidth = 3;
      const lx = Math.min(w - 22, Math.max(4, px + 10));
      const ly = Math.min(h - 6, Math.max(14, py - 8));
      ctx.strokeText(labels[idx], lx, ly);
      ctx.fillText(labels[idx], lx, ly);
    });

    if (coordsText) {
      const activeIdx = state.draggingIdx >= 0 ? state.draggingIdx : state.hoverIdx;
      if (activeIdx >= 0) {
        const [nx, ny] = state.corners[activeIdx];
        coordsText.textContent = `${labels[activeIdx]}: (${Math.round(nx * state.imgW)}, ${Math.round(ny * state.imgH)})`;
      } else {
        coordsText.textContent = `${state.imgW} × ${state.imgH} px`;
      }
    }
  }

  function getNormalizedPointer(e) {
    const rect = canvas.getBoundingClientRect();
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / Math.max(1, rect.height)));
    return [nx, ny];
  }

  function findNearestCorner(e) {
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    let best = -1;
    let bestDist = 24;
    state.corners.forEach(([nx, ny], idx) => {
      const cx = nx * rect.width;
      const cy = ny * rect.height;
      const d = Math.hypot(px - cx, py - cy);
      if (d < bestDist) {
        bestDist = d;
        best = idx;
      }
    });
    return best;
  }

  canvas.onpointerdown = (e) => {
    const idx = findNearestCorner(e);
    if (idx >= 0) {
      state.draggingIdx = idx;
      canvas.setPointerCapture(e.pointerId);
      draw();
    }
  };

  canvas.onpointermove = (e) => {
    if (state.draggingIdx >= 0) {
      state.corners[state.draggingIdx] = getNormalizedPointer(e);
      draw();
    } else {
      const hIdx = findNearestCorner(e);
      if (hIdx !== state.hoverIdx) {
        state.hoverIdx = hIdx;
        canvas.style.cursor = hIdx >= 0 ? "grab" : "crosshair";
        draw();
      }
    }
  };

  function commitDrag(e) {
    if (state.draggingIdx >= 0) {
      state.draggingIdx = -1;
      if (e && canvas.hasPointerCapture && canvas.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
      draw();
      setStateValue(
        "corners",
        state.corners.map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))])
      );
    }
  }

  canvas.onpointerup = commitDrag;
  canvas.onpointercancel = commitDrag;

  // Hydrate from Python data
  state.found = Boolean(data?.found ?? true);
  state.imgW = Number(data?.imgWidth ?? 1);
  state.imgH = Number(data?.imgHeight ?? 1);

  if (Array.isArray(data?.corners) && data.corners.length === 4 && state.draggingIdx < 0) {
    state.corners = data.corners.map(([x, y]) => [Number(x), Number(y)]);
  }

  const nextUrl = data?.imageDataUrl ?? "";
  if (nextUrl && state.imageUrl !== nextUrl) {
    state.imageUrl = nextUrl;
    state.img.onload = () => {
      const maxDisplayW = 720;
      const ratio = Math.min(1, maxDisplayW / Math.max(1, state.img.naturalWidth));
      canvas.width = Math.max(120, Math.round(state.img.naturalWidth * ratio));
      canvas.height = Math.max(120, Math.round(state.img.naturalHeight * ratio));
      draw();
    };
    state.img.src = nextUrl;
  } else {
    draw();
  }

  return () => {
    canvas.onpointerdown = null;
    canvas.onpointermove = null;
    canvas.onpointerup = null;
    canvas.onpointercancel = null;
    instances.delete(parentElement);
  };
}
"""

_CORNER_COMPONENT = st.components.v2.component(
    "document_corner_editor",
    html=_CORNER_HTML,
    css=_CORNER_CSS,
    js=_CORNER_JS,
)


@st.cache_data(max_entries=12, show_spinner=False)
def _cached_preview_data_url(cache_key: str, _bgr: np.ndarray, max_dim: int = 900) -> str:
    """Create and cache a lightweight JPEG data URL for smooth interactive canvas rendering."""
    h, w = _bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        preview = cv2.resize(
            _bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        preview = _bgr
    ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _encode_preview_data_url(bgr: np.ndarray, max_dim: int = 900) -> str:
    """Return cached JPEG data URL keyed by fast subsampled pixel fingerprint."""
    import hashlib

    h, w = bgr.shape[:2]
    sample = np.ascontiguousarray(bgr[::8, ::8]).tobytes()
    fp = f"{w}x{h}:{hashlib.blake2b(sample, digest_size=8).hexdigest()}"
    return _cached_preview_data_url(fp, bgr, max_dim=max_dim)


def corner_editor(
    bgr: np.ndarray,
    corners_px: np.ndarray,
    *,
    found: bool = True,
    key: str = "corner_editor",
    on_corners_change: Callable[[], None] | None = None,
) -> np.ndarray:
    """Render an interactive 4-corner canvas selector and return ordered pixel corners (4, 2)."""
    h, w = bgr.shape[:2]
    norm_initial = [
        [float(np.clip(x / max(1, w), 0.0, 1.0)), float(np.clip(y / max(1, h), 0.0, 1.0))]
        for x, y in order_points(corners_px)
    ]

    comp_state = st.session_state.get(key, {})
    if isinstance(comp_state, dict) and isinstance(comp_state.get("corners"), list) and len(comp_state["corners"]) == 4:
        norm_current = comp_state["corners"]
    else:
        norm_current = norm_initial

    result = _CORNER_COMPONENT(
        key=key,
        data={
            "imageDataUrl": _encode_preview_data_url(bgr),
            "corners": norm_current,
            "found": found,
            "imgWidth": int(w),
            "imgHeight": int(h),
        },
        on_corners_change=on_corners_change or (lambda: None),
    )

    returned_norm = getattr(result, "corners", None) or norm_current
    px_pts = np.array(
        [[float(nx) * w, float(ny) * h] for nx, ny in returned_norm],
        dtype=np.float32,
    )
    px_pts[:, 0] = np.clip(px_pts[:, 0], 0, max(0, w - 1))
    px_pts[:, 1] = np.clip(px_pts[:, 1], 0, max(0, h - 1))
    return order_points(px_pts)
