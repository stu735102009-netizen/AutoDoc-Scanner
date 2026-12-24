"""Streamlined, user-friendly Document Scanner studio: auto-detect, edit, OCR, and PDF export."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from scanner.corner_editor import corner_editor
from scanner.detector import (
    DetectionResult,
    default_inset_corners,
    detect_document_corners,
    four_point_transform,
    order_points,
)
from scanner.editor import (
    SCAN_MODE_LABELS,
    EditConfig,
    ScanMode,
    apply_edit_pipeline,
    estimate_skew_angle,
)
from scanner.exceptions import DocumentScanError, ErrorReport
from scanner.image_io import SUPPORTED_EXTENSIONS, bgr_to_rgb, encode_image_bytes, load_image_from_bytes
from scanner.logging_utils import get_scanner_logger
from scanner.ocr_engine import (
    OCR_MODE_LABELS,
    OCRLine,
    OCRMode,
    OCRResult,
    analyze_text_lines,
    get_available_languages,
    run_ocr,
)
from scanner.pdf_exporter import PageSizeMode, PDFExportReport, export_images_to_pdf
from scanner.samples import generate_sample_cases
from scanner.storage import save_scanned_document
from scanner.text_refiner import refine_ocr_text
from scanner.translator import SOURCE_LANGUAGES, TARGET_LANGUAGES, translate_text

logger = get_scanner_logger(__name__)


def _show_error(err: DocumentScanError) -> None:
    """Log error and display a clear, actionable alert."""
    report: ErrorReport = err.to_report()
    logger.warning(report.format_text())
    st.error(
        f"{report.details}\n\n**Cách khắc phục:** {report.suggestion}" if report.details else report.suggestion,
        title=report.title,
        icon=":material/error:",
    )


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_samples():
    return generate_sample_cases()


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_load_and_detect(image_bytes: bytes, filename: str):
    loaded = load_image_from_bytes(image_bytes, filename)
    detection = detect_document_corners(loaded.bgr, return_debug=False)
    return loaded, detection


@st.cache_data(max_entries=12, show_spinner=False)
def _cached_edit_pipeline(
    source_sig: str,
    _source_bgr: np.ndarray,
    corners_key: tuple[tuple[float, float], ...],
    cfg_key: tuple[int, float, float, float, float, float, int, float, float, str, bool],
) -> np.ndarray:
    corners_arr = np.asarray(corners_key, dtype=np.float32)
    warped_bgr = four_point_transform(_source_bgr, corners_arr)
    edit_cfg = EditConfig(
        rotate_90_steps=cfg_key[0],
        fine_angle_deg=cfg_key[1],
        crop_top_pct=cfg_key[2],
        crop_bottom_pct=cfg_key[3],
        crop_left_pct=cfg_key[4],
        crop_right_pct=cfg_key[5],
        brightness=cfg_key[6],
        contrast=cfg_key[7],
        sharpness=cfg_key[8],
        scan_mode=cfg_key[9],  # type: ignore[arg-type]
        flatten_wrinkles=cfg_key[10],
    )
    return apply_edit_pipeline(warped_bgr, edit_cfg)


@st.cache_data(max_entries=12, show_spinner=False)
def _cached_preview_bytes(edit_key: str, _bgr: np.ndarray, max_dim: int = 1150) -> bytes:
    import cv2

    h, w = _bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        view = cv2.resize(
            _bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        view = _bgr
    return encode_image_bytes(view, ".jpg", quality=88)


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_png_download_bytes(edit_key: str, _bgr: np.ndarray) -> bytes:
    return encode_image_bytes(_bgr, ".png")


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_run_ocr(
    edit_key: str,
    _target_bgr: np.ndarray,
    lang: str,
    enhance: bool,
    auto_orient: bool,
    tess_path: str | None,
    ocr_mode: OCRMode,
    auto_refine: bool = True,
) -> OCRResult:
    return run_ocr(
        _target_bgr,
        lang=lang,
        enhance=enhance,
        auto_orient=auto_orient,
        ocr_mode=ocr_mode,
        tesseract_path=tess_path,
        draw_boxes=True,
        auto_refine=auto_refine,
    )


@st.cache_data(ttl=60, show_spinner=False)
def _cached_ocr_languages(tess_override: str | None) -> tuple[list[str], DocumentScanError | None]:
    try:
        return get_available_languages(tess_override), None
    except DocumentScanError as err:
        return [], err


def _ensure_scan_state() -> None:
    defaults: dict[str, object] = {
        "scan_source_sig": "",
        "scan_corners": None,
        "scan_detection": None,
        "scan_loaded": None,
        "scan_ocr_result": None,
        "scan_ocr_text_edit": "",
        "scan_translated_text": "",
        "scan_translation_info": "",
        "scan_rotate_90": 0,
        "scan_fine_angle": 0.0,
        "scan_crop_top": 0.0,
        "scan_crop_bottom": 0.0,
        "scan_crop_left": 0.0,
        "scan_crop_right": 0.0,
        "scan_brightness": 0,
        "scan_contrast": 1.0,
        "scan_sharpness": 0.35,
        "scan_flatten_wrinkles": True,
        "scan_mode": "enhance_color",
        "ocr_mode": "auto",
        "studio_step": "1. Cắt & Xoay",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_edits() -> None:
    st.session_state.scan_rotate_90 = 0
    st.session_state.scan_fine_angle = 0.0
    st.session_state.scan_crop_top = 0.0
    st.session_state.scan_crop_bottom = 0.0
    st.session_state.scan_crop_left = 0.0
    st.session_state.scan_crop_right = 0.0
    st.session_state.scan_brightness = 0
    st.session_state.scan_contrast = 1.0
    st.session_state.scan_sharpness = 0.35
    st.session_state.scan_flatten_wrinkles = True
    st.session_state.scan_mode = "enhance_color"


def _set_corner_state_for_component(editor_key: str, corners_px: np.ndarray, img_w: int, img_h: int) -> None:
    norm = [
        [round(float(np.clip(x / max(1, img_w), 0.0, 1.0)), 4), round(float(np.clip(y / max(1, img_h), 0.0, 1.0)), 4)]
        for x, y in order_points(corners_px)
    ]
    st.session_state[editor_key] = {"corners": norm}


def _run_ocr_and_store(
    target_bgr: np.ndarray,
    lang: str,
    enhance: bool,
    auto_orient: bool,
    tess_path: str | None,
    ocr_mode: OCRMode = "standard",
    edit_key: str = "",
    auto_refine: bool = True,
) -> bool:
    try:
        cache_sig = edit_key or f"{target_bgr.shape}:{hashlib.blake2b(np.ascontiguousarray(target_bgr[::8, ::8]).tobytes(), digest_size=8).hexdigest()}"
        ocr_res: OCRResult = _cached_run_ocr(
            cache_sig,
            target_bgr,
            lang=lang,
            enhance=enhance,
            auto_orient=auto_orient,
            tess_path=tess_path,
            ocr_mode=ocr_mode,
            auto_refine=auto_refine,
        )
        st.session_state.scan_ocr_result = ocr_res
        st.session_state.scan_ocr_text_edit = ocr_res.text
        return True
    except DocumentScanError as err:
        _show_error(err)
        return False


_ensure_scan_state()

# ---------------------------------------------------------------------------
# 1. Compact Input Source Bar
# ---------------------------------------------------------------------------
with st.container(border=True):
    top_left, top_right = st.columns([1.4, 2.6], vertical_alignment="center")
    with top_left:
        source_mode = st.segmented_control(
            "Nguồn ảnh",
            options=["Tải ảnh lên", "Chụp camera", "Ảnh mẫu"],
            default="Tải ảnh lên",
            key="input_source_mode",
        )
        if source_mode is None:
            source_mode = "Tải ảnh lên"

    active_bytes: bytes | None = None
    active_filename: str = "document.png"
    uploaded_batch: list[tuple[str, bytes]] = []

    with top_right:
        if source_mode == "Tải ảnh lên":
            allowed_exts = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]
            files = st.file_uploader(
                "Chọn ảnh tài liệu (JPG, PNG, HEIC, TIFF, WebP, BMP)",
                type=allowed_exts,
                accept_multiple_files=True,
                key="doc_uploader",
            )
            if files:
                uploaded_batch = [(f.name, f.getvalue()) for f in files]
                if len(uploaded_batch) == 1:
                    active_filename, active_bytes = uploaded_batch[0]
                else:
                    c_pick, c_batch = st.columns([2, 1], vertical_alignment="bottom")
                    with c_pick:
                        idx = st.selectbox(
                            "Đang chọn ảnh",
                            options=list(range(len(uploaded_batch))),
                            format_func=lambda i: f"Ảnh {i + 1}/{len(uploaded_batch)}: {uploaded_batch[i][0]}",
                            key="active_upload_idx",
                        )
                        active_filename, active_bytes = uploaded_batch[idx]
                    with c_batch:
                        if st.button(
                            "Quét tất cả vào PDF",
                            icon=":material/auto_fix_high:",
                            width="stretch",
                            key="batch_scan_btn",
                        ):
                            added_count = 0
                            for fname, raw_bytes in uploaded_batch:
                                try:
                                    l_img, d_res = _cached_load_and_detect(raw_bytes, fname)
                                    warped = four_point_transform(l_img.bgr, d_res.corners)
                                    edited = apply_edit_pipeline(
                                        warped,
                                        EditConfig(scan_mode=st.session_state.scan_mode),
                                    )
                                    st.session_state.pdf_queue.append(
                                        {
                                            "id": str(uuid.uuid4())[:8],
                                            "name": Path(fname).stem,
                                            "bgr": edited,
                                            "ocr_result": None,
                                        }
                                    )
                                    added_count += 1
                                except DocumentScanError as err:
                                    _show_error(err)
                            if added_count:
                                st.toast(f"Đã thêm {added_count} trang vào bộ PDF.", icon=":material/check_circle:")

        elif source_mode == "Chụp camera":
            cam_file = st.camera_input("Chụp trực tiếp từ webcam", key="doc_camera")
            if cam_file is not None:
                active_filename = cam_file.name or "camera_capture.jpg"
                active_bytes = cam_file.getvalue()

        else:
            samples = _cached_samples()
            selected_sample = st.selectbox(
                "Chọn ảnh mẫu kiểm thử nhanh",
                options=samples,
                format_func=lambda s: s.label,
                key="sample_selector",
            )
            if selected_sample is not None:
                st.caption(selected_sample.description)
                active_filename = selected_sample.filename
                active_bytes = selected_sample.image_bytes

if active_bytes is None:
    st.info(
        "Hãy kéo thả ảnh tài liệu vào ô phía trên, chụp bằng camera hoặc chuyển sang tab **Ảnh mẫu** để dùng thử ngay.",
        title="Sẵn sàng quét tài liệu",
        icon=":material/upload_file:",
    )
    st.stop()

# ---------------------------------------------------------------------------
# 2. Load & Auto-Detect Document
# ---------------------------------------------------------------------------
sig = hashlib.sha256(active_bytes).hexdigest()[:16] + f":{active_filename}"
CORNER_EDITOR_KEY = f"corners_{sig[:10]}"

if st.session_state.scan_source_sig != sig:
    try:
        loaded_img, det_res = _cached_load_and_detect(active_bytes, active_filename)
        st.session_state.scan_source_sig = sig
        st.session_state.scan_loaded = loaded_img
        st.session_state.scan_detection = det_res
        st.session_state.scan_corners = det_res.corners.copy()
        st.session_state.scan_ocr_result = None
        st.session_state.scan_ocr_text_edit = ""
        st.session_state.scan_translated_text = ""
        st.session_state.scan_translation_info = ""
        _reset_edits()
        _set_corner_state_for_component(
            CORNER_EDITOR_KEY, det_res.corners, loaded_img.width, loaded_img.height
        )
    except DocumentScanError as err:
        _show_error(err)
        st.stop()
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected error loading image")
        st.error(f"Không thể đọc ảnh: {exc}", title="Lỗi đọc tệp ảnh", icon=":material/error:")
        st.stop()

loaded_img = st.session_state.scan_loaded
det_res: DetectionResult = st.session_state.scan_detection

# Pre-check OCR availability (cached so slider drags stay instantaneous)
tess_override = st.session_state.tesseract_path.strip() or None
avail_langs, ocr_init_err = _cached_ocr_languages(tess_override)
lang_options: list[str] = []
for combo in ("vie+eng", "jpn+eng", "kor+eng"):
    parts = combo.split("+")
    if all(p in avail_langs for p in parts):
        lang_options.append(combo)
for l_code in avail_langs:
    if l_code not in lang_options:
        lang_options.append(l_code)
if not lang_options:
    lang_options = ["vie+eng", "vie", "eng", "chi_sim", "jpn", "kor"]

_OCR_LANG_LABELS: dict[str, str] = {
    "vie+eng": "Tiếng Việt + Anh (vie+eng)",
    "vie": "Tiếng Việt (vie)",
    "eng": "Tiếng Anh (eng)",
    "chi_sim": "Tiếng Trung Giản thể (chi_sim)",
    "chi_tra": "Tiếng Trung Phồn thể (chi_tra)",
    "jpn": "Tiếng Nhật (jpn)",
    "jpn+eng": "Tiếng Nhật + Anh (jpn+eng)",
    "kor": "Tiếng Hàn (kor)",
    "kor+eng": "Tiếng Hàn + Anh (kor+eng)",
}

# ---------------------------------------------------------------------------
# 3. Main Two-Column Studio: Controls (Left) + Sticky Live Preview (Right)
# ---------------------------------------------------------------------------
col_studio, col_preview = st.columns([1.05, 0.95], gap="medium")

with col_studio:
    with st.container(border=True):
        pending_step = st.session_state.pop("_pending_studio_step", None)
        if pending_step is not None:
            st.session_state.studio_step = pending_step

        studio_step = st.segmented_control(
            "Bước thực hiện",
            options=["1. Cắt & Xoay", "2. Làm đẹp ảnh", "3. OCR & Dịch", "4. Xuất PDF & Lưu"],
            key="studio_step",
            label_visibility="collapsed",
        )
        if studio_step is None:
            studio_step = "1. Cắt & Xoay"

        # Always keep current corners resolved even when on other tabs
        current_corners = st.session_state.scan_corners

        if studio_step == "1. Cắt & Xoay":
            if not det_res.found:
                st.warning(
                    f"{det_res.message} Bạn có thể kéo 4 điểm góc bên dưới hoặc bấm **Chọn toàn ảnh**.",
                    icon=":material/warning:",
                )
            else:
                st.caption(
                    f"Đã tự động nhận diện khung tài liệu ({det_res.confidence * 100:.0f}% • {det_res.strategy}). "
                    "Kéo các điểm góc nếu muốn tinh chỉnh."
                )

            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Tìm góc lại", icon=":material/refresh:", key="redetect_btn"):
                    fresh_det = detect_document_corners(loaded_img.bgr, return_debug=True)
                    st.session_state.scan_detection = fresh_det
                    st.session_state.scan_corners = fresh_det.corners.copy()
                    _set_corner_state_for_component(
                        CORNER_EDITOR_KEY, fresh_det.corners, loaded_img.width, loaded_img.height
                    )
                    det_res = fresh_det

                if st.button("Chọn toàn ảnh", icon=":material/restart_alt:", key="full_frame_btn"):
                    full_corners = default_inset_corners(loaded_img.width, loaded_img.height, margin_ratio=0.005)
                    st.session_state.scan_corners = full_corners
                    _set_corner_state_for_component(
                        CORNER_EDITOR_KEY, full_corners, loaded_img.width, loaded_img.height
                    )

                if st.button("Xoay trái", icon=":material/rotate_left:", key="quick_rot_left"):
                    st.session_state.scan_rotate_90 = (st.session_state.scan_rotate_90 - 1) % 4

                if st.button("Xoay phải", icon=":material/rotate_right:", key="quick_rot_right"):
                    st.session_state.scan_rotate_90 = (st.session_state.scan_rotate_90 + 1) % 4

            view_debug = st.toggle("Xem ảnh biên cạnh xử lý (Canny)", value=False, key="toggle_canny_view")
            if view_debug:
                if det_res.debug_edges is None:
                    det_res = detect_document_corners(loaded_img.bgr, return_debug=True)
                    st.session_state.scan_detection = det_res
                if det_res.debug_edges is not None:
                    st.image(
                        det_res.debug_edges,
                        caption="Bản đồ biên cạnh Canny dùng để tìm khung tài liệu",
                        alt="Biên cạnh trắng đen phát hiện được từ ảnh gốc",
                        width="stretch",
                    )
            else:
                current_corners = corner_editor(
                    loaded_img.bgr,
                    st.session_state.scan_corners,
                    found=det_res.found,
                    key=CORNER_EDITOR_KEY,
                )
                st.session_state.scan_corners = current_corners

        elif studio_step == "2. Làm đẹp ảnh":
            mode_keys: list[ScanMode] = [
                "enhance_color",
                "magic_bw",
                "sauvola_bw",
                "adaptive_bw",
                "grayscale",
                "original",
            ]
            st.segmented_control(
                "Chế độ lọc tài liệu",
                options=mode_keys,
                format_func=lambda m: SCAN_MODE_LABELS[m],
                key="scan_mode",
            )
            st.toggle(
                "Trải phẳng giấy nhăn bằng AI (UVDoc + nắn dòng cong)",
                value=True,
                key="scan_flatten_wrinkles",
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Xoay trái 90°", icon=":material/rotate_left:", key="rot_left_btn"):
                    st.session_state.scan_rotate_90 = (st.session_state.scan_rotate_90 - 1) % 4
                if st.button("Xoay phải 90°", icon=":material/rotate_right:", key="rot_right_btn"):
                    st.session_state.scan_rotate_90 = (st.session_state.scan_rotate_90 + 1) % 4
                if st.button("Căn thẳng chữ", icon=":material/auto_fix_high:", key="auto_deskew_btn"):
                    try:
                        w_tmp = four_point_transform(loaded_img.bgr, current_corners)
                        est = estimate_skew_angle(w_tmp)
                        st.session_state.scan_fine_angle = float(np.clip(est, -20.0, 20.0))
                        st.toast(f"Đã căn thẳng góc nghiêng {est:+.2f}°", icon=":material/check_circle:")
                    except DocumentScanError as err:
                        _show_error(err)
                st.button(
                    "Đặt lại",
                    icon=":material/restart_alt:",
                    on_click=_reset_edits,
                    key="reset_edits_btn",
                )

            c_b, c_c = st.columns(2)
            with c_b:
                st.slider("Độ sáng", -100, 100, step=2, key="scan_brightness")
                st.slider("Độ sắc nét", 0.0, 2.0, step=0.1, key="scan_sharpness")
            with c_c:
                st.slider("Độ tương phản", 0.4, 2.4, step=0.05, key="scan_contrast")
                st.slider("Xoay tinh chỉnh (độ)", -20.0, 20.0, step=0.5, key="scan_fine_angle")

            crop_exp = st.expander("Cắt gọn thêm 4 mép (%)", icon=":material/crop:", on_change="rerun")
            if crop_exp.open:
                with crop_exp:
                    c2_1, c2_2 = st.columns(2)
                    with c2_1:
                        st.slider("Cắt trên (%)", 0.0, 35.0, step=0.5, key="scan_crop_top")
                        st.slider("Cắt trái (%)", 0.0, 35.0, step=0.5, key="scan_crop_left")
                    with c2_2:
                        st.slider("Cắt dưới (%)", 0.0, 35.0, step=0.5, key="scan_crop_bottom")
                        st.slider("Cắt phải (%)", 0.0, 35.0, step=0.5, key="scan_crop_right")

        # Compute cached warped + edited image inside studio container so Tabs 3, 4 and Preview share it instantly
        edited_bgr: np.ndarray | None = None
        edit_error: DocumentScanError | None = None
        corners_key = tuple((round(float(x), 1), round(float(y), 1)) for x, y in order_points(current_corners))
        cfg_key = (
            int(st.session_state.scan_rotate_90),
            float(st.session_state.scan_fine_angle),
            float(st.session_state.scan_crop_top),
            float(st.session_state.scan_crop_bottom),
            float(st.session_state.scan_crop_left),
            float(st.session_state.scan_crop_right),
            int(st.session_state.scan_brightness),
            float(st.session_state.scan_contrast),
            float(st.session_state.scan_sharpness),
            str(st.session_state.scan_mode),
            bool(st.session_state.scan_flatten_wrinkles),
        )
        edit_cache_key = f"{sig}:{corners_key}:{cfg_key}"
        try:
            edited_bgr = _cached_edit_pipeline(sig, loaded_img.bgr, corners_key, cfg_key)
        except DocumentScanError as err:
            edit_error = err

        if studio_step == "3. OCR & Dịch":
            pending_ocr_mode = st.session_state.pop("_pending_ocr_mode", None)
            if pending_ocr_mode is not None:
                st.session_state.ocr_mode = pending_ocr_mode

            selected_ocr_mode: OCRMode = st.segmented_control(
                "Chế độ nhận diện",
                options=["auto", "standard", "handwriting", "math"],
                format_func=lambda m: {
                    "auto": "Tự động cả trang",
                    "standard": "Văn bản in",
                    "handwriting": "Chữ viết tay",
                    "math": "Công thức Toán",
                }[m],
                key="ocr_mode",
            ) or "auto"

            if selected_ocr_mode in ("auto", "standard"):
                if ocr_init_err is not None:
                    _show_error(ocr_init_err)
                if selected_ocr_mode == "auto":
                    st.caption(OCR_MODE_LABELS["auto"])
                o1, o2, o3 = st.columns([1.4, 1.0, 1.0], vertical_alignment="bottom")
                with o1:
                    ocr_lang = st.selectbox(
                        "Ngôn ngữ tài liệu",
                        options=lang_options,
                        format_func=lambda v: _OCR_LANG_LABELS.get(v, v),
                        key="ocr_lang_select",
                    )
                with o2:
                    ocr_enhance = st.toggle("Tăng nét dấu", value=True, key="ocr_enhance_toggle")
                with o3:
                    ocr_auto_orient = st.toggle("Tự xoay chiều chữ", value=True, key="ocr_auto_orient_toggle")
            else:
                ocr_lang = st.session_state.get("ocr_lang_select", lang_options[0])
                o1, o2 = st.columns([1.6, 1.0], vertical_alignment="center")
                with o1:
                    st.caption(OCR_MODE_LABELS[selected_ocr_mode])
                with o2:
                    ocr_enhance = st.toggle("Khử bóng trước OCR", value=True, key="ocr_enhance_toggle")
                ocr_auto_orient = False

            auto_refine_on = st.toggle(
                "Tự động tinh chỉnh văn bản thông minh sau OCR (sửa lỗi dấu Việt, nhiễu ký tự & LaTeX)",
                value=True,
                key="ocr_auto_refine_toggle",
            )
            run_disabled = (edited_bgr is None) or (
                selected_ocr_mode in ("auto", "standard") and ocr_init_err is not None
            )
            if st.button(
                "Nhận diện ngay (OCR)",
                type="primary",
                icon=":material/text_fields:",
                disabled=run_disabled,
                width="stretch",
                key="run_ocr_btn",
            ) and edited_bgr is not None:
                with st.spinner(f"Đang chạy: {OCR_MODE_LABELS[selected_ocr_mode]}..."):
                    _run_ocr_and_store(
                        edited_bgr,
                        ocr_lang,
                        ocr_enhance,
                        ocr_auto_orient,
                        tess_override,
                        ocr_mode=selected_ocr_mode,
                        edit_key=edit_cache_key,
                        auto_refine=auto_refine_on,
                    )

            curr_ocr: OCRResult | None = st.session_state.scan_ocr_result
            if curr_ocr is not None:
                line_cnt_val = len(curr_ocr.lines) if curr_ocr.lines else len(
                    [ln for ln in curr_ocr.text.splitlines() if ln.strip()]
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Số dòng", str(line_cnt_val), border=True, height="stretch")
                m2.metric("Tổng số chữ", str(curr_ocr.word_count), border=True, height="stretch")
                m3.metric("Số ký tự", str(curr_ocr.char_count), border=True, height="stretch")
                m4.metric("Độ tin cậy", f"{curr_ocr.mean_confidence:.1f}%", border=True, height="stretch")
                st.caption(f"Định tuyến OCR: `{curr_ocr.engine_detail}`")
                if curr_ocr.refine_notes:
                    st.caption(f"Tinh chỉnh thông minh: {' • '.join(curr_ocr.refine_notes)}")

                for w_msg in curr_ocr.warnings:
                    st.warning(w_msg, icon=":material/warning:")

                if curr_ocr.ocr_mode == "standard" and curr_ocr.mean_confidence < 60.0 and edited_bgr is not None:
                    with st.container(horizontal=True):
                        if st.button(
                            "Thử bằng Chữ viết tay (VietOCR)",
                            icon=":material/auto_fix_high:",
                            key="retry_handwriting_btn",
                        ):
                            with st.spinner("Đang nhận diện chữ viết tay..."):
                                _run_ocr_and_store(
                                    edited_bgr,
                                    ocr_lang,
                                    ocr_enhance,
                                    False,
                                    tess_override,
                                    ocr_mode="handwriting",
                                )
                            st.session_state["_pending_ocr_mode"] = "handwriting"
                            st.rerun()
                        if st.button(
                            "Thử bằng Công thức Toán",
                            icon=":material/science:",
                            key="retry_math_btn",
                        ):
                            with st.spinner("Đang nhận dạng công thức toán..."):
                                _run_ocr_and_store(
                                    edited_bgr,
                                    ocr_lang,
                                    ocr_enhance,
                                    False,
                                    tess_override,
                                    ocr_mode="math",
                                )
                            st.session_state["_pending_ocr_mode"] = "math"
                            st.rerun()

            pending_refined_txt = st.session_state.pop("_pending_refined_ocr_text", None)
            if pending_refined_txt is not None:
                st.session_state.scan_ocr_text_edit = pending_refined_txt

            edited_ocr_text = st.text_area(
                "Văn bản / LaTeX đã quét (có thể sửa hoặc dán thêm trước khi dịch)",
                height=180,
                key="scan_ocr_text_edit",
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                reflow_opt = st.toggle(
                    "Ghép dòng ngắt quãng khi tinh chỉnh",
                    value=False,
                    key="refine_reflow_toggle",
                )
                if st.button(
                    "Tinh chỉnh thông minh",
                    icon=":material/auto_fix_high:",
                    disabled=not edited_ocr_text.strip(),
                    key="manual_smart_refine_btn",
                ):
                    rep = refine_ocr_text(
                        edited_ocr_text,
                        lang_hint=ocr_lang,
                        reflow_paragraphs=reflow_opt,
                    )
                    st.session_state["_pending_refined_ocr_text"] = rep.refined_text
                    if rep.applied_fixes:
                        st.toast(f"Đã tinh chỉnh: {', '.join(rep.applied_fixes)}", icon=":material/check_circle:")
                    else:
                        st.toast("Văn bản đã sạch và chuẩn.", icon=":material/check_circle:")
                    st.rerun()

            # Live line-by-line word counter & content classifier table
            if edited_ocr_text.strip():
                display_lines: list[OCRLine]
                if curr_ocr is not None and curr_ocr.lines and edited_ocr_text.strip() == curr_ocr.text.strip():
                    display_lines = curr_ocr.lines
                else:
                    fallback_conf = curr_ocr.mean_confidence if curr_ocr is not None else 0.0
                    display_lines = analyze_text_lines(edited_ocr_text, default_conf=fallback_conf)

                if display_lines:
                    _KIND_VN = {
                        "text": "Văn bản",
                        "mixed": "Chữ + Toán",
                        "math": "Công thức",
                        "handwriting": "Viết tay",
                    }
                    total_ln_words = sum(ln.word_count for ln in display_lines)
                    avg_words = total_ln_words / len(display_lines)
                    line_exp = st.expander(
                        f"Kiểm tra từng dòng ({len(display_lines)} dòng • {total_ln_words} chữ)",
                        expanded=True,
                        icon=":material/format_list_numbered:",
                    )
                    with line_exp:
                        st.caption(
                            f"Trung bình **{avg_words:.1f} chữ/dòng** — bảng tự động cập nhật khi bạn sửa văn bản."
                        )
                        df_lines = pd.DataFrame(
                            [
                                {
                                    "Dòng": ln.line_number,
                                    "Loại": _KIND_VN.get(ln.kind, ln.kind),
                                    "Số chữ": ln.word_count,
                                    "Ký tự": ln.char_count,
                                    "Tin cậy": ln.confidence,
                                    "Nội dung": ln.text,
                                }
                                for ln in display_lines
                            ]
                        )
                        st.dataframe(
                            df_lines,
                            alt="Bảng thống kê số chữ, loại nội dung và độ tin cậy trên từng dòng đã quét",
                            hide_index=True,
                            width="stretch",
                            height=min(280, 42 + 35 * len(df_lines)),
                            column_config={
                                "Dòng": st.column_config.NumberColumn("Dòng", format="%d", width="small"),
                                "Loại": st.column_config.TextColumn("Loại", width="small"),
                                "Số chữ": st.column_config.NumberColumn("Số chữ", format="%d", width="small"),
                                "Ký tự": st.column_config.NumberColumn("Ký tự", format="%d", width="small"),
                                "Tin cậy": st.column_config.ProgressColumn(
                                    "Tin cậy", min_value=0.0, max_value=100.0, format="%.0f%%", width="small"
                                ),
                                "Nội dung": st.column_config.TextColumn("Nội dung", width="large"),
                            },
                        )

            is_pure_math_view = selected_ocr_mode == "math" or (curr_ocr is not None and curr_ocr.ocr_mode == "math")
            if is_pure_math_view and edited_ocr_text.strip():
                with st.container(border=True):
                    st.caption("Xem trước công thức Toán học (LaTeX):")
                    for formula_line in edited_ocr_text.strip().splitlines():
                        cleaned_f = formula_line.strip()
                        if not cleaned_f:
                            continue
                        if cleaned_f.count("{") == cleaned_f.count("}") and (
                            "\\begin{" not in cleaned_f or "\\end{" in cleaned_f
                        ):
                            st.latex(cleaned_f)
                        else:
                            st.code(cleaned_f, language="latex")
            elif edited_ocr_text.strip() and "$" in edited_ocr_text:
                with st.container(border=True):
                    st.caption("Xem trước tài liệu kết hợp (Chữ + Công thức Toán):")
                    for preview_line in edited_ocr_text.strip().splitlines():
                        if preview_line.strip():
                            st.markdown(preview_line.strip())

            st.download_button(
                "Tải văn bản gốc (.txt)",
                data=edited_ocr_text.encode("utf-8"),
                file_name=f"{Path(active_filename).stem}_ocr.txt",
                mime="text/plain",
                icon=":material/download:",
                disabled=not edited_ocr_text.strip(),
                key="download_ocr_txt",
            )

            st.space("small")
            st.markdown("**:material/translate: Dịch văn bản sang ngôn ngữ khác**")
            with st.container(horizontal=True, vertical_alignment="center"):
                merge_lines = st.toggle(
                    "Ghép dòng ngắt quãng",
                    value=True,
                    key="trans_merge_lines",
                )
                preserve_math = st.toggle(
                    "Giữ nguyên công thức Toán (LaTeX)",
                    value=True,
                    key="trans_preserve_math",
                )
            t1, t2, t3 = st.columns([1.1, 1.1, 1.0], vertical_alignment="bottom")
            with t1:
                src_lang = st.selectbox(
                    "Từ ngôn ngữ",
                    options=list(SOURCE_LANGUAGES.keys()),
                    format_func=lambda c: SOURCE_LANGUAGES[c],
                    index=0,
                    key="trans_source_lang",
                )
            with t2:
                tgt_options = list(TARGET_LANGUAGES.keys())
                tgt_lang = st.selectbox(
                    "Sang ngôn ngữ",
                    options=tgt_options,
                    format_func=lambda c: TARGET_LANGUAGES[c],
                    index=tgt_options.index("en") if "en" in tgt_options else 0,
                    key="trans_target_lang",
                )
            with t3:
                if st.button(
                    "Dịch ngay",
                    type="primary",
                    icon=":material/translate:",
                    disabled=not edited_ocr_text.strip(),
                    width="stretch",
                    key="run_translate_btn",
                ):
                    with st.spinner("Đang dịch văn bản..."):
                        try:
                            t_res = translate_text(
                                edited_ocr_text,
                                source_lang=src_lang,
                                target_lang=tgt_lang,
                                merge_broken_lines=merge_lines,
                                preserve_math=preserve_math,
                            )
                            st.session_state.scan_translated_text = t_res.translated_text
                            st.session_state.scan_translation_info = (
                                f"Đã dịch sang {TARGET_LANGUAGES[tgt_lang]} ({t_res.char_count} ký tự • {t_res.backend_used})"
                            )
                            st.toast("Dịch văn bản thành công.", icon=":material/check_circle:")
                        except DocumentScanError as err:
                            _show_error(err)

            if st.session_state.scan_translation_info:
                st.caption(st.session_state.scan_translation_info)

            translated_edit = st.text_area(
                "Bản dịch",
                height=165,
                key="scan_translated_text",
                placeholder="Kết quả dịch sang ngôn ngữ đích sẽ hiển thị tại đây...",
            )
            if translated_edit.strip() and "$" in translated_edit:
                with st.container(border=True):
                    st.caption("Xem trước bản dịch kèm công thức Toán:")
                    for tr_line in translated_edit.strip().splitlines():
                        if tr_line.strip():
                            st.markdown(tr_line.strip())
            if translated_edit.strip():
                st.download_button(
                    "Tải bản dịch (.txt)",
                    data=translated_edit.encode("utf-8"),
                    file_name=f"{Path(active_filename).stem}_dich_{tgt_lang}.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    key="download_translated_txt",
                )

        elif studio_step == "4. Xuất PDF & Lưu":
            queue: list[dict] = st.session_state.pdf_queue
            if queue:
                st.caption(f"Bộ PDF nhiều trang đang có **{len(queue)}** trang:")
                for idx, item in enumerate(list(queue)):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**Trang {idx + 1}:** {item['name']} ({item['bgr'].shape[1]}×{item['bgr'].shape[0]}px)")
                        if st.button("", icon=":material/delete:", key=f"rm_page_{item['id']}"):
                            st.session_state.pdf_queue = [p for p in queue if p["id"] != item["id"]]
                            st.rerun()
                if st.button("Xóa hàng đợi trang", icon=":material/delete:", key="clear_queue_btn"):
                    st.session_state.pdf_queue = []
                    st.rerun()
            else:
                st.caption("Đang xuất trực tiếp trang hiện tại (hoặc nhấn **+ Thêm vào bộ PDF** bên phải để ghép nhiều trang).")

            doc_title = st.text_input(
                "Tên tài liệu PDF",
                value=Path(active_filename).stem,
                key="pdf_doc_title",
            )
            p1, p2 = st.columns(2)
            with p1:
                page_size: PageSizeMode = st.selectbox(
                    "Khổ trang",
                    options=["A4", "Letter", "fit"],
                    format_func=lambda v: {"A4": "A4 (Chuẩn in)", "Letter": "Letter", "fit": "Khớp kích thước ảnh"}[v],
                    key="pdf_page_size",
                )
            with p2:
                jpeg_quality = st.slider("Chất lượng ảnh (%)", 50, 100, value=92, key="pdf_jpeg_quality")

            searchable_pdf = st.toggle(
                "Nhúng lớp chữ tìm kiếm được (Searchable PDF)",
                value=True,
                key="pdf_searchable_toggle",
            )

            export_images: list[np.ndarray] = []
            export_ocrs: list[OCRResult | None] = []
            if queue:
                export_images = [p["bgr"] for p in queue]
                export_ocrs = [p["ocr_result"] for p in queue]
            elif edited_bgr is not None:
                export_images = [edited_bgr]
                export_ocrs = [st.session_state.scan_ocr_result]

            with st.container(horizontal=True):
                if st.button(
                    "Tạo PDF",
                    type="primary",
                    icon=":material/picture_as_pdf:",
                    disabled=not export_images,
                    key="generate_pdf_btn",
                ):
                    try:
                        report: PDFExportReport = export_images_to_pdf(
                            export_images,
                            page_size=page_size,
                            jpeg_quality=jpeg_quality,
                            title=doc_title.strip() or "Tai lieu quet",
                            ocr_results=export_ocrs if searchable_pdf else None,
                        )
                        st.session_state.last_pdf_report = report
                        st.toast("Đã tạo tệp PDF thành công.", icon=":material/check_circle:")
                    except DocumentScanError as err:
                        _show_error(err)

                if st.button(
                    "Lưu vào Thư viện",
                    icon=":material/save:",
                    disabled=not export_images,
                    key="save_archive_btn",
                ):
                    try:
                        report = export_images_to_pdf(
                            export_images,
                            page_size=page_size,
                            jpeg_quality=jpeg_quality,
                            title=doc_title.strip() or "Tai lieu quet",
                            ocr_results=export_ocrs if searchable_pdf else None,
                        )
                        st.session_state.last_pdf_report = report
                        combined_ocr = st.session_state.scan_ocr_text_edit.strip()
                        if queue:
                            queue_texts = [
                                p["ocr_result"].text.strip()
                                for p in queue
                                if p["ocr_result"] is not None and p["ocr_result"].text.strip()
                            ]
                            if queue_texts:
                                combined_ocr = "\n\n--- Trang tiếp theo ---\n\n".join(queue_texts)

                        saved = save_scanned_document(
                            title=doc_title.strip() or "Tai lieu quet",
                            pdf_bytes=report.pdf_bytes,
                            pages_bgr=export_images,
                            ocr_text=combined_ocr,
                            ocr_language=st.session_state.get("ocr_lang_select", "vie+eng") if combined_ocr else "",
                            searchable_pdf=report.searchable,
                            storage_dir=Path(st.session_state.storage_dir),
                        )
                        st.success(
                            f"Đã lưu vào thư mục cố định:\n`{saved.pdf_path}`",
                            icon=":material/check_circle:",
                        )
                    except DocumentScanError as err:
                        _show_error(err)

            pdf_report: PDFExportReport | None = st.session_state.last_pdf_report
            if pdf_report is not None:
                size_kb = pdf_report.size_bytes / 1024.0
                st.caption(f"PDF sẵn sàng: **{pdf_report.page_count} trang** • **{size_kb:.1f} KB** • Khổ **{pdf_report.page_size_mode}**")
                st.download_button(
                    "Tải xuống PDF",
                    data=pdf_report.pdf_bytes,
                    file_name=f"{doc_title.strip() or 'tai_lieu'}.pdf",
                    mime="application/pdf",
                    icon=":material/download:",
                    width="stretch",
                    key="download_pdf_btn",
                )

# ---------------------------------------------------------------------------
# Right Column: Always-visible Live Preview & 1-Click Quick Actions
# ---------------------------------------------------------------------------
with col_preview:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Xem trước kết quả", icon=":material/visibility:")
            if det_res.found:
                st.badge(f"Góc {det_res.confidence * 100:.0f}%", color="green")
            else:
                st.badge("Chỉnh thủ công", color="orange")

        if edit_error is not None:
            _show_error(edit_error)
        elif edited_bgr is not None:
            eh, ew = edited_bgr.shape[:2]
            curr_ocr = st.session_state.scan_ocr_result
            show_ocr_boxes = False
            if curr_ocr is not None and curr_ocr.annotated_bgr is not None:
                show_ocr_boxes = st.toggle(
                    "Hiện khung từ OCR đã nhận diện",
                    value=(studio_step == "3. OCR & Dịch"),
                    key="show_ocr_boxes_toggle",
                )

            display_bgr = (
                curr_ocr.annotated_bgr
                if show_ocr_boxes and curr_ocr is not None and curr_ocr.annotated_bgr is not None
                else edited_bgr
            )
            preview_sig = (
                f"{edit_cache_key}:boxes:{len(curr_ocr.words)}:{curr_ocr.char_count}"
                if show_ocr_boxes and curr_ocr is not None and curr_ocr.annotated_bgr is not None
                else edit_cache_key
            )
            st.image(
                _cached_preview_bytes(preview_sig, display_bgr),
                caption=f"{SCAN_MODE_LABELS[st.session_state.scan_mode]} • {ew}×{eh} px",
                alt="Bản xem trước trang tài liệu sau khi cắt phẳng và áp dụng bộ lọc",
                width="stretch",
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button(
                    f"Thêm trang PDF ({len(st.session_state.pdf_queue)})",
                    icon=":material/add:",
                    key="add_to_queue_btn",
                ):
                    st.session_state.pdf_queue.append(
                        {
                            "id": str(uuid.uuid4())[:8],
                            "name": f"{Path(active_filename).stem}_trang_{len(st.session_state.pdf_queue) + 1}",
                            "bgr": edited_bgr.copy(),
                            "ocr_result": st.session_state.scan_ocr_result,
                        }
                    )
                    st.toast(
                        f"Đã thêm vào bộ PDF (tổng {len(st.session_state.pdf_queue)} trang).",
                        icon=":material/check_circle:",
                    )

                curr_ocr_mode: OCRMode = st.session_state.get("ocr_mode", "auto") or "auto"
                if st.button(
                    "Quét OCR nhanh",
                    type="primary",
                    icon=":material/text_fields:",
                    disabled=(curr_ocr_mode in ("auto", "standard") and ocr_init_err is not None),
                    key="quick_ocr_btn",
                ):
                    with st.spinner("Đang nhận diện nội dung..."):
                        ok = _run_ocr_and_store(
                            edited_bgr,
                            st.session_state.get("ocr_lang_select", lang_options[0]),
                            st.session_state.get("ocr_enhance_toggle", True),
                            st.session_state.get("ocr_auto_orient_toggle", True),
                            tess_override,
                            ocr_mode=curr_ocr_mode,
                            edit_key=edit_cache_key,
                            auto_refine=st.session_state.get("ocr_auto_refine_toggle", True),
                        )
                    if ok:
                        st.session_state["_pending_studio_step"] = "3. OCR & Dịch"
                        st.rerun()

                png_bytes = _cached_png_download_bytes(edit_cache_key, edited_bgr)
                st.download_button(
                    "Tải PNG",
                    data=png_bytes,
                    file_name=f"{Path(active_filename).stem}_scan.png",
                    mime="image/png",
                    icon=":material/download:",
                    key="download_single_png",
                )
