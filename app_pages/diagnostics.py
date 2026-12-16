"""Algorithm benchmarking, system health diagnostics, and error logs page."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from scanner.detector import detect_document_corners, four_point_transform
from scanner.editor import apply_edit_pipeline, EditConfig
from scanner.exceptions import DocumentScanError
from scanner.image_io import bgr_to_rgb, load_image_from_bytes
from scanner.logging_utils import read_recent_logs
from scanner.ocr_engine import find_tesseract_cmd, get_available_languages, run_ocr
from scanner.samples import generate_sample_cases
from scanner.storage import DEFAULT_STORAGE_DIR, ensure_storage_dir

st.caption("Kiểm thử độ chính xác thuật toán quét trên nhiều điều kiện ánh sáng, kiểm tra Tesseract OCR và nhật ký hệ thống.")

# ---------------------------------------------------------------------------
# 1. System readiness checks
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Trạng thái hệ thống", icon=":material/info:")

    col_ocr_cfg, col_storage_cfg = st.columns(2, gap="medium")
    with col_ocr_cfg:
        custom_tess = st.text_input(
            "Đường dẫn Tesseract OCR (để trống để tự động tìm)",
            value=st.session_state.get("tesseract_path", ""),
            placeholder=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            key="diag_tesseract_input",
        )
        st.session_state.tesseract_path = custom_tess.strip()

        detected_cmd = find_tesseract_cmd(custom_tess.strip() or None)
        if detected_cmd:
            try:
                langs = get_available_languages(detected_cmd)
                st.success(
                    f"Tesseract sẵn sàng: `{detected_cmd}`\n\nNgôn ngữ hỗ trợ: `{', '.join(langs)}`",
                    icon=":material/check_circle:",
                )
            except DocumentScanError as err:
                st.warning(f"{err.message} ({err.details})", icon=":material/warning:")
        else:
            st.error(
                "Chưa tìm thấy Tesseract-OCR. Vui lòng cài đặt hoặc nhập đúng đường dẫn `tesseract.exe`.",
                icon=":material/error:",
            )

    with col_storage_cfg:
        storage_dir = Path(st.session_state.get("storage_dir", str(DEFAULT_STORAGE_DIR)))
        try:
            resolved = ensure_storage_dir(storage_dir)
            st.success(f"Thư mục lưu trữ hoạt động bình thường:\n`{resolved}`", icon=":material/check_circle:")
        except DocumentScanError as err:
            st.error(f"Lỗi thư mục lưu trữ: {err.message} ({err.details})", icon=":material/error:")

# ---------------------------------------------------------------------------
# 2. Automated sample test runner
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Kiểm thử đa điều kiện ánh sáng & góc chụp", icon=":material/science:")
    st.caption(
        "Chạy quy trình phát hiện tài liệu (và tùy chọn OCR) trên 6 kịch bản mẫu: "
        "ảnh rõ nét, chụp nghiêng phối cảnh, bóng đổ mạnh, thiếu sáng nhiễu hạt, xoay 90° và ảnh không có tài liệu."
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        include_ocr = st.toggle("Chạy kèm kiểm thử OCR (vie+eng)", value=False, key="diag_include_ocr")
        run_bench = st.button(
            "Chạy kiểm thử 6 kịch bản",
            type="primary",
            icon=":material/science:",
            key="run_benchmark_btn",
        )

    if run_bench:
        samples = generate_sample_cases()
        rows = []
        previews = []
        progress = st.progress(0, text="Đang chạy kiểm thử...")

        for idx, sample in enumerate(samples):
            t0 = time.perf_counter()
            loaded = load_image_from_bytes(sample.image_bytes, sample.filename)
            det = detect_document_corners(loaded.bgr, return_debug=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            passed = det.found == sample.expect_detected
            ocr_info = "—"
            warped_preview = None
            if det.found:
                warped = four_point_transform(loaded.bgr, det.corners)
                warped_preview = apply_edit_pipeline(warped, EditConfig(scan_mode="magic_bw"))
                if include_ocr:
                    try:
                        ocr_res = run_ocr(
                            warped_preview,
                            lang="vie+eng",
                            tesseract_path=st.session_state.tesseract_path.strip() or None,
                            draw_boxes=False,
                        )
                        ocr_info = f"{ocr_res.word_count} từ ({ocr_res.mean_confidence:.0f}%)"
                    except DocumentScanError as err:
                        ocr_info = f"Lỗi: {err.code}"

            rows.append(
                {
                    "Kịch bản": sample.label,
                    "Kỳ vọng phát hiện": "Có" if sample.expect_detected else "Không",
                    "Thực tế": "Phát hiện" if det.found else "Không thấy",
                    "Kết quả": "ĐẠT" if passed else "CHƯA ĐẠT",
                    "Độ tin cậy": f"{det.confidence * 100:.0f}%",
                    "Thuật toán": det.strategy,
                    "Thời gian (ms)": round(elapsed_ms, 1),
                    "OCR": ocr_info,
                }
            )
            previews.append((sample, det, warped_preview))
            progress.progress(int(((idx + 1) / len(samples)) * 100), text=f"Đã kiểm thử {idx + 1}/{len(samples)}...")

        progress.empty()
        df = pd.DataFrame(rows)
        st.dataframe(
            df,
            alt="Bảng kết quả kiểm thử phát hiện tài liệu và OCR trên 6 điều kiện ánh sáng khác nhau",
            hide_index=True,
        )

        st.markdown("**So sánh trực quan kết quả phát hiện & cắt phẳng**")
        with st.grid(3, gap="medium"):
            for sample, det, warped_preview in previews:
                with st.container(border=True):
                    st.markdown(f"**{sample.label}**")
                    if det.debug_overlay is not None:
                        st.image(
                            bgr_to_rgb(det.debug_overlay),
                            caption=det.message,
                            alt=f"Ảnh kiểm thử {sample.filename} với khung phát hiện tài liệu",
                            width="stretch",
                        )
                    if warped_preview is not None:
                        st.image(
                            bgr_to_rgb(warped_preview),
                            caption="Sau cắt phẳng & khử bóng",
                            alt=f"Tài liệu sau cắt phẳng và khử bóng từ {sample.filename}",
                            width="stretch",
                        )

# ---------------------------------------------------------------------------
# 3. Error log viewer
# ---------------------------------------------------------------------------
log_exp = st.expander("Nhật ký lỗi hệ thống (logs/scanner.log)", icon=":material/warning:", on_change="rerun")
if log_exp.open:
    with log_exp:
        st.code(read_recent_logs(100), language="text")
