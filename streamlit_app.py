"""Main Streamlit entrypoint for the Automatic Document Scanner application."""

from __future__ import annotations

import streamlit as st

from scanner.storage import DEFAULT_STORAGE_DIR, ensure_storage_dir

st.set_page_config(
    page_icon=":material/document_scanner:",
    layout="wide",
)


def _init_session_state() -> None:
    """Initialize shared per-session state once."""
    if "pdf_queue" not in st.session_state:
        # List of dicts: {id, name, bgr, ocr_result}
        st.session_state.pdf_queue = []
    if "storage_dir" not in st.session_state:
        ensure_storage_dir(DEFAULT_STORAGE_DIR)
        st.session_state.storage_dir = str(DEFAULT_STORAGE_DIR)
    if "tesseract_path" not in st.session_state:
        st.session_state.tesseract_path = ""
    if "last_pdf_report" not in st.session_state:
        st.session_state.last_pdf_report = None


_init_session_state()

pages = [
    st.Page(
        "app_pages/scan.py",
        title="Quét tài liệu",
        icon=":material/document_scanner:",
        help=(
            "Tải ảnh lên hoặc chụp ảnh để tự động phát hiện, cắt phẳng, chỉnh sửa, "
            "nhận diện OCR và chuyển đổi sang PDF."
        ),
        default=True,
    ),
    st.Page(
        "app_pages/archive.py",
        title="Thư viện tài liệu",
        icon=":material/folder_open:",
        help=(
            "Xem, tìm kiếm, tải xuống và quản lý các tài liệu PDF/OCR đã lưu "
            "trong thư mục cố định trên hệ thống."
        ),
    ),
    st.Page(
        "app_pages/diagnostics.py",
        title="Kiểm thử & Chẩn đoán",
        icon=":material/science:",
        help=(
            "Chạy kiểm thử tự động trên nhiều điều kiện ánh sáng, kiểm tra trạng thái "
            "Tesseract OCR và xem nhật ký lỗi."
        ),
    ),
    st.Page(
        "app_pages/guide.py",
        title="Hướng dẫn sử dụng",
        icon=":material/menu_book:",
        help=(
            "Hướng dẫn cài đặt, thao tác quét tài liệu, nhận diện chữ và xử lý lỗi."
        ),
    ),
]

current_page = st.navigation(pages, position="top")
st.title(current_page.title, icon=current_page.icon)
current_page.run()
