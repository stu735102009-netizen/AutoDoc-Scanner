"""Saved scanned documents gallery, search, download, and management page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from scanner.exceptions import DocumentScanError
from scanner.storage import (
    DEFAULT_STORAGE_DIR,
    StoredDocument,
    delete_stored_document,
    ensure_storage_dir,
    list_stored_documents,
)

st.caption("Quản lý các tài liệu PDF và văn bản OCR đã lưu trong thư mục cố định trên hệ thống.")

storage_path = Path(st.session_state.get("storage_dir", str(DEFAULT_STORAGE_DIR)))

with st.container(border=True):
    col_dir, col_search, col_refresh = st.columns([2, 2, 1], vertical_alignment="bottom")
    with col_dir:
        custom_dir = st.text_input(
            "Thư mục lưu trữ cố định",
            value=str(storage_path),
            key="archive_storage_dir_input",
        )
        if custom_dir.strip() and custom_dir.strip() != str(storage_path):
            try:
                new_path = ensure_storage_dir(Path(custom_dir.strip()))
                st.session_state.storage_dir = str(new_path)
                storage_path = new_path
                st.toast(f"Đã chuyển thư mục lưu trữ sang {new_path}", icon=":material/check_circle:")
            except DocumentScanError as err:
                st.error(err.message, icon=":material/error:")
    with col_search:
        search_query = st.text_input(
            "Tìm kiếm theo tên hoặc nội dung OCR",
            type="search",
            live="300ms",
            placeholder="Nhập từ khóa tìm kiếm...",
            key="archive_search_input",
        )
    with col_refresh:
        if st.button("Làm mới", icon=":material/refresh:", width="stretch", key="archive_refresh_btn"):
            st.rerun()


@st.dialog("Xác nhận xóa tài liệu")
def _confirm_delete_dialog(doc: StoredDocument, root_dir: Path) -> None:
    st.write(f"Bạn có chắc chắn muốn xóa tài liệu **{doc.title}** (`{doc.pdf_filename}`)?")
    st.caption("Thao tác này sẽ xóa cả tệp PDF, văn bản OCR (nếu có) và ảnh xem trước.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Hủy", key="cancel_del_btn"):
            st.rerun()
        if st.button("Xóa vĩnh viễn", type="primary", icon=":material/delete:", key="confirm_del_btn"):
            try:
                delete_stored_document(doc.doc_id, storage_dir=root_dir)
                st.toast(f"Đã xóa {doc.title}.", icon=":material/check_circle:")
                st.rerun()
            except DocumentScanError as err:
                st.error(f"{err.message}: {err.details}", icon=":material/error:")


@st.dialog("Nội dung OCR đầy đủ", width="large")
def _view_ocr_dialog(doc: StoredDocument) -> None:
    st.write(f"**Tài liệu:** {doc.title}")
    if doc.txt_path and Path(doc.txt_path).exists():
        content = Path(doc.txt_path).read_text(encoding="utf-8", errors="replace")
        st.text_area(
            "Văn bản OCR đã lưu",
            value=content,
            height=360,
            key=f"dlg_ocr_{doc.doc_id}",
        )
    else:
        st.info("Tài liệu này chưa có dữ liệu OCR đính kèm.", icon=":material/info:")


try:
    documents = list_stored_documents(query=search_query, storage_dir=storage_path)
except DocumentScanError as err:
    st.error(f"{err.message}\n\n{err.details}", icon=":material/error:")
    st.stop()

if not documents:
    st.info(
        f"Chưa có tài liệu nào khớp trong `{storage_path}`. Hãy quét và lưu tài liệu ở trang **Quét tài liệu**.",
        icon=":material/folder_open:",
    )
    st.stop()

st.caption(f"Tìm thấy **{len(documents)}** tài liệu trong `{storage_path}`.")

with st.grid(3, gap="medium"):
    for doc in documents:
        with st.container(border=True, height="stretch"):
            if doc.thumb_path and Path(doc.thumb_path).exists():
                st.image(
                    doc.thumb_path,
                    alt=f"Ảnh thu nhỏ trang đầu của tài liệu {doc.title}",
                    width="stretch",
                )
            st.markdown(f"**{doc.title}**")
            size_kb = doc.pdf_size_bytes / 1024.0
            searchable_badge = " • Searchable" if doc.searchable_pdf else ""
            st.caption(
                f"{doc.created_at.replace('T', ' ')} • {doc.page_count} trang • {size_kb:.1f} KB{searchable_badge}"
            )
            if doc.ocr_preview:
                snippet = doc.ocr_preview[:130].replace("\n", " ")
                st.caption(f"OCR: {snippet}{'...' if len(doc.ocr_preview) > 130 else ''}")

            st.space("stretch")

            with st.container(horizontal=True):
                pdf_file = Path(doc.pdf_path)
                if pdf_file.exists():
                    st.download_button(
                        "PDF",
                        data=pdf_file.read_bytes(),
                        file_name=doc.pdf_filename,
                        mime="application/pdf",
                        icon=":material/download:",
                        key=f"dl_pdf_{doc.doc_id}",
                    )
                if doc.txt_path and Path(doc.txt_path).exists():
                    if st.button("OCR", icon=":material/text_fields:", key=f"view_ocr_{doc.doc_id}"):
                        _view_ocr_dialog(doc)
                if st.button("", icon=":material/delete:", key=f"del_doc_{doc.doc_id}"):
                    _confirm_delete_dialog(doc, storage_path)
