"""Tests for fixed-directory scanned document storage."""

from __future__ import annotations

import pytest

from scanner.exceptions import StorageError
from scanner.pdf_exporter import export_images_to_pdf
from scanner.samples import make_synthetic_page
from scanner.storage import (
    delete_stored_document,
    list_stored_documents,
    sanitize_filename,
    save_scanned_document,
)


def test_sanitize_filename_removes_unsafe_chars() -> None:
    assert sanitize_filename("Hợp đồng mua bán #1 / 2026") == "Hop_dong_mua_ban_1_2026"
    assert sanitize_filename("///", fallback="default_doc") == "default_doc"


def test_save_list_search_and_delete_document(tmp_path) -> None:
    page = make_synthetic_page(400, 560)
    pdf_report = export_images_to_pdf([page], page_size="A4")

    saved = save_scanned_document(
        title="Hóa đơn điện tử tháng 12",
        pdf_bytes=pdf_report.pdf_bytes,
        pages_bgr=[page],
        ocr_text="Số hóa đơn INV-2026-999 Tổng tiền 1,500,000 VND",
        ocr_language="vie+eng",
        searchable_pdf=False,
        storage_dir=tmp_path,
    )
    assert saved.page_count == 1
    assert (tmp_path / saved.pdf_filename).exists()
    assert saved.txt_filename and (tmp_path / saved.txt_filename).exists()

    all_docs = list_stored_documents(storage_dir=tmp_path)
    assert len(all_docs) == 1
    assert all_docs[0].doc_id == saved.doc_id

    matched = list_stored_documents(query="INV-2026-999", storage_dir=tmp_path)
    assert len(matched) == 1
    unmatched = list_stored_documents(query="khong_ton_tai", storage_dir=tmp_path)
    assert len(unmatched) == 0

    delete_stored_document(saved.doc_id, storage_dir=tmp_path)
    assert list_stored_documents(storage_dir=tmp_path) == []


def test_storage_error_cases(tmp_path) -> None:
    with pytest.raises(StorageError):
        save_scanned_document(title="Empty", pdf_bytes=b"", pages_bgr=[], storage_dir=tmp_path)

    with pytest.raises(StorageError):
        delete_stored_document("nonexistent_doc_id", storage_dir=tmp_path)
