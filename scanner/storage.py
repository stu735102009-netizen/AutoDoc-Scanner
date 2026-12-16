"""Fixed-directory storage manager for scanned PDFs, preview thumbnails, and OCR text."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from scanner.exceptions import StorageError
from scanner.image_io import encode_image_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORAGE_DIR = Path(os.environ.get("SCANNER_STORAGE_DIR", str(PROJECT_ROOT / "scanned_documents")))


@dataclass(slots=True)
class StoredDocument:
    """Metadata describing a saved document bundle in the fixed storage directory."""

    doc_id: str
    title: str
    created_at: str
    page_count: int
    pdf_filename: str
    pdf_size_bytes: int
    txt_filename: str | None
    thumb_filename: str | None
    ocr_preview: str
    ocr_language: str
    searchable_pdf: bool
    pdf_path: str
    txt_path: str | None
    thumb_path: str | None


def sanitize_filename(name: str, fallback: str = "tai_lieu") -> str:
    """Convert any Vietnamese/Unicode document title into a safe filesystem slug."""
    pre = name.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", pre).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized).strip("_-")
    return cleaned[:60] or fallback


def ensure_storage_dir(storage_dir: Path | None = None) -> Path:
    """Create and return the fixed storage directory and its internal metadata folder."""
    root = Path(storage_dir) if storage_dir is not None else DEFAULT_STORAGE_DIR
    try:
        root.mkdir(parents=True, exist_ok=True)
        (root / ".metadata").mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        raise StorageError(
            f"Không thể khởi tạo thư mục lưu trữ '{root}'.",
            details=str(exc),
        ) from exc
    return root


def _make_thumbnail(first_page_bgr: np.ndarray, max_width: int = 420) -> bytes:
    """Create a small JPEG thumbnail for gallery display."""
    h, w = first_page_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            first_page_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = first_page_bgr
    return encode_image_bytes(resized, ext=".jpg", quality=85)


def save_scanned_document(
    *,
    title: str,
    pdf_bytes: bytes,
    pages_bgr: Sequence[np.ndarray],
    ocr_text: str = "",
    ocr_language: str = "",
    searchable_pdf: bool = False,
    storage_dir: Path | None = None,
) -> StoredDocument:
    """Persist scanned PDF, optional OCR .txt, thumbnail, and metadata into the fixed folder."""
    if not pdf_bytes:
        raise StorageError("Dữ liệu PDF trống, không thể lưu trữ.")

    root = ensure_storage_dir(storage_dir)
    meta_dir = root / ".metadata"

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    slug = sanitize_filename(title)
    doc_id = f"{timestamp}_{slug}"

    # Avoid rare same-second collision.
    counter = 1
    while (root / f"{doc_id}.pdf").exists():
        doc_id = f"{timestamp}_{slug}_{counter}"
        counter += 1

    pdf_filename = f"{doc_id}.pdf"
    pdf_path = root / pdf_filename

    txt_filename: str | None = None
    txt_path: Path | None = None
    if ocr_text.strip():
        txt_filename = f"{doc_id}.txt"
        txt_path = root / txt_filename

    thumb_filename: str | None = None
    thumb_path: Path | None = None
    if pages_bgr:
        thumb_filename = f"{doc_id}_thumb.jpg"
        thumb_path = meta_dir / thumb_filename

    try:
        pdf_path.write_bytes(pdf_bytes)
        if txt_path is not None:
            txt_path.write_text(ocr_text.strip(), encoding="utf-8")
        if thumb_path is not None:
            thumb_path.write_bytes(_make_thumbnail(pages_bgr[0]))

        record = StoredDocument(
            doc_id=doc_id,
            title=title.strip() or doc_id,
            created_at=now.isoformat(timespec="seconds"),
            page_count=len(pages_bgr),
            pdf_filename=pdf_filename,
            pdf_size_bytes=len(pdf_bytes),
            txt_filename=txt_filename,
            thumb_filename=thumb_filename,
            ocr_preview=ocr_text.strip()[:400],
            ocr_language=ocr_language,
            searchable_pdf=searchable_pdf,
            pdf_path=str(pdf_path),
            txt_path=str(txt_path) if txt_path is not None else None,
            thumb_path=str(thumb_path) if thumb_path is not None else None,
        )
        meta_path = meta_dir / f"{doc_id}.json"
        meta_path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")
        return record
    except Exception as exc:
        raise StorageError(
            f"Không thể lưu tài liệu '{title}' vào thư mục '{root}'.",
            details=str(exc),
        ) from exc


def list_stored_documents(
    *,
    query: str = "",
    storage_dir: Path | None = None,
) -> list[StoredDocument]:
    """List saved documents newest-first, optionally filtered by title or OCR text."""
    root = ensure_storage_dir(storage_dir)
    meta_dir = root / ".metadata"
    docs: list[StoredDocument] = []

    for meta_file in meta_dir.glob("*.json"):
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            pdf_file = root / raw["pdf_filename"]
            if not pdf_file.exists():
                continue
            txt_name = raw.get("txt_filename")
            txt_file = (root / txt_name) if txt_name and (root / txt_name).exists() else None
            thumb_name = raw.get("thumb_filename")
            thumb_file = (meta_dir / thumb_name) if thumb_name and (meta_dir / thumb_name).exists() else None

            doc = StoredDocument(
                doc_id=raw["doc_id"],
                title=raw.get("title", raw["doc_id"]),
                created_at=raw.get("created_at", ""),
                page_count=int(raw.get("page_count", 1)),
                pdf_filename=raw["pdf_filename"],
                pdf_size_bytes=pdf_file.stat().st_size,
                txt_filename=txt_name if txt_file else None,
                thumb_filename=thumb_name if thumb_file else None,
                ocr_preview=raw.get("ocr_preview", ""),
                ocr_language=raw.get("ocr_language", ""),
                searchable_pdf=bool(raw.get("searchable_pdf", False)),
                pdf_path=str(pdf_file),
                txt_path=str(txt_file) if txt_file else None,
                thumb_path=str(thumb_file) if thumb_file else None,
            )
            if query.strip():
                q = query.strip().lower()
                full_ocr = txt_file.read_text(encoding="utf-8").lower() if txt_file else doc.ocr_preview.lower()
                if q not in doc.title.lower() and q not in doc.doc_id.lower() and q not in full_ocr:
                    continue
            docs.append(doc)
        except Exception:
            continue

    docs.sort(key=lambda d: d.created_at, reverse=True)
    return docs


def delete_stored_document(doc_id: str, *, storage_dir: Path | None = None) -> None:
    """Delete a stored document's PDF, OCR text, thumbnail, and metadata."""
    root = ensure_storage_dir(storage_dir)
    meta_dir = root / ".metadata"
    targets = [
        root / f"{doc_id}.pdf",
        root / f"{doc_id}.txt",
        meta_dir / f"{doc_id}.json",
        meta_dir / f"{doc_id}_thumb.jpg",
    ]
    deleted_any = False
    try:
        for path in targets:
            if path.exists():
                path.unlink()
                deleted_any = True
    except Exception as exc:
        raise StorageError(
            f"Không thể xóa tài liệu '{doc_id}'.",
            details=str(exc),
        ) from exc

    if not deleted_any:
        raise StorageError(
            f"Không tìm thấy tài liệu '{doc_id}' để xóa.",
            details=f"Thư mục: {root}",
        )
