"""Tests for multi-format image loading, EXIF orientation, and error handling."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from scanner.exceptions import CorruptedImageError, UnsupportedImageError
from scanner.image_io import encode_image_bytes, load_image_from_bytes, load_image_from_path


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("JPEG", ".jpg"), ("BMP", ".bmp"), ("WEBP", ".webp"), ("TIFF", ".tiff")])
def test_load_supported_formats(fmt: str, ext: str) -> None:
    img = Image.new("RGB", (240, 180), color=(40, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format=fmt)

    loaded = load_image_from_bytes(buf.getvalue(), f"photo{ext}")
    assert loaded.width == 240
    assert loaded.height == 180
    assert loaded.bgr.shape == (180, 240, 3)


def test_load_rgba_composites_white_background() -> None:
    rgba = Image.new("RGBA", (100, 100), color=(0, 0, 0, 0))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")

    loaded = load_image_from_bytes(buf.getvalue(), "transparent.png")
    assert loaded.bgr.shape == (100, 100, 3)
    assert np.all(loaded.bgr == 255)


def test_load_exif_orientation_transposes() -> None:
    img = Image.new("RGB", (300, 150), color=(255, 0, 0))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    loaded = load_image_from_bytes(buf.getvalue(), "mobile.jpg")
    assert loaded.exif_transposed is True
    assert loaded.width == 150
    assert loaded.height == 300


def test_load_resizes_oversized_image() -> None:
    arr = np.full((600, 1200, 3), 180, dtype=np.uint8)
    raw = encode_image_bytes(arr, ".png")
    loaded = load_image_from_bytes(raw, "huge.png", max_dimension=400)
    assert loaded.was_resized is True
    assert max(loaded.width, loaded.height) == 400
    assert loaded.original_width == 1200


def test_load_rejects_empty_and_corrupted_bytes() -> None:
    with pytest.raises(CorruptedImageError):
        load_image_from_bytes(b"", "empty.png")

    with pytest.raises(CorruptedImageError):
        load_image_from_bytes(b"not-an-image-at-all", "broken.jpg")


def test_load_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedImageError):
        load_image_from_bytes(b"hello", "notes.txt")


def test_load_rejects_too_small_image() -> None:
    tiny = Image.new("RGB", (16, 16), color=(255, 255, 255))
    buf = io.BytesIO()
    tiny.save(buf, format="PNG")
    with pytest.raises(CorruptedImageError):
        load_image_from_bytes(buf.getvalue(), "tiny.png")


def test_load_missing_path_raises(tmp_path) -> None:
    with pytest.raises(CorruptedImageError):
        load_image_from_path(tmp_path / "missing.png")
