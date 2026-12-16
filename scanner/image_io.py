"""Multi-format image loading, EXIF normalization, validation, and encoding helpers."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from scanner.exceptions import CorruptedImageError, UnsupportedImageError

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:  # pragma: no cover - optional at import time
    HEIF_SUPPORTED = False

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
)

# Cap huge phone photos (e.g., 48MP) to avoid excessive memory usage while preserving clarity.
DEFAULT_MAX_DIMENSION = 2400
MIN_IMAGE_DIMENSION = 32


@dataclass(slots=True)
class LoadedImage:
    """Normalized BGR image and metadata loaded from file, bytes, or camera."""

    bgr: np.ndarray
    filename: str
    original_width: int
    original_height: int
    source_format: str
    was_resized: bool = False
    exif_transposed: bool = False

    @property
    def width(self) -> int:
        return int(self.bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.bgr.shape[0])


def validate_extension(filename: str) -> str:
    """Return normalized lowercase extension or raise UnsupportedImageError."""
    suffix = Path(filename).suffix.lower()
    if not suffix:
        return ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageError(
            f"Định dạng tệp '{suffix}' không được hỗ trợ.",
            details=f"Tệp '{filename}' không nằm trong danh sách định dạng cho phép: {', '.join(SUPPORTED_EXTENSIONS)}.",
        )
    if suffix in (".heic", ".heif") and not HEIF_SUPPORTED:
        raise UnsupportedImageError(
            "Chưa hỗ trợ đọc ảnh HEIC/HEIF trên môi trường hiện tại.",
            details="Thiếu thư viện pillow-heif để giải mã ảnh iPhone HEIC/HEIF.",
            suggestion="Cài đặt pillow-heif hoặc chuyển ảnh sang JPG/PNG.",
        )
    return suffix


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert any PIL image mode (RGB, RGBA, L, P, CMYK, I;16) safely to 3-channel uint8 BGR."""
    if pil_image.mode == "RGBA":
        background = Image.new("RGB", pil_image.size, (255, 255, 255))
        background.paste(pil_image, mask=pil_image.split()[3])
        rgb = np.asarray(background, dtype=np.uint8)
    elif pil_image.mode == "LA":
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        rgb = np.asarray(background, dtype=np.uint8)
    elif pil_image.mode == "I;16" or pil_image.mode.startswith("I;16"):
        arr = np.asarray(pil_image, dtype=np.float32)
        if arr.max() > 0:
            arr = (arr / arr.max()) * 255.0
        gray = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_from_bytes(
    data: bytes,
    filename: str = "image.png",
    *,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> LoadedImage:
    """Load, validate, EXIF-orient, and normalize an image from raw bytes."""
    if not data:
        raise CorruptedImageError(
            "Dữ liệu ảnh trống (0 byte).",
            details=f"Tệp '{filename}' không chứa dữ liệu.",
        )

    ext = validate_extension(filename)

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            source_format = (img.format or ext.lstrip(".") or "UNKNOWN").upper()
            orig_w, orig_h = img.size

            orientation = img.getexif().get(274, 1) if hasattr(img, "getexif") else 1
            oriented = ImageOps.exif_transpose(img)
            exif_transposed = orientation not in (None, 1)

            if oriented.width < MIN_IMAGE_DIMENSION or oriented.height < MIN_IMAGE_DIMENSION:
                raise CorruptedImageError(
                    "Kích thước ảnh quá nhỏ để xử lý.",
                    details=(
                        f"Ảnh '{filename}' có kích thước {oriented.width}x{oriented.height}px, "
                        f"yêu cầu tối thiểu {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
                    ),
                    suggestion="Vui lòng chọn ảnh có độ phân giải rõ nét hơn.",
                )

            bgr = _pil_to_bgr(oriented)
    except (UnsupportedImageError, CorruptedImageError):
        raise
    except UnidentifiedImageError as exc:
        raise CorruptedImageError(
            f"Không thể nhận diện dữ liệu ảnh '{filename}'.",
            details=f"Tệp có thể bị hỏng hoặc không phải tệp ảnh hợp lệ ({exc}).",
        ) from exc
    except Exception as exc:
        # Fallback to OpenCV decoder in case of unusual BMP/TIFF headers.
        arr = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            raise CorruptedImageError(
                f"Không thể giải mã tệp ảnh '{filename}'.",
                details=str(exc),
            ) from exc
        bgr = decoded
        orig_h, orig_w = bgr.shape[:2]
        source_format = ext.lstrip(".").upper() or "OPENCV"
        exif_transposed = False
        if orig_w < MIN_IMAGE_DIMENSION or orig_h < MIN_IMAGE_DIMENSION:
            raise CorruptedImageError(
                "Kích thước ảnh quá nhỏ để xử lý.",
                details=f"Kích thước: {orig_w}x{orig_h}px.",
            )

    was_resized = False
    h, w = bgr.shape[:2]
    if max_dimension > 0 and max(h, w) > max_dimension:
        scale = max_dimension / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        was_resized = True

    return LoadedImage(
        bgr=bgr,
        filename=filename,
        original_width=orig_w,
        original_height=orig_h,
        source_format=source_format,
        was_resized=was_resized,
        exif_transposed=exif_transposed,
    )


def load_image_from_path(
    path: str | Path,
    *,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> LoadedImage:
    """Load an image file from disk with full validation."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise CorruptedImageError(
            f"Không tìm thấy tệp ảnh '{file_path}'.",
            details="Đường dẫn không tồn tại hoặc không phải tệp hợp lệ.",
        )
    data = file_path.read_bytes()
    return load_image_from_bytes(data, file_path.name, max_dimension=max_dimension)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to RGB."""
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert a BGR numpy array to a PIL RGB Image."""
    return Image.fromarray(bgr_to_rgb(bgr))


def encode_image_bytes(bgr: np.ndarray, ext: str = ".png", quality: int = 95) -> bytes:
    """Encode a BGR image into PNG or JPEG bytes."""
    norm_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    params: list[int] = []
    if norm_ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 10, 100))]
    ok, buf = cv2.imencode(norm_ext, bgr, params)
    if not ok:
        raise CorruptedImageError(
            f"Không thể mã hóa ảnh sang định dạng {norm_ext}.",
            details="cv2.imencode trả về False.",
        )
    return buf.tobytes()
