"""Synthetic multi-condition document sample generator for testing & demos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scanner.image_io import encode_image_bytes

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@dataclass(slots=True)
class SampleCase:
    """Metadata and bytes for a test/demo document sample."""

    key: str
    filename: str
    label: str
    description: str
    expect_detected: bool
    image_bytes: bytes


def _load_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_synthetic_page(
    width: int = 720,
    height: int = 980,
    *,
    title: str = "BIÊN BẢN QUÉT TÀI LIỆU",
    lines: list[str] | None = None,
) -> np.ndarray:
    """Render a crisp white paper page with black Vietnamese & English text."""
    pil_img = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(pil_img)

    title_font = _load_pil_font(34)
    body_font = _load_pil_font(22)
    small_font = _load_pil_font(18)

    # Header bar & frame
    draw.rectangle([42, 42, width - 42, height - 42], outline=(210, 214, 220), width=2)
    draw.text((70, 78), title, fill=(15, 23, 42), font=title_font)
    draw.line([(70, 132), (width - 70, 132)], fill=(37, 99, 235), width=4)

    default_lines = lines or [
        "1. Hệ thống tự động phát hiện đường viền 4 cạnh.",
        "2. Cắt phối cảnh và làm phẳng trang tài liệu.",
        "3. Chỉnh sửa: xoay, cắt, độ sáng, tương phản.",
        "4. Chuyển đổi sang PDF một hoặc nhiều trang.",
        "5. Nhận diện văn bản OCR tiếng Việt và tiếng Anh.",
        "",
        "Document Scanner Verification Sample - 2026",
        "Invoice ID: INV-2026-0842 | Total: $1,250.00",
        "Status: APPROVED FOR ARCHIVING",
    ]
    y = 175
    for idx, line in enumerate(default_lines):
        font = body_font if idx < 5 else small_font
        color = (20, 25, 35) if idx < 5 else (55, 65, 81)
        draw.text((70, y), line, fill=color, font=font)
        y += 58 if line else 30

    # Add a mock stamp / signature box near bottom
    draw.rectangle([width - 280, height - 210, width - 70, height - 95], outline=(220, 38, 38), width=3)
    draw.text((width - 255, height - 170), "ĐÃ KIỂM TRA", fill=(220, 38, 38), font=body_font)

    rgb = np.asarray(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def place_page_on_background(
    page_bgr: np.ndarray,
    *,
    canvas_w: int = 1280,
    canvas_h: int = 960,
    dst_corners: np.ndarray | None = None,
    bg_color: tuple[int, int, int] = (45, 52, 64),
    add_wood_texture: bool = False,
) -> np.ndarray:
    """Warp a synthetic page onto a background canvas at the given perspective corners."""
    bg = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
    if add_wood_texture:
        rng = np.random.default_rng(42)
        stripes = np.sin(np.linspace(0, 18 * np.pi, canvas_h))[:, None] * 14.0
        noise = rng.normal(0, 5, (canvas_h, canvas_w, 1))
        bg = np.clip(bg.astype(np.float32) + stripes[:, :, None] + noise, 0, 255).astype(np.uint8)

    ph, pw = page_bgr.shape[:2]
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    if dst_corners is None:
        dst_corners = np.array(
            [
                [canvas_w * 0.24, canvas_h * 0.10],
                [canvas_w * 0.76, canvas_h * 0.12],
                [canvas_w * 0.80, canvas_h * 0.90],
                [canvas_w * 0.20, canvas_h * 0.88],
            ],
            dtype=np.float32,
        )

    mat = cv2.getPerspectiveTransform(src, dst_corners.astype(np.float32))
    warped_page = cv2.warpPerspective(page_bgr, mat, (canvas_w, canvas_h), borderValue=(0, 0, 0))

    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_corners.astype(np.int32), 255)
    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) > 0

    out = bg.copy()
    out[mask_3] = warped_page[mask_3]
    return out


def generate_sample_cases() -> list[SampleCase]:
    """Build all 6 representative test cases covering normal, skewed, shadow, low-light, rotated, and negative."""
    page = make_synthetic_page()

    # 1. Clean high-contrast PNG
    clean_img = place_page_on_background(
        page,
        dst_corners=np.array([[300, 90], [970, 95], [985, 870], [290, 865]], dtype=np.float32),
        bg_color=(36, 42, 54),
    )

    # 2. Perspective-skewed photo on textured wooden desk
    skewed_img = place_page_on_background(
        page,
        dst_corners=np.array([[360, 130], [920, 85], [1050, 860], [220, 830]], dtype=np.float32),
        bg_color=(86, 118, 156),
        add_wood_texture=True,
    )

    # 3. Heavy diagonal cast shadow across page
    shadow_img = place_page_on_background(
        page,
        dst_corners=np.array([[280, 100], [960, 115], [945, 860], [270, 850]], dtype=np.float32),
        bg_color=(52, 58, 66),
    )
    yy, xx = np.mgrid[0 : shadow_img.shape[0], 0 : shadow_img.shape[1]]
    shadow_mask = (0.75 * xx + 0.65 * yy) > 950
    shadow_float = shadow_img.astype(np.float32)
    shadow_float[shadow_mask] *= 0.42
    shadow_img = np.clip(shadow_float, 0, 255).astype(np.uint8)

    # 4. Low-light noisy mobile camera simulation
    low_light = place_page_on_background(
        page,
        dst_corners=np.array([[310, 110], [940, 120], [955, 855], [295, 845]], dtype=np.float32),
        bg_color=(24, 24, 28),
    )
    rng = np.random.default_rng(7)
    low_light = np.clip(
        low_light.astype(np.float32) * 0.48 + rng.normal(0, 7.5, low_light.shape),
        0,
        255,
    ).astype(np.uint8)

    # 5. Rotated 90 degrees clockwise
    rotated_90 = cv2.rotate(clean_img, cv2.ROTATE_90_CLOCKWISE)

    # 6. Negative case: empty uniform textured surface (no document)
    blank_desk = np.full((720, 960, 3), (120, 124, 130), dtype=np.uint8)
    blank_desk = np.clip(blank_desk.astype(np.float32) + rng.normal(0, 1.5, blank_desk.shape), 0, 255).astype(
        np.uint8
    )

    return [
        SampleCase(
            key="clean",
            filename="01_clean_document.png",
            label="1. Tài liệu rõ nét (nền tối)",
            description="Tài liệu chữ Việt/Anh trên nền tối tương phản cao.",
            expect_detected=True,
            image_bytes=encode_image_bytes(clean_img, ".png"),
        ),
        SampleCase(
            key="skewed",
            filename="02_skewed_perspective.jpg",
            label="2. Tài liệu chụp nghiêng phối cảnh",
            description="Góc chụp nghiêng hình thang trên mặt bàn vân gỗ.",
            expect_detected=True,
            image_bytes=encode_image_bytes(skewed_img, ".jpg", quality=92),
        ),
        SampleCase(
            key="shadow",
            filename="03_heavy_shadow.jpg",
            label="3. Tài liệu có bóng đổ mạnh",
            description="Ánh sáng không đều với bóng râm chéo qua trang giấy.",
            expect_detected=True,
            image_bytes=encode_image_bytes(shadow_img, ".jpg", quality=92),
        ),
        SampleCase(
            key="low_light",
            filename="04_low_light_noisy.jpg",
            label="4. Ảnh thiếu sáng & nhiễu hạt",
            description="Mô phỏng ảnh chụp điện thoại trong phòng tối.",
            expect_detected=True,
            image_bytes=encode_image_bytes(low_light, ".jpg", quality=88),
        ),
        SampleCase(
            key="rotated",
            filename="05_rotated_90.jpg",
            label="5. Tài liệu xoay ngang 90°",
            description="Ảnh chụp bị xoay ngang cần xoay lại sau khi quét.",
            expect_detected=True,
            image_bytes=encode_image_bytes(rotated_90, ".jpg", quality=92),
        ),
        SampleCase(
            key="no_doc",
            filename="06_no_document_error.png",
            label="6. Ảnh không chứa tài liệu (kiểm thử lỗi)",
            description="Bề mặt trống để kiểm tra cảnh báo khi không tìm thấy tài liệu.",
            expect_detected=False,
            image_bytes=encode_image_bytes(blank_desk, ".png"),
        ),
    ]


def write_samples_to_disk(output_dir: Path | None = None) -> list[Path]:
    """Generate and save sample test images into the samples/ folder."""
    target = Path(output_dir) if output_dir is not None else SAMPLES_DIR
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sample in generate_sample_cases():
        out_path = target / sample.filename
        out_path.write_bytes(sample.image_bytes)
        written.append(out_path)
    return written
