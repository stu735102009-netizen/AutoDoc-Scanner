"""Tests for rotation, deskew, cropping, brightness/contrast, and scan modes."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from scanner.editor import (
    EditConfig,
    adjust_brightness_contrast,
    apply_edit_pipeline,
    apply_scan_mode,
    crop_margins_percent,
    estimate_skew_angle,
    rotate_90,
    rotate_angle,
)
from scanner.exceptions import InvalidEditParametersError
from scanner.samples import make_synthetic_page


def test_rotate_90_dimensions() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    r1 = rotate_90(img, 1)
    assert r1.shape == (200, 100, 3)
    r2 = rotate_90(img, 2)
    assert r2.shape == (100, 200, 3)
    r4 = rotate_90(img, 4)
    assert r4.shape == (100, 200, 3)


def test_rotate_angle_and_estimate_skew() -> None:
    page = make_synthetic_page(600, 800)
    tilted = rotate_angle(page, -4.5, expand=True)
    est = estimate_skew_angle(tilted)
    assert 2.0 <= abs(est) <= 7.5

    with pytest.raises(InvalidEditParametersError):
        rotate_angle(page, 250.0)


def test_crop_margins_percent_and_validation() -> None:
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    cropped = crop_margins_percent(img, left_pct=10.0, right_pct=10.0, top_pct=25.0, bottom_pct=25.0)
    assert cropped.shape == (100, 320, 3)

    with pytest.raises(InvalidEditParametersError):
        crop_margins_percent(img, left_pct=50.0, right_pct=50.0)


def test_brightness_contrast_and_scan_modes() -> None:
    page = make_synthetic_page(400, 500)
    bright = adjust_brightness_contrast(page, brightness=30, contrast=1.2, sharpness=0.8)
    assert bright.shape == page.shape
    assert float(bright.mean()) >= float(page.mean()) - 1.0

    for mode in ("original", "enhance_color", "grayscale", "magic_bw", "adaptive_bw", "sauvola_bw"):
        out = apply_scan_mode(page, mode)  # type: ignore[arg-type]
        assert out.shape == page.shape
        assert out.dtype == np.uint8

    with pytest.raises(InvalidEditParametersError):
        apply_scan_mode(page, "unknown_mode")  # type: ignore[arg-type]


def test_apply_edit_pipeline() -> None:
    page = make_synthetic_page(400, 600)
    cfg = EditConfig(
        rotate_90_steps=1,
        fine_angle_deg=1.5,
        crop_left_pct=5.0,
        crop_right_pct=5.0,
        brightness=10,
        contrast=1.15,
        sharpness=0.5,
        scan_mode="magic_bw",
    )
    out = apply_edit_pipeline(page, cfg)
    assert out.ndim == 3 and out.shape[2] == 3
    assert out.shape[1] > out.shape[0]  # rotated 90 deg from portrait to landscape
