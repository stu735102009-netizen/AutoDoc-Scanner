"""Tests for automatic document detection and perspective warping."""

from __future__ import annotations

import numpy as np
import pytest

from scanner.detector import detect_document_corners, four_point_transform, order_points
from scanner.exceptions import DocumentNotFoundError, InvalidEditParametersError
from scanner.image_io import load_image_from_bytes
from scanner.samples import generate_sample_cases, make_synthetic_page, place_page_on_background


def test_order_points_handles_shuffled_quad() -> None:
    pts = np.array([[400, 500], [50, 40], [420, 60], [40, 490]], dtype=np.float32)
    ordered = order_points(pts)
    assert tuple(ordered[0]) == (50.0, 40.0)   # TL
    assert tuple(ordered[1]) == (420.0, 60.0)  # TR
    assert tuple(ordered[2]) == (400.0, 500.0) # BR
    assert tuple(ordered[3]) == (40.0, 490.0)  # BL


def test_detect_all_synthetic_lighting_and_pose_samples() -> None:
    samples = generate_sample_cases()
    for use_dl in (True, False):
        for sample in samples:
            loaded = load_image_from_bytes(sample.image_bytes, sample.filename)
            det = detect_document_corners(loaded.bgr, return_debug=True, use_deep_learning=use_dl)
            assert det.found is sample.expect_detected, (
                f"Unexpected detection (use_dl={use_dl}) for {sample.filename}: "
                f"found={det.found}, msg={det.message}"
            )
            if sample.expect_detected:
                warped = four_point_transform(loaded.bgr, det.corners)
                assert warped.shape[0] >= 200 and warped.shape[1] >= 200


def test_four_point_transform_validation_errors() -> None:
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    with pytest.raises(InvalidEditParametersError):
        four_point_transform(img, np.array([[0, 0], [10, 10]], dtype=np.float32))

    with pytest.raises(DocumentNotFoundError):
        tiny_quad = np.array([[10, 10], [15, 10], [15, 15], [10, 15]], dtype=np.float32)
        four_point_transform(img, tiny_quad)


def test_detect_white_paper_on_pale_colored_desk() -> None:
    page = make_synthetic_page(680, 900)
    # Pale warm beige/pinkish desk with similar luminance to paper, challenging pure grayscale Canny.
    pale_desk_img = place_page_on_background(
        page,
        canvas_w=1200,
        canvas_h=960,
        dst_corners=np.array([[280, 100], [910, 115], [935, 855], [250, 840]], dtype=np.float32),
        bg_color=(188, 200, 224),
        add_wood_texture=True,
    )
    det = detect_document_corners(pale_desk_img, return_debug=False)
    assert det.found is True, f"Failed on pale desk: {det.message}"
    warped = four_point_transform(pale_desk_img, det.corners)
    assert warped.shape[0] >= 300 and warped.shape[1] >= 250


def test_detector_corner_accuracy_and_steep_perspective_aspect_ratio() -> None:
    page = make_synthetic_page(700, 990)  # A4 aspect ratio (W/H = 0.707)
    # Real 3D camera projection tilted 42 degrees backward (f=1100 px) -> severely foreshortened trapezoid
    f = 1100.0
    theta = np.radians(42.0)
    z0 = 1450.0
    pts_3d = np.array(
        [[-350, -495, 0], [350, -495, 0], [350, 495, 0], [-350, 495, 0]],
        dtype=np.float64,
    )
    rot_x = np.array(
        [[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    proj = (pts_3d @ rot_x.T) + np.array([0.0, 0.0, z0])
    gt = np.column_stack([600.0 + f * proj[:, 0] / proj[:, 2], 480.0 + f * proj[:, 1] / proj[:, 2]]).astype(np.float32)

    steep_scene = place_page_on_background(
        page,
        canvas_w=1200,
        canvas_h=960,
        dst_corners=gt,
        bg_color=(42, 48, 58),
    )

    for use_dl in (True, False):
        det = detect_document_corners(steep_scene, return_debug=False, use_deep_learning=use_dl)
        assert det.found is True
        err = float(np.mean(np.linalg.norm(det.corners - gt, axis=1)))
        assert err < 20.0, f"Corner error too high (use_dl={use_dl}): {err:.2f}px"

    warped = four_point_transform(steep_scene, gt)
    aspect_wh = warped.shape[1] / max(1.0, float(warped.shape[0]))
    # True A4 aspect ratio (0.707) should be recovered cleanly instead of compressed trapezoid (~1.05+)
    assert 0.60 <= aspect_wh <= 0.85
