"""Unit tests for dual-camera OpenCV ArUco detection, calibration, filtering, and staleness."""

import math
import cv2
import numpy as np

from tankbot_start_zone.aruco_detector import ArucoDetectorEngine, DetectorSettings
from tankbot_start_zone.models import CameraCalibration, MarkerConfig


def _make_calibration(confirmed: bool = True) -> CameraCalibration:
    fx = 320.0
    k = np.array([[fx, 0.0, 320.0], [0.0, fx, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CameraCalibration(
        camera_matrix=k,
        dist_coeffs=np.zeros(5, dtype=np.float64),
        width=640,
        height=480,
        confirmed=confirmed,
    )


def _render_projected_markers(
    markers_cam_xyz: list[tuple[int, float, float, float, float]],
    cal: CameraCalibration,
    dictionary_name: str = 'DICT_4X4_50',
) -> np.ndarray:
    """Render test ArUco markers at exact camera-optical (x, y, z) positions via cv2.projectPoints."""
    w, h = cal.width, cal.height
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))

    for marker_id, tx, ty, tz, size_m in markers_cam_xyz:
        half = 0.5 * size_m
        obj_pts = np.array(
            [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
            dtype=np.float32,
        )
        # Facing camera head-on: marker +Z points toward -Z_cam -> 180 deg around X_cam
        rvec = np.array([[math.pi], [0.0], [0.0]], dtype=np.float64)
        tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, cal.camera_matrix, cal.dist_coeffs)
        dst = proj.reshape(4, 2).astype(np.float32)

        tile_px = 160
        border = 24
        full_px = tile_px + 2 * border
        marker_gray = cv2.aruco.generateImageMarker(dictionary, marker_id, tile_px)
        card = np.full((full_px, full_px, 3), 250, dtype=np.uint8)
        card[border:border + tile_px, border:border + tile_px] = cv2.cvtColor(
            marker_gray, cv2.COLOR_GRAY2BGR
        )
        src = np.array(
            [
                [border, border],
                [border + tile_px - 1, border],
                [border + tile_px - 1, border + tile_px - 1],
                [border, border + tile_px - 1],
            ],
            dtype=np.float32,
        )
        h_mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(card, h_mat, (w, h), flags=cv2.INTER_NEAREST)
        mask = np.zeros((h, w), dtype=np.uint8)
        card_corners = np.array(
            [[[0.0, 0.0]], [[float(full_px - 1), 0.0]], [[float(full_px - 1), float(full_px - 1)]], [[0.0, float(full_px - 1)]]],
            dtype=np.float32,
        )
        cv2.fillConvexPoly(mask, np.round(cv2.perspectiveTransform(card_corners, h_mat)).astype(np.int32), 255)
        img[mask > 0] = warped[mask > 0]
    return img


def test_front_and_rear_camera_marker_detection():
    cal = _make_calibration(confirmed=True)
    engine = ArucoDetectorEngine(MarkerConfig())

    front_img = _render_projected_markers([(2, 0.0, 0.0, 1.0, 0.20)], cal)
    rear_img = _render_projected_markers([(1, 0.15, 0.0, 1.2, 0.20)], cal)

    f_res, f_ann = engine.process_image(
        front_img,
        camera_name='front',
        frame_id='camera_front_optical_frame',
        stamp_s=10.0,
        now_s=10.05,
        calibration=cal,
        draw_annotated=True,
    )
    r_res, _ = engine.process_image(
        rear_img,
        camera_name='rear',
        frame_id='camera_rear_optical_frame',
        stamp_s=10.0,
        now_s=10.05,
        calibration=cal,
        draw_annotated=False,
    )

    assert f_res.valid is True
    assert f_res.calibrated is True
    assert [d.marker_id for d in f_res.detections] == [2]
    det_f = f_res.detections[0]
    assert det_f.source_camera == 'front'
    assert det_f.pose_valid is True
    assert len(det_f.corners_px) == 4
    assert abs(det_f.centroid_px[0] - 320.0) < 2.0
    assert abs(det_f.distance_m - 1.0) < 0.03
    assert f_ann is not None and f_ann.shape == front_img.shape

    assert r_res.valid is True
    assert [d.marker_id for d in r_res.detections] == [1]
    det_r = r_res.detections[0]
    assert det_r.source_camera == 'rear'
    assert det_r.pose_valid is True
    assert abs(det_r.distance_m - math.hypot(0.15, 1.2)) < 0.04


def test_multiple_simultaneous_markers():
    cal = _make_calibration(confirmed=True)
    engine = ArucoDetectorEngine(MarkerConfig())
    img = _render_projected_markers([(0, -0.45, 0.0, 1.5, 0.20), (2, 0.45, 0.0, 1.5, 0.20)], cal)

    res, _ = engine.process_image(
        img,
        camera_name='front',
        frame_id='camera_front_optical_frame',
        stamp_s=5.0,
        now_s=5.02,
        calibration=cal,
    )
    ids = sorted(d.marker_id for d in res.detections)
    assert ids == [0, 2]
    assert all(d.pose_valid for d in res.detections)


def test_unknown_marker_ids_filtered_and_tagged():
    cal = _make_calibration(confirmed=True)
    img = _render_projected_markers([(2, -0.35, 0.0, 1.4, 0.20), (42, 0.35, 0.0, 1.4, 0.20)], cal)

    strict_engine = ArucoDetectorEngine(MarkerConfig(filter_unknown_ids=True))
    strict_res, _ = strict_engine.process_image(
        img, 'front', 'camera_front_optical_frame', 1.0, 1.01, cal
    )
    assert [d.marker_id for d in strict_res.detections] == [2]
    assert 42 in strict_res.filtered_unknown_ids

    pass_engine = ArucoDetectorEngine(MarkerConfig(filter_unknown_ids=False))
    pass_res, _ = pass_engine.process_image(
        img, 'front', 'camera_front_optical_frame', 1.0, 1.01, cal
    )
    by_id = {d.marker_id: d for d in pass_res.detections}
    assert 42 in by_id
    assert by_id[42].is_known_id is False
    assert by_id[2].is_known_id is True


def test_missing_camera_calibration_withholds_3d_pose():
    cal_render = _make_calibration(confirmed=True)
    img = _render_projected_markers([(2, 0.0, 0.0, 1.0, 0.20)], cal_render)
    engine = ArucoDetectorEngine(MarkerConfig())

    res_none, _ = engine.process_image(
        img, 'front', 'camera_front_optical_frame', 2.0, 2.01, calibration=None
    )
    assert res_none.valid is True
    assert res_none.calibrated is False
    assert len(res_none.detections) == 1
    assert res_none.detections[0].marker_id == 2
    assert res_none.detections[0].pose_valid is False
    assert res_none.detections[0].pose_cam is None

    unconf_cal = _make_calibration(confirmed=False)
    res_unconf, _ = engine.process_image(
        img, 'front', 'camera_front_optical_frame', 2.0, 2.01, calibration=unconf_cal
    )
    assert res_unconf.calibrated is False
    assert res_unconf.detections[0].pose_valid is False


def test_stale_image_and_future_timestamp_rejected():
    cal = _make_calibration(confirmed=True)
    img = _render_projected_markers([(2, 0.0, 0.0, 1.0, 0.20)], cal)
    engine = ArucoDetectorEngine(MarkerConfig(), DetectorSettings(max_image_age_s=0.5))

    stale_res, _ = engine.process_image(
        img, 'front', 'camera_front_optical_frame', stamp_s=10.0, now_s=10.8, calibration=cal
    )
    assert stale_res.valid is False
    assert len(stale_res.detections) == 0
    assert 'Stale' in stale_res.diagnostic_note

    future_res, _ = engine.process_image(
        img, 'front', 'camera_front_optical_frame', stamp_s=12.0, now_s=10.0, calibration=cal
    )
    assert future_res.valid is False
    assert 'Future' in future_res.diagnostic_note
