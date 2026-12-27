"""Unit tests for dual-camera visual alignment, search hints, target loss, standstill hold, and calibration."""

import numpy as np

from tankbot_start_zone.models import (
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraCalibration,
    MarkerConfig,
    OdomSample,
    Pose2D,
)
from tankbot_start_zone.visual_alignment import AlignmentSettings, VisualAlignmentController


def _cal(confirmed: bool = True) -> CameraCalibration:
    return CameraCalibration(
        camera_matrix=np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.zeros(5, dtype=np.float64),
        width=640,
        height=480,
        confirmed=confirmed,
    )


def _frame(cam: str, detections: list[tuple[int, float]], stamp_s: float) -> ArucoFrameResult:
    items = []
    for mid, cx_px in detections:
        items.append(
            ArucoDetectionItem(
                marker_id=mid,
                semantic_role='east_exit_ref' if mid == 2 else 'ref',
                is_known_id=True,
                corners_px=[(cx_px - 20, 220.0), (cx_px + 20, 220.0), (cx_px + 20, 260.0), (cx_px - 20, 260.0)],
                centroid_px=(cx_px, 240.0),
                marker_area_px2=1600.0,
                quality=0.9,
                pose_valid=True,
                pose_cam=None,
                covariance_6x6=[0.0] * 36,
                reprojection_error_px=0.2,
                distance_m=1.0,
                viewing_angle_rad=0.0,
                source_camera=cam,
                stamp_s=stamp_s,
            )
        )
    return ArucoFrameResult(cam, f'camera_{cam}_optical_frame', stamp_s, 640, 480, True, True, 'OK', items)


def test_proportional_front_centering_and_standstill_verification():
    cfg = MarkerConfig()
    cal = _cal(True)
    ctrl = VisualAlignmentController(
        cfg,
        AlignmentSettings(center_tolerance_px=10.0, stability_duration_s=0.4, max_angular_speed_rps=0.5),
    )
    ctrl.reset(10.0)

    # Target right of center (u = 420 > 320) -> negative angular.z (CW/right turn)
    out_r = ctrl.step(10.0, _frame('front', [(2, 420.0)], 10.0), _frame('rear', [], 10.0), cal, cal, OdomSample(10.0, Pose2D(), 0.0, 0.0))
    assert out_r.angular_vel_cmd_rps < 0.0
    assert out_r.aligned is False

    # Target left of center (u = 220 < 320) -> positive angular.z (CCW/left turn)
    out_l = ctrl.step(10.1, _frame('front', [(2, 220.0)], 10.1), _frame('rear', [], 10.1), cal, cal, OdomSample(10.1, Pose2D(), 0.0, 0.0))
    assert out_l.angular_vel_cmd_rps > 0.0

    # Within tolerance while still moving -> holds 0 velocity, does not complete alignment
    out_mv = ctrl.step(10.2, _frame('front', [(2, 323.0)], 10.2), _frame('rear', [], 10.2), cal, cal, OdomSample(10.2, Pose2D(), 0.0, 0.2))
    assert out_mv.angular_vel_cmd_rps == 0.0
    assert out_mv.aligned is False
    assert out_mv.hold_elapsed_s == 0.0

    # Stationary inside tolerance across stability_duration_s (0.4 s) -> completes alignment
    ctrl.step(10.3, _frame('front', [(2, 323.0)], 10.3), _frame('rear', [], 10.3), cal, cal, OdomSample(10.3, Pose2D(), 0.0, 0.0))
    out_ok = ctrl.step(10.75, _frame('front', [(2, 322.0)], 10.75), _frame('rear', [], 10.75), cal, cal, OdomSample(10.75, Pose2D(), 0.0, 0.0))
    assert out_ok.aligned is True
    assert out_ok.robot_stationary is True
    assert out_ok.angular_vel_cmd_rps == 0.0


def test_rear_and_directional_hint_guidance_and_target_loss():
    cfg = MarkerConfig()
    cal = _cal(True)

    # Rear camera sees ID 2 on right half (u=400 > 320) -> shortest turn is LEFT (+CCW)
    ctrl_rear = VisualAlignmentController(cfg, AlignmentSettings(search_angular_speed_rps=0.3))
    ctrl_rear.reset(1.0)
    out_rear = ctrl_rear.step(1.0, _frame('front', [], 1.0), _frame('rear', [(2, 400.0)], 1.0), cal, cal, OdomSample(1.0, Pose2D(), 0.0, 0.0))
    assert out_rear.angular_vel_cmd_rps > 0.0
    assert out_rear.target_visible_rear is True

    # Front camera sees North (ID 0) -> configured hint is -1 (CW/right toward East)
    ctrl_hint = VisualAlignmentController(cfg, AlignmentSettings(search_angular_speed_rps=0.3))
    ctrl_hint.reset(1.0)
    out_hint = ctrl_hint.step(1.0, _frame('front', [(0, 310.0)], 1.0), _frame('rear', [], 1.0), cal, cal, OdomSample(1.0, Pose2D(), 0.0, 0.0))
    assert out_hint.angular_vel_cmd_rps < 0.0

    # Sudden target loss -> grace window holds zero velocity, then sweep limit triggers failure
    ctrl_loss = VisualAlignmentController(
        cfg,
        AlignmentSettings(target_loss_grace_s=0.25, max_sweep_rad=1.5, search_angular_speed_rps=0.6),
    )
    ctrl_loss.reset(10.0)
    ctrl_loss.step(10.0, _frame('front', [(2, 320.0)], 10.0), _frame('rear', [], 10.0), cal, cal, OdomSample(10.0, Pose2D(), 0.0, 0.0))

    out_grace = ctrl_loss.step(10.1, _frame('front', [], 10.1), _frame('rear', [], 10.1), cal, cal, OdomSample(10.1, Pose2D(), 0.0, 0.0))
    assert out_grace.angular_vel_cmd_rps == 0.0
    assert out_grace.failed is False

    # Past grace window and past sweep limit -> fails cleanly
    failed = False
    for k in range(1, 50):
        t = 10.4 + k * 0.05
        out = ctrl_loss.step(t, _frame('front', [], t), _frame('rear', [], t), cal, cal, OdomSample(t, Pose2D(0.0, 0.0, min(2.0, k * 0.08)), 0.0, 0.5))
        if out.failed:
            failed = True
            assert out.angular_vel_cmd_rps == 0.0
            break
    assert failed is True


def test_missing_calibration_fails_alignment_when_required():
    ctrl = VisualAlignmentController(MarkerConfig(), AlignmentSettings(require_calibrated_center=True))
    ctrl.reset(1.0)
    out = ctrl.step(1.0, _frame('front', [(2, 320.0)], 1.0), None, front_cal=None, rear_cal=None, odom=OdomSample(1.0, Pose2D(), 0.0, 0.0))
    assert out.failed is True
    assert out.aligned is False
    assert 'calibration' in out.reason.lower()
