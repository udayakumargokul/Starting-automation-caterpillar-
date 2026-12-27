"""Unit tests for semantic exit-reference estimation and availability gating."""

import math

from tankbot_start_zone.exit_reference import ExitReferenceEstimator, ExitReferenceSettings
from tankbot_start_zone.models import (
    AlignmentOutput,
    ArucoDetectionItem,
    ArucoFrameResult,
    ExitReferenceStatus,
    LandmarkMapSnapshot,
    LandmarkState,
    MarkerConfig,
    OdomSample,
    Pose2D,
)


def _sample_landmark(marker_id: int = 2, unc: float = 0.05) -> LandmarkState:
    return LandmarkState(
        marker_id=marker_id,
        semantic_role='east_exit_ref',
        x=1.5,
        y=0.0,
        z=0.25,
        yaw=math.pi,
        orientation_valid=True,
        is_target_exit=(marker_id == 2),
        position_variance_m2=unc * unc,
        yaw_variance_rad2=0.01,
        observation_count=5,
        observed_by={'front'},
        first_seen_s=1.0,
        last_seen_s=2.0,
        last_quality=0.9,
    )


def test_exit_reference_levels_and_boundaries():
    cfg = MarkerConfig(exit_offset_confirmed=False)
    est = ExitReferenceEstimator(cfg, ExitReferenceSettings(planner_supports_local_reference=False))
    odom = OdomSample(2.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0)

    # 1. Unavailable when nothing seen
    r0 = est.evaluate(2.0, None, None, None, None, odom)
    assert r0.status == ExitReferenceStatus.UNAVAILABLE
    assert r0.available is False

    # 2. Marker identified in 2D only (no 3D landmark map)
    det2d = ArucoDetectionItem(
        marker_id=2,
        semantic_role='east_exit_ref',
        is_known_id=True,
        corners_px=[(300.0, 220.0), (340.0, 220.0), (340.0, 260.0), (300.0, 260.0)],
        centroid_px=(320.0, 240.0),
        marker_area_px2=1600.0,
        quality=0.8,
        pose_valid=False,
        pose_cam=None,
        covariance_6x6=[0.0] * 36,
        reprojection_error_px=0.0,
        distance_m=0.0,
        viewing_angle_rad=0.0,
        source_camera='front',
        stamp_s=2.0,
    )
    fr2d = ArucoFrameResult('front', 'camera_front_optical_frame', 2.0, 640, 480, False, True, 'OK', [det2d])
    r1 = est.evaluate(2.0, None, None, fr2d, None, odom)
    assert r1.status == ExitReferenceStatus.MARKER_IDENTIFIED
    assert r1.available is False
    assert r1.position_valid is False

    # 3. Relative localized without confirmed exit offset -> unavailable for strict planner
    lm_map = LandmarkMapSnapshot(2.0, 'start_zone_local', False, True, True, True, 'OK', [_sample_landmark(2, 0.05)])
    r2 = est.evaluate(2.0, lm_map, None, fr2d, None, odom)
    assert r2.status == ExitReferenceStatus.RELATIVE_LOCALIZED
    assert r2.available is False
    assert r2.is_absolute_arena_pose is False

    # 4. Visually aligned with local bearing support explicitly enabled
    aligned = AlignmentOutput(True, True, False, 1.0, 0.002, 0.0, 0.6, 0.2, True, True, False, 'Aligned')
    est_local = ExitReferenceEstimator(cfg, ExitReferenceSettings(planner_supports_local_reference=True))
    r3 = est_local.evaluate(2.0, lm_map, aligned, fr2d, None, odom)
    assert r3.status == ExitReferenceStatus.VISUALLY_ALIGNED
    assert r3.available is True
    assert r3.direction_valid is True
    assert r3.position_valid is False

    # 5. Verified exit pose when exit_offset_confirmed=True and uncertainty within bounds
    cfg_conf = MarkerConfig(exit_offset_confirmed=True)
    est_conf = ExitReferenceEstimator(cfg_conf, ExitReferenceSettings(default_exit_standoff_m=0.6))
    r4 = est_conf.evaluate(2.0, lm_map, aligned, fr2d, None, odom)
    assert r4.status == ExitReferenceStatus.VERIFIED_EXIT_POSE
    assert r4.available is True
    assert r4.position_valid is True
    assert r4.exit_pose_local is not None
    assert abs(r4.exit_pose_local.x - 0.9) < 0.05


def test_excessive_uncertainty_withholds_exit_reference():
    cfg = MarkerConfig(exit_offset_confirmed=True)
    est = ExitReferenceEstimator(cfg, ExitReferenceSettings(max_position_uncertainty_m=0.20))
    lm_map = LandmarkMapSnapshot(2.0, 'start_zone_local', False, True, True, True, 'OK', [_sample_landmark(2, 0.65)])
    res = est.evaluate(2.0, lm_map, None, None, None, OdomSample(2.0, Pose2D(), 0.0, 0.0))
    assert res.status == ExitReferenceStatus.RELATIVE_LOCALIZED
    assert res.available is False
    assert res.position_uncertainty_m > 0.20


def test_stale_or_missing_odom_never_substitutes_origin_pose():
    cfg = MarkerConfig(exit_offset_confirmed=True)
    est = ExitReferenceEstimator(cfg, ExitReferenceSettings(odom_freshness_s=0.5))
    lm_map = LandmarkMapSnapshot(10.0, 'start_zone_local', False, True, True, True, 'OK', [_sample_landmark(2, 0.05)])

    # Missing odometry
    res_none = est.evaluate(10.0, lm_map, None, None, None, odom=None)
    assert res_none.available is False
    assert res_none.direction_valid is False
    assert res_none.position_valid is False
    assert res_none.exit_pose_local is None

    # Stale odometry
    stale_odom = OdomSample(5.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0)
    res_stale = est.evaluate(10.0, lm_map, None, None, None, odom=stale_odom)
    assert res_stale.available is False
    assert res_stale.exit_pose_local is None

