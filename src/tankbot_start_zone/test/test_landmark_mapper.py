"""Unit tests for dual-camera relative landmark mapping and extrinsics/staleness guards."""

import math
import numpy as np

from tankbot_start_zone.geometry_utils import (
    base_to_optical_from_mount,
    camera_link_to_optical_matrix,
    matrix_to_quaternion,
    quaternion_to_matrix,
)
from tankbot_start_zone.landmark_mapper import MapperSettings, RelativeLandmarkMapper
from tankbot_start_zone.models import (
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraExtrinsics,
    MarkerConfig,
    OdomSample,
    Pose2D,
    Pose3D,
)


def _ext(side: str, xyz: tuple[float, float, float], rpy_deg: tuple[float, float, float], confirmed: bool = True) -> CameraExtrinsics:
    return CameraExtrinsics(
        camera_name=side,
        link_frame=f'camera_{side}_link',
        optical_frame=f'camera_{side}_optical_frame',
        mount_xyz_m=xyz,
        mount_rpy_deg=rpy_deg,
        confirmed=confirmed,
        t_base_optical=base_to_optical_from_mount(xyz, rpy_deg),
    )


def _det(marker_id: int, camera_name: str, z_m: float, x_m: float = 0.0, stamp_s: float = 10.0, is_known: bool = True) -> ArucoDetectionItem:
    # Marker facing camera: 180 deg around optical X so +Z_marker points along -Z_cam
    return ArucoDetectionItem(
        marker_id=marker_id,
        semantic_role='east_exit_ref' if marker_id == 2 else 'west_ref',
        is_known_id=is_known,
        corners_px=[(300.0, 220.0), (340.0, 220.0), (340.0, 260.0), (300.0, 260.0)],
        centroid_px=(320.0, 240.0),
        marker_area_px2=1600.0,
        quality=0.85,
        pose_valid=True,
        pose_cam=Pose3D(x=x_m, y=0.0, z=z_m, qx=1.0, qy=0.0, qz=0.0, qw=0.0),
        covariance_6x6=[0.0] * 36,
        reprojection_error_px=0.3,
        distance_m=math.hypot(x_m, z_m),
        viewing_angle_rad=0.0,
        source_camera=camera_name,
        stamp_s=stamp_s,
    )


def test_optical_to_link_quaternion_roundtrip():
    r_expected = camera_link_to_optical_matrix()[:3, :3]
    q = matrix_to_quaternion(r_expected)
    r_got = quaternion_to_matrix(*q)
    assert np.allclose(r_expected, r_got, atol=1e-9)


def test_dual_camera_fusion_into_consistent_local_frame():
    marker_cfg = MarkerConfig()
    front_ext = _ext('front', (0.525, 0.0, 0.25), (0.0, 0.0, 0.0), confirmed=True)
    rear_ext = _ext('rear', (-0.525, 0.0, 0.25), (0.0, 0.0, 180.0), confirmed=True)
    mapper = RelativeLandmarkMapper(
        marker_cfg,
        extrinsics={'front': front_ext, 'rear': rear_ext},
        settings=MapperSettings(require_confirmed_extrinsics=True),
    )

    # Robot at (0, 0, 0): front sees ID 2 at z=0.625 m -> local x = 0.525 + 0.625 = 1.15 m
    # Rear sees ID 1 at z=0.625 m -> local x = -0.525 - 0.625 = -1.15 m
    mapper.update_odom(OdomSample(stamp_s=10.0, pose=Pose2D(0.0, 0.0, 0.0), linear_vel_mps=0.0, angular_vel_rps=0.0))
    f_res = ArucoFrameResult('front', 'camera_front_optical_frame', 10.0, 640, 480, True, True, 'OK', [_det(2, 'front', 0.625, 0.0, 10.0)])
    r_res = ArucoFrameResult('rear', 'camera_rear_optical_frame', 10.0, 640, 480, True, True, 'OK', [_det(1, 'rear', 0.625, 0.0, 10.0)])
    mapper.ingest_frame(f_res, 10.02)
    snap = mapper.ingest_frame(r_res, 10.02)

    assert snap.is_absolute_arena_frame is False
    assert snap.reference_frame == 'start_zone_local'
    assert snap.odom_integrated is True
    by_id = {lm.marker_id: lm for lm in snap.landmarks}
    assert set(by_id) == {1, 2}
    assert abs(by_id[2].x - 1.15) < 0.01
    assert abs(by_id[2].y - 0.0) < 0.01
    assert abs(by_id[1].x - (-1.15)) < 0.01
    assert abs(by_id[1].y - 0.0) < 0.01

    # Robot moves to (0.10, 0.0) and turns 180 deg so REAR camera now re-observes ID 2 at z=0.525 m (0.10 + 0.525 + 0.525 = 1.15 m)
    mapper.update_odom(OdomSample(stamp_s=10.4, pose=Pose2D(0.10, 0.0, math.pi), linear_vel_mps=0.0, angular_vel_rps=0.0))
    r_res2 = ArucoFrameResult('rear', 'camera_rear_optical_frame', 10.4, 640, 480, True, True, 'OK', [_det(2, 'rear', 0.525, 0.0, 10.4)])
    unc_before = by_id[2].position_uncertainty_m
    snap2 = mapper.ingest_frame(r_res2, 10.41)
    lm2 = next(lm for lm in snap2.landmarks if lm.marker_id == 2)
    assert lm2.observation_count == 2
    assert lm2.observed_by == {'front', 'rear'}
    assert lm2.position_uncertainty_m < unc_before
    assert abs(lm2.x - 1.15) < 0.02


def test_missing_or_unconfirmed_mounting_transforms_rejected():
    marker_cfg = MarkerConfig()
    f_res = ArucoFrameResult('front', 'camera_front_optical_frame', 1.0, 640, 480, True, True, 'OK', [_det(2, 'front', 1.0, 0.0, 1.0)])

    mapper_missing = RelativeLandmarkMapper(marker_cfg, extrinsics={}, settings=MapperSettings(require_confirmed_extrinsics=True))
    mapper_missing.update_odom(OdomSample(1.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0))
    snap_missing = mapper_missing.ingest_frame(f_res, 1.02)
    assert snap_missing.transforms_available is False
    assert len(snap_missing.landmarks) == 0

    mapper_unconf = RelativeLandmarkMapper(
        marker_cfg,
        extrinsics={'front': _ext('front', (0.525, 0.0, 0.25), (0.0, 0.0, 0.0), confirmed=False)},
        settings=MapperSettings(require_confirmed_extrinsics=True),
    )
    mapper_unconf.update_odom(OdomSample(1.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0))
    snap_unconf = mapper_unconf.ingest_frame(f_res, 1.02)
    assert snap_unconf.transforms_confirmed is False
    assert len(snap_unconf.landmarks) == 0


def test_unknown_ids_and_stale_observations_never_enter_map():
    marker_cfg = MarkerConfig(filter_unknown_ids=False)
    front_ext = _ext('front', (0.525, 0.0, 0.25), (0.0, 0.0, 0.0), confirmed=True)
    mapper = RelativeLandmarkMapper(
        marker_cfg,
        extrinsics={'front': front_ext},
        settings=MapperSettings(max_observation_age_s=0.4),
    )
    mapper.update_odom(OdomSample(2.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0))

    unknown_frame = ArucoFrameResult('front', 'camera_front_optical_frame', 2.0, 640, 480, True, True, 'OK', [_det(49, 'front', 1.0, 0.0, 2.0, is_known=False)])
    snap = mapper.ingest_frame(unknown_frame, 2.02)
    assert len(snap.landmarks) == 0

    valid_old = ArucoFrameResult('front', 'camera_front_optical_frame', 2.0, 640, 480, True, True, 'OK', [_det(2, 'front', 1.0, 0.0, 2.0, is_known=True)])
    snap_stale = mapper.ingest_frame(valid_old, 3.0)
    assert len(snap_stale.landmarks) == 0
