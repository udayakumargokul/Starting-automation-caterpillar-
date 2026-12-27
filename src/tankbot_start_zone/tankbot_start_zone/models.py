"""Shared data structures, state enums, and configuration loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml


class StartZoneState(str, Enum):
    """Explicit finite-state machine states for starting-zone autonomy."""

    INITIALIZE = 'INITIALIZE'
    OBSERVE = 'OBSERVE'
    LOCALIZE = 'LOCALIZE'
    RECOVERY_ASSESSMENT = 'RECOVERY_ASSESSMENT'
    ALIGN = 'ALIGN'
    VERIFY_EXIT_REFERENCE = 'VERIFY_EXIT_REFERENCE'
    PLAN_REQUEST = 'PLAN_REQUEST'
    EXECUTE_MONITOR = 'EXECUTE_MONITOR'
    HANDOVER = 'HANDOVER'
    FAILURE = 'FAILURE'
    STOPPED = 'STOPPED'


class ExitReferenceStatus(IntEnum):
    """Semantic distinction between detection, relative mapping, alignment, and exit pose."""

    UNAVAILABLE = 0
    MARKER_IDENTIFIED = 1
    RELATIVE_LOCALIZED = 2
    VISUALLY_ALIGNED = 3
    VERIFIED_EXIT_POSE = 4


@dataclass
class Pose2D:
    """Planar 2D pose (x, y, yaw in radians) in a right-handed frame."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class Pose3D:
    """3D pose with position (m) and quaternion (x, y, z, w)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0


@dataclass
class CameraCalibration:
    """Pinhole camera intrinsics and distortion parameters."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    width: int
    height: int
    confirmed: bool = False

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])

    def is_valid(self) -> bool:
        return (
            self.camera_matrix.shape == (3, 3)
            and np.all(np.isfinite(self.camera_matrix))
            and self.fx > 1.0
            and self.fy > 1.0
            and self.width > 0
            and self.height > 0
        )


@dataclass
class CameraExtrinsics:
    """Camera mounting transform relative to base_link (REP-103)."""

    camera_name: str
    link_frame: str
    optical_frame: str
    mount_xyz_m: tuple[float, float, float]
    mount_rpy_deg: tuple[float, float, float]
    confirmed: bool = False
    t_base_optical: np.ndarray | None = None


@dataclass
class MarkerConfig:
    """Configurable ArUco dictionary, sizes, roles, and exit reference assumptions."""

    dictionary: str = 'DICT_4X4_50'
    default_size_m: float = 0.20
    size_overrides_m: dict[int, float] = field(default_factory=dict)
    known_ids: tuple[int, ...] = (0, 1, 2, 3)
    filter_unknown_ids: bool = True
    target_exit_id: int = 2
    roles: dict[int, str] = field(
        default_factory=lambda: {
            0: 'north_ref',
            1: 'west_ref',
            2: 'east_exit_ref',
            3: 'south_ref',
        }
    )
    hint_front_turn_sign: dict[int, int] = field(
        default_factory=lambda: {0: -1, 1: 1, 2: 0, 3: 1}
    )
    exit_offset_confirmed: bool = False
    exit_offset_in_marker_frame: tuple[float, float, float] = (0.0, 0.0, 0.0)
    arena_reference_confirmed: bool = False
    max_mounting_height_m: float = 0.60
    allow_non_orthogonal_spacing: bool = True

    def size_for_id(self, marker_id: int) -> float:
        return float(self.size_overrides_m.get(marker_id, self.default_size_m))

    def role_for_id(self, marker_id: int) -> str:
        return self.roles.get(marker_id, 'unknown_ref')


@dataclass
class ArucoDetectionItem:
    """Single detected ArUco marker in image and optional camera 3D space."""

    marker_id: int
    semantic_role: str
    is_known_id: bool
    corners_px: list[tuple[float, float]]
    centroid_px: tuple[float, float]
    marker_area_px2: float
    quality: float
    pose_valid: bool
    pose_cam: Pose3D | None
    covariance_6x6: list[float]
    reprojection_error_px: float
    distance_m: float
    viewing_angle_rad: float
    source_camera: str
    stamp_s: float


@dataclass
class ArucoFrameResult:
    """Complete detection packet for one camera frame."""

    camera_name: str
    frame_id: str
    stamp_s: float
    image_width: int
    image_height: int
    calibrated: bool
    valid: bool
    diagnostic_note: str
    detections: list[ArucoDetectionItem] = field(default_factory=list)
    filtered_unknown_ids: list[int] = field(default_factory=list)


@dataclass
class LandmarkState:
    """Tracked relative landmark estimate in local map coordinates."""

    marker_id: int
    semantic_role: str
    x: float
    y: float
    z: float
    yaw: float | None
    orientation_valid: bool
    is_target_exit: bool
    position_variance_m2: float
    yaw_variance_rad2: float
    observation_count: int
    observed_by: set[str]
    first_seen_s: float
    last_seen_s: float
    last_quality: float

    @property
    def position_uncertainty_m(self) -> float:
        return float(np.sqrt(max(0.0, self.position_variance_m2)))

    @property
    def yaw_uncertainty_rad(self) -> float:
        return float(np.sqrt(max(0.0, self.yaw_variance_rad2)))


@dataclass
class LandmarkMapSnapshot:
    """Snapshot of the local relative landmark map."""

    stamp_s: float
    reference_frame: str
    is_absolute_arena_frame: bool
    odom_integrated: bool
    transforms_confirmed: bool
    transforms_available: bool
    diagnostic_note: str
    landmarks: list[LandmarkState] = field(default_factory=list)


@dataclass
class OdomSample:
    """Odometry pose and body twist sample."""

    stamp_s: float
    pose: Pose2D
    linear_vel_mps: float
    angular_vel_rps: float
    valid: bool = True


@dataclass
class ClearanceReport:
    """Clearance evaluation result from teammate navigation/costmap layer."""

    stamp_s: float
    clearance_known: bool
    sufficient_clearance: bool
    min_clearance_m: float
    reason: str


@dataclass
class ExitReferenceEstimate:
    """Distinguished exit-reference evaluation result."""

    stamp_s: float
    status: ExitReferenceStatus
    available: bool
    direction_valid: bool
    position_valid: bool
    is_absolute_arena_pose: bool
    target_marker_id: int
    bearing_rad: float
    angular_uncertainty_rad: float
    position_uncertainty_m: float
    exit_pose_local: Pose2D | None
    reference_frame: str
    reason: str


@dataclass
class AlignmentOutput:
    """Output from visual alignment step."""

    aligned: bool
    target_visible_front: bool
    target_visible_rear: bool
    pixel_error_px: float | None
    angular_error_rad: float | None
    angular_vel_cmd_rps: float
    hold_elapsed_s: float
    cumulative_sweep_rad: float
    robot_stationary: bool
    calibrated_center_used: bool
    failed: bool
    reason: str


@dataclass
class RecoveryDecision:
    """Result of blind-spot recovery assessment."""

    feasible: bool
    authorized: bool
    operator_assist_active: bool
    requested_yaw_delta_rad: float
    requested_angular_speed_rps: float
    reason: str


def unwrap_ros_params(raw_yaml: dict[str, Any]) -> dict[str, Any]:
    """Extract parameter dictionary from ROS 2 parameter YAML structure."""
    if not isinstance(raw_yaml, dict):
        return {}
    if '/**' in raw_yaml and isinstance(raw_yaml['/**'], dict):
        return dict(raw_yaml['/**'].get('ros__parameters', {}))
    if 'ros__parameters' in raw_yaml:
        return dict(raw_yaml['ros__parameters'])
    return dict(raw_yaml)


def load_yaml_params(path: str | Path) -> dict[str, Any]:
    """Load and unwrap parameters from a YAML file."""
    with Path(path).open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    return unwrap_ros_params(data)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested parameter dicts without mutating inputs."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def parse_marker_config(params: dict[str, Any]) -> MarkerConfig:
    """Construct MarkerConfig from unwrapped YAML parameter dictionary."""
    m = params.get('markers', params)
    size_overrides: dict[int, float] = {}
    for k, v in (m.get('size_overrides_m') or {}).items():
        idx = int(str(k).removeprefix('id_'))
        size_overrides[idx] = float(v)
    roles: dict[int, str] = {}
    for k, v in (m.get('roles') or {}).items():
        idx = int(str(k).removeprefix('id_'))
        roles[idx] = str(v)
    hints: dict[int, int] = {}
    for k, v in (m.get('hint_front_turn_sign') or {}).items():
        idx = int(str(k).removeprefix('id_'))
        hints[idx] = int(v)
    offset = tuple(float(x) for x in m.get('exit_offset_in_marker_frame', (0.0, 0.0, 0.0)))
    return MarkerConfig(
        dictionary=str(m.get('dictionary', 'DICT_4X4_50')),
        default_size_m=float(m.get('default_size_m', 0.20)),
        size_overrides_m=size_overrides or {0: 0.20, 1: 0.20, 2: 0.20, 3: 0.20},
        known_ids=tuple(int(x) for x in m.get('known_ids', (0, 1, 2, 3))),
        filter_unknown_ids=bool(m.get('filter_unknown_ids', True)),
        target_exit_id=int(m.get('target_exit_id', 2)),
        roles=roles or {0: 'north_ref', 1: 'west_ref', 2: 'east_exit_ref', 3: 'south_ref'},
        hint_front_turn_sign=hints or {0: -1, 1: 1, 2: 0, 3: 1},
        exit_offset_confirmed=bool(m.get('exit_offset_confirmed', False)),
        exit_offset_in_marker_frame=(offset[0], offset[1], offset[2]),
        arena_reference_confirmed=bool(m.get('arena_reference_confirmed', False)),
        max_mounting_height_m=float(m.get('max_mounting_height_m', 0.60)),
        allow_non_orthogonal_spacing=bool(m.get('allow_non_orthogonal_spacing', True)),
    )
