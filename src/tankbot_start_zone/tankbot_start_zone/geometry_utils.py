"""SE(2)/SE(3), quaternion, and REP-103 coordinate transformation utilities."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from tankbot_start_zone.models import Pose2D, Pose3D


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX extrinsic / XYZ intrinsic Euler angles (radians) to 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_quaternion(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 orthonormal matrix to (qx, qy, qz, qw) quaternion."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def quaternion_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert quaternion (qx, qy, qz, qw) to 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract yaw (rotation around Z) from quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Convert planar yaw angle (radians) to quaternion (qx, qy, qz, qw)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def make_transform(xyz: Iterable[float], rot: np.ndarray) -> np.ndarray:
    """Build 4x4 homogeneous transform matrix from translation and 3x3 rotation."""
    tx, ty, tz = (float(v) for v in xyz)
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = [tx, ty, tz]
    return t


def transform_from_xyz_rpy_deg(
    xyz: Iterable[float], rpy_deg: Iterable[float]
) -> np.ndarray:
    """Build 4x4 transform from translation (m) and roll/pitch/yaw (degrees)."""
    r, p, y = (math.radians(float(a)) for a in rpy_deg)
    return make_transform(xyz, rpy_to_matrix(r, p, y))


def camera_link_to_optical_matrix() -> np.ndarray:
    """
    REP-103 camera link (+X forward, +Y left, +Z up) to optical (+Z forward, +X right, +Y down).

    Returns T_{link <- optical}.
    """
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return t


def base_to_optical_from_mount(
    mount_xyz_m: Iterable[float], mount_rpy_deg: Iterable[float]
) -> np.ndarray:
    """Compute T_{base <- optical} from camera link mount pose in base_link."""
    t_base_link = transform_from_xyz_rpy_deg(mount_xyz_m, mount_rpy_deg)
    return t_base_link @ camera_link_to_optical_matrix()


def pose2d_to_matrix(pose: Pose2D) -> np.ndarray:
    """Convert planar Pose2D into 4x4 homogeneous transform in XY plane."""
    return make_transform((pose.x, pose.y, 0.0), rpy_to_matrix(0.0, 0.0, pose.yaw))


def pose3d_to_matrix(pose: Pose3D) -> np.ndarray:
    """Convert Pose3D into 4x4 homogeneous transform."""
    return make_transform(
        (pose.x, pose.y, pose.z),
        quaternion_to_matrix(pose.qx, pose.qy, pose.qz, pose.qw),
    )


def matrix_to_pose3d(mat: np.ndarray) -> Pose3D:
    """Convert 4x4 homogeneous transform into Pose3D."""
    qx, qy, qz, qw = matrix_to_quaternion(mat[:3, :3])
    return Pose3D(
        x=float(mat[0, 3]),
        y=float(mat[1, 3]),
        z=float(mat[2, 3]),
        qx=qx,
        qy=qy,
        qz=qz,
        qw=qw,
    )


def compute_circumscribed_radius(length_m: float, width_m: float) -> float:
    """Compute half-diagonal turning radius of rectangular chassis footprint."""
    return 0.5 * math.hypot(length_m, width_m)
