"""Dual-camera ArUco detector (OpenCV engine + ROS 2 node)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from tankbot_start_zone.geometry_utils import matrix_to_quaternion
from tankbot_start_zone.models import (
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraCalibration,
    MarkerConfig,
    Pose3D,
    load_yaml_params,
    parse_marker_config,
)


def resolve_aruco_dictionary(name: str) -> Any:
    """Resolve an OpenCV ArUco predefined dictionary by name."""
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('OpenCV cv2.aruco module is unavailable')
    if not hasattr(cv2.aruco, name):
        raise ValueError(f'Unknown OpenCV ArUco dictionary: {name}')
    dict_id = getattr(cv2.aruco, name)
    return cv2.aruco.getPredefinedDictionary(dict_id)


def _create_detector(dictionary: Any, corner_refinement: str = 'CORNER_REFINE_SUBPIX') -> Any:
    """Create OpenCV ArUcoDetector or parameter tuple compatible across OpenCV 4.x."""
    if hasattr(cv2.aruco, 'DetectorParameters'):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()
    if hasattr(cv2.aruco, corner_refinement):
        params.cornerRefinementMethod = getattr(cv2.aruco, corner_refinement)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        return ('new', cv2.aruco.ArucoDetector(dictionary, params))
    return ('legacy', (dictionary, params))


def _detect_markers(detector_handle: Any, gray: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None]:
    kind, impl = detector_handle
    if kind == 'new':
        corners, ids, _ = impl.detectMarkers(gray)
    else:
        dictionary, params = impl
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    return corners, ids


def _marker_object_points(size_m: float) -> np.ndarray:
    """Canonical planar corners in marker frame matching OpenCV TL, TR, BR, BL order."""
    half = 0.5 * size_m
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )


@dataclass
class DetectorSettings:
    """Thresholds for filtering and scoring ArUco detections."""

    min_marker_perimeter_px: float = 48.0
    min_marker_area_px2: float = 144.0
    max_reprojection_error_px: float = 4.5
    max_viewing_angle_deg: float = 75.0
    min_range_m: float = 0.15
    max_range_m: float = 12.0
    max_image_age_s: float = 0.50
    max_future_skew_s: float = 0.25
    corner_refinement: str = 'CORNER_REFINE_SUBPIX'


class ArucoDetectorEngine:
    """Stateless per-camera OpenCV ArUco detector and 3D PnP estimator."""

    def __init__(
        self,
        marker_config: MarkerConfig,
        settings: DetectorSettings | None = None,
    ) -> None:
        self.marker_config = marker_config
        self.settings = settings or DetectorSettings()
        self.dictionary = resolve_aruco_dictionary(marker_config.dictionary)
        self._detector = _create_detector(self.dictionary, self.settings.corner_refinement)

    def _estimate_pose(
        self,
        corners_2d: np.ndarray,
        marker_size_m: float,
        calibration: CameraCalibration,
    ) -> tuple[bool, Pose3D | None, float, float, float]:
        """Estimate 3D marker pose in camera optical frame using SQPNP / ITERATIVE."""
        if not calibration.is_valid() or marker_size_m <= 0.0:
            return (False, None, float('inf'), 0.0, math.pi)

        obj_pts = _marker_object_points(marker_size_m)
        img_pts = corners_2d.reshape(4, 2).astype(np.float32)

        flags = getattr(cv2, 'SOLVEPNP_SQPNP', cv2.SOLVEPNP_ITERATIVE)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj_pts,
            img_pts,
            calibration.camera_matrix,
            calibration.dist_coeffs,
            flags=flags,
        )
        if not ok or len(rvecs) == 0:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts,
                img_pts,
                calibration.camera_matrix,
                calibration.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        if not ok or len(rvecs) == 0:
            return (False, None, float('inf'), 0.0, math.pi)

        best = None
        best_err = float('inf')
        for rvec, tvec in zip(rvecs, tvecs):
            tv = np.asarray(tvec, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(tv)) or tv[2] <= 0.05:
                continue
            rot, _ = cv2.Rodrigues(rvec)
            # Marker +Z normal points toward camera when dot(tvec, z_marker) < 0
            z_marker = rot[:, 2]
            dist = float(np.linalg.norm(tv))
            cos_view = float(-np.dot(tv / max(dist, 1e-9), z_marker))
            if cos_view <= 0.0:
                continue
            proj, _ = cv2.projectPoints(
                obj_pts, rvec, tvec, calibration.camera_matrix, calibration.dist_coeffs
            )
            err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1)))
            if err < best_err:
                best_err = err
                view_angle = float(math.acos(max(-1.0, min(1.0, cos_view))))
                best = (rot, tv, dist, view_angle)

        if best is None:
            return (False, None, float('inf'), 0.0, math.pi)

        rot, tv, dist, view_angle = best
        if (
            best_err > self.settings.max_reprojection_error_px
            or dist < self.settings.min_range_m
            or dist > self.settings.max_range_m
            or math.degrees(view_angle) > self.settings.max_viewing_angle_deg
        ):
            return (False, None, best_err, dist, view_angle)

        qx, qy, qz, qw = matrix_to_quaternion(rot)
        pose = Pose3D(
            x=float(tv[0]),
            y=float(tv[1]),
            z=float(tv[2]),
            qx=qx,
            qy=qy,
            qz=qz,
            qw=qw,
        )
        return (True, pose, best_err, dist, view_angle)

    @staticmethod
    def _compute_quality(
        corners_2d: np.ndarray,
        area_px2: float,
        img_w: int,
        img_h: int,
        pose_valid: bool,
        reproj_err_px: float,
        viewing_angle_rad: float,
    ) -> float:
        """Compute normalized quality score in [0, 1] from geometry and reprojection."""
        # Area score saturates cleanly around 60x60 px marker
        area_score = min(1.0, area_px2 / 3600.0)
        # Border margin score avoids clipped edges
        xs = corners_2d[:, 0]
        ys = corners_2d[:, 1]
        margin = min(
            float(np.min(xs)),
            float(img_w - 1.0 - np.max(xs)),
            float(np.min(ys)),
            float(img_h - 1.0 - np.max(ys)),
        )
        margin_score = max(0.2, min(1.0, margin / 12.0))
        if pose_valid:
            reproj_score = max(0.1, 1.0 - (reproj_err_px / 5.0))
            angle_score = max(0.2, math.cos(viewing_angle_rad))
            return float(max(0.0, min(1.0, 0.35 * area_score + 0.25 * margin_score + 0.25 * reproj_score + 0.15 * angle_score)))
        return float(max(0.0, min(1.0, 0.55 * area_score + 0.45 * margin_score)))

    def process_image(
        self,
        image: np.ndarray,
        camera_name: str,
        frame_id: str,
        stamp_s: float,
        now_s: float,
        calibration: CameraCalibration | None,
        max_age_s: float | None = None,
        draw_annotated: bool = False,
    ) -> tuple[ArucoFrameResult, np.ndarray | None]:
        """Detect ArUco markers on a single camera frame and optionally annotate."""
        if image is None or image.size == 0:
            return (
                ArucoFrameResult(
                    camera_name=camera_name,
                    frame_id=frame_id,
                    stamp_s=stamp_s,
                    image_width=0,
                    image_height=0,
                    calibrated=bool(calibration and calibration.is_valid()),
                    valid=False,
                    diagnostic_note='Empty image frame rejected',
                ),
                None,
            )

        age_limit = self.settings.max_image_age_s if max_age_s is None else max_age_s
        age_s = now_s - stamp_s
        img_h, img_w = image.shape[:2]
        calibrated = calibration is not None and calibration.is_valid() and calibration.confirmed

        if age_s > age_limit:
            return (
                ArucoFrameResult(
                    camera_name=camera_name,
                    frame_id=frame_id,
                    stamp_s=stamp_s,
                    image_width=img_w,
                    image_height=img_h,
                    calibrated=calibrated,
                    valid=False,
                    diagnostic_note=f'Stale image rejected (age {age_s:.3f}s > {age_limit:.3f}s)',
                ),
                None,
            )
        if age_s < -self.settings.max_future_skew_s:
            return (
                ArucoFrameResult(
                    camera_name=camera_name,
                    frame_id=frame_id,
                    stamp_s=stamp_s,
                    image_width=img_w,
                    image_height=img_h,
                    calibrated=calibrated,
                    valid=False,
                    diagnostic_note=f'Future-timestamped image rejected (skew {-age_s:.3f}s)',
                ),
                None,
            )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners_list, ids = _detect_markers(self._detector, gray)

        detections: list[ArucoDetectionItem] = []
        filtered_unknown: list[int] = []
        annotated = image.copy() if draw_annotated else None
        if annotated is not None and annotated.ndim == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

        if ids is not None and len(ids) > 0:
            for raw_corners, raw_id in zip(corners_list, ids.flatten()):
                marker_id = int(raw_id)
                pts = raw_corners.reshape(4, 2).astype(np.float64)
                area = float(abs(cv2.contourArea(pts.astype(np.float32))))
                perim = float(cv2.arcLength(pts.astype(np.float32), True))
                if area < self.settings.min_marker_area_px2 or perim < self.settings.min_marker_perimeter_px:
                    continue

                is_known = marker_id in self.marker_config.known_ids
                if not is_known and self.marker_config.filter_unknown_ids:
                    filtered_unknown.append(marker_id)
                    continue

                cx_px = float(np.mean(pts[:, 0]))
                cy_px = float(np.mean(pts[:, 1]))
                pose_valid = False
                pose_cam: Pose3D | None = None
                reproj_err = 0.0
                dist_m = 0.0
                view_angle = 0.0
                cov = [0.0] * 36

                if calibration is not None and calibration.is_valid():
                    size_m = self.marker_config.size_for_id(marker_id)
                    pose_valid, pose_cam, reproj_err, dist_m, view_angle = self._estimate_pose(
                        pts, size_m, calibration
                    )
                    if not calibration.confirmed:
                        # Pose estimated from unconfirmed intrinsics must not masquerade as confirmed
                        pose_valid = pose_valid and False

                    if pose_valid and pose_cam is not None:
                        sig_xy = 0.02 + 0.03 * dist_m
                        sig_z = 0.03 + 0.05 * dist_m
                        sig_rot = 0.08 + 0.05 * view_angle
                        cov[0] = sig_xy * sig_xy
                        cov[7] = sig_xy * sig_xy
                        cov[14] = sig_z * sig_z
                        cov[21] = sig_rot * sig_rot
                        cov[28] = sig_rot * sig_rot
                        cov[35] = sig_rot * sig_rot

                quality = self._compute_quality(
                    pts, area, img_w, img_h, pose_valid, reproj_err, view_angle
                )
                detections.append(
                    ArucoDetectionItem(
                        marker_id=marker_id,
                        semantic_role=self.marker_config.role_for_id(marker_id),
                        is_known_id=is_known,
                        corners_px=[(float(p[0]), float(p[1])) for p in pts],
                        centroid_px=(cx_px, cy_px),
                        marker_area_px2=area,
                        quality=quality,
                        pose_valid=pose_valid,
                        pose_cam=pose_cam,
                        covariance_6x6=cov,
                        reprojection_error_px=0.0 if not math.isfinite(reproj_err) else reproj_err,
                        distance_m=dist_m,
                        viewing_angle_rad=view_angle,
                        source_camera=camera_name,
                        stamp_s=stamp_s,
                    )
                )

                if annotated is not None:
                    color = (0, 210, 110) if marker_id == self.marker_config.target_exit_id else (
                        (255, 180, 0) if is_known else (0, 0, 255)
                    )
                    poly = pts.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(annotated, [poly], True, color, 2)
                    cv2.circle(annotated, (int(round(cx_px)), int(round(cy_px))), 4, (0, 255, 255), -1)
                    label = f'ID {marker_id}' + (f' {dist_m:.2f}m' if pose_valid else ' (2D)')
                    cv2.putText(
                        annotated,
                        label,
                        (int(round(cx_px)) - 25, max(16, int(round(cy_px)) - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

        if annotated is not None:
            center_x = int(round(calibration.cx)) if calibration and calibration.is_valid() else img_w // 2
            cv2.line(annotated, (center_x, 0), (center_x, img_h - 1), (100, 235, 190), 1)
            if not calibrated:
                cv2.putText(
                    annotated,
                    'UNCALIBRATED (2D ONLY)',
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 140, 255),
                    2,
                )

        notes: list[str] = []
        if calibration is None or not calibration.is_valid():
            notes.append('Missing camera calibration; 3D pose unavailable')
        elif not calibration.confirmed:
            notes.append('Camera calibration unconfirmed; 3D pose withheld')
        if filtered_unknown:
            notes.append(f'Filtered unknown marker IDs: {filtered_unknown}')
        if not notes:
            notes.append('OK')

        return (
            ArucoFrameResult(
                camera_name=camera_name,
                frame_id=frame_id,
                stamp_s=stamp_s,
                image_width=img_w,
                image_height=img_h,
                calibrated=calibrated,
                valid=True,
                diagnostic_note='; '.join(notes),
                detections=detections,
                filtered_unknown_ids=filtered_unknown,
            ),
            annotated,
        )


def _stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _sec_to_stamp(sec_f: float) -> tuple[int, int]:
    sec = int(math.floor(sec_f))
    nsec = int(round((sec_f - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    return (sec, max(0, nsec))


def calibration_from_camera_info(msg: Any, confirmed: bool = True) -> CameraCalibration | None:
    """Build CameraCalibration from sensor_msgs/CameraInfo if intrinsics are valid."""
    k = list(msg.k)
    if len(k) != 9 or k[0] <= 1.0 or k[4] <= 1.0:
        return None
    cam_mat = np.array(k, dtype=np.float64).reshape(3, 3)
    dist = np.array(list(msg.d) if len(msg.d) > 0 else [0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cal = CameraCalibration(
        camera_matrix=cam_mat,
        dist_coeffs=dist,
        width=int(msg.width),
        height=int(msg.height),
        confirmed=confirmed,
    )
    return cal if cal.is_valid() else None


def build_ros_node(parameter_overrides: list[Any] | None = None) -> Any:
    """Create and return the ROS 2 DualArucoDetectorNode (deferred import for unit testing)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Point
    from sensor_msgs.msg import CameraInfo, Image
    from tankbot_start_zone_msgs.msg import ArucoDetection, ArucoDetectionArray
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

    class DualArucoDetectorNode(Node):
        """ROS 2 node independently subscribing to front and rear camera streams."""

        def __init__(self) -> None:
            super().__init__('aruco_detector', parameter_overrides=parameter_overrides or [])
            self.declare_parameter('markers_config_file', '')
            self.declare_parameter('cameras_config_file', '')
            self.declare_parameter('start_zone_config_file', '')

            # Load YAML configs if provided, or allow direct ROS parameter overrides
            self.declare_parameter('markers.dictionary', 'DICT_4X4_50')
            self.declare_parameter('markers.default_size_m', 0.20)
            self.declare_parameter('markers.known_ids', [0, 1, 2, 3])
            self.declare_parameter('markers.filter_unknown_ids', True)
            self.declare_parameter('markers.target_exit_id', 2)
            self.declare_parameter('detector.min_marker_perimeter_px', 48.0)
            self.declare_parameter('detector.min_marker_area_px2', 144.0)
            self.declare_parameter('detector.max_reprojection_error_px', 4.5)
            self.declare_parameter('detector.max_viewing_angle_deg', 75.0)
            self.declare_parameter('detector.min_range_m', 0.15)
            self.declare_parameter('detector.max_range_m', 12.0)
            self.declare_parameter('detector.corner_refinement', 'CORNER_REFINE_SUBPIX')

            for side in ('front', 'rear'):
                self.declare_parameter(f'cameras.{side}.enabled', True)
                self.declare_parameter(f'cameras.{side}.image_topic', f'/camera/{side}/image_raw')
                self.declare_parameter(f'cameras.{side}.camera_info_topic', f'/camera/{side}/camera_info')
                self.declare_parameter(f'cameras.{side}.detections_topic', f'/aruco/{side}')
                self.declare_parameter(f'cameras.{side}.detections_2d_topic', f'/aruco/{side}/detections')
                self.declare_parameter(f'cameras.{side}.annotated_topic', f'/aruco/{side}/image_annotated')
                self.declare_parameter(f'cameras.{side}.optical_frame', f'camera_{side}_optical_frame')
                self.declare_parameter(f'cameras.{side}.calibration_confirmed', False)
                self.declare_parameter(f'cameras.{side}.allow_camera_info_override', True)
                self.declare_parameter(f'cameras.{side}.fallback_camera_matrix', [0.0])
                self.declare_parameter(f'cameras.{side}.fallback_distortion_coeffs', [0.0])
                self.declare_parameter(f'cameras.{side}.fallback_image_width', 640)
                self.declare_parameter(f'cameras.{side}.fallback_image_height', 480)
                self.declare_parameter(f'cameras.{side}.max_image_age_s', 0.50)
                self.declare_parameter(f'cameras.{side}.publish_annotated', True)
                self.declare_parameter(f'cameras.{side}.qos_reliability', 'best_effort')

            marker_cfg = self._load_marker_config()
            det_settings = DetectorSettings(
                min_marker_perimeter_px=float(self.get_parameter('detector.min_marker_perimeter_px').value),
                min_marker_area_px2=float(self.get_parameter('detector.min_marker_area_px2').value),
                max_reprojection_error_px=float(self.get_parameter('detector.max_reprojection_error_px').value),
                max_viewing_angle_deg=float(self.get_parameter('detector.max_viewing_angle_deg').value),
                min_range_m=float(self.get_parameter('detector.min_range_m').value),
                max_range_m=float(self.get_parameter('detector.max_range_m').value),
                corner_refinement=str(self.get_parameter('detector.corner_refinement').value),
            )
            self.engine = ArucoDetectorEngine(marker_cfg, det_settings)
            self.bridge = CvBridge()
            self._calibrations: dict[str, CameraCalibration | None] = {}
            self._pubs: dict[str, Any] = {}
            self._pubs_2d: dict[str, Any] = {}
            self._ann_pubs: dict[str, Any] = {}
            self._cam_opts: dict[str, dict[str, Any]] = {}

            for side in ('front', 'rear'):
                enabled = bool(self.get_parameter(f'cameras.{side}.enabled').value)
                if not enabled:
                    continue
                opts = {
                    'image_topic': str(self.get_parameter(f'cameras.{side}.image_topic').value),
                    'info_topic': str(self.get_parameter(f'cameras.{side}.camera_info_topic').value),
                    'det_topic': str(self.get_parameter(f'cameras.{side}.detections_topic').value),
                    'det2d_topic': str(self.get_parameter(f'cameras.{side}.detections_2d_topic').value),
                    'ann_topic': str(self.get_parameter(f'cameras.{side}.annotated_topic').value),
                    'optical_frame': str(self.get_parameter(f'cameras.{side}.optical_frame').value),
                    'calibration_confirmed': bool(self.get_parameter(f'cameras.{side}.calibration_confirmed').value),
                    'allow_info_override': bool(self.get_parameter(f'cameras.{side}.allow_camera_info_override').value),
                    'max_age_s': float(self.get_parameter(f'cameras.{side}.max_image_age_s').value),
                    'publish_annotated': bool(self.get_parameter(f'cameras.{side}.publish_annotated').value),
                    'qos_reliability': str(self.get_parameter(f'cameras.{side}.qos_reliability').value),
                }
                rel_policy = (
                    ReliabilityPolicy.RELIABLE
                    if opts['qos_reliability'].lower() == 'reliable'
                    else ReliabilityPolicy.BEST_EFFORT
                )
                sub_qos = QoSProfile(
                    reliability=rel_policy,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=5,
                )
                self._cam_opts[side] = opts
                self._calibrations[side] = self._fallback_calibration(side, opts['calibration_confirmed'])
                self._pubs[side] = self.create_publisher(ArucoDetectionArray, opts['det_topic'], 10)
                self._pubs_2d[side] = self.create_publisher(Detection2DArray, opts['det2d_topic'], 10)
                if opts['publish_annotated']:
                    self._ann_pubs[side] = self.create_publisher(Image, opts['ann_topic'], 10)

                self.create_subscription(
                    CameraInfo,
                    opts['info_topic'],
                    lambda msg, s=side: self._on_camera_info(s, msg),
                    sub_qos,
                )
                self.create_subscription(
                    Image,
                    opts['image_topic'],
                    lambda msg, s=side: self._on_image(s, msg),
                    sub_qos,
                )
                self.get_logger().info(
                    f'Subscribed camera [{side}] image={opts["image_topic"]} info={opts["info_topic"]} -> {opts["det_topic"]}'
                )

        def _load_marker_config(self) -> MarkerConfig:
            cfg_path = str(self.get_parameter('markers_config_file').value)
            if cfg_path:
                return parse_marker_config(load_yaml_params(cfg_path))
            return MarkerConfig(
                dictionary=str(self.get_parameter('markers.dictionary').value),
                default_size_m=float(self.get_parameter('markers.default_size_m').value),
                known_ids=tuple(int(x) for x in self.get_parameter('markers.known_ids').value),
                filter_unknown_ids=bool(self.get_parameter('markers.filter_unknown_ids').value),
                target_exit_id=int(self.get_parameter('markers.target_exit_id').value),
            )

        def _fallback_calibration(self, side: str, confirmed: bool) -> CameraCalibration | None:
            from rclpy.exceptions import ParameterUninitializedException

            try:
                k_val = self.get_parameter(f'cameras.{side}.fallback_camera_matrix').value
            except ParameterUninitializedException:
                k_val = None
            k_raw = list(k_val) if k_val is not None else []
            if len(k_raw) != 9 or k_raw[0] <= 1.0 or k_raw[4] <= 1.0:
                return None
            try:
                d_val = self.get_parameter(f'cameras.{side}.fallback_distortion_coeffs').value
            except ParameterUninitializedException:
                d_val = None
            d_raw = list(d_val) if d_val is not None else []
            if len(d_raw) == 0 or (len(d_raw) == 1 and d_raw[0] == 0.0):
                d_raw = [0.0, 0.0, 0.0, 0.0, 0.0]
            cal = CameraCalibration(
                camera_matrix=np.array(k_raw, dtype=np.float64).reshape(3, 3),
                dist_coeffs=np.array(d_raw, dtype=np.float64),
                width=int(self.get_parameter(f'cameras.{side}.fallback_image_width').value),
                height=int(self.get_parameter(f'cameras.{side}.fallback_image_height').value),
                confirmed=confirmed,
            )
            return cal if cal.is_valid() else None

        def _on_camera_info(self, side: str, msg: CameraInfo) -> None:
            opts = self._cam_opts[side]
            if not opts['allow_info_override'] and self._calibrations.get(side) is not None:
                return
            cal = calibration_from_camera_info(msg, confirmed=True)
            if cal is not None:
                self._calibrations[side] = cal

        def _on_image(self, side: str, msg: Image) -> None:
            opts = self._cam_opts[side]
            try:
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            except Exception as exc:
                self.get_logger().warning(f'Failed to decode image on {side}: {exc}')
                return

            stamp_s = _stamp_to_sec(msg.header.stamp)
            now_s = float(self.get_clock().now().nanoseconds) * 1e-9
            if stamp_s <= 0.0:
                stamp_s = now_s
            frame_id = msg.header.frame_id or opts['optical_frame']

            result, annotated = self.engine.process_image(
                cv_img,
                camera_name=side,
                frame_id=frame_id,
                stamp_s=stamp_s,
                now_s=now_s,
                calibration=self._calibrations.get(side),
                max_age_s=opts['max_age_s'],
                draw_annotated=opts['publish_annotated'],
            )
            self._publish_result(side, msg.header, result, annotated)

        def _publish_result(
            self,
            side: str,
            header: Any,
            result: ArucoFrameResult,
            annotated: np.ndarray | None,
        ) -> None:
            arr = ArucoDetectionArray()
            arr.header.stamp = header.stamp
            arr.header.frame_id = result.frame_id
            arr.camera_name = result.camera_name
            arr.calibrated = result.calibrated
            arr.valid = result.valid
            arr.diagnostic_note = result.diagnostic_note

            det2d_arr = Detection2DArray()
            det2d_arr.header = arr.header

            for item in result.detections:
                m = ArucoDetection()
                m.id = item.marker_id
                m.semantic_role = item.semantic_role
                m.is_known_id = item.is_known_id
                for idx, (px, py) in enumerate(item.corners_px):
                    m.corners_px[idx] = Point(x=px, y=py, z=0.0)
                m.centroid_px = Point(x=item.centroid_px[0], y=item.centroid_px[1], z=0.0)
                m.marker_area_px2 = item.marker_area_px2
                m.quality = item.quality
                m.pose_valid = item.pose_valid
                if item.pose_cam is not None:
                    m.pose.pose.position.x = item.pose_cam.x
                    m.pose.pose.position.y = item.pose_cam.y
                    m.pose.pose.position.z = item.pose_cam.z
                    m.pose.pose.orientation.x = item.pose_cam.qx
                    m.pose.pose.orientation.y = item.pose_cam.qy
                    m.pose.pose.orientation.z = item.pose_cam.qz
                    m.pose.pose.orientation.w = item.pose_cam.qw
                    m.pose.covariance = list(item.covariance_6x6)
                m.reprojection_error_px = item.reprojection_error_px
                m.distance_m = item.distance_m
                m.viewing_angle_rad = item.viewing_angle_rad
                m.source_camera = item.source_camera
                sec, nsec = _sec_to_stamp(item.stamp_s)
                m.stamp.sec = sec
                m.stamp.nanosec = nsec
                arr.detections.append(m)

                d2 = Detection2D()
                d2.header = arr.header
                d2.id = str(item.marker_id)
                xs = [c[0] for c in item.corners_px]
                ys = [c[1] for c in item.corners_px]
                d2.bbox.center.position.x = item.centroid_px[0]
                d2.bbox.center.position.y = item.centroid_px[1]
                d2.bbox.size_x = float(max(xs) - min(xs))
                d2.bbox.size_y = float(max(ys) - min(ys))
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = str(item.marker_id)
                hyp.hypothesis.score = item.quality
                if item.pose_valid:
                    hyp.pose = m.pose
                d2.results.append(hyp)
                det2d_arr.detections.append(d2)

            self._pubs[side].publish(arr)
            self._pubs_2d[side].publish(det2d_arr)
            if annotated is not None and side in self._ann_pubs:
                ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
                ann_msg.header = arr.header
                self._ann_pubs[side].publish(ann_msg)

    return DualArucoDetectorNode()


def main(args: list[str] | None = None) -> None:
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = build_ros_node()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
