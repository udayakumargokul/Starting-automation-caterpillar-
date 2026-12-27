"""Relative dual-camera landmark mapper (core estimator + ROS 2 node)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from tankbot_start_zone.geometry_utils import (
    base_to_optical_from_mount,
    matrix_to_quaternion,
    pose2d_to_matrix,
    pose3d_to_matrix,
    quaternion_to_yaw,
    wrap_angle,
    yaw_to_quaternion,
)
from tankbot_start_zone.models import (
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraExtrinsics,
    LandmarkMapSnapshot,
    LandmarkState,
    MarkerConfig,
    OdomSample,
    Pose2D,
)


@dataclass
class MapperSettings:
    """Configuration for local relative landmark mapping."""

    local_frame_id: str = 'start_zone_local'
    base_frame_id: str = 'base_link'
    odom_frame_id: str = 'odom'
    max_observation_age_s: float = 0.60
    max_odom_age_s: float = 0.50
    max_imu_age_s: float = 0.50
    base_position_noise_m: float = 0.03
    range_noise_factor: float = 0.04
    max_innovation_m: float = 0.90
    min_quality_for_map: float = 0.20
    landmark_stale_s: float = 30.0
    require_confirmed_extrinsics: bool = True
    allow_unintegrated_snapshot: bool = False


class RelativeLandmarkMapper:
    """
    Combines front & rear camera ArUco detections into a consistent local landmark map.

    This frame is strictly a relative local map (`start_zone_local`), NEVER claimed
    as an absolute arena map unless arena coordinates are explicitly confirmed.
    """

    def __init__(
        self,
        marker_config: MarkerConfig,
        extrinsics: dict[str, CameraExtrinsics] | None = None,
        settings: MapperSettings | None = None,
    ) -> None:
        self.marker_config = marker_config
        self.settings = settings or MapperSettings()
        self.extrinsics: dict[str, CameraExtrinsics] = extrinsics or {}
        self._odom_history: deque[OdomSample] = deque(maxlen=400)
        self._latest_imu_stamp_s: float | None = None
        self._landmarks: dict[int, LandmarkState] = {}
        self._local_origin_odom: Pose2D | None = None
        self._last_note: str = 'Waiting for observations'

    def set_extrinsics(self, camera_name: str, ext: CameraExtrinsics) -> None:
        self.extrinsics[camera_name] = ext

    def update_odom(self, sample: OdomSample) -> None:
        if sample.valid:
            if self._local_origin_odom is None:
                self._local_origin_odom = sample.pose
            self._odom_history.append(sample)

    def update_imu_timestamp(self, stamp_s: float) -> None:
        self._latest_imu_stamp_s = stamp_s

    def reset(self) -> None:
        self._landmarks.clear()
        self._local_origin_odom = None
        self._odom_history.clear()
        self._last_note = 'Mapper reset'

    def _lookup_odom_at(self, target_stamp_s: float, now_s: float) -> tuple[bool, Pose2D]:
        if not self._odom_history:
            return (False, Pose2D())
        latest = self._odom_history[-1]
        if now_s - latest.stamp_s > self.settings.max_odom_age_s:
            return (False, Pose2D())

        closest = min(self._odom_history, key=lambda s: abs(s.stamp_s - target_stamp_s))
        if abs(closest.stamp_s - target_stamp_s) > self.settings.max_odom_age_s:
            return (False, Pose2D())

        origin = self._local_origin_odom or Pose2D()
        # Express robot pose relative to initial odom pose so local frame stays anchored
        t_odom_origin_inv = np.linalg.inv(pose2d_to_matrix(origin))
        t_odom_robot = pose2d_to_matrix(closest.pose)
        t_local_robot = t_odom_origin_inv @ t_odom_robot
        yaw = math.atan2(t_local_robot[1, 0], t_local_robot[0, 0])
        return (
            True,
            Pose2D(x=float(t_local_robot[0, 3]), y=float(t_local_robot[1, 3]), yaw=yaw),
        )

    def _get_camera_matrix(self, camera_name: str) -> tuple[bool, bool, np.ndarray | None, str]:
        ext = self.extrinsics.get(camera_name)
        if ext is None:
            return (False, False, None, f'Missing mounting transform for camera [{camera_name}]')
        if self.settings.require_confirmed_extrinsics and not ext.confirmed:
            return (
                True,
                False,
                None,
                f'Unconfirmed mounting transform for camera [{camera_name}]; withholding local map projection',
            )
        mat = ext.t_base_optical
        if mat is None:
            mat = base_to_optical_from_mount(ext.mount_xyz_m, ext.mount_rpy_deg)
        return (True, ext.confirmed, mat, 'OK')

    def ingest_frame(
        self,
        frame: ArucoFrameResult,
        now_s: float,
        tf_base_optical: np.ndarray | None = None,
        tf_confirmed: bool | None = None,
    ) -> LandmarkMapSnapshot:
        """Integrate valid detections from one camera frame into the local map."""
        if tf_base_optical is not None:
            ext = self.extrinsics.get(frame.camera_name)
            confirmed = tf_confirmed if tf_confirmed is not None else (ext.confirmed if ext else True)
            self.extrinsics[frame.camera_name] = CameraExtrinsics(
                camera_name=frame.camera_name,
                link_frame=f'camera_{frame.camera_name}_link',
                optical_frame=frame.frame_id,
                mount_xyz_m=(0.0, 0.0, 0.0),
                mount_rpy_deg=(0.0, 0.0, 0.0),
                confirmed=confirmed,
                t_base_optical=tf_base_optical,
            )

        if not frame.valid:
            self._last_note = f'Frame ignored ({frame.camera_name}): {frame.diagnostic_note}'
            return self.snapshot(now_s)

        obs_age = now_s - frame.stamp_s
        if obs_age > self.settings.max_observation_age_s:
            self._last_note = f'Stale observation frame ({frame.camera_name}) age={obs_age:.3f}s'
            return self.snapshot(now_s)

        if not frame.calibrated:
            self._last_note = f'Camera [{frame.camera_name}] uncalibrated; cannot triangulate 3D landmarks'
            return self.snapshot(now_s)

        avail, confirmed, t_base_opt, tf_note = self._get_camera_matrix(frame.camera_name)
        if not avail or (self.settings.require_confirmed_extrinsics and not confirmed) or t_base_opt is None:
            self._last_note = tf_note
            return self.snapshot(now_s)

        odom_ok, local_robot_pose = self._lookup_odom_at(frame.stamp_s, now_s)
        if not odom_ok and not self.settings.allow_unintegrated_snapshot:
            self._last_note = 'Odometry missing or stale; refusing to merge moving camera observations'
            return self.snapshot(now_s)

        t_local_base = pose2d_to_matrix(local_robot_pose) if odom_ok else np.eye(4, dtype=np.float64)
        updated_any = False

        for det in frame.detections:
            if not det.is_known_id or not det.pose_valid or det.pose_cam is None:
                continue
            if det.quality < self.settings.min_quality_for_map:
                continue

            t_opt_marker = pose3d_to_matrix(det.pose_cam)
            t_local_marker = t_local_base @ t_base_opt @ t_opt_marker
            mx = float(t_local_marker[0, 3])
            my = float(t_local_marker[1, 3])
            mz = float(t_local_marker[2, 3])
            # Marker face normal (+Z_marker) projected into local XY plane gives inward normal
            normal_xy = t_local_marker[:2, 2]
            norm_len = float(np.hypot(normal_xy[0], normal_xy[1]))
            meas_yaw = float(math.atan2(normal_xy[1], normal_xy[0])) if norm_len > 0.2 else 0.0

            q_eff = max(0.15, det.quality)
            sigma_p = (
                self.settings.base_position_noise_m
                + self.settings.range_noise_factor * det.distance_m
            ) / q_eff
            var_p = sigma_p * sigma_p
            sigma_yaw = (0.06 + 0.08 * det.viewing_angle_rad) / q_eff
            var_yaw = sigma_yaw * sigma_yaw

            self._fuse_landmark(
                det=det,
                mx=mx,
                my=my,
                mz=mz,
                meas_yaw=meas_yaw,
                var_p=var_p,
                var_yaw=var_yaw,
                stamp_s=frame.stamp_s,
            )
            updated_any = True

        self._last_note = 'Updated local landmark map' if updated_any else 'No mappable known 3D landmarks in frame'
        return self.snapshot(now_s, odom_ok=odom_ok)

    def _fuse_landmark(
        self,
        det: ArucoDetectionItem,
        mx: float,
        my: float,
        mz: float,
        meas_yaw: float,
        var_p: float,
        var_yaw: float,
        stamp_s: float,
    ) -> None:
        existing = self._landmarks.get(det.marker_id)
        if existing is None:
            self._landmarks[det.marker_id] = LandmarkState(
                marker_id=det.marker_id,
                semantic_role=det.semantic_role,
                x=mx,
                y=my,
                z=mz,
                yaw=meas_yaw,
                orientation_valid=True,
                is_target_exit=(det.marker_id == self.marker_config.target_exit_id),
                position_variance_m2=var_p,
                yaw_variance_rad2=var_yaw,
                observation_count=1,
                observed_by={det.source_camera},
                first_seen_s=stamp_s,
                last_seen_s=stamp_s,
                last_quality=det.quality,
            )
            return

        # Innovation gating protects against planar solvePnP outliers
        innov = math.hypot(mx - existing.x, my - existing.y)
        is_stale = (stamp_s - existing.last_seen_s) > self.settings.landmark_stale_s
        if innov > self.settings.max_innovation_m and existing.observation_count >= 2 and not is_stale:
            return

        # Scalar inverse-variance fusion
        inv_old = 1.0 / max(existing.position_variance_m2, 1e-6)
        inv_new = 1.0 / max(var_p, 1e-6)
        inv_sum = inv_old + inv_new
        existing.x = (existing.x * inv_old + mx * inv_new) / inv_sum
        existing.y = (existing.y * inv_old + my * inv_new) / inv_sum
        existing.z = (existing.z * inv_old + mz * inv_new) / inv_sum
        existing.position_variance_m2 = max(1e-4, 1.0 / inv_sum)

        if existing.yaw is not None:
            w_old = 1.0 / max(existing.yaw_variance_rad2, 1e-5)
            w_new = 1.0 / max(var_yaw, 1e-5)
            delta_yaw = wrap_angle(meas_yaw - existing.yaw)
            existing.yaw = wrap_angle(existing.yaw + (w_new / (w_old + w_new)) * delta_yaw)
            existing.yaw_variance_rad2 = max(1e-4, 1.0 / (w_old + w_new))

        existing.observation_count += 1
        existing.observed_by.add(det.source_camera)
        existing.last_seen_s = stamp_s
        existing.last_quality = det.quality

    def snapshot(self, now_s: float, odom_ok: bool | None = None) -> LandmarkMapSnapshot:
        """Return immutable-style snapshot of local landmark map."""
        if odom_ok is None:
            odom_ok, _ = self._lookup_odom_at(now_s, now_s)

        any_avail = any(
            self._get_camera_matrix(name)[0] for name in self.extrinsics
        )
        all_confirmed = bool(self.extrinsics) and all(
            self._get_camera_matrix(name)[1] for name in self.extrinsics
        )
        ordered = sorted(self._landmarks.values(), key=lambda l: l.marker_id)
        return LandmarkMapSnapshot(
            stamp_s=now_s,
            reference_frame=self.settings.local_frame_id,
            is_absolute_arena_frame=bool(self.marker_config.arena_reference_confirmed),
            odom_integrated=odom_ok,
            transforms_confirmed=all_confirmed,
            transforms_available=any_avail,
            diagnostic_note=self._last_note,
            landmarks=ordered,
        )


def build_ros_node(parameter_overrides: list[Any] | None = None) -> Any:
    """Create and return the ROS 2 LandmarkMapperNode."""
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import ColorRGBA
    from tankbot_start_zone_msgs.msg import ArucoDetectionArray, LandmarkEstimate, LandmarkMap
    from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
    from visualization_msgs.msg import Marker, MarkerArray

    from tankbot_start_zone.aruco_detector import _sec_to_stamp, _stamp_to_sec
    from tankbot_start_zone.geometry_utils import make_transform, quaternion_to_matrix, rpy_to_matrix
    from tankbot_start_zone.models import load_yaml_params, parse_marker_config

    class LandmarkMapperNode(Node):
        """ROS 2 node merging dual-camera ArUco detections into a relative local landmark map."""

        def __init__(self) -> None:
            super().__init__('landmark_mapper', parameter_overrides=parameter_overrides or [])
            self.declare_parameter('markers_config_file', '')
            self.declare_parameter('require_confirmed_extrinsics', True)
            self.declare_parameter('topics.odom', '/odom')
            self.declare_parameter('topics.imu', '/imu/data')
            self.declare_parameter('topics.landmark_map', '/landmark_map')
            self.declare_parameter('topics.landmark_markers', '/landmark_map/markers')
            self.declare_parameter('mapper.local_frame_id', 'start_zone_local')
            self.declare_parameter('mapper.base_frame_id', 'base_link')
            self.declare_parameter('mapper.odom_frame_id', 'odom')
            self.declare_parameter('mapper.publish_rate_hz', 10.0)
            self.declare_parameter('mapper.max_observation_age_s', 0.60)
            self.declare_parameter('mapper.max_odom_age_s', 0.50)
            self.declare_parameter('mapper.tf_lookup_timeout_s', 0.05)
            self.declare_parameter('mapper.allow_unintegrated_snapshot', False)
            self.declare_parameter('imu.ignore_magnetometer', True)

            for side, default_xyz, default_rpy in (
                ('front', [0.525, 0.0, 0.25], [0.0, 0.0, 0.0]),
                ('rear', [-0.525, 0.0, 0.25], [0.0, 0.0, 180.0]),
            ):
                self.declare_parameter(f'cameras.{side}.enabled', True)
                self.declare_parameter(f'cameras.{side}.detections_topic', f'/aruco/{side}')
                self.declare_parameter(f'cameras.{side}.link_frame', f'camera_{side}_link')
                self.declare_parameter(f'cameras.{side}.optical_frame', f'camera_{side}_optical_frame')
                self.declare_parameter(f'cameras.{side}.extrinsics_confirmed', False)
                self.declare_parameter(f'cameras.{side}.allow_unconfirmed_extrinsics', False)
                self.declare_parameter(f'cameras.{side}.use_tf', True)
                self.declare_parameter(f'cameras.{side}.publish_static_tf', False)
                self.declare_parameter(f'cameras.{side}.mount_xyz_m', default_xyz)
                self.declare_parameter(f'cameras.{side}.mount_rpy_deg', default_rpy)

            cfg_path = str(self.get_parameter('markers_config_file').value)
            marker_cfg = parse_marker_config(load_yaml_params(cfg_path)) if cfg_path else MarkerConfig()

            require_conf_ext = bool(self.get_parameter('require_confirmed_extrinsics').value)
            settings = MapperSettings(
                local_frame_id=str(self.get_parameter('mapper.local_frame_id').value),
                base_frame_id=str(self.get_parameter('mapper.base_frame_id').value),
                odom_frame_id=str(self.get_parameter('mapper.odom_frame_id').value),
                max_observation_age_s=float(self.get_parameter('mapper.max_observation_age_s').value),
                max_odom_age_s=float(self.get_parameter('mapper.max_odom_age_s').value),
                require_confirmed_extrinsics=require_conf_ext,
                allow_unintegrated_snapshot=bool(self.get_parameter('mapper.allow_unintegrated_snapshot').value),
            )

            extrinsics: dict[str, CameraExtrinsics] = {}
            static_tfs: list[TransformStamped] = []
            self._cam_cfg: dict[str, dict[str, Any]] = {}

            any_allow_unconf = False
            for side in ('front', 'rear'):
                if not bool(self.get_parameter(f'cameras.{side}.enabled').value):
                    continue
                xyz = tuple(float(v) for v in self.get_parameter(f'cameras.{side}.mount_xyz_m').value)
                rpy = tuple(float(v) for v in self.get_parameter(f'cameras.{side}.mount_rpy_deg').value)
                ext_confirmed = bool(self.get_parameter(f'cameras.{side}.extrinsics_confirmed').value)
                allow_unconf = bool(self.get_parameter(f'cameras.{side}.allow_unconfirmed_extrinsics').value)
                use_tf = bool(self.get_parameter(f'cameras.{side}.use_tf').value)
                pub_static = bool(self.get_parameter(f'cameras.{side}.publish_static_tf').value)
                link_frame = str(self.get_parameter(f'cameras.{side}.link_frame').value)
                opt_frame = str(self.get_parameter(f'cameras.{side}.optical_frame').value)
                if allow_unconf:
                    any_allow_unconf = True

                self._cam_cfg[side] = {
                    'det_topic': str(self.get_parameter(f'cameras.{side}.detections_topic').value),
                    'link_frame': link_frame,
                    'optical_frame': opt_frame,
                    'use_tf': use_tf,
                    'confirmed': ext_confirmed,
                }
                if not use_tf or pub_static or allow_unconf or ext_confirmed:
                    extrinsics[side] = CameraExtrinsics(
                        camera_name=side,
                        link_frame=link_frame,
                        optical_frame=opt_frame,
                        mount_xyz_m=(xyz[0], xyz[1], xyz[2]),
                        mount_rpy_deg=(rpy[0], rpy[1], rpy[2]),
                        confirmed=ext_confirmed,
                        t_base_optical=base_to_optical_from_mount(xyz, rpy),
                    )
                if pub_static and (ext_confirmed or allow_unconf):
                    static_tfs.extend(self._make_camera_static_tfs(settings.base_frame_id, link_frame, opt_frame, xyz, rpy))

            if any_allow_unconf:
                settings.require_confirmed_extrinsics = False

            self.mapper = RelativeLandmarkMapper(marker_cfg, extrinsics=extrinsics, settings=settings)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            if static_tfs:
                self.static_broadcaster = StaticTransformBroadcaster(self)
                self.static_broadcaster.sendTransform(static_tfs)

            self.map_pub = self.create_publisher(
                LandmarkMap, str(self.get_parameter('topics.landmark_map').value), 10
            )
            self.viz_pub = self.create_publisher(
                MarkerArray, str(self.get_parameter('topics.landmark_markers').value), 10
            )

            self.create_subscription(
                Odometry,
                str(self.get_parameter('topics.odom').value),
                self._on_odom,
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Imu,
                str(self.get_parameter('topics.imu').value),
                self._on_imu,
                qos_profile_sensor_data,
            )
            for side, cfg in self._cam_cfg.items():
                self.create_subscription(
                    ArucoDetectionArray,
                    cfg['det_topic'],
                    lambda msg, s=side: self._on_detections(s, msg),
                    10,
                )

            rate_hz = max(1.0, float(self.get_parameter('mapper.publish_rate_hz').value))
            self.create_timer(1.0 / rate_hz, self._publish_snapshot)

        def _make_camera_static_tfs(
            self,
            base_frame: str,
            link_frame: str,
            optical_frame: str,
            xyz: tuple[float, ...],
            rpy_deg: tuple[float, ...],
        ) -> list[TransformStamped]:
            now = self.get_clock().now().to_msg()
            t1 = TransformStamped()
            t1.header.stamp = now
            t1.header.frame_id = base_frame
            t1.child_frame_id = link_frame
            t1.transform.translation.x = float(xyz[0])
            t1.transform.translation.y = float(xyz[1])
            t1.transform.translation.z = float(xyz[2])
            qx, qy, qz, qw = matrix_to_quaternion(
                rpy_to_matrix(*(math.radians(a) for a in rpy_deg))
            )
            t1.transform.rotation.x = qx
            t1.transform.rotation.y = qy
            t1.transform.rotation.z = qz
            t1.transform.rotation.w = qw

            t2 = TransformStamped()
            t2.header.stamp = now
            t2.header.frame_id = link_frame
            t2.child_frame_id = optical_frame
            # REP-103 link -> optical rotation (-90 deg yaw, +90 deg roll? Check matrix!)
            from tankbot_start_zone.geometry_utils import camera_link_to_optical_matrix
            opt_q = matrix_to_quaternion(camera_link_to_optical_matrix()[:3, :3])
            t2.transform.rotation.x = opt_q[0]
            t2.transform.rotation.y = opt_q[1]
            t2.transform.rotation.z = opt_q[2]
            t2.transform.rotation.w = opt_q[3]
            return [t1, t2]

        def _on_odom(self, msg: Odometry) -> None:
            stamp_s = _stamp_to_sec(msg.header.stamp)
            if stamp_s <= 0.0:
                stamp_s = float(self.get_clock().now().nanoseconds) * 1e-9
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            vx = msg.twist.twist.linear.x
            vy = msg.twist.twist.linear.y
            wz = msg.twist.twist.angular.z
            if not all(math.isfinite(float(v)) for v in (p.x, p.y, q.x, q.y, q.z, q.w, vx, vy, wz)):
                return
            yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
            self.mapper.update_odom(
                OdomSample(
                    stamp_s=stamp_s,
                    pose=Pose2D(x=float(p.x), y=float(p.y), yaw=yaw),
                    linear_vel_mps=float(math.hypot(vx, vy)),
                    angular_vel_rps=float(wz),
                    valid=True,
                )
            )

        def _on_imu(self, msg: Imu) -> None:
            # Competition compliance: never consume magnetometer/compass data; only track timing
            stamp_s = _stamp_to_sec(msg.header.stamp)
            if stamp_s <= 0.0:
                stamp_s = float(self.get_clock().now().nanoseconds) * 1e-9
            self.mapper.update_imu_timestamp(stamp_s)

        def _lookup_tf_matrix(self, side: str, frame_id: str, stamp: Any) -> np.ndarray | None:
            cfg = self._cam_cfg[side]
            if not cfg['use_tf']:
                return None
            timeout = Duration(seconds=float(self.get_parameter('mapper.tf_lookup_timeout_s').value))
            target_frame = self.mapper.settings.base_frame_id
            source_frame = frame_id or cfg['optical_frame']
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, stamp, timeout=timeout
                )
            except TransformException:
                return None
            tr = tf_msg.transform.translation
            rot = tf_msg.transform.rotation
            return make_transform(
                (tr.x, tr.y, tr.z),
                quaternion_to_matrix(rot.x, rot.y, rot.z, rot.w),
            )

        def _on_detections(self, side: str, msg: ArucoDetectionArray) -> None:
            from tankbot_start_zone.models import Pose3D

            now_s = float(self.get_clock().now().nanoseconds) * 1e-9
            stamp_s = _stamp_to_sec(msg.header.stamp) or now_s
            tf_mat = self._lookup_tf_matrix(side, msg.header.frame_id, msg.header.stamp)

            items: list[ArucoDetectionItem] = []
            for d in msg.detections:
                pose_cam = None
                if d.pose_valid:
                    pp = d.pose.pose.position
                    pq = d.pose.pose.orientation
                    pose_cam = Pose3D(pp.x, pp.y, pp.z, pq.x, pq.y, pq.z, pq.w)
                items.append(
                    ArucoDetectionItem(
                        marker_id=int(d.id),
                        semantic_role=d.semantic_role,
                        is_known_id=bool(d.is_known_id),
                        corners_px=[(c.x, c.y) for c in d.corners_px],
                        centroid_px=(d.centroid_px.x, d.centroid_px.y),
                        marker_area_px2=float(d.marker_area_px2),
                        quality=float(d.quality),
                        pose_valid=bool(d.pose_valid),
                        pose_cam=pose_cam,
                        covariance_6x6=list(d.pose.covariance),
                        reprojection_error_px=float(d.reprojection_error_px),
                        distance_m=float(d.distance_m),
                        viewing_angle_rad=float(d.viewing_angle_rad),
                        source_camera=d.source_camera or side,
                        stamp_s=_stamp_to_sec(d.stamp) or stamp_s,
                    )
                )

            frame_res = ArucoFrameResult(
                camera_name=msg.camera_name or side,
                frame_id=msg.header.frame_id,
                stamp_s=stamp_s,
                image_width=0,
                image_height=0,
                calibrated=bool(msg.calibrated),
                valid=bool(msg.valid),
                diagnostic_note=msg.diagnostic_note,
                detections=items,
            )
            tf_conf = True if tf_mat is not None else None
            self.mapper.ingest_frame(frame_res, now_s, tf_base_optical=tf_mat, tf_confirmed=tf_conf)

        def _publish_snapshot(self) -> None:
            now_msg = self.get_clock().now().to_msg()
            now_s = float(now_msg.sec) + float(now_msg.nanosec) * 1e-9
            snap = self.mapper.snapshot(now_s)

            out = LandmarkMap()
            out.header.stamp = now_msg
            out.header.frame_id = snap.reference_frame
            out.reference_frame = snap.reference_frame
            out.is_absolute_arena_frame = snap.is_absolute_arena_frame
            out.odom_integrated = snap.odom_integrated
            out.transforms_confirmed = snap.transforms_confirmed
            out.transforms_available = snap.transforms_available
            out.diagnostic_note = snap.diagnostic_note

            viz = MarkerArray()
            for lm in snap.landmarks:
                est = LandmarkEstimate()
                est.id = lm.marker_id
                est.semantic_role = lm.semantic_role
                est.pose.pose.position.x = lm.x
                est.pose.pose.position.y = lm.y
                est.pose.pose.position.z = lm.z
                if lm.yaw is not None:
                    qx, qy, qz, qw = yaw_to_quaternion(lm.yaw)
                    est.pose.pose.orientation.x = qx
                    est.pose.pose.orientation.y = qy
                    est.pose.pose.orientation.z = qz
                    est.pose.pose.orientation.w = qw
                cov = [0.0] * 36
                cov[0] = lm.position_variance_m2
                cov[7] = lm.position_variance_m2
                cov[14] = lm.position_variance_m2
                cov[35] = lm.yaw_variance_rad2
                est.pose.covariance = cov
                est.position_uncertainty_m = lm.position_uncertainty_m
                est.yaw_uncertainty_rad = lm.yaw_uncertainty_rad
                est.orientation_valid = lm.orientation_valid
                est.is_target_exit = lm.is_target_exit
                est.observation_count = lm.observation_count
                est.observed_by = sorted(lm.observed_by)
                s1, ns1 = _sec_to_stamp(lm.first_seen_s)
                s2, ns2 = _sec_to_stamp(lm.last_seen_s)
                est.first_seen.sec, est.first_seen.nanosec = s1, ns1
                est.last_seen.sec, est.last_seen.nanosec = s2, ns2
                est.last_quality = lm.last_quality
                out.landmarks.append(est)

                mk = Marker()
                mk.header = out.header
                mk.ns = 'tankbot_landmarks'
                mk.id = lm.marker_id
                mk.type = Marker.ARROW if lm.orientation_valid else Marker.SPHERE
                mk.action = Marker.ADD
                mk.pose = est.pose.pose
                mk.scale.x = 0.35 if lm.orientation_valid else 0.25
                mk.scale.y = 0.08 if lm.orientation_valid else 0.25
                mk.scale.z = 0.08 if lm.orientation_valid else 0.25
                mk.color = ColorRGBA(
                    r=0.1 if lm.is_target_exit else 0.2,
                    g=0.9 if lm.is_target_exit else 0.7,
                    b=0.4 if lm.is_target_exit else 0.9,
                    a=0.95,
                )
                viz.markers.append(mk)

            self.map_pub.publish(out)
            self.viz_pub.publish(viz)

    return LandmarkMapperNode()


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
