"""Dual-camera visual alignment controller for starting-zone target centring."""

from __future__ import annotations

from dataclasses import dataclass
import math

from tankbot_start_zone.geometry_utils import wrap_angle
from tankbot_start_zone.models import (
    AlignmentOutput,
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraCalibration,
    MarkerConfig,
    OdomSample,
)


@dataclass
class AlignmentSettings:
    """Configurable visual servoing parameters (unvalidated initial placeholders)."""

    center_tolerance_px: float = 12.0
    angular_tolerance_rad: float = 0.04
    require_calibrated_center: bool = True
    kp_angular: float = 0.65
    max_angular_speed_rps: float = 0.35
    min_angular_speed_rps: float = 0.04
    search_angular_speed_rps: float = 0.28
    stability_duration_s: float = 0.60
    stop_linear_vel_mps: float = 0.03
    stop_angular_vel_rps: float = 0.05
    require_odom_stop_verification: bool = True
    max_sweep_rad: float = 2.0 * math.pi
    alignment_timeout_s: float = 20.0
    target_loss_grace_s: float = 0.40
    observation_freshness_s: float = 0.75
    odom_freshness_s: float = 0.50


class VisualAlignmentController:
    """
    Computes bounded angular velocity commands to centre the exit marker in the front camera.

    - Final alignment uses ONLY the front camera target observation.
    - Rear camera and directional marker hints guide search rotation through blind sectors.
    - Alignment completion requires stable tolerance satisfaction while robot is stationary.
    """

    def __init__(
        self,
        marker_config: MarkerConfig,
        settings: AlignmentSettings | None = None,
    ) -> None:
        self.marker_config = marker_config
        self.settings = settings or AlignmentSettings()
        self.reset()

    def reset(self, start_time_s: float | None = None) -> None:
        self._start_time_s: float | None = start_time_s
        self._last_step_s: float | None = start_time_s
        self._hold_elapsed_s: float = 0.0
        self._cumulative_sweep_rad: float = 0.0
        self._search_sign: int = 0
        self._last_search_reason: str = ''
        self._last_target_seen_front_s: float | None = None
        self._last_odom_yaw: float | None = None
        self._prev_cmd_rps: float = 0.0

    def _find_known_target(
        self, frame: ArucoFrameResult | None, now_s: float
    ) -> ArucoDetectionItem | None:
        if frame is None or not frame.valid:
            return None
        if now_s - frame.stamp_s > self.settings.observation_freshness_s:
            return None
        target_id = self.marker_config.target_exit_id
        matches = [
            d for d in frame.detections
            if d.is_known_id and d.marker_id == target_id
        ]
        if not matches:
            return None
        return max(matches, key=lambda d: d.quality)

    def _choose_search_sign(
        self,
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        rear_target: ArucoDetectionItem | None,
        rear_cal: CameraCalibration | None,
        now_s: float,
    ) -> tuple[int, str]:
        # Priority 1: rear camera sees target marker directly
        if rear_target is not None and rear_frame is not None:
            if rear_cal is not None and rear_cal.is_valid():
                rear_cx = rear_cal.cx
            elif rear_frame.image_width > 0:
                rear_cx = 0.5 * rear_frame.image_width
            else:
                rear_cx = rear_target.centroid_px[0]
            # In REP-103 optical frame of rear camera, +u (right in rear image) is robot LEFT (+CCW)
            sign = 1 if rear_target.centroid_px[0] >= rear_cx else -1
            return (
                sign,
                f'Target ID {self.marker_config.target_exit_id} visible in rear camera; turning {"left" if sign > 0 else "right"}',
            )

        # Priority 2: directional hints from any known marker in front or rear
        for cam_sign, frame in ((1, front_frame), (-1, rear_frame)):
            if frame is None or not frame.valid:
                continue
            if now_s - frame.stamp_s > self.settings.observation_freshness_s:
                continue
            known = sorted(
                (d for d in frame.detections if d.is_known_id),
                key=lambda d: d.quality,
                reverse=True,
            )
            for det in known:
                hint = self.marker_config.hint_front_turn_sign.get(det.marker_id, 0)
                if hint != 0:
                    chosen = hint * cam_sign
                    return (
                        chosen,
                        f'Directional hint from {frame.camera_name} ID {det.marker_id} suggests {"left" if chosen > 0 else "right"} turn',
                    )

        # Default scan direction when no hint is visible
        return (-1, 'No directional hint visible; scanning right within bounded sweep limit')

    def step(
        self,
        now_s: float,
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        front_cal: CameraCalibration | None = None,
        rear_cal: CameraCalibration | None = None,
        odom: OdomSample | None = None,
    ) -> AlignmentOutput:
        """Advance alignment control by one step and return velocity/status output."""
        if self._start_time_s is None:
            self._start_time_s = now_s
        dt = 0.0 if self._last_step_s is None else max(0.0, now_s - self._last_step_s)
        self._last_step_s = now_s

        elapsed = now_s - self._start_time_s
        if elapsed > self.settings.alignment_timeout_s:
            self._prev_cmd_rps = 0.0
            return AlignmentOutput(
                aligned=False,
                target_visible_front=False,
                target_visible_rear=False,
                pixel_error_px=None,
                angular_error_rad=None,
                angular_vel_cmd_rps=0.0,
                hold_elapsed_s=self._hold_elapsed_s,
                cumulative_sweep_rad=self._cumulative_sweep_rad,
                robot_stationary=False,
                calibrated_center_used=False,
                failed=True,
                reason=f'Alignment timed out after {elapsed:.2f}s',
            )

        # Check robot stationary state via fresh odometry
        odom_fresh = (
            odom is not None
            and odom.valid
            and (now_s - odom.stamp_s) <= self.settings.odom_freshness_s
        )
        if odom_fresh and odom is not None:
            robot_stationary = (
                abs(odom.linear_vel_mps) <= self.settings.stop_linear_vel_mps
                and abs(odom.angular_vel_rps) <= self.settings.stop_angular_vel_rps
            )
            if self._last_odom_yaw is not None:
                self._cumulative_sweep_rad += abs(wrap_angle(odom.pose.yaw - self._last_odom_yaw))
            self._last_odom_yaw = odom.pose.yaw
        else:
            robot_stationary = not self.settings.require_odom_stop_verification and abs(self._prev_cmd_rps) < 1e-6
            self._cumulative_sweep_rad += abs(self._prev_cmd_rps) * dt

        front_target = self._find_known_target(front_frame, now_s)
        rear_target = self._find_known_target(rear_frame, now_s)

        # Determine image center & calibration validity
        calibrated_center_used = (
            front_cal is not None and front_cal.is_valid() and front_cal.confirmed
        )
        if calibrated_center_used and front_cal is not None:
            center_x = front_cal.cx
        elif not self.settings.require_calibrated_center and front_frame is not None and front_frame.image_width > 0:
            center_x = 0.5 * front_frame.image_width
        else:
            self._prev_cmd_rps = 0.0
            self._hold_elapsed_s = 0.0
            return AlignmentOutput(
                aligned=False,
                target_visible_front=front_target is not None,
                target_visible_rear=rear_target is not None,
                pixel_error_px=None,
                angular_error_rad=None,
                angular_vel_cmd_rps=0.0,
                hold_elapsed_s=0.0,
                cumulative_sweep_rad=self._cumulative_sweep_rad,
                robot_stationary=robot_stationary,
                calibrated_center_used=False,
                failed=True,
                reason='Missing confirmed front camera calibration center for visual alignment',
            )

        if front_target is not None:
            self._last_target_seen_front_s = now_s
            self._search_sign = 0
            err_px = float(front_target.centroid_px[0] - center_x)
            if calibrated_center_used and front_cal is not None:
                err_rad = math.atan2(err_px, front_cal.fx)
                within_ang = abs(err_rad) <= self.settings.angular_tolerance_rad
            else:
                err_rad = err_px / max(1.0, center_x)
                within_ang = True

            within_tol = abs(err_px) <= self.settings.center_tolerance_px and within_ang
            if within_tol:
                self._prev_cmd_rps = 0.0
                if robot_stationary:
                    self._hold_elapsed_s += dt
                else:
                    self._hold_elapsed_s = 0.0
                aligned = self._hold_elapsed_s >= self.settings.stability_duration_s
                reason = (
                    'Visual alignment verified with tracks stopped'
                    if aligned
                    else (
                        f'Within tolerance ({err_px:+.1f} px); holding steady {self._hold_elapsed_s:.2f}/{self.settings.stability_duration_s:.2f}s'
                        if robot_stationary
                        else 'Within tolerance; waiting for robot standstill verification'
                    )
                )
                return AlignmentOutput(
                    aligned=aligned,
                    target_visible_front=True,
                    target_visible_rear=rear_target is not None,
                    pixel_error_px=err_px,
                    angular_error_rad=err_rad,
                    angular_vel_cmd_rps=0.0,
                    hold_elapsed_s=min(self._hold_elapsed_s, self.settings.stability_duration_s),
                    cumulative_sweep_rad=self._cumulative_sweep_rad,
                    robot_stationary=robot_stationary,
                    calibrated_center_used=calibrated_center_used,
                    failed=False,
                    reason=reason,
                )

            # Outside tolerance: proportional turn toward center
            # Positive err_px (target right of center) -> negative angular.z (turn right/CW)
            self._hold_elapsed_s = 0.0
            raw_omega = -self.settings.kp_angular * err_rad
            mag = max(self.settings.min_angular_speed_rps, min(self.settings.max_angular_speed_rps, abs(raw_omega)))
            omega_cmd = math.copysign(mag, raw_omega)
            self._prev_cmd_rps = omega_cmd
            return AlignmentOutput(
                aligned=False,
                target_visible_front=True,
                target_visible_rear=rear_target is not None,
                pixel_error_px=err_px,
                angular_error_rad=err_rad,
                angular_vel_cmd_rps=omega_cmd,
                hold_elapsed_s=0.0,
                cumulative_sweep_rad=self._cumulative_sweep_rad,
                robot_stationary=robot_stationary,
                calibrated_center_used=calibrated_center_used,
                failed=False,
                reason=f'Centring front target ID {self.marker_config.target_exit_id} (err={err_px:+.1f} px)',
            )

        # Front target not visible
        self._hold_elapsed_s = 0.0
        if (
            self._last_target_seen_front_s is not None
            and (now_s - self._last_target_seen_front_s) <= self.settings.target_loss_grace_s
        ):
            self._prev_cmd_rps = 0.0
            return AlignmentOutput(
                aligned=False,
                target_visible_front=False,
                target_visible_rear=rear_target is not None,
                pixel_error_px=None,
                angular_error_rad=None,
                angular_vel_cmd_rps=0.0,
                hold_elapsed_s=0.0,
                cumulative_sweep_rad=self._cumulative_sweep_rad,
                robot_stationary=robot_stationary,
                calibrated_center_used=calibrated_center_used,
                failed=False,
                reason='Target marker temporarily lost in front view; holding within grace window',
            )

        if self._cumulative_sweep_rad >= self.settings.max_sweep_rad:
            self._prev_cmd_rps = 0.0
            return AlignmentOutput(
                aligned=False,
                target_visible_front=False,
                target_visible_rear=rear_target is not None,
                pixel_error_px=None,
                angular_error_rad=None,
                angular_vel_cmd_rps=0.0,
                hold_elapsed_s=0.0,
                cumulative_sweep_rad=self._cumulative_sweep_rad,
                robot_stationary=robot_stationary,
                calibrated_center_used=calibrated_center_used,
                failed=True,
                reason='Target marker not acquired within configured sweep rotation limit',
            )

        if self._search_sign == 0:
            self._search_sign, self._last_search_reason = self._choose_search_sign(
                front_frame, rear_frame, rear_target, rear_cal, now_s
            )
        omega_cmd = self._search_sign * abs(self.settings.search_angular_speed_rps)
        self._prev_cmd_rps = omega_cmd
        return AlignmentOutput(
            aligned=False,
            target_visible_front=False,
            target_visible_rear=rear_target is not None,
            pixel_error_px=None,
            angular_error_rad=None,
            angular_vel_cmd_rps=omega_cmd,
            hold_elapsed_s=0.0,
            cumulative_sweep_rad=self._cumulative_sweep_rad,
            robot_stationary=robot_stationary,
            calibrated_center_used=calibrated_center_used,
            failed=False,
            reason=self._last_search_reason,
        )
