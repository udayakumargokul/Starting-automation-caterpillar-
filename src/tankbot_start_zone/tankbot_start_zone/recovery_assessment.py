"""Blind-spot recovery assessment and separate operator-assist fallback."""

from __future__ import annotations

from dataclasses import dataclass

from tankbot_start_zone.geometry_utils import compute_circumscribed_radius
from tankbot_start_zone.models import (
    ArucoFrameResult,
    ClearanceReport,
    OdomSample,
    RecoveryDecision,
)


@dataclass
class RecoverySettings:
    """Bounded recovery limits and safety prerequisites."""

    robot_length_m: float = 1.05
    robot_width_m: float = 0.80
    safety_clearance_margin_m: float = 0.10
    max_attempts: int = 2
    yaw_step_rad: float = 0.5235988
    max_total_rotation_rad: float = 1.5707963
    angular_speed_rps: float = 0.25
    timeout_s: float = 15.0
    require_pose_for_recovery: bool = True
    require_clearance_for_motion: bool = True
    clearance_freshness_s: float = 1.0
    odom_freshness_s: float = 0.50
    observation_freshness_s: float = 0.75


class RecoveryAssessor:
    """
    Evaluates blind-spot recovery feasibility without authorizing unsafe motion.

    Rulebook operator-controlled localization before declaring hands-free mode is
    represented explicitly via `operator_assist_active` and never injects manual
    orientation updates during autonomous operation.
    """

    def __init__(self, settings: RecoverySettings | None = None) -> None:
        self.settings = settings or RecoverySettings()
        self.attempts_used: int = 0
        self.cumulative_rotation_rad: float = 0.0
        self.operator_assist_active: bool = False

    def reset(self) -> None:
        self.attempts_used = 0
        self.cumulative_rotation_rad = 0.0

    def set_operator_assist(self, active: bool) -> None:
        self.operator_assist_active = bool(active)

    @property
    def required_turning_radius_m(self) -> float:
        return (
            compute_circumscribed_radius(self.settings.robot_length_m, self.settings.robot_width_m)
            + self.settings.safety_clearance_margin_m
        )

    @staticmethod
    def has_usable_marker(
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        now_s: float,
        freshness_s: float,
    ) -> bool:
        for frame in (front_frame, rear_frame):
            if frame is None or not frame.valid:
                continue
            if now_s - frame.stamp_s > freshness_s:
                continue
            if any(d.is_known_id for d in frame.detections):
                return True
        return False

    def assess(
        self,
        now_s: float,
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        odom: OdomSample | None,
        clearance: ClearanceReport | None,
        navigation_available: bool,
        estop_active: bool,
        dry_run: bool,
        allow_autonomous_motion: bool,
    ) -> RecoveryDecision:
        """Determine whether blind-spot recovery is needed, feasible, and authorized."""
        if self.operator_assist_active:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=True,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Operator-controlled localization fallback active; autonomous recovery disabled',
            )

        if self.has_usable_marker(
            front_frame, rear_frame, now_s, self.settings.observation_freshness_s
        ):
            return RecoveryDecision(
                feasible=True,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Usable marker already visible; blind-spot recovery unnecessary',
            )

        if estop_active:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Emergency stop active; recovery motion blocked',
            )

        if not navigation_available:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Navigation/planning interface unavailable; recovery cannot proceed',
            )

        odom_fresh = (
            odom is not None
            and odom.valid
            and (now_s - odom.stamp_s) <= self.settings.odom_freshness_s
        )
        if self.settings.require_pose_for_recovery and not odom_fresh:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Robot odometry/pose missing or stale; recovery motion withheld',
            )

        if self.settings.require_clearance_for_motion:
            if (
                clearance is None
                or not clearance.clearance_known
                or (now_s - clearance.stamp_s) > self.settings.clearance_freshness_s
            ):
                return RecoveryDecision(
                    feasible=False,
                    authorized=False,
                    operator_assist_active=False,
                    requested_yaw_delta_rad=0.0,
                    requested_angular_speed_rps=0.0,
                    reason='Required clearance information missing or stale; recovery motion withheld',
                )
            req_r = self.required_turning_radius_m
            if not clearance.sufficient_clearance or clearance.min_clearance_m < req_r:
                return RecoveryDecision(
                    feasible=False,
                    authorized=False,
                    operator_assist_active=False,
                    requested_yaw_delta_rad=0.0,
                    requested_angular_speed_rps=0.0,
                    reason=(
                        f'Insufficient rotation clearance ({clearance.min_clearance_m:.2f}m < required {req_r:.2f}m)'
                    ),
                )

        if self.attempts_used >= self.settings.max_attempts:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason=f'Recovery attempt limit reached ({self.attempts_used}/{self.settings.max_attempts})',
            )

        remaining_rot = self.settings.max_total_rotation_rad - self.cumulative_rotation_rad
        if remaining_rot <= 1e-3:
            return RecoveryDecision(
                feasible=False,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=0.0,
                requested_angular_speed_rps=0.0,
                reason='Bounded recovery rotation budget exhausted',
            )

        # Expanding alternating sweep: +step, -2*step, +3*step (bounded by remaining rotation budget)
        direction = 1.0 if (self.attempts_used % 2 == 0) else -1.0
        step_mag = min(self.settings.yaw_step_rad * (self.attempts_used + 1), remaining_rot)
        requested_yaw = direction * step_mag

        if dry_run or not allow_autonomous_motion:
            return RecoveryDecision(
                feasible=True,
                authorized=False,
                operator_assist_active=False,
                requested_yaw_delta_rad=requested_yaw,
                requested_angular_speed_rps=0.0,
                reason='Recovery feasible, but motion is inhibited (dry_run or allow_autonomous_motion=false)',
            )

        return RecoveryDecision(
            feasible=True,
            authorized=True,
            operator_assist_active=False,
            requested_yaw_delta_rad=requested_yaw,
            requested_angular_speed_rps=direction * abs(self.settings.angular_speed_rps),
            reason=f'Authorized bounded recovery rotation ({requested_yaw:+.3f} rad, attempt {self.attempts_used + 1}/{self.settings.max_attempts})',
        )

    def record_attempt(self, executed_rotation_rad: float) -> None:
        self.attempts_used += 1
        self.cumulative_rotation_rad += abs(executed_rotation_rad)
