"""Starting-zone autonomy finite-state machine manager (core FSM + ROS 2 node)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from tankbot_start_zone.exit_reference import ExitReferenceEstimator, ExitReferenceSettings
from tankbot_start_zone.geometry_utils import wrap_angle, yaw_to_quaternion
from tankbot_start_zone.models import (
    AlignmentOutput,
    ArucoFrameResult,
    CameraCalibration,
    ExitReferenceEstimate,
    ExitReferenceStatus,
    LandmarkMapSnapshot,
    MarkerConfig,
    OdomSample,
    Pose2D,
    StartZoneState,
    load_yaml_params,
    parse_marker_config,
)
from tankbot_start_zone.navigation_interface import NavigationBridge, RosNavigationInterface
from tankbot_start_zone.recovery_assessment import RecoveryAssessor, RecoverySettings
from tankbot_start_zone.visual_alignment import AlignmentSettings, VisualAlignmentController


@dataclass
class ManagerSettings:
    """Policy, timeout, and safety settings for starting-zone orchestration."""

    dry_run: bool = True
    allow_autonomous_motion: bool = False
    require_confirmed_calibration: bool = True
    require_confirmed_extrinsics: bool = True
    require_3d_localization_for_handover: bool = True
    require_visual_alignment: bool = True
    require_odom_for_motion: bool = True
    require_clearance_for_motion: bool = True
    require_navigation_for_handover: bool = True
    planner_supports_local_reference: bool = False
    handover_mode: str = 'on_plan_accepted'
    stop_before_handover: bool = True
    auto_start: bool = True
    init_timeout_s: float = 5.0
    observe_timeout_s: float = 3.0
    localize_timeout_s: float = 3.0
    plan_timeout_s: float = 5.0
    execute_timeout_s: float = 30.0
    detection_freshness_s: float = 0.75
    odom_freshness_s: float = 0.50
    imu_freshness_s: float = 1.0
    owner_name: str = 'tankbot_start_zone'


@dataclass
class ManagerInputs:
    """Latest synchronized sensor and mapping observations consumed by the FSM."""

    front_frame: ArucoFrameResult | None = None
    rear_frame: ArucoFrameResult | None = None
    front_cal: CameraCalibration | None = None
    rear_cal: CameraCalibration | None = None
    landmark_map: LandmarkMapSnapshot | None = None
    odom: OdomSample | None = None
    imu_stamp_s: float | None = None


@dataclass
class StatusSnapshot:
    """Structured status matching tankbot_start_zone_msgs/StartZoneStatus."""

    stamp_s: float
    state: StartZoneState
    previous_state: StartZoneState
    exit_reference_status: ExitReferenceStatus
    dry_run: bool
    motion_authorized: bool
    operator_assist_active: bool
    ready_for_handover: bool
    front_camera_ok: bool
    rear_camera_ok: bool
    calibration_ok: bool
    transforms_ok: bool
    odom_ok: bool
    imu_ok: bool
    clearance_ok: bool
    navigation_ok: bool
    estop_active: bool
    exit_reference_ok: bool
    visible_marker_ids: list[int] = field(default_factory=list)
    mapped_marker_ids: list[int] = field(default_factory=list)
    recovery_attempts: int = 0
    recovery_rotation_rad: float = 0.0
    detail: str = ''
    fault_reason: str = ''


@dataclass
class ManagerTickOutput:
    """Combined outputs produced by a single FSM tick."""

    status: StatusSnapshot
    exit_reference: ExitReferenceEstimate


class StartZoneStateMachine:
    """
    Explicit 11-state starting-zone autonomy FSM.

    States: INITIALIZE, OBSERVE, LOCALIZE, RECOVERY_ASSESSMENT, ALIGN,
    VERIFY_EXIT_REFERENCE, PLAN_REQUEST, EXECUTE_MONITOR, HANDOVER, FAILURE, STOPPED.
    """

    def __init__(
        self,
        marker_config: MarkerConfig,
        bridge: NavigationBridge,
        settings: ManagerSettings | None = None,
        alignment_settings: AlignmentSettings | None = None,
        recovery_settings: RecoverySettings | None = None,
        exit_settings: ExitReferenceSettings | None = None,
    ) -> None:
        self.marker_config = marker_config
        self.bridge = bridge
        self.settings = settings or ManagerSettings()
        self.alignment = VisualAlignmentController(marker_config, alignment_settings)
        self.recovery = RecoveryAssessor(recovery_settings)
        self.exit_estimator = ExitReferenceEstimator(marker_config, exit_settings)

        self.state: StartZoneState = (
            StartZoneState.INITIALIZE if self.settings.auto_start else StartZoneState.STOPPED
        )
        self.previous_state: StartZoneState = self.state
        self._state_entered_s: float | None = None
        self._detail: str = 'Initializing starting-zone module'
        self._fault_reason: str = ''
        self._handover_notified: bool = False
        self._active_execution_mode: str = ''  # '' | 'recovery' | 'exit'
        self._recovery_target_yaw_delta: float = 0.0
        self._recovery_speed_rps: float = 0.0
        self._recovery_start_yaw: float | None = None
        self._last_alignment: AlignmentOutput | None = None
        self._local_origin_odom: Pose2D | None = None

    def _transition(self, target: StartZoneState, now_s: float, detail: str, fault_reason: str = '') -> None:
        if target != self.state:
            self.previous_state = self.state
            self.state = target
            self._state_entered_s = now_s
            if target == StartZoneState.ALIGN:
                self.alignment.reset(now_s)
                self._last_alignment = None
            elif target == StartZoneState.HANDOVER:
                if self.settings.stop_before_handover:
                    self.bridge.send_stop()
                if not self._handover_notified:
                    self.bridge.notify_handover()
                    self._handover_notified = True
            elif target in (StartZoneState.FAILURE, StartZoneState.STOPPED):
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._active_execution_mode = ''
        self._detail = detail
        if fault_reason:
            self._fault_reason = fault_reason

    def reset(self, now_s: float, auto_start: bool = True) -> None:
        """Reset FSM back to INITIALIZE or STOPPED, clearing latched faults."""
        self.bridge.send_stop()
        self.bridge.release_ownership(self.settings.owner_name)
        self.recovery.reset()
        self.alignment.reset(now_s)
        self._last_alignment = None
        self._handover_notified = False
        self._active_execution_mode = ''
        self._fault_reason = ''
        self._local_origin_odom = None
        target = StartZoneState.INITIALIZE if auto_start else StartZoneState.STOPPED
        self.previous_state = self.state
        self.state = target
        self._state_entered_s = now_s
        self._detail = 'Reset starting-zone manager'

    def stop(self, now_s: float, reason: str = 'Stopped by external command') -> None:
        self.bridge.cancel_execution()
        self._transition(StartZoneState.STOPPED, now_s, reason, fault_reason='')

    def set_operator_assist(self, active: bool, now_s: float) -> None:
        """Enable or disable rulebook operator-controlled localization fallback."""
        self.recovery.set_operator_assist(active)
        if active:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.STOPPED,
                now_s,
                'Operator-controlled localization fallback active; autonomous motion inhibited',
            )

    def start_hands_free_autonomy(self, now_s: float) -> tuple[bool, str]:
        """Begin autonomous cycle after operator setup completes (if not E-stopped)."""
        if self.bridge.is_estop_active():
            return (False, 'Cannot start autonomy while E-stop is active')
        self.recovery.set_operator_assist(False)
        self.reset(now_s, auto_start=True)
        return (True, 'Started starting-zone autonomous cycle')

    def _frame_fresh(self, frame: ArucoFrameResult | None, now_s: float) -> bool:
        return (
            frame is not None
            and frame.valid
            and (now_s - frame.stamp_s) <= self.settings.detection_freshness_s
        )

    def _visible_known_ids(self, inputs: ManagerInputs, now_s: float) -> list[int]:
        ids: set[int] = set()
        for frame in (inputs.front_frame, inputs.rear_frame):
            if self._frame_fresh(frame, now_s) and frame is not None:
                for d in frame.detections:
                    if d.is_known_id:
                        ids.add(d.marker_id)
        return sorted(ids)

    def _calibration_ok(self, inputs: ManagerInputs) -> bool:
        f_ok = inputs.front_cal is not None and inputs.front_cal.is_valid() and inputs.front_cal.confirmed
        r_ok = inputs.rear_cal is not None and inputs.rear_cal.is_valid() and inputs.rear_cal.confirmed
        if f_ok or r_ok:
            return True
        for fr in (inputs.front_frame, inputs.rear_frame):
            if fr is not None and fr.valid and fr.calibrated:
                return True
        return False

    def _transforms_ok(self, inputs: ManagerInputs) -> bool:
        lm = inputs.landmark_map
        if lm is None:
            return False
        if not lm.transforms_available:
            return False
        if self.settings.require_confirmed_extrinsics and not lm.transforms_confirmed:
            return False
        return True

    def _motion_authorized(self) -> bool:
        return (
            not self.settings.dry_run
            and self.settings.allow_autonomous_motion
            and not self.recovery.operator_assist_active
            and not self.bridge.is_estop_active()
        )

    def step(self, now_s: float, inputs: ManagerInputs) -> ManagerTickOutput:
        """Advance FSM by one control cycle."""
        if self._state_entered_s is None:
            self._state_entered_s = now_s

        if inputs.odom is not None and inputs.odom.valid and self._local_origin_odom is None:
            self._local_origin_odom = inputs.odom.pose

        front_ok = self._frame_fresh(inputs.front_frame, now_s)
        rear_ok = self._frame_fresh(inputs.rear_frame, now_s)
        odom_ok = (
            inputs.odom is not None
            and inputs.odom.valid
            and (now_s - inputs.odom.stamp_s) <= self.settings.odom_freshness_s
        )
        imu_ok = (
            inputs.imu_stamp_s is not None
            and (now_s - inputs.imu_stamp_s) <= self.settings.imu_freshness_s
        )
        cal_ok = self._calibration_ok(inputs)
        tf_ok = self._transforms_ok(inputs)
        estop_active = self.bridge.is_estop_active()
        nav_ok = self.bridge.is_navigation_available(now_s)
        clearance = self.bridge.get_clearance(now_s, self.recovery.required_turning_radius_m)
        clearance_ok = clearance.clearance_known and clearance.sufficient_clearance
        visible_ids = self._visible_known_ids(inputs, now_s)
        mapped_ids = sorted(lm.marker_id for lm in inputs.landmark_map.landmarks) if inputs.landmark_map else []

        # Safety overrides
        if estop_active and self.state != StartZoneState.STOPPED:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.STOPPED,
                now_s,
                'Emergency stop active; all motion inhibited',
                fault_reason='estop_active',
            )
        elif self.recovery.operator_assist_active and self.state not in (
            StartZoneState.STOPPED,
            StartZoneState.HANDOVER,
        ):
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.STOPPED,
                now_s,
                'Operator-controlled localization fallback active',
            )

        elapsed_in_state = now_s - self._state_entered_s

        if self.state == StartZoneState.INITIALIZE:
            self._step_initialize(now_s, elapsed_in_state, front_ok, rear_ok, cal_ok, tf_ok, inputs)

        elif self.state == StartZoneState.OBSERVE:
            self._step_observe(now_s, elapsed_in_state, front_ok, rear_ok, visible_ids)

        elif self.state == StartZoneState.LOCALIZE:
            self._step_localize(now_s, elapsed_in_state, cal_ok, tf_ok, mapped_ids, inputs)

        elif self.state == StartZoneState.RECOVERY_ASSESSMENT:
            self._step_recovery_assessment(
                now_s, visible_ids, inputs, clearance, nav_ok, estop_active
            )

        elif self.state == StartZoneState.ALIGN:
            self._step_align(now_s, front_ok, rear_ok, odom_ok, inputs, clearance, clearance_ok)

        elif self.state == StartZoneState.VERIFY_EXIT_REFERENCE:
            self._step_verify_exit(now_s, inputs)

        elif self.state == StartZoneState.PLAN_REQUEST:
            self._step_plan_request(now_s, elapsed_in_state, odom_ok, inputs, nav_ok, clearance, clearance_ok)

        elif self.state == StartZoneState.EXECUTE_MONITOR:
            self._step_execute_monitor(
                now_s, elapsed_in_state, visible_ids, inputs, odom_ok, clearance, clearance_ok
            )

        elif self.state == StartZoneState.HANDOVER:
            if self.settings.stop_before_handover:
                self.bridge.send_stop()
            if not self._handover_notified:
                self.bridge.notify_handover()
                self._handover_notified = True
            self._detail = 'Handover complete; obstacle-zone navigation authorized'

        elif self.state in (StartZoneState.FAILURE, StartZoneState.STOPPED):
            self.bridge.send_stop()

        exit_ref = self.exit_estimator.evaluate(
            now_s=now_s,
            landmark_map=inputs.landmark_map,
            alignment=self._last_alignment,
            front_frame=inputs.front_frame,
            rear_frame=inputs.rear_frame,
            odom=inputs.odom,
            local_origin_odom=self._local_origin_odom,
        )

        ready = self.state == StartZoneState.HANDOVER and exit_ref.available and not estop_active
        status = StatusSnapshot(
            stamp_s=now_s,
            state=self.state,
            previous_state=self.previous_state,
            exit_reference_status=exit_ref.status,
            dry_run=self.settings.dry_run,
            motion_authorized=self._motion_authorized(),
            operator_assist_active=self.recovery.operator_assist_active,
            ready_for_handover=ready,
            front_camera_ok=front_ok,
            rear_camera_ok=rear_ok,
            calibration_ok=cal_ok,
            transforms_ok=tf_ok,
            odom_ok=odom_ok,
            imu_ok=imu_ok,
            clearance_ok=clearance_ok,
            navigation_ok=nav_ok,
            estop_active=estop_active,
            exit_reference_ok=exit_ref.available,
            visible_marker_ids=visible_ids,
            mapped_marker_ids=mapped_ids,
            recovery_attempts=self.recovery.attempts_used,
            recovery_rotation_rad=self.recovery.cumulative_rotation_rad,
            detail=self._detail,
            fault_reason=self._fault_reason,
        )
        return ManagerTickOutput(status=status, exit_reference=exit_ref)

    def _step_initialize(
        self,
        now_s: float,
        elapsed: float,
        front_ok: bool,
        rear_ok: bool,
        cal_ok: bool,
        tf_ok: bool,
        inputs: ManagerInputs,
    ) -> None:
        if not (front_ok or rear_ok):
            if elapsed >= self.settings.init_timeout_s:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Initialization failed: camera streams missing or stale',
                    fault_reason='sensor_timeout_cameras',
                )
            else:
                self._detail = 'Waiting for front/rear camera ArUco stream'
            return

        if self.settings.require_confirmed_calibration and not cal_ok:
            if elapsed >= self.settings.init_timeout_s:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Initialization failed: missing confirmed camera calibration',
                    fault_reason='missing_camera_calibration',
                )
            else:
                self._detail = 'Waiting for confirmed camera calibration'
            return

        if self.settings.require_confirmed_extrinsics and not tf_ok:
            if elapsed >= self.settings.init_timeout_s:
                note = (
                    inputs.landmark_map.diagnostic_note
                    if inputs.landmark_map
                    else 'Landmark mapper or camera mounting transforms unavailable'
                )
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Initialization failed: {note}',
                    fault_reason='missing_mounting_transforms',
                )
            else:
                self._detail = 'Waiting for camera mounting transforms'
            return

        self._transition(StartZoneState.OBSERVE, now_s, 'Sensors initialized; observing markers')

    def _step_observe(
        self,
        now_s: float,
        elapsed: float,
        front_ok: bool,
        rear_ok: bool,
        visible_ids: list[int],
    ) -> None:
        if not (front_ok or rear_ok):
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                'Camera observations timed out or became stale during OBSERVE',
                fault_reason='stale_sensor_observations',
            )
            return

        if visible_ids:
            self._transition(
                StartZoneState.LOCALIZE,
                now_s,
                f'Observed known marker(s) {visible_ids}; building relative localization',
            )
            return

        if elapsed >= self.settings.observe_timeout_s:
            self._transition(
                StartZoneState.RECOVERY_ASSESSMENT,
                now_s,
                'No known markers observed by either camera; assessing blind-spot recovery',
            )
        else:
            self._detail = 'Observing front and rear camera feeds for known markers'

    def _step_localize(
        self,
        now_s: float,
        elapsed: float,
        cal_ok: bool,
        tf_ok: bool,
        mapped_ids: list[int],
        inputs: ManagerInputs,
    ) -> None:
        if self.settings.require_3d_localization_for_handover:
            if not cal_ok:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Incomplete localization: missing confirmed camera calibration',
                    fault_reason='missing_camera_calibration',
                )
                return
            if not tf_ok:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Incomplete localization: missing or unconfirmed mounting transforms',
                    fault_reason='missing_mounting_transforms',
                )
                return
            if mapped_ids:
                next_state = (
                    StartZoneState.ALIGN
                    if self.settings.require_visual_alignment
                    else StartZoneState.VERIFY_EXIT_REFERENCE
                )
                self._transition(
                    next_state,
                    now_s,
                    f'Relative landmarks localized: {mapped_ids}',
                )
                return
            if elapsed >= self.settings.localize_timeout_s:
                note = inputs.landmark_map.diagnostic_note if inputs.landmark_map else 'No landmark map'
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Localization incomplete after timeout: {note}',
                    fault_reason='incomplete_localization',
                )
            else:
                self._detail = 'Waiting for relative landmark map update'
        else:
            next_state = (
                StartZoneState.ALIGN
                if self.settings.require_visual_alignment
                else StartZoneState.VERIFY_EXIT_REFERENCE
            )
            self._transition(next_state, now_s, 'Proceeding with 2D/partial localization policy')

    def _step_recovery_assessment(
        self,
        now_s: float,
        visible_ids: list[int],
        inputs: ManagerInputs,
        clearance: Any,
        nav_ok: bool,
        estop_active: bool,
    ) -> None:
        if visible_ids:
            self._transition(
                StartZoneState.LOCALIZE,
                now_s,
                f'Marker(s) {visible_ids} acquired; returning to LOCALIZE',
            )
            return

        decision = self.recovery.assess(
            now_s=now_s,
            front_frame=inputs.front_frame,
            rear_frame=inputs.rear_frame,
            odom=inputs.odom,
            clearance=clearance,
            navigation_available=nav_ok,
            estop_active=estop_active,
            dry_run=self.settings.dry_run,
            allow_autonomous_motion=self.settings.allow_autonomous_motion,
        )
        if decision.operator_assist_active:
            self._transition(StartZoneState.STOPPED, now_s, decision.reason)
            return
        if not decision.feasible:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                decision.reason,
                fault_reason='recovery_infeasible',
            )
            return
        if not decision.authorized:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                decision.reason,
                fault_reason='motion_inhibited_dry_run',
            )
            return

        self._recovery_target_yaw_delta = decision.requested_yaw_delta_rad
        self._recovery_speed_rps = decision.requested_angular_speed_rps
        self._recovery_start_yaw = inputs.odom.pose.yaw if inputs.odom else 0.0
        self._active_execution_mode = 'recovery'
        self._transition(
            StartZoneState.PLAN_REQUEST,
            now_s,
            decision.reason,
        )

    def _step_align(
        self,
        now_s: float,
        front_ok: bool,
        rear_ok: bool,
        odom_ok: bool,
        inputs: ManagerInputs,
        clearance: Any,
        clearance_ok: bool,
    ) -> None:
        if not (front_ok or rear_ok):
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                'Sensor timeout: camera observations stale during visual alignment',
                fault_reason='stale_sensor_observations',
            )
            return

        out = self.alignment.step(
            now_s=now_s,
            front_frame=inputs.front_frame,
            rear_frame=inputs.rear_frame,
            front_cal=inputs.front_cal,
            rear_cal=inputs.rear_cal,
            odom=inputs.odom,
        )
        self._last_alignment = out

        if out.failed:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                f'Visual alignment failed: {out.reason}',
                fault_reason='alignment_failed',
            )
            return

        if out.aligned:
            self.bridge.send_stop()
            self.bridge.release_ownership(self.settings.owner_name)
            self._transition(
                StartZoneState.VERIFY_EXIT_REFERENCE,
                now_s,
                'Visual alignment complete with robot stationary; verifying exit reference',
            )
            return

        if abs(out.angular_vel_cmd_rps) > 1e-6:
            if not self._motion_authorized():
                self.bridge.send_stop()
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Alignment requires robot rotation, but autonomous motion is disabled (dry_run)',
                    fault_reason='motion_inhibited_dry_run',
                )
                return
            if self.settings.require_odom_for_motion and not odom_ok:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Alignment rotation blocked: onboard odometry missing or stale',
                    fault_reason='stale_or_missing_odometry',
                )
                return
            if self.settings.require_clearance_for_motion and not clearance_ok:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Alignment rotation blocked: {clearance.reason}',
                    fault_reason='insufficient_clearance',
                )
                return
            if not self.bridge.has_motion_ownership():
                ok, own_msg = self.bridge.request_ownership(self.settings.owner_name)
                if not ok:
                    self._transition(
                        StartZoneState.FAILURE,
                        now_s,
                        f'Alignment ownership denied: {own_msg}',
                        fault_reason='ownership_denied',
                    )
                    return
            self.bridge.send_velocity(0.0, out.angular_vel_cmd_rps)
        else:
            self.bridge.send_stop()

        self._detail = out.reason

    def _step_verify_exit(self, now_s: float, inputs: ManagerInputs) -> None:
        exit_ref = self.exit_estimator.evaluate(
            now_s=now_s,
            landmark_map=inputs.landmark_map,
            alignment=self._last_alignment,
            front_frame=inputs.front_frame,
            rear_frame=inputs.rear_frame,
            odom=inputs.odom,
            local_origin_odom=self._local_origin_odom,
        )
        if not exit_ref.available:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                f'Exit reference unavailable: {exit_ref.reason}',
                fault_reason='unavailable_exit_reference',
            )
            return

        self._active_execution_mode = 'exit'
        self._transition(
            StartZoneState.PLAN_REQUEST,
            now_s,
            f'Exit reference verified ({exit_ref.status.name}); requesting plan',
        )

    def _step_plan_request(
        self,
        now_s: float,
        elapsed: float,
        odom_ok: bool,
        inputs: ManagerInputs,
        nav_ok: bool,
        clearance: Any,
        clearance_ok: bool,
    ) -> None:
        if self._active_execution_mode == 'recovery':
            if not nav_ok:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Navigation interface became unavailable before bounded recovery',
                    fault_reason='navigation_unavailable',
                )
                return
            if self.settings.require_odom_for_motion and not odom_ok:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Recovery rotation blocked: onboard odometry missing or stale',
                    fault_reason='stale_or_missing_odometry',
                )
                return
            if self.settings.require_clearance_for_motion and not clearance_ok:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Clearance check failed before recovery: {clearance.reason}',
                    fault_reason='insufficient_clearance',
                )
                return
            if not self.bridge.has_motion_ownership():
                ok, msg = self.bridge.request_ownership(self.settings.owner_name)
                if not ok:
                    self._transition(
                        StartZoneState.FAILURE,
                        now_s,
                        f'Cannot claim exclusive ownership for recovery: {msg}',
                        fault_reason='ownership_denied',
                    )
                    return
            self.recovery.record_attempt(self._recovery_target_yaw_delta)
            self._transition(
                StartZoneState.EXECUTE_MONITOR,
                now_s,
                'Executing bounded blind-spot recovery rotation',
            )
            return

        # Exit planning request
        if self.settings.require_navigation_for_handover and not nav_ok:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                'Navigation interface unavailable; cannot submit exit plan or hand over',
                fault_reason='navigation_unavailable',
            )
            return

        exit_ref = self.exit_estimator.evaluate(
            now_s=now_s,
            landmark_map=inputs.landmark_map,
            alignment=self._last_alignment,
            front_frame=inputs.front_frame,
            rear_frame=inputs.rear_frame,
            odom=inputs.odom,
            local_origin_odom=self._local_origin_odom,
        )
        if not exit_ref.available:
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                f'Exit reference lost before plan request: {exit_ref.reason}',
                fault_reason='unavailable_exit_reference',
            )
            return

        goal_pose = exit_ref.exit_pose_local
        if goal_pose is None:
            # Local bearing reference when planner explicitly supports it
            origin = Pose2D()
            if inputs.odom is not None and self._local_origin_odom is not None:
                dx = inputs.odom.pose.x - self._local_origin_odom.x
                dy = inputs.odom.pose.y - self._local_origin_odom.y
                c = math.cos(self._local_origin_odom.yaw)
                s = math.sin(self._local_origin_odom.yaw)
                origin = Pose2D(x=c * dx + s * dy, y=-s * dx + c * dy, yaw=wrap_angle(inputs.odom.pose.yaw - self._local_origin_odom.yaw))
            step_m = 0.80
            goal_pose = Pose2D(
                x=origin.x + step_m * math.cos(exit_ref.bearing_rad),
                y=origin.y + step_m * math.sin(exit_ref.bearing_rad),
                yaw=exit_ref.bearing_rad,
            )

        if self.settings.require_navigation_for_handover:
            dispatch = self.bridge.submit_exit_goal(goal_pose, exit_ref.reference_frame)
            if not dispatch.accepted:
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Plan request rejected: {dispatch.reason}',
                    fault_reason='plan_rejected',
                )
                return
            if self.settings.handover_mode == 'on_plan_accepted' or dispatch.completed:
                self._transition(
                    StartZoneState.HANDOVER,
                    now_s,
                    f'Plan accepted ({dispatch.reason}); transferring control to obstacle-zone navigator',
                )
            else:
                self._transition(
                    StartZoneState.EXECUTE_MONITOR,
                    now_s,
                    'Monitoring start-zone exit trajectory execution',
                )
        else:
            if elapsed >= 0.0:
                self._transition(
                    StartZoneState.HANDOVER,
                    now_s,
                    'Exit reference ready (standalone handover without live planner action)',
                )

    def _step_execute_monitor(
        self,
        now_s: float,
        elapsed: float,
        visible_ids: list[int],
        inputs: ManagerInputs,
        odom_ok: bool,
        clearance: Any,
        clearance_ok: bool,
    ) -> None:
        if elapsed >= self.settings.execute_timeout_s:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                'Execution monitor timed out',
                fault_reason='execution_timeout',
            )
            return

        if self._active_execution_mode == 'recovery':
            if visible_ids:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.LOCALIZE,
                    now_s,
                    f'Recovery succeeded: acquired marker(s) {visible_ids}',
                )
                return
            if not odom_ok or inputs.odom is None:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Odometry lost during bounded recovery motion',
                    fault_reason='odom_lost_during_recovery',
                )
                return
            if self.settings.require_odom_for_motion and not odom_ok:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    'Alignment rotation blocked: onboard odometry missing or stale',
                    fault_reason='stale_or_missing_odometry',
                )
                return
            if self.settings.require_clearance_for_motion and not clearance_ok:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.FAILURE,
                    now_s,
                    f'Clearance lost during recovery motion: {clearance.reason}',
                    fault_reason='insufficient_clearance',
                )
                return
            start_yaw = self._recovery_start_yaw if self._recovery_start_yaw is not None else inputs.odom.pose.yaw
            turned = abs(wrap_angle(inputs.odom.pose.yaw - start_yaw))
            if turned >= abs(self._recovery_target_yaw_delta) - 0.02:
                self.bridge.send_stop()
                self.bridge.release_ownership(self.settings.owner_name)
                self._transition(
                    StartZoneState.RECOVERY_ASSESSMENT,
                    now_s,
                    'Bounded recovery segment complete; reassessing visibility',
                )
                return
            self.bridge.send_velocity(0.0, self._recovery_speed_rps)
            return

        # Exit trajectory monitoring
        if self.settings.require_odom_for_motion and not odom_ok:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                'Odometry lost or stale during exit trajectory execution',
                fault_reason='stale_or_missing_odometry',
            )
            return
        if self.settings.require_clearance_for_motion and not clearance_ok:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                f'Clearance lost during exit trajectory execution: {clearance.reason}',
                fault_reason='insufficient_clearance',
            )
            return
        completed, failed, msg = self.bridge.poll_execution()
        if failed:
            self.bridge.cancel_execution()
            self._transition(
                StartZoneState.FAILURE,
                now_s,
                f'Start-zone exit trajectory failed: {msg}',
                fault_reason='exit_execution_failed',
            )
        elif completed:
            self._transition(
                StartZoneState.HANDOVER,
                now_s,
                'Start-zone exit trajectory completed; handing over',
            )
        else:
            self._detail = msg or 'Executing start-zone exit trajectory'


def build_ros_node(parameter_overrides: list[Any] | None = None) -> Any:
    """Create and return the ROS 2 StartZoneManagerNode."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo, Imu
    from std_msgs.msg import Bool
    from std_srvs.srv import SetBool, Trigger
    from tankbot_start_zone_msgs.msg import (
        ArucoDetectionArray,
        ExitReference,
        LandmarkMap,
        StartZoneStatus,
    )

    from tankbot_start_zone.aruco_detector import (
        _sec_to_stamp,
        _stamp_to_sec,
        calibration_from_camera_info,
    )
    from tankbot_start_zone.geometry_utils import quaternion_to_yaw
    from tankbot_start_zone.models import (
        ArucoDetectionItem,
        LandmarkState,
        Pose3D,
    )

    class StartZoneManagerNode(Node):
        """ROS 2 orchestrator node for Tankbot starting-zone autonomy."""

        def __init__(self) -> None:
            super().__init__('start_zone_manager', parameter_overrides=parameter_overrides or [])
            self.declare_parameter('markers_config_file', '')
            self.declare_parameter('dry_run', True)
            self.declare_parameter('allow_autonomous_motion', False)
            self.declare_parameter('require_confirmed_calibration', True)
            self.declare_parameter('require_confirmed_extrinsics', True)
            self.declare_parameter('require_3d_localization_for_handover', True)
            self.declare_parameter('require_visual_alignment', True)
            self.declare_parameter('require_odom_for_motion', True)
            self.declare_parameter('require_clearance_for_motion', True)
            self.declare_parameter('require_navigation_for_handover', True)
            self.declare_parameter('planner_supports_local_reference', False)
            self.declare_parameter('handover_mode', 'on_plan_accepted')
            self.declare_parameter('stop_before_handover', True)

            for name, default in (
                ('robot.length_m', 1.05),
                ('robot.width_m', 0.80),
                ('robot.safety_clearance_margin_m', 0.10),
                ('alignment.center_tolerance_px', 12.0),
                ('alignment.angular_tolerance_rad', 0.04),
                ('alignment.require_calibrated_center', True),
                ('alignment.kp_angular', 0.65),
                ('alignment.max_angular_speed_rps', 0.35),
                ('alignment.min_angular_speed_rps', 0.04),
                ('alignment.search_angular_speed_rps', 0.28),
                ('alignment.stability_duration_s', 0.60),
                ('alignment.stop_linear_vel_mps', 0.03),
                ('alignment.stop_angular_vel_rps', 0.05),
                ('alignment.require_odom_stop_verification', True),
                ('alignment.max_sweep_rad', 6.2831853),
                ('alignment.alignment_timeout_s', 20.0),
                ('alignment.target_loss_grace_s', 0.40),
                ('recovery.max_attempts', 2),
                ('recovery.yaw_step_rad', 0.5235988),
                ('recovery.max_total_rotation_rad', 1.5707963),
                ('recovery.angular_speed_rps', 0.25),
                ('recovery.timeout_s', 15.0),
                ('recovery.require_pose_for_recovery', True),
                ('recovery.clearance_freshness_s', 1.0),
                ('recovery.costmap_occupied_threshold', 50),
                ('exit_reference.max_position_uncertainty_m', 0.35),
                ('exit_reference.max_angular_uncertainty_rad', 0.15),
                ('exit_reference.default_exit_standoff_m', 0.80),
                ('fsm.control_rate_hz', 10.0),
                ('fsm.auto_start', True),
                ('fsm.init_timeout_s', 5.0),
                ('fsm.observe_timeout_s', 3.0),
                ('fsm.localize_timeout_s', 3.0),
                ('fsm.plan_timeout_s', 5.0),
                ('fsm.execute_timeout_s', 30.0),
                ('fsm.detection_freshness_s', 0.75),
                ('fsm.odom_freshness_s', 0.50),
                ('fsm.nav_freshness_s', 2.0),
                ('fsm.owner_name', 'tankbot_start_zone'),
            ):
                self.declare_parameter(name, default)

            for name, default in (
                ('cameras.front.detections_topic', '/aruco/front'),
                ('cameras.front.camera_info_topic', '/camera/front/camera_info'),
                ('cameras.rear.detections_topic', '/aruco/rear'),
                ('cameras.rear.camera_info_topic', '/camera/rear/camera_info'),
                ('topics.odom', '/odom'),
                ('topics.imu', '/imu/data'),
                ('topics.landmark_map', '/landmark_map'),
                ('topics.status', '/start_zone/status'),
                ('topics.ready', '/start_zone/ready'),
                ('topics.exit_reference', '/start_zone/exit_reference'),
                ('topics.goal_pose', '/start_zone/goal_pose'),
                ('topics.diagnostics', '/diagnostics'),
                ('topics.cmd_vel_out', '/cmd_vel_start_zone'),
                ('topics.estop', '/safety/estop'),
                ('topics.control_owner', '/control/owner'),
                ('topics.local_costmap', '/local_costmap/costmap'),
                ('topics.clearance_status', '/navigation/clearance_status'),
                ('services.check_clearance', '/navigation/check_clearance'),
                ('services.request_ownership', '/control/request_ownership'),
                ('services.handover', '/navigation/handover'),
                ('actions.navigate_to_pose', '/navigate_to_pose'),
            ):
                self.declare_parameter(name, default)

            cfg_path = str(self.get_parameter('markers_config_file').value)
            marker_cfg = parse_marker_config(load_yaml_params(cfg_path)) if cfg_path else MarkerConfig()

            dry_run = bool(self.get_parameter('dry_run').value)
            allow_motion = bool(self.get_parameter('allow_autonomous_motion').value)

            topics = {
                'odom': str(self.get_parameter('topics.odom').value),
                'goal_pose': str(self.get_parameter('topics.goal_pose').value),
                'cmd_vel_out': str(self.get_parameter('topics.cmd_vel_out').value),
                'estop': str(self.get_parameter('topics.estop').value),
                'control_owner': str(self.get_parameter('topics.control_owner').value),
                'local_costmap': str(self.get_parameter('topics.local_costmap').value),
                'clearance_status': str(self.get_parameter('topics.clearance_status').value),
            }
            services = {
                'check_clearance': str(self.get_parameter('services.check_clearance').value),
                'request_ownership': str(self.get_parameter('services.request_ownership').value),
                'handover': str(self.get_parameter('services.handover').value),
            }
            actions = {
                'navigate_to_pose': str(self.get_parameter('actions.navigate_to_pose').value),
            }

            self.bridge = RosNavigationInterface(
                node=self,
                owner_name=str(self.get_parameter('fsm.owner_name').value),
                dry_run=dry_run,
                allow_autonomous_motion=allow_motion,
                robot_length_m=float(self.get_parameter('robot.length_m').value),
                robot_width_m=float(self.get_parameter('robot.width_m').value),
                safety_margin_m=float(self.get_parameter('robot.safety_clearance_margin_m').value),
                nav_freshness_s=float(self.get_parameter('fsm.nav_freshness_s').value),
                clearance_freshness_s=float(self.get_parameter('recovery.clearance_freshness_s').value),
                costmap_occupied_threshold=int(self.get_parameter('recovery.costmap_occupied_threshold').value),
                topics=topics,
                services=services,
                actions=actions,
            )

            mgr_settings = ManagerSettings(
                dry_run=dry_run,
                allow_autonomous_motion=allow_motion,
                require_confirmed_calibration=bool(self.get_parameter('require_confirmed_calibration').value),
                require_confirmed_extrinsics=bool(self.get_parameter('require_confirmed_extrinsics').value),
                require_3d_localization_for_handover=bool(self.get_parameter('require_3d_localization_for_handover').value),
                require_visual_alignment=bool(self.get_parameter('require_visual_alignment').value),
                require_odom_for_motion=bool(self.get_parameter('require_odom_for_motion').value),
                require_clearance_for_motion=bool(self.get_parameter('require_clearance_for_motion').value),
                require_navigation_for_handover=bool(self.get_parameter('require_navigation_for_handover').value),
                planner_supports_local_reference=bool(self.get_parameter('planner_supports_local_reference').value),
                handover_mode=str(self.get_parameter('handover_mode').value),
                stop_before_handover=bool(self.get_parameter('stop_before_handover').value),
                auto_start=bool(self.get_parameter('fsm.auto_start').value),
                init_timeout_s=float(self.get_parameter('fsm.init_timeout_s').value),
                observe_timeout_s=float(self.get_parameter('fsm.observe_timeout_s').value),
                localize_timeout_s=float(self.get_parameter('fsm.localize_timeout_s').value),
                plan_timeout_s=float(self.get_parameter('fsm.plan_timeout_s').value),
                execute_timeout_s=float(self.get_parameter('fsm.execute_timeout_s').value),
                detection_freshness_s=float(self.get_parameter('fsm.detection_freshness_s').value),
                odom_freshness_s=float(self.get_parameter('fsm.odom_freshness_s').value),
                owner_name=str(self.get_parameter('fsm.owner_name').value),
            )
            align_settings = AlignmentSettings(
                center_tolerance_px=float(self.get_parameter('alignment.center_tolerance_px').value),
                angular_tolerance_rad=float(self.get_parameter('alignment.angular_tolerance_rad').value),
                require_calibrated_center=bool(self.get_parameter('alignment.require_calibrated_center').value),
                kp_angular=float(self.get_parameter('alignment.kp_angular').value),
                max_angular_speed_rps=float(self.get_parameter('alignment.max_angular_speed_rps').value),
                min_angular_speed_rps=float(self.get_parameter('alignment.min_angular_speed_rps').value),
                search_angular_speed_rps=float(self.get_parameter('alignment.search_angular_speed_rps').value),
                stability_duration_s=float(self.get_parameter('alignment.stability_duration_s').value),
                stop_linear_vel_mps=float(self.get_parameter('alignment.stop_linear_vel_mps').value),
                stop_angular_vel_rps=float(self.get_parameter('alignment.stop_angular_vel_rps').value),
                require_odom_stop_verification=bool(self.get_parameter('alignment.require_odom_stop_verification').value),
                max_sweep_rad=float(self.get_parameter('alignment.max_sweep_rad').value),
                alignment_timeout_s=float(self.get_parameter('alignment.alignment_timeout_s').value),
                target_loss_grace_s=float(self.get_parameter('alignment.target_loss_grace_s').value),
            )
            rec_settings = RecoverySettings(
                robot_length_m=float(self.get_parameter('robot.length_m').value),
                robot_width_m=float(self.get_parameter('robot.width_m').value),
                safety_clearance_margin_m=float(self.get_parameter('robot.safety_clearance_margin_m').value),
                max_attempts=int(self.get_parameter('recovery.max_attempts').value),
                yaw_step_rad=float(self.get_parameter('recovery.yaw_step_rad').value),
                max_total_rotation_rad=float(self.get_parameter('recovery.max_total_rotation_rad').value),
                angular_speed_rps=float(self.get_parameter('recovery.angular_speed_rps').value),
                timeout_s=float(self.get_parameter('recovery.timeout_s').value),
                require_pose_for_recovery=bool(self.get_parameter('recovery.require_pose_for_recovery').value),
                require_clearance_for_motion=bool(self.get_parameter('require_clearance_for_motion').value),
                clearance_freshness_s=float(self.get_parameter('recovery.clearance_freshness_s').value),
            )
            exit_settings = ExitReferenceSettings(
                max_position_uncertainty_m=float(self.get_parameter('exit_reference.max_position_uncertainty_m').value),
                max_angular_uncertainty_rad=float(self.get_parameter('exit_reference.max_angular_uncertainty_rad').value),
                default_exit_standoff_m=float(self.get_parameter('exit_reference.default_exit_standoff_m').value),
                planner_supports_local_reference=bool(self.get_parameter('planner_supports_local_reference').value),
                require_3d_localization_for_handover=bool(self.get_parameter('require_3d_localization_for_handover').value),
                odom_freshness_s=float(self.get_parameter('fsm.odom_freshness_s').value),
            )

            self.fsm = StartZoneStateMachine(
                marker_config=marker_cfg,
                bridge=self.bridge,
                settings=mgr_settings,
                alignment_settings=align_settings,
                recovery_settings=rec_settings,
                exit_settings=exit_settings,
            )
            self._inputs = ManagerInputs()

            # Publishers
            self._status_pub = self.create_publisher(
                StartZoneStatus, str(self.get_parameter('topics.status').value), 10
            )
            self._ready_pub = self.create_publisher(
                Bool, str(self.get_parameter('topics.ready').value), 10
            )
            self._exit_pub = self.create_publisher(
                ExitReference, str(self.get_parameter('topics.exit_reference').value), 10
            )
            self._diag_pub = self.create_publisher(
                DiagnosticArray, str(self.get_parameter('topics.diagnostics').value), 10
            )

            # Subscriptions
            self.create_subscription(
                ArucoDetectionArray,
                str(self.get_parameter('cameras.front.detections_topic').value),
                lambda m: self._on_det('front', m),
                10,
            )
            self.create_subscription(
                ArucoDetectionArray,
                str(self.get_parameter('cameras.rear.detections_topic').value),
                lambda m: self._on_det('rear', m),
                10,
            )
            self.create_subscription(
                CameraInfo,
                str(self.get_parameter('cameras.front.camera_info_topic').value),
                lambda m: self._on_cam_info('front', m),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                CameraInfo,
                str(self.get_parameter('cameras.rear.camera_info_topic').value),
                lambda m: self._on_cam_info('rear', m),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                LandmarkMap,
                str(self.get_parameter('topics.landmark_map').value),
                self._on_landmark_map,
                10,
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

            # Services for explicit lifecycle / operator assist fallback
            self.create_service(Trigger, '/start_zone/reset', self._srv_reset)
            self.create_service(Trigger, '/start_zone/stop', self._srv_stop)
            self.create_service(Trigger, '/start_zone/start_autonomy', self._srv_start_autonomy)
            self.create_service(SetBool, '/start_zone/set_operator_assist', self._srv_operator_assist)

            rate_hz = max(1.0, float(self.get_parameter('fsm.control_rate_hz').value))
            self.create_timer(1.0 / rate_hz, self._on_timer)
            self.get_logger().info(
                f'StartZoneManagerNode started (dry_run={dry_run}, allow_autonomous_motion={allow_motion})'
            )

            self._ArucoDetectionItem = ArucoDetectionItem
            self._LandmarkState = LandmarkState
            self._Pose3D = Pose3D
            self._stamp_to_sec = _stamp_to_sec
            self._sec_to_stamp = _sec_to_stamp
            self._cal_from_info = calibration_from_camera_info
            self._q_to_yaw = quaternion_to_yaw
            self._StartZoneStatus = StartZoneStatus
            self._Bool = Bool
            self._ExitReference = ExitReference
            self._DiagnosticArray = DiagnosticArray
            self._DiagnosticStatus = DiagnosticStatus
            self._KeyValue = KeyValue

        def _now_s(self) -> float:
            return float(self.get_clock().now().nanoseconds) * 1e-9

        def _on_cam_info(self, side: str, msg: Any) -> None:
            cal = self._cal_from_info(msg, confirmed=True)
            if cal is not None:
                if side == 'front':
                    self._inputs.front_cal = cal
                else:
                    self._inputs.rear_cal = cal

        def _on_det(self, side: str, msg: Any) -> None:
            stamp_s = self._stamp_to_sec(msg.header.stamp) or self._now_s()
            items = []
            for d in msg.detections:
                pose_cam = None
                if d.pose_valid:
                    p = d.pose.pose.position
                    q = d.pose.pose.orientation
                    pose_cam = self._Pose3D(p.x, p.y, p.z, q.x, q.y, q.z, q.w)
                items.append(
                    self._ArucoDetectionItem(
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
                        stamp_s=self._stamp_to_sec(d.stamp) or stamp_s,
                    )
                )
            cal_ref = self._inputs.front_cal if side == 'front' else self._inputs.rear_cal
            fr = ArucoFrameResult(
                camera_name=msg.camera_name or side,
                frame_id=msg.header.frame_id,
                stamp_s=stamp_s,
                image_width=cal_ref.width if cal_ref else 640,
                image_height=cal_ref.height if cal_ref else 480,
                calibrated=bool(msg.calibrated),
                valid=bool(msg.valid),
                diagnostic_note=msg.diagnostic_note,
                detections=items,
            )
            if side == 'front':
                self._inputs.front_frame = fr
            else:
                self._inputs.rear_frame = fr

        def _on_landmark_map(self, msg: Any) -> None:
            stamp_s = self._stamp_to_sec(msg.header.stamp) or self._now_s()
            lms = []
            for e in msg.landmarks:
                p = e.pose.pose.position
                q = e.pose.pose.orientation
                yaw = self._q_to_yaw(q.x, q.y, q.z, q.w) if e.orientation_valid else None
                lms.append(
                    self._LandmarkState(
                        marker_id=int(e.id),
                        semantic_role=e.semantic_role,
                        x=float(p.x),
                        y=float(p.y),
                        z=float(p.z),
                        yaw=yaw,
                        orientation_valid=bool(e.orientation_valid),
                        is_target_exit=bool(e.is_target_exit),
                        position_variance_m2=float(e.position_uncertainty_m ** 2),
                        yaw_variance_rad2=float(e.yaw_uncertainty_rad ** 2),
                        observation_count=int(e.observation_count),
                        observed_by=set(e.observed_by),
                        first_seen_s=self._stamp_to_sec(e.first_seen),
                        last_seen_s=self._stamp_to_sec(e.last_seen),
                        last_quality=float(e.last_quality),
                    )
                )
            self._inputs.landmark_map = LandmarkMapSnapshot(
                stamp_s=stamp_s,
                reference_frame=msg.reference_frame,
                is_absolute_arena_frame=bool(msg.is_absolute_arena_frame),
                odom_integrated=bool(msg.odom_integrated),
                transforms_confirmed=bool(msg.transforms_confirmed),
                transforms_available=bool(msg.transforms_available),
                diagnostic_note=msg.diagnostic_note,
                landmarks=lms,
            )

        def _on_odom(self, msg: Any) -> None:
            stamp_s = self._stamp_to_sec(msg.header.stamp) or self._now_s()
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            vx = msg.twist.twist.linear.x
            vy = msg.twist.twist.linear.y
            wz = msg.twist.twist.angular.z
            finite = all(math.isfinite(float(v)) for v in (p.x, p.y, q.x, q.y, q.z, q.w, vx, vy, wz))
            if not finite:
                self._inputs.odom = OdomSample(stamp_s=stamp_s, pose=Pose2D(), linear_vel_mps=0.0, angular_vel_rps=0.0, valid=False)
                return
            pose = Pose2D(x=float(p.x), y=float(p.y), yaw=self._q_to_yaw(q.x, q.y, q.z, q.w))
            self._inputs.odom = OdomSample(
                stamp_s=stamp_s,
                pose=pose,
                linear_vel_mps=float(math.hypot(vx, vy)),
                angular_vel_rps=float(wz),
                valid=True,
            )
            self.bridge.update_robot_pose(pose, stamp_s)

        def _on_imu(self, msg: Any) -> None:
            self._inputs.imu_stamp_s = self._stamp_to_sec(msg.header.stamp) or self._now_s()

        def _srv_reset(self, _req: Any, resp: Any) -> Any:
            self.fsm.reset(self._now_s(), auto_start=True)
            resp.success = True
            resp.message = 'Starting-zone FSM reset to INITIALIZE'
            return resp

        def _srv_stop(self, _req: Any, resp: Any) -> Any:
            self.fsm.stop(self._now_s(), reason='Stopped via /start_zone/stop service')
            resp.success = True
            resp.message = 'Starting-zone FSM stopped'
            return resp

        def _srv_start_autonomy(self, _req: Any, resp: Any) -> Any:
            ok, msg = self.fsm.start_hands_free_autonomy(self._now_s())
            resp.success = ok
            resp.message = msg
            return resp

        def _srv_operator_assist(self, req: Any, resp: Any) -> Any:
            self.fsm.set_operator_assist(bool(req.data), self._now_s())
            resp.success = True
            resp.message = f'operator_assist_active set to {bool(req.data)}'
            return resp

        def _on_timer(self) -> None:
            now_msg = self.get_clock().now().to_msg()
            now_s = float(now_msg.sec) + float(now_msg.nanosec) * 1e-9
            out = self.fsm.step(now_s, self._inputs)
            st = out.status
            er = out.exit_reference

            msg = self._StartZoneStatus()
            msg.header.stamp = now_msg
            msg.header.frame_id = er.reference_frame
            msg.state = st.state.value
            msg.previous_state = st.previous_state.value
            msg.exit_reference_status = st.exit_reference_status.name
            msg.dry_run = st.dry_run
            msg.motion_authorized = st.motion_authorized
            msg.operator_assist_active = st.operator_assist_active
            msg.ready_for_handover = st.ready_for_handover
            msg.front_camera_ok = st.front_camera_ok
            msg.rear_camera_ok = st.rear_camera_ok
            msg.calibration_ok = st.calibration_ok
            msg.transforms_ok = st.transforms_ok
            msg.odom_ok = st.odom_ok
            msg.imu_ok = st.imu_ok
            msg.clearance_ok = st.clearance_ok
            msg.navigation_ok = st.navigation_ok
            msg.estop_active = st.estop_active
            msg.exit_reference_ok = st.exit_reference_ok
            msg.visible_marker_ids = list(st.visible_marker_ids)
            msg.mapped_marker_ids = list(st.mapped_marker_ids)
            msg.recovery_attempts = st.recovery_attempts
            msg.recovery_rotation_rad = st.recovery_rotation_rad
            msg.detail = st.detail
            msg.fault_reason = st.fault_reason
            self._status_pub.publish(msg)

            self._ready_pub.publish(self._Bool(data=st.ready_for_handover))

            ex = self._ExitReference()
            ex.header.stamp = now_msg
            ex.header.frame_id = er.reference_frame
            ex.status = int(er.status)
            ex.available = er.available
            ex.direction_valid = er.direction_valid
            ex.position_valid = er.position_valid
            ex.is_absolute_arena_pose = er.is_absolute_arena_pose
            ex.target_marker_id = er.target_marker_id
            ex.bearing_rad = er.bearing_rad
            ex.angular_uncertainty_rad = er.angular_uncertainty_rad
            ex.position_uncertainty_m = er.position_uncertainty_m if math.isfinite(er.position_uncertainty_m) else -1.0
            ex.exit_pose.header = ex.header
            if er.exit_pose_local is not None:
                ex.exit_pose.pose.pose.position.x = er.exit_pose_local.x
                ex.exit_pose.pose.pose.position.y = er.exit_pose_local.y
                qx, qy, qz, qw = yaw_to_quaternion(er.exit_pose_local.yaw)
                ex.exit_pose.pose.pose.orientation.x = qx
                ex.exit_pose.pose.pose.orientation.y = qy
                ex.exit_pose.pose.pose.orientation.z = qz
                ex.exit_pose.pose.pose.orientation.w = qw
            ex.reason = er.reason
            self._exit_pub.publish(ex)

            diag = self._DiagnosticArray()
            diag.header.stamp = now_msg
            ds = self._DiagnosticStatus()
            ds.name = 'tankbot_start_zone/manager'
            ds.hardware_id = 'tankbot_jetson_orin_nano'
            if st.state == StartZoneState.FAILURE:
                ds.level = self._DiagnosticStatus.ERROR
            elif st.estop_active or st.dry_run or not st.clearance_ok:
                ds.level = self._DiagnosticStatus.WARN
            else:
                ds.level = self._DiagnosticStatus.OK
            ds.message = f'{st.state.value}: {st.detail}'
            ds.values = [
                self._KeyValue(key='state', value=st.state.value),
                self._KeyValue(key='dry_run', value=str(st.dry_run)),
                self._KeyValue(key='ready', value=str(st.ready_for_handover)),
                self._KeyValue(key='exit_ref_status', value=st.exit_reference_status.name),
                self._KeyValue(key='fault_reason', value=st.fault_reason),
            ]
            diag.status.append(ds)
            self._diag_pub.publish(diag)

    return StartZoneManagerNode()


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
