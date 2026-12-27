"""Unit tests for the StartZoneStateMachine FSM, safety interlocks, configs, and launch file."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import numpy as np

from tankbot_start_zone.exit_reference import ExitReferenceSettings
from tankbot_start_zone.models import (
    ArucoDetectionItem,
    ArucoFrameResult,
    CameraCalibration,
    ClearanceReport,
    ExitReferenceStatus,
    LandmarkMapSnapshot,
    LandmarkState,
    MarkerConfig,
    OdomSample,
    Pose2D,
    StartZoneState,
    load_yaml_params,
    parse_marker_config,
)
from tankbot_start_zone.navigation_interface import PlanDispatchResult
from tankbot_start_zone.recovery_assessment import RecoverySettings
from tankbot_start_zone.start_zone_manager import (
    ManagerInputs,
    ManagerSettings,
    StartZoneStateMachine,
)
from tankbot_start_zone.visual_alignment import AlignmentSettings


def _cal(confirmed: bool = True) -> CameraCalibration:
    return CameraCalibration(
        camera_matrix=np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.zeros(5, dtype=np.float64),
        width=640,
        height=480,
        confirmed=confirmed,
    )


def _frame(cam: str, marker_ids: list[tuple[int, float]], stamp_s: float, calibrated: bool = True) -> ArucoFrameResult:
    items = [
        ArucoDetectionItem(
            marker_id=mid,
            semantic_role='east_exit_ref' if mid == 2 else 'ref',
            is_known_id=mid in (0, 1, 2, 3),
            corners_px=[(cx - 20, 220.0), (cx + 20, 220.0), (cx + 20, 260.0), (cx - 20, 260.0)],
            centroid_px=(cx, 240.0),
            marker_area_px2=1600.0,
            quality=0.9,
            pose_valid=calibrated,
            pose_cam=None,
            covariance_6x6=[0.0] * 36,
            reprojection_error_px=0.2,
            distance_m=1.2,
            viewing_angle_rad=0.0,
            source_camera=cam,
            stamp_s=stamp_s,
        )
        for mid, cx in marker_ids
    ]
    return ArucoFrameResult(cam, f'camera_{cam}_optical_frame', stamp_s, 640, 480, calibrated, True, 'OK', items)


def _landmark_map(
    stamp_s: float,
    ids: list[int],
    transforms_available: bool = True,
    transforms_confirmed: bool = True,
) -> LandmarkMapSnapshot:
    lms = [
        LandmarkState(
            marker_id=mid,
            semantic_role='east_exit_ref' if mid == 2 else 'ref',
            x=1.2 if mid == 2 else -1.2,
            y=0.0,
            z=0.25,
            yaw=math.pi if mid == 2 else 0.0,
            orientation_valid=True,
            is_target_exit=(mid == 2),
            position_variance_m2=0.0025,
            yaw_variance_rad2=0.01,
            observation_count=3,
            observed_by={'front'} if mid == 2 else {'rear'},
            first_seen_s=stamp_s,
            last_seen_s=stamp_s,
            last_quality=0.9,
        )
        for mid in ids
    ]
    return LandmarkMapSnapshot(
        stamp_s=stamp_s,
        reference_frame='start_zone_local',
        is_absolute_arena_frame=False,
        odom_integrated=True,
        transforms_confirmed=transforms_confirmed,
        transforms_available=transforms_available,
        diagnostic_note='OK' if transforms_available else 'Missing mounting transforms',
        landmarks=lms,
    )


@dataclass
class _BridgeStub:
    """Deterministic NavigationBridge test stub (no simulator)."""

    nav_available: bool = True
    estop_active: bool = False
    clearance_known: bool = True
    min_clearance_m: float = 0.90
    goal_accepted: bool = True
    goal_completes: bool = True
    owner: str = ''
    cmd_history: list[tuple[float, float]] = field(default_factory=list)
    handover_count: int = 0

    def is_navigation_available(self, now_s: float) -> bool:
        return self.nav_available

    def is_estop_active(self) -> bool:
        return self.estop_active

    def has_motion_ownership(self) -> bool:
        return self.owner == 'tankbot_start_zone'

    def request_ownership(self, owner_name: str) -> tuple[bool, str]:
        if self.estop_active:
            return (False, 'E-stop active')
        if self.owner and self.owner != owner_name:
            return (False, f'Owned by {self.owner}')
        self.owner = owner_name
        return (True, 'Granted')

    def release_ownership(self, owner_name: str) -> None:
        if self.owner == owner_name:
            self.owner = ''

    def get_clearance(self, now_s: float, required_radius_m: float) -> ClearanceReport:
        if not self.clearance_known:
            return ClearanceReport(now_s, False, False, 0.0, 'Unknown clearance')
        ok = self.min_clearance_m >= required_radius_m
        return ClearanceReport(now_s, True, ok, self.min_clearance_m, 'OK' if ok else 'Insufficient clearance')

    def send_velocity(self, linear_x: float, angular_z: float) -> bool:
        self.cmd_history.append((linear_x, angular_z))
        return True

    def send_stop(self) -> None:
        pass

    def submit_exit_goal(self, pose: Pose2D, frame_id: str) -> PlanDispatchResult:
        if not self.nav_available:
            return PlanDispatchResult(False, False, 'Nav unavailable')
        if not self.goal_accepted:
            return PlanDispatchResult(False, False, 'Goal rejected')
        return PlanDispatchResult(True, self.goal_completes, 'Accepted')

    def poll_execution(self) -> tuple[bool, bool, str]:
        return (self.goal_completes, not self.goal_completes, 'Done' if self.goal_completes else 'Failed')

    def cancel_execution(self) -> None:
        pass

    def notify_handover(self) -> tuple[bool, str]:
        self.release_ownership('tankbot_start_zone')
        self.handover_count += 1
        return (True, 'Handover OK')


def test_nominal_alignment_and_handover_sequence():
    bridge = _BridgeStub()
    cfg = MarkerConfig(exit_offset_confirmed=True)
    fsm = StartZoneStateMachine(
        cfg,
        bridge,
        settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True),
        alignment_settings=AlignmentSettings(center_tolerance_px=12.0, stability_duration_s=0.4),
    )
    cal = _cal(True)
    history = []

    # Step 0..2: INITIALIZE -> OBSERVE -> LOCALIZE -> ALIGN (target off-center in front)
    for t in (10.0, 10.1, 10.2, 10.3):
        out = fsm.step(
            t,
            ManagerInputs(
                front_frame=_frame('front', [(2, 380.0)], t),
                rear_frame=_frame('rear', [(1, 320.0)], t),
                front_cal=cal,
                rear_cal=cal,
                landmark_map=_landmark_map(t, [1, 2]),
                odom=OdomSample(t, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0),
                imu_stamp_s=t,
            ),
        )
        history.append(out.status.state)

    assert fsm.state == StartZoneState.ALIGN
    assert len(bridge.cmd_history) > 0
    assert bridge.cmd_history[-1][1] < 0.0  # u=380 > 320 -> CW right

    # Target centered and robot stationary through 0.4s stability hold -> VERIFY -> PLAN -> HANDOVER
    for t in (10.4, 10.9, 11.0, 11.1):
        out = fsm.step(
            t,
            ManagerInputs(
                front_frame=_frame('front', [(2, 322.0)], t),
                rear_frame=_frame('rear', [(1, 320.0)], t),
                front_cal=cal,
                rear_cal=cal,
                landmark_map=_landmark_map(t, [1, 2]),
                odom=OdomSample(t, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0),
                imu_stamp_s=t,
            ),
        )
        history.append(out.status.state)
        if out.status.state == StartZoneState.HANDOVER:
            break

    assert out.status.state == StartZoneState.HANDOVER
    assert out.status.ready_for_handover is True
    assert out.exit_reference.status == ExitReferenceStatus.VERIFIED_EXIT_POSE
    assert bridge.handover_count == 1
    assert not bridge.has_motion_ownership()
    assert StartZoneState.OBSERVE in history
    assert StartZoneState.LOCALIZE in history
    assert StartZoneState.ALIGN in history
    assert StartZoneState.VERIFY_EXIT_REFERENCE in history
    assert StartZoneState.PLAN_REQUEST in history


def test_blind_spot_recovery_sequence_and_handover():
    bridge = _BridgeStub()
    cfg = MarkerConfig(exit_offset_confirmed=True)
    fsm = StartZoneStateMachine(
        cfg,
        bridge,
        settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, observe_timeout_s=0.3),
        alignment_settings=AlignmentSettings(center_tolerance_px=12.0, stability_duration_s=0.2),
        recovery_settings=RecoverySettings(max_attempts=2, yaw_step_rad=0.5, max_total_rotation_rad=1.5),
    )
    cal = _cal(True)
    history = []

    # Blind observations up to observe_timeout_s -> RECOVERY_ASSESSMENT -> PLAN_REQUEST -> EXECUTE_MONITOR
    for t in (1.0, 1.2, 1.4, 1.5, 1.6):
        out = fsm.step(
            t,
            ManagerInputs(
                front_frame=_frame('front', [], t),
                rear_frame=_frame('rear', [], t),
                front_cal=cal,
                rear_cal=cal,
                landmark_map=_landmark_map(t, []),
                odom=OdomSample(t, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0),
                imu_stamp_s=t,
            ),
        )
        history.append(out.status.state)

    assert StartZoneState.RECOVERY_ASSESSMENT in history
    assert fsm.state == StartZoneState.EXECUTE_MONITOR

    # Marker ID 2 becomes visible during bounded recovery -> LOCALIZE -> ALIGN -> VERIFY -> PLAN -> HANDOVER
    for t in (1.7, 1.8, 1.9, 2.2, 2.3, 2.4):
        out = fsm.step(
            t,
            ManagerInputs(
                front_frame=_frame('front', [(2, 320.0)], t),
                rear_frame=_frame('rear', [], t),
                front_cal=cal,
                rear_cal=cal,
                landmark_map=_landmark_map(t, [2]),
                odom=OdomSample(t, Pose2D(0.0, 0.0, 0.3), 0.0, 0.0),
                imu_stamp_s=t,
            ),
        )
        history.append(out.status.state)
        if out.status.state == StartZoneState.HANDOVER:
            break

    assert out.status.state == StartZoneState.HANDOVER
    assert out.status.ready_for_handover is True
    assert bridge.handover_count == 1


def test_dry_run_safety_lock_inhibits_motion():
    bridge = _BridgeStub()
    cfg = MarkerConfig(exit_offset_confirmed=True)
    cal = _cal(True)

    # Off-center start requires rotation -> dry_run refuses motion and withholds handover
    fsm = StartZoneStateMachine(cfg, bridge, settings=ManagerSettings(dry_run=True, allow_autonomous_motion=False))
    for t in (1.0, 1.1, 1.2, 1.3):
        out = fsm.step(
            t,
            ManagerInputs(_frame('front', [(2, 410.0)], t), _frame('rear', [], t), cal, cal, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t),
        )
    assert out.status.state == StartZoneState.FAILURE
    assert out.status.fault_reason == 'motion_inhibited_dry_run'
    assert out.status.ready_for_handover is False
    assert len(bridge.cmd_history) == 0

    # Pre-aligned stationary observation in dry_run: zero commands, verifies readiness cleanly
    bridge_ok = _BridgeStub()
    fsm_ok = StartZoneStateMachine(cfg, bridge_ok, settings=ManagerSettings(dry_run=True, allow_autonomous_motion=False))
    for t in (1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2):
        out2 = fsm_ok.step(
            t,
            ManagerInputs(_frame('front', [(2, 320.0)], t), _frame('rear', [], t), cal, cal, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t),
        )
        if out2.status.state == StartZoneState.HANDOVER:
            break
    assert len(bridge_ok.cmd_history) == 0
    assert out2.status.state == StartZoneState.HANDOVER
    assert out2.status.ready_for_handover is True


def test_all_safety_and_fault_rejection_paths():
    cal = _cal(True)

    # 1. Missing calibration
    b1 = _BridgeStub()
    fsm1 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b1, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, init_timeout_s=0.2))
    for t in (1.0, 1.3):
        out1 = fsm1.step(t, ManagerInputs(_frame('front', [(2, 320.0)], t, calibrated=False), None, None, None, _landmark_map(t, []), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out1.status.state == StartZoneState.FAILURE
    assert out1.status.fault_reason == 'missing_camera_calibration'

    # 2. Missing mounting transforms
    b2 = _BridgeStub()
    fsm2 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b2, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, init_timeout_s=0.2))
    for t in (1.0, 1.3):
        out2 = fsm2.step(t, ManagerInputs(_frame('front', [(2, 320.0)], t), None, cal, None, _landmark_map(t, [], transforms_available=False, transforms_confirmed=False), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out2.status.state == StartZoneState.FAILURE
    assert out2.status.fault_reason == 'missing_mounting_transforms'

    # 3. Stale sensor observations during OBSERVE/ALIGN
    b3 = _BridgeStub()
    fsm3 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b3, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, detection_freshness_s=0.3))
    fsm3.step(1.0, ManagerInputs(_frame('front', [(2, 380.0)], 1.0), None, cal, None, _landmark_map(1.0, [2]), OdomSample(1.0, Pose2D(), 0.0, 0.0), 1.0))
    out3 = fsm3.step(2.0, ManagerInputs(_frame('front', [(2, 380.0)], 1.0), None, cal, None, _landmark_map(1.0, [2]), OdomSample(2.0, Pose2D(), 0.0, 0.0), 2.0))
    assert out3.status.state == StartZoneState.FAILURE
    assert out3.status.fault_reason == 'stale_sensor_observations'

    # 4. Stale odometry during ALIGN must block velocity immediately
    b4 = _BridgeStub()
    fsm4 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b4, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, odom_freshness_s=0.4))
    for t in (1.0, 1.1, 1.2):
        fsm4.step(t, ManagerInputs(_frame('front', [(2, 380.0)], t), None, cal, None, _landmark_map(t, [2]), OdomSample(1.0, Pose2D(), 0.0, 0.0), t))
    assert fsm4.state == StartZoneState.ALIGN
    b4.cmd_history.clear()
    out4 = fsm4.step(2.0, ManagerInputs(_frame('front', [(2, 380.0)], 2.0), None, cal, None, _landmark_map(2.0, [2]), OdomSample(1.0, Pose2D(), 0.0, 0.0), 2.0))
    assert out4.status.state == StartZoneState.FAILURE
    assert out4.status.fault_reason == 'stale_or_missing_odometry'
    assert len(b4.cmd_history) == 0

    # 5. Unknown clearance blocks alignment rotation
    b5 = _BridgeStub(clearance_known=False)
    fsm5 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b5, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True))
    for t in (1.0, 1.1, 1.2, 1.3):
        out5 = fsm5.step(t, ManagerInputs(_frame('front', [(2, 380.0)], t), None, cal, None, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out5.status.state == StartZoneState.FAILURE
    assert out5.status.fault_reason == 'insufficient_clearance'
    assert len(b5.cmd_history) == 0

    # 6. Insufficient rotation clearance blocks blind-spot recovery
    b6 = _BridgeStub(clearance_known=True, min_clearance_m=0.60)
    fsm6 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b6, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True, observe_timeout_s=0.2))
    for t in (1.0, 1.1, 1.4, 1.5):
        out6 = fsm6.step(t, ManagerInputs(_frame('front', [], t), _frame('rear', [], t), cal, cal, _landmark_map(t, []), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out6.status.state == StartZoneState.FAILURE
    assert out6.status.fault_reason == 'recovery_infeasible'

    # 7. Unavailable navigation interface blocks handover
    b7 = _BridgeStub(nav_available=False)
    fsm7 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b7, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True))
    for t in (1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2):
        out7 = fsm7.step(t, ManagerInputs(_frame('front', [(2, 320.0)], t), None, cal, None, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out7.status.state == StartZoneState.FAILURE
    assert out7.status.fault_reason == 'navigation_unavailable'
    assert b7.handover_count == 0

    # 8. Unavailable exit reference (unconfirmed exit offset & strict planner)
    b8 = _BridgeStub()
    fsm8 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=False), b8, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True))
    for t in (1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2):
        out8 = fsm8.step(t, ManagerInputs(_frame('front', [(2, 320.0)], t), None, cal, None, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out8.status.state == StartZoneState.FAILURE
    assert out8.status.fault_reason == 'unavailable_exit_reference'
    assert b8.handover_count == 0

    # 9. Rejected exit plan fails handover cleanly
    b9 = _BridgeStub(goal_accepted=False)
    fsm9 = StartZoneStateMachine(MarkerConfig(exit_offset_confirmed=True), b9, settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True))
    for t in (1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2):
        out9 = fsm9.step(t, ManagerInputs(_frame('front', [(2, 320.0)], t), None, cal, None, _landmark_map(t, [2]), OdomSample(t, Pose2D(), 0.0, 0.0), t))
    assert out9.status.state == StartZoneState.FAILURE
    assert out9.status.fault_reason == 'plan_rejected'
    assert b9.handover_count == 0


def test_estop_and_operator_assist_lifecycle():
    bridge = _BridgeStub()
    fsm = StartZoneStateMachine(
        MarkerConfig(exit_offset_confirmed=True),
        bridge,
        settings=ManagerSettings(dry_run=False, allow_autonomous_motion=True),
    )

    bridge.estop_active = True
    out = fsm.step(1.0, ManagerInputs())
    assert out.status.state == StartZoneState.STOPPED
    assert out.status.ready_for_handover is False

    ok, _ = fsm.start_hands_free_autonomy(1.1)
    assert ok is False

    bridge.estop_active = False
    fsm.set_operator_assist(True, 1.2)
    out_op = fsm.step(1.3, ManagerInputs())
    assert out_op.status.state == StartZoneState.STOPPED
    assert out_op.status.operator_assist_active is True
    assert out_op.status.motion_authorized is False

    ok2, _ = fsm.start_hands_free_autonomy(1.4)
    assert ok2 is True
    assert fsm.state == StartZoneState.INITIALIZE


def test_default_yaml_configs_and_production_launch_file():
    pkg_dir = Path(__file__).resolve().parents[1]
    cfg_dir = pkg_dir / 'config'
    markers_raw = load_yaml_params(cfg_dir / 'markers.yaml')
    cameras_raw = load_yaml_params(cfg_dir / 'cameras.yaml')
    sz_raw = load_yaml_params(cfg_dir / 'start_zone.yaml')

    m_cfg = parse_marker_config(markers_raw)
    assert m_cfg.target_exit_id == 2
    assert m_cfg.exit_offset_confirmed is False
    assert m_cfg.arena_reference_confirmed is False

    assert cameras_raw['cameras']['front']['calibration_confirmed'] is False
    assert cameras_raw['cameras']['front']['extrinsics_confirmed'] is False
    assert cameras_raw['cameras']['rear']['calibration_confirmed'] is False
    assert cameras_raw['cameras']['rear']['extrinsics_confirmed'] is False
    assert cameras_raw['imu']['ignore_magnetometer'] is True

    assert sz_raw['dry_run'] is True
    assert sz_raw['allow_autonomous_motion'] is False
    assert sz_raw['require_confirmed_calibration'] is True
    assert sz_raw['require_confirmed_extrinsics'] is True
    assert sz_raw['require_clearance_for_motion'] is True
    assert sz_raw['planner_supports_local_reference'] is False

    # Verify launch directory contains only production launch file
    launches = list((pkg_dir / 'launch').glob('*.launch.py'))
    assert [p.name for p in launches] == ['start_zone.launch.py']
