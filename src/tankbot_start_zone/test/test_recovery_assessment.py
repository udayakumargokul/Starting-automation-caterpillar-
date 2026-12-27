"""Unit tests for blind-spot recovery assessment, clearance gating, and operator fallback."""

from tankbot_start_zone.models import ArucoFrameResult, ClearanceReport, OdomSample, Pose2D
from tankbot_start_zone.recovery_assessment import RecoveryAssessor, RecoverySettings


def _empty_frame(cam: str, stamp_s: float = 5.0) -> ArucoFrameResult:
    return ArucoFrameResult(cam, f'camera_{cam}_optical_frame', stamp_s, 640, 480, True, True, 'OK', [])


def test_recovery_blocked_without_pose_or_clearance_or_nav():
    assessor = RecoveryAssessor(RecoverySettings())
    f_empty = _empty_frame('front', 5.0)
    r_empty = _empty_frame('rear', 5.0)
    odom = OdomSample(5.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0)
    good_clr = ClearanceReport(5.0, clearance_known=True, sufficient_clearance=True, min_clearance_m=0.95, reason='OK')

    # Missing nav
    d_nav = assessor.assess(5.0, f_empty, r_empty, odom, good_clr, navigation_available=False, estop_active=False, dry_run=False, allow_autonomous_motion=True)
    assert d_nav.feasible is False and d_nav.authorized is False

    # Missing pose/odom
    d_odom = assessor.assess(5.0, f_empty, r_empty, None, good_clr, navigation_available=True, estop_active=False, dry_run=False, allow_autonomous_motion=True)
    assert d_odom.feasible is False and d_odom.authorized is False

    # Missing clearance info
    d_clr_none = assessor.assess(5.0, f_empty, r_empty, odom, None, navigation_available=True, estop_active=False, dry_run=False, allow_autonomous_motion=True)
    assert d_clr_none.feasible is False and d_clr_none.authorized is False

    # Insufficient turning clearance (robot circumscribed radius is 0.66m + 0.10m margin = 0.76m)
    tight_clr = ClearanceReport(5.0, clearance_known=True, sufficient_clearance=False, min_clearance_m=0.68, reason='Tight')
    d_tight = assessor.assess(5.0, f_empty, r_empty, odom, tight_clr, navigation_available=True, estop_active=False, dry_run=False, allow_autonomous_motion=True)
    assert d_tight.feasible is False and d_tight.authorized is False


def test_bounded_recovery_budget_dry_run_and_operator_fallback():
    assessor = RecoveryAssessor(RecoverySettings(max_attempts=2, yaw_step_rad=0.5, max_total_rotation_rad=1.0))
    f_empty = _empty_frame('front', 5.0)
    r_empty = _empty_frame('rear', 5.0)
    odom = OdomSample(5.0, Pose2D(0.0, 0.0, 0.0), 0.0, 0.0)
    good_clr = ClearanceReport(5.0, True, True, 0.95, 'OK')

    # Dry-run: feasible, never authorized
    d_dry = assessor.assess(5.0, f_empty, r_empty, odom, good_clr, True, False, dry_run=True, allow_autonomous_motion=False)
    assert d_dry.feasible is True and d_dry.authorized is False

    # Authorized bounded steps up to max_attempts
    d1 = assessor.assess(5.0, f_empty, r_empty, odom, good_clr, True, False, dry_run=False, allow_autonomous_motion=True)
    assert d1.feasible and d1.authorized and abs(d1.requested_yaw_delta_rad) <= 0.51
    assessor.record_attempt(d1.requested_yaw_delta_rad)

    d2 = assessor.assess(5.5, f_empty, r_empty, odom, good_clr, True, False, dry_run=False, allow_autonomous_motion=True)
    assert d2.feasible and d2.authorized and d2.requested_yaw_delta_rad * d1.requested_yaw_delta_rad < 0.0
    assessor.record_attempt(d2.requested_yaw_delta_rad)

    d3 = assessor.assess(6.0, f_empty, r_empty, odom, good_clr, True, False, dry_run=False, allow_autonomous_motion=True)
    assert d3.feasible is False and d3.authorized is False

    # Separate operator-controlled initialization fallback
    assessor.reset()
    assessor.set_operator_assist(True)
    d_op = assessor.assess(6.5, f_empty, r_empty, odom, good_clr, True, False, dry_run=False, allow_autonomous_motion=True)
    assert d_op.operator_assist_active is True
    assert d_op.authorized is False
