"""Unit tests for costmap clearance calculation and ROS navigation interface safety contracts."""

from types import SimpleNamespace
import rclpy

from tankbot_start_zone.models import Pose2D
from tankbot_start_zone.navigation_interface import (
    RosNavigationInterface,
    evaluate_costmap_clearance,
)


def test_costmap_clearance_detects_tight_obstacle_and_clear_space():
    w, h, res = 20, 20, 0.10
    ox, oy = -1.0, -1.0
    grid = [0] * (w * h)

    clr_ok = evaluate_costmap_clearance(ox, oy, res, w, h, grid, Pose2D(0.0, 0.0, 0.0), required_radius_m=0.76)
    assert clr_ok.clearance_known is True
    assert clr_ok.sufficient_clearance is True

    gx = int((0.55 - ox) / res)
    gy = int((0.0 - oy) / res)
    grid[gy * w + gx] = 100
    clr_blocked = evaluate_costmap_clearance(ox, oy, res, w, h, grid, Pose2D(0.0, 0.0, 0.0), required_radius_m=0.76)
    assert clr_blocked.clearance_known is True
    assert clr_blocked.sufficient_clearance is False
    assert clr_blocked.min_clearance_m < 0.76


def test_costmap_unknown_cells_withhold_clearance_certification():
    w, h, res = 20, 20, 0.10
    grid = [-1] * (w * h)
    clr = evaluate_costmap_clearance(-1.0, -1.0, res, w, h, grid, Pose2D(0.0, 0.0, 0.0), required_radius_m=0.76)
    assert clr.clearance_known is False
    assert clr.sufficient_clearance is False


def test_ros_navigation_interface_safety_gates_and_unknown_clearance_json():
    rclpy.init()
    node = rclpy.create_node('test_nav_bridge_node')
    try:
        bridge = RosNavigationInterface(
            node=node,
            dry_run=True,
            allow_autonomous_motion=False,
        )
        # Dry-run blocks ownership and velocity commands
        ok_own, _ = bridge.request_ownership('tankbot_start_zone')
        assert ok_own is False
        assert bridge.send_velocity(0.0, 0.2) is False

        # Omitting clearance_known in JSON payload must NOT default to known=True
        bridge._on_clearance_msg(SimpleNamespace(data='{"sufficient_clearance": true}'))
        rep = bridge.get_clearance(bridge._now_s(), 0.76)
        assert rep.clearance_known is False

        # Unpopulated onboard pose must block costmap clearance certification
        grid_msg = SimpleNamespace(
            info=SimpleNamespace(
                origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=-1.0)),
                resolution=0.1,
                width=20,
                height=20,
            ),
            data=[0] * 400,
        )
        bridge._last_clearance = None
        bridge._on_costmap(grid_msg)
        rep_no_odom = bridge.get_clearance(bridge._now_s(), 0.76)
        assert rep_no_odom.clearance_known is False
        assert rep_no_odom.sufficient_clearance is False
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
