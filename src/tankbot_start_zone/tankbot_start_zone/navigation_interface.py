"""Teammate navigation, costmap clearance, command arbitration, and E-stop bridge."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Protocol

from tankbot_start_zone.geometry_utils import compute_circumscribed_radius, yaw_to_quaternion
from tankbot_start_zone.models import ClearanceReport, Pose2D


@dataclass
class PlanDispatchResult:
    """Result of submitting a bounded recovery or start-zone exit plan request."""

    accepted: bool
    completed: bool
    reason: str


class NavigationBridge(Protocol):
    """Abstract interface decoupling start-zone FSM from teammate ROS 2 navigation nodes."""

    def is_navigation_available(self, now_s: float) -> bool: ...

    def is_estop_active(self) -> bool: ...

    def has_motion_ownership(self) -> bool: ...

    def request_ownership(self, owner_name: str) -> tuple[bool, str]: ...

    def release_ownership(self, owner_name: str) -> None: ...

    def get_clearance(self, now_s: float, required_radius_m: float) -> ClearanceReport: ...

    def send_velocity(self, linear_x: float, angular_z: float) -> bool: ...

    def send_stop(self) -> None: ...

    def submit_exit_goal(self, pose: Pose2D, frame_id: str) -> PlanDispatchResult: ...

    def poll_execution(self) -> tuple[bool, bool, str]: ...

    def cancel_execution(self) -> None: ...

    def notify_handover(self) -> tuple[bool, str]: ...


def evaluate_costmap_clearance(
    origin_x: float,
    origin_y: float,
    resolution: float,
    width: int,
    height: int,
    data: list[int] | tuple[int, ...],
    robot_pose: Pose2D,
    required_radius_m: float,
    occupied_threshold: int = 50,
    stamp_s: float = 0.0,
) -> ClearanceReport:
    """Compute minimum obstacle clearance around robot_pose from a 2D OccupancyGrid."""
    if resolution <= 0.0 or width <= 0 or height <= 0 or len(data) != width * height:
        return ClearanceReport(
            stamp_s=stamp_s,
            clearance_known=False,
            sufficient_clearance=False,
            min_clearance_m=0.0,
            reason='Invalid local costmap dimensions',
        )

    min_obs_dist = float('inf')
    unknown_inside = 0
    search_r = required_radius_m + 0.50
    c_min_x = max(0, int(math.floor((robot_pose.x - search_r - origin_x) / resolution)))
    c_max_x = min(width - 1, int(math.ceil((robot_pose.x + search_r - origin_x) / resolution)))
    c_min_y = max(0, int(math.floor((robot_pose.y - search_r - origin_y) / resolution)))
    c_max_y = min(height - 1, int(math.ceil((robot_pose.y + search_r - origin_y) / resolution)))

    for gy in range(c_min_y, c_max_y + 1):
        wy = origin_y + (gy + 0.5) * resolution
        row_offset = gy * width
        for gx in range(c_min_x, c_max_x + 1):
            val = data[row_offset + gx]
            wx = origin_x + (gx + 0.5) * resolution
            d = math.hypot(wx - robot_pose.x, wy - robot_pose.y)
            if val < 0:
                if d <= required_radius_m:
                    unknown_inside += 1
            elif val >= occupied_threshold:
                if d < min_obs_dist:
                    min_obs_dist = d

    if unknown_inside > 0 and min_obs_dist == float('inf'):
        return ClearanceReport(
            stamp_s=stamp_s,
            clearance_known=False,
            sufficient_clearance=False,
            min_clearance_m=0.0,
            reason='Costmap contains unknown cells inside swept turning footprint',
        )

    sufficient = min_obs_dist >= required_radius_m
    reported_dist = search_r if min_obs_dist == float('inf') else min_obs_dist
    return ClearanceReport(
        stamp_s=stamp_s,
        clearance_known=True,
        sufficient_clearance=sufficient,
        min_clearance_m=reported_dist,
        reason=(
            f'Costmap clearance OK ({reported_dist:.2f}m >= {required_radius_m:.2f}m)'
            if sufficient
            else f'Costmap obstacle within required radius ({reported_dist:.2f}m < {required_radius_m:.2f}m)'
        ),
    )


class RosNavigationInterface:
    """
    ROS 2 integration bridge to teammate kinematics, EKF/odom, costmap, Nav2, and arbiter.

    Strict safety invariants:
    - Never commands non-zero velocity when `dry_run=True`, `allow_autonomous_motion=False`,
      `estop_active=True`, or motion ownership is not held.
    - Never publishes conflicting motor commands during or after handover.
    """

    def __init__(
        self,
        node: Any,
        owner_name: str = 'tankbot_start_zone',
        dry_run: bool = True,
        allow_autonomous_motion: bool = False,
        robot_length_m: float = 1.05,
        robot_width_m: float = 0.80,
        safety_margin_m: float = 0.10,
        nav_freshness_s: float = 2.0,
        clearance_freshness_s: float = 1.0,
        costmap_occupied_threshold: int = 50,
        topics: dict[str, str] | None = None,
        services: dict[str, str] | None = None,
        actions: dict[str, str] | None = None,
    ) -> None:
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        from geometry_msgs.msg import PoseStamped, Twist
        from nav2_msgs.action import NavigateToPose
        from nav_msgs.msg import OccupancyGrid
        from std_msgs.msg import Bool, String
        from std_srvs.srv import SetBool, Trigger
        from tankbot_start_zone_msgs.srv import CheckClearance

        self.node = node
        self.owner_name = owner_name
        self.dry_run = dry_run
        self.allow_autonomous_motion = allow_autonomous_motion
        self.required_radius_m = compute_circumscribed_radius(robot_length_m, robot_width_m) + safety_margin_m
        self.nav_freshness_s = nav_freshness_s
        self.clearance_freshness_s = clearance_freshness_s
        self.costmap_occupied_threshold = costmap_occupied_threshold

        t = topics or {}
        s = services or {}
        a = actions or {}

        self._Twist = Twist
        self._PoseStamped = PoseStamped
        self._NavigateToPose = NavigateToPose
        self._Trigger = Trigger
        self._SetBool = SetBool
        self._CheckClearance = CheckClearance

        self._cmd_vel_pub = node.create_publisher(Twist, t.get('cmd_vel_out', '/cmd_vel_start_zone'), 10)
        self._goal_pub = node.create_publisher(PoseStamped, t.get('goal_pose', '/start_zone/goal_pose'), 10)
        self._owner_pub = node.create_publisher(String, t.get('control_owner', '/control/owner'), 10)

        self._estop_active = False
        self._estop_seen = False
        self._current_owner = ''
        self._ownership_held = False
        self._last_clearance: ClearanceReport | None = None
        self._last_costmap: OccupancyGrid | None = None
        self._last_costmap_stamp_s: float = 0.0
        self._latest_robot_pose: Pose2D = Pose2D()
        self._latest_robot_pose_stamp_s: float | None = None
        self._active_goal_future: Any = None
        self._active_result_future: Any = None
        self._goal_completed = False
        self._goal_failed = False
        self._goal_status_msg = ''
        self._clearance_req_in_flight = False
        self._last_clearance_req_s = 0.0

        node.create_subscription(Bool, t.get('estop', '/safety/estop'), self._on_estop, 10)
        node.create_subscription(String, t.get('control_owner', '/control/owner'), self._on_owner, 10)
        node.create_subscription(String, t.get('clearance_status', '/navigation/clearance_status'), self._on_clearance_msg, 10)
        node.create_subscription(OccupancyGrid, t.get('local_costmap', '/local_costmap/costmap'), self._on_costmap, qos_profile_sensor_data)

        self._clearance_srv_name = s.get('check_clearance', '/navigation/check_clearance')
        self._clearance_client = node.create_client(CheckClearance, self._clearance_srv_name)
        self._owner_client = node.create_client(SetBool, s.get('request_ownership', '/control/request_ownership'))
        self._handover_client = node.create_client(Trigger, s.get('handover', '/navigation/handover'))
        self._nav_client = ActionClient(node, NavigateToPose, a.get('navigate_to_pose', '/navigate_to_pose'))

    def update_robot_pose(self, pose: Pose2D, stamp_s: float | None = None) -> None:
        self._latest_robot_pose = pose
        self._latest_robot_pose_stamp_s = stamp_s if stamp_s is not None else self._now_s()

    def _now_s(self) -> float:
        return float(self.node.get_clock().now().nanoseconds) * 1e-9

    def _on_estop(self, msg: Any) -> None:
        self._estop_seen = True
        self._estop_active = bool(msg.data)
        if self._estop_active:
            self.send_stop()
            self.cancel_execution()

    def _on_owner(self, msg: Any) -> None:
        self._current_owner = str(msg.data)
        if self._current_owner and self._current_owner != self.owner_name:
            self._ownership_held = False

    def _on_clearance_msg(self, msg: Any) -> None:
        now_s = self._now_s()
        raw = str(msg.data).strip()
        try:
            payload = json.loads(raw)
            self._last_clearance = ClearanceReport(
                stamp_s=now_s,
                clearance_known=bool(payload.get('clearance_known', False)),
                sufficient_clearance=bool(payload.get('sufficient_clearance', False)),
                min_clearance_m=float(payload.get('min_clearance_m', 0.0)),
                reason=str(payload.get('reason', 'Teammate clearance topic')),
            )
        except Exception:
            ok = raw.lower() in ('ok', 'clear', 'true', '1')
            self._last_clearance = ClearanceReport(
                stamp_s=now_s,
                clearance_known=raw.lower() in ('ok', 'clear', 'true', '1', 'blocked', 'false', '0'),
                sufficient_clearance=ok,
                min_clearance_m=self.required_radius_m if ok else 0.0,
                reason=f'Clearance status: {raw}',
            )

    def _on_costmap(self, msg: Any) -> None:
        self._last_costmap = msg
        self._last_costmap_stamp_s = self._now_s()

    def is_estop_active(self) -> bool:
        return self._estop_active

    def is_navigation_available(self, now_s: float) -> bool:
        if self._nav_client.server_is_ready():
            return True
        if self._handover_client.service_is_ready():
            return True
        if self._clearance_client.service_is_ready():
            return True
        if self._last_clearance is not None and (now_s - self._last_clearance.stamp_s) <= self.nav_freshness_s:
            return True
        if self._last_costmap is not None and (now_s - self._last_costmap_stamp_s) <= self.nav_freshness_s:
            return True
        return False

    def has_motion_ownership(self) -> bool:
        return self._ownership_held and (not self._current_owner or self._current_owner == self.owner_name)

    def request_ownership(self, owner_name: str) -> tuple[bool, str]:
        if self.dry_run or not self.allow_autonomous_motion:
            return (False, 'Motion ownership withheld in dry-run/disabled-motion mode')
        if self._estop_active:
            return (False, 'Cannot claim ownership while E-stop is active')
        if self._current_owner and self._current_owner not in ('', owner_name, 'none', 'idle'):
            return (False, f'Motion currently owned by [{self._current_owner}]')
        if self._owner_client.service_is_ready():
            req = self._SetBool.Request()
            req.data = True
            self._owner_client.call_async(req)
        self._ownership_held = True
        from std_msgs.msg import String
        self._owner_pub.publish(String(data=owner_name))
        return (True, f'Ownership claimed by {owner_name}')

    def release_ownership(self, owner_name: str) -> None:
        self.send_stop()
        self._ownership_held = False
        if self._owner_client.service_is_ready():
            req = self._SetBool.Request()
            req.data = False
            self._owner_client.call_async(req)
        from std_msgs.msg import String
        if not self._current_owner or self._current_owner == owner_name:
            self._owner_pub.publish(String(data='idle'))

    def get_clearance(self, now_s: float, required_radius_m: float) -> ClearanceReport:
        if (
            self._last_clearance is not None
            and (now_s - self._last_clearance.stamp_s) <= self.clearance_freshness_s
        ):
            return self._last_clearance
        if (
            self._last_costmap is not None
            and (now_s - self._last_costmap_stamp_s) <= self.clearance_freshness_s
        ):
            if (
                self._latest_robot_pose_stamp_s is None
                or (now_s - self._latest_robot_pose_stamp_s) > self.clearance_freshness_s
            ):
                return ClearanceReport(
                    stamp_s=now_s,
                    clearance_known=False,
                    sufficient_clearance=False,
                    min_clearance_m=0.0,
                    reason='Onboard pose missing or stale for costmap clearance check',
                )
            info = self._last_costmap.info
            return evaluate_costmap_clearance(
                origin_x=float(info.origin.position.x),
                origin_y=float(info.origin.position.y),
                resolution=float(info.resolution),
                width=int(info.width),
                height=int(info.height),
                data=self._last_costmap.data,
                robot_pose=self._latest_robot_pose,
                required_radius_m=required_radius_m,
                occupied_threshold=self.costmap_occupied_threshold,
                stamp_s=self._last_costmap_stamp_s,
            )
        if (
            self._clearance_client.service_is_ready()
            and not self._clearance_req_in_flight
            and (now_s - self._last_clearance_req_s) >= 0.25
        ):
            self._clearance_req_in_flight = True
            self._last_clearance_req_s = now_s
            req = self._CheckClearance.Request()
            req.pose.header.stamp = self.node.get_clock().now().to_msg()
            req.pose.pose.position.x = self._latest_robot_pose.x
            req.pose.pose.position.y = self._latest_robot_pose.y
            qx, qy, qz, qw = yaw_to_quaternion(self._latest_robot_pose.yaw)
            req.pose.pose.orientation.x = qx
            req.pose.pose.orientation.y = qy
            req.pose.pose.orientation.z = qz
            req.pose.pose.orientation.w = qw
            req.radius_m = float(required_radius_m)
            req.rotate_in_place = True
            fut = self._clearance_client.call_async(req)
            fut.add_done_callback(self._on_clearance_service_response)
        return ClearanceReport(
            stamp_s=now_s,
            clearance_known=False,
            sufficient_clearance=False,
            min_clearance_m=0.0,
            reason='No fresh clearance report or local costmap from teammate navigation stack',
        )

    def _on_clearance_service_response(self, future: Any) -> None:
        self._clearance_req_in_flight = False
        try:
            resp = future.result()
        except Exception:
            return
        self._last_clearance = ClearanceReport(
            stamp_s=self._now_s(),
            clearance_known=bool(resp.clearance_known),
            sufficient_clearance=bool(resp.sufficient_clearance),
            min_clearance_m=float(resp.min_clearance_m),
            reason=str(resp.reason),
        )

    def send_velocity(self, linear_x: float, angular_z: float) -> bool:
        if self.dry_run or not self.allow_autonomous_motion or self._estop_active or not self.has_motion_ownership():
            self.send_stop()
            return False
        if not (math.isfinite(linear_x) and math.isfinite(angular_z)):
            self.send_stop()
            return False
        twist = self._Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = float(angular_z)
        self._cmd_vel_pub.publish(twist)
        return True

    def send_stop(self) -> None:
        self._cmd_vel_pub.publish(self._Twist())

    def submit_exit_goal(self, pose: Pose2D, frame_id: str) -> PlanDispatchResult:
        if not self.is_navigation_available(self._now_s()):
            return PlanDispatchResult(False, False, 'Navigation interface unavailable')
        goal_msg = self._PoseStamped()
        goal_msg.header.stamp = self.node.get_clock().now().to_msg()
        goal_msg.header.frame_id = frame_id
        goal_msg.pose.position.x = float(pose.x)
        goal_msg.pose.position.y = float(pose.y)
        qx, qy, qz, qw = yaw_to_quaternion(pose.yaw)
        goal_msg.pose.orientation.x = qx
        goal_msg.pose.orientation.y = qy
        goal_msg.pose.orientation.z = qz
        goal_msg.pose.orientation.w = qw
        self._goal_pub.publish(goal_msg)

        if self.dry_run or not self.allow_autonomous_motion:
            return PlanDispatchResult(True, True, 'Dry-run validated goal pose without dispatching motion')

        if not self._nav_client.server_is_ready():
            return PlanDispatchResult(False, False, 'NavigateToPose action server not ready')

        action_goal = self._NavigateToPose.Goal()
        action_goal.pose = goal_msg
        self._goal_completed = False
        self._goal_failed = False
        self._goal_status_msg = 'Goal submitted to NavigateToPose'
        self._active_goal_future = self._nav_client.send_goal_async(action_goal)
        self._active_goal_future.add_done_callback(self._on_goal_response)
        return PlanDispatchResult(True, False, self._goal_status_msg)

    def _on_goal_response(self, future: Any) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self._goal_failed = True
            self._goal_status_msg = f'Goal submission error: {exc}'
            return
        if not goal_handle.accepted:
            self._goal_failed = True
            self._goal_status_msg = 'Navigation goal rejected by planner'
            return
        self._active_result_future = goal_handle.get_result_async()
        self._active_result_future.add_done_callback(self._on_goal_result)

    def _on_goal_result(self, future: Any) -> None:
        try:
            res = future.result()
            if res.status == 4:  # SUCCEEDED
                self._goal_completed = True
                self._goal_status_msg = 'Exit trajectory completed'
            else:
                self._goal_failed = True
                self._goal_status_msg = f'Exit trajectory ended with status={res.status}'
        except Exception as exc:
            self._goal_failed = True
            self._goal_status_msg = f'Navigation execution error: {exc}'

    def poll_execution(self) -> tuple[bool, bool, str]:
        return (self._goal_completed, self._goal_failed, self._goal_status_msg)

    def cancel_execution(self) -> None:
        self.send_stop()

    def notify_handover(self) -> tuple[bool, str]:
        self.release_ownership(self.owner_name)
        if self._handover_client.service_is_ready():
            self._handover_client.call_async(self._Trigger.Request())
            return (True, 'Handover triggered via navigation handover service')
        return (True, 'Handover published on /start_zone/ready (no handover service registered)')
