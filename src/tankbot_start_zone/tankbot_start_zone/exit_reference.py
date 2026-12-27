"""Exit-reference estimation distinguishing detection, alignment, local map, and exit pose."""

from __future__ import annotations

from dataclasses import dataclass
import math

from tankbot_start_zone.geometry_utils import wrap_angle
from tankbot_start_zone.models import (
    AlignmentOutput,
    ArucoFrameResult,
    ExitReferenceEstimate,
    ExitReferenceStatus,
    LandmarkMapSnapshot,
    LandmarkState,
    MarkerConfig,
    OdomSample,
    Pose2D,
)


@dataclass
class ExitReferenceSettings:
    """Validation thresholds for certifying an exit direction or pose."""

    max_position_uncertainty_m: float = 0.35
    max_angular_uncertainty_rad: float = 0.15
    default_exit_standoff_m: float = 0.80
    planner_supports_local_reference: bool = False
    require_3d_localization_for_handover: bool = True
    observation_freshness_s: float = 0.75
    odom_freshness_s: float = 0.50


class ExitReferenceEstimator:
    """
    Evaluates whether available landmark and alignment observations establish a usable exit reference.

    Never infers starting-zone boundaries or absolute arena pose from arbitrary markers.
    """

    def __init__(
        self,
        marker_config: MarkerConfig,
        settings: ExitReferenceSettings | None = None,
    ) -> None:
        self.marker_config = marker_config
        self.settings = settings or ExitReferenceSettings()

    def _find_target_landmark(self, landmark_map: LandmarkMapSnapshot | None) -> LandmarkState | None:
        if landmark_map is None:
            return None
        for lm in landmark_map.landmarks:
            if lm.marker_id == self.marker_config.target_exit_id:
                return lm
        return None

    def _has_2d_target_detection(
        self,
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        now_s: float,
    ) -> bool:
        tid = self.marker_config.target_exit_id
        for frame in (front_frame, rear_frame):
            if frame is None or not frame.valid:
                continue
            if now_s - frame.stamp_s > self.settings.observation_freshness_s:
                continue
            if any(d.is_known_id and d.marker_id == tid for d in frame.detections):
                return True
        return False

    def evaluate(
        self,
        now_s: float,
        landmark_map: LandmarkMapSnapshot | None,
        alignment: AlignmentOutput | None,
        front_frame: ArucoFrameResult | None,
        rear_frame: ArucoFrameResult | None,
        odom: OdomSample | None,
        local_origin_odom: Pose2D | None = None,
    ) -> ExitReferenceEstimate:
        """Compute exit-reference status, uncertainty, and local exit pose when justified."""
        target_id = self.marker_config.target_exit_id
        target_lm = self._find_target_landmark(landmark_map)
        seen_2d = self._has_2d_target_detection(front_frame, rear_frame, now_s)
        ref_frame = landmark_map.reference_frame if landmark_map else 'start_zone_local'
        is_abs = bool(landmark_map and landmark_map.is_absolute_arena_frame)

        # Robot pose in local map coordinates (must have fresh onboard odom; never fabricate pose)
        odom_fresh = (
            odom is not None
            and odom.valid
            and (now_s - odom.stamp_s) <= self.settings.odom_freshness_s
        )
        robot_pose = Pose2D()
        if odom_fresh and odom is not None:
            if local_origin_odom is None:
                robot_pose = odom.pose
            else:
                dx = odom.pose.x - local_origin_odom.x
                dy = odom.pose.y - local_origin_odom.y
                c = math.cos(local_origin_odom.yaw)
                s = math.sin(local_origin_odom.yaw)
                robot_pose = Pose2D(
                    x=c * dx + s * dy,
                    y=-s * dx + c * dy,
                    yaw=wrap_angle(odom.pose.yaw - local_origin_odom.yaw),
                )

        # Case 1: Target marker is localized in 3D relative landmark map
        if target_lm is not None:
            if not odom_fresh:
                return ExitReferenceEstimate(
                    stamp_s=now_s,
                    status=ExitReferenceStatus.RELATIVE_LOCALIZED,
                    available=False,
                    direction_valid=False,
                    position_valid=False,
                    is_absolute_arena_pose=is_abs,
                    target_marker_id=target_id,
                    bearing_rad=0.0,
                    angular_uncertainty_rad=math.pi,
                    position_uncertainty_m=target_lm.position_uncertainty_m,
                    exit_pose_local=None,
                    reference_frame=ref_frame,
                    reason='Onboard odometry missing or stale; cannot relate robot pose to local exit reference',
                )
            dx = target_lm.x - robot_pose.x
            dy = target_lm.y - robot_pose.y
            dist = max(0.05, math.hypot(dx, dy))
            bearing_local = math.atan2(dy, dx)
            pos_unc = target_lm.position_uncertainty_m
            ang_unc = min(math.pi, pos_unc / dist)
            within_unc = (
                pos_unc <= self.settings.max_position_uncertainty_m
                and ang_unc <= self.settings.max_angular_uncertainty_rad
            )

            if not within_unc:
                return ExitReferenceEstimate(
                    stamp_s=now_s,
                    status=ExitReferenceStatus.RELATIVE_LOCALIZED,
                    available=False,
                    direction_valid=False,
                    position_valid=False,
                    is_absolute_arena_pose=is_abs,
                    target_marker_id=target_id,
                    bearing_rad=bearing_local,
                    angular_uncertainty_rad=ang_unc,
                    position_uncertainty_m=pos_unc,
                    exit_pose_local=None,
                    reference_frame=ref_frame,
                    reason=(
                        f'Target landmark ID {target_id} uncertainty too high '
                        f'(pos={pos_unc:.3f}m, ang={ang_unc:.3f}rad)'
                    ),
                )

            # Verified metric exit pose requires confirmed exit geometry offset
            if self.marker_config.exit_offset_confirmed:
                ox, oy, oyaw = self.marker_config.exit_offset_in_marker_frame
                if abs(ox) < 1e-6 and abs(oy) < 1e-6:
                    # Stand off along marker inward normal (toward robot/start zone) facing marker
                    normal_yaw = target_lm.yaw if target_lm.yaw is not None else wrap_angle(bearing_local + math.pi)
                    standoff = self.settings.default_exit_standoff_m
                    gx = target_lm.x + standoff * math.cos(normal_yaw)
                    gy = target_lm.y + standoff * math.sin(normal_yaw)
                    gyaw = wrap_angle(normal_yaw + math.pi + oyaw)
                else:
                    m_yaw = target_lm.yaw if target_lm.yaw is not None else bearing_local
                    c, s = math.cos(m_yaw), math.sin(m_yaw)
                    gx = target_lm.x + c * ox - s * oy
                    gy = target_lm.y + s * ox + c * oy
                    gyaw = wrap_angle(m_yaw + oyaw)

                return ExitReferenceEstimate(
                    stamp_s=now_s,
                    status=ExitReferenceStatus.VERIFIED_EXIT_POSE,
                    available=True,
                    direction_valid=True,
                    position_valid=True,
                    is_absolute_arena_pose=is_abs,
                    target_marker_id=target_id,
                    bearing_rad=bearing_local,
                    angular_uncertainty_rad=ang_unc,
                    position_uncertainty_m=pos_unc,
                    exit_pose_local=Pose2D(x=gx, y=gy, yaw=gyaw),
                    reference_frame=ref_frame,
                    reason='Verified exit waypoint computed from confirmed marker-to-exit geometry',
                )

            # Exit offset NOT confirmed: distinguish visual alignment vs relative localization
            if alignment is not None and alignment.aligned:
                return ExitReferenceEstimate(
                    stamp_s=now_s,
                    status=ExitReferenceStatus.VISUALLY_ALIGNED,
                    available=self.settings.planner_supports_local_reference,
                    direction_valid=True,
                    position_valid=False,
                    is_absolute_arena_pose=is_abs,
                    target_marker_id=target_id,
                    bearing_rad=bearing_local,
                    angular_uncertainty_rad=ang_unc,
                    position_uncertainty_m=pos_unc,
                    exit_pose_local=None,
                    reference_frame=ref_frame,
                    reason=(
                        'Visually aligned with relative target ID; exact exit pose unconfirmed '
                        '(handover allowed via local bearing support)'
                        if self.settings.planner_supports_local_reference
                        else 'Visually aligned with target ID, but exact exit pose unconfirmed and planner local-reference handover is disabled'
                    ),
                )

            return ExitReferenceEstimate(
                stamp_s=now_s,
                status=ExitReferenceStatus.RELATIVE_LOCALIZED,
                available=self.settings.planner_supports_local_reference and not self.settings.require_3d_localization_for_handover,
                direction_valid=True,
                position_valid=False,
                is_absolute_arena_pose=is_abs,
                target_marker_id=target_id,
                bearing_rad=bearing_local,
                angular_uncertainty_rad=ang_unc,
                position_uncertainty_m=pos_unc,
                exit_pose_local=None,
                reference_frame=ref_frame,
                reason='Target marker relatively localized, but exact exit pose unconfirmed',
            )

        # Case 2: Visual alignment without 3D landmark map (e.g. unconfirmed extrinsics)
        if alignment is not None and alignment.aligned:
            allow_early = (
                self.settings.planner_supports_local_reference
                and not self.settings.require_3d_localization_for_handover
            )
            return ExitReferenceEstimate(
                stamp_s=now_s,
                status=ExitReferenceStatus.VISUALLY_ALIGNED,
                available=allow_early,
                direction_valid=True,
                position_valid=False,
                is_absolute_arena_pose=False,
                target_marker_id=target_id,
                bearing_rad=robot_pose.yaw,
                angular_uncertainty_rad=0.10,
                position_uncertainty_m=float('inf'),
                exit_pose_local=None,
                reference_frame='base_link',
                reason=(
                    'Visually aligned in 2D only; 3D relative landmark localization unavailable'
                ),
            )

        # Case 3: 2D marker detection only (e.g., missing calibration or extrinsics)
        if seen_2d:
            return ExitReferenceEstimate(
                stamp_s=now_s,
                status=ExitReferenceStatus.MARKER_IDENTIFIED,
                available=False,
                direction_valid=False,
                position_valid=False,
                is_absolute_arena_pose=False,
                target_marker_id=target_id,
                bearing_rad=0.0,
                angular_uncertainty_rad=math.pi,
                position_uncertainty_m=float('inf'),
                exit_pose_local=None,
                reference_frame=ref_frame,
                reason=f'Marker ID {target_id} identified in 2D image, but 3D localization/alignment incomplete',
            )

        # Case 4: Unavailable
        return ExitReferenceEstimate(
            stamp_s=now_s,
            status=ExitReferenceStatus.UNAVAILABLE,
            available=False,
            direction_valid=False,
            position_valid=False,
            is_absolute_arena_pose=False,
            target_marker_id=target_id,
            bearing_rad=0.0,
            angular_uncertainty_rad=math.pi,
            position_uncertainty_m=float('inf'),
            exit_pose_local=None,
            reference_frame=ref_frame,
            reason=f'Target exit marker ID {target_id} not observed or localized',
        )
