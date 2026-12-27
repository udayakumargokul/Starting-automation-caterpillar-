#!/usr/bin/env python3
"""Live Intel RealSense D415 V4L2 -> ROS 2 tankbot_start_zone ArUco detection tester.

Publishes the D415 RGB UVC stream and factory CameraInfo onto /camera/front/*,
runs the `tankbot_start_zone` `aruco_detector` node, and displays the live
annotated ROS 2 stream with diagnostic hints for mobile-screen or printed-marker checks.
"""

from __future__ import annotations

import argparse
import glob
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tankbot_start_zone_msgs.msg import ArucoDetectionArray


# Factory intrinsics reported by `rs-enumerate-devices -c` for Intel RealSense D415 Color
D415_FACTORY_INTRINSICS: dict[tuple[int, int], tuple[float, float, float, float]] = {
    (424, 240): (304.171539306641, 303.365966796875, 211.827163696289, 119.631050109863),
    (640, 480): (608.343139648438, 606.73193359375, 319.654296875, 239.262100219727),
    (1280, 720): (912.5146484375, 910.097900390625, 639.4814453125, 358.893157958984),
}

COMPETITION_IDS: tuple[int, ...] = (0, 1, 2, 3)

ROLE_FALLBACK: dict[int, str] = {
    0: 'north_ref',
    1: 'west_ref',
    2: 'east_exit_ref',
    3: 'south_ref',
}

FALLBACK_DICTS: tuple[str, ...] = (
    'DICT_4X4_50',
    'DICT_5X5_50',
    'DICT_6X6_50',
    'DICT_5X5_100',
    'DICT_6X6_250',
    'DICT_4X4_100',
    'DICT_APRILTAG_36h11',
    'DICT_ARUCO_ORIGINAL',
)


def find_realsense_rgb_device(explicit: str = '') -> str:
    """Resolve the RealSense D415 RGB V4L2 device node, or empty string if absent."""
    if explicit:
        return explicit
    for path in sorted(glob.glob('/dev/v4l/by-id/*RealSense*video-index0')):
        if os.path.exists(path):
            return os.path.realpath(path)
    return ''


def _make_detector(dict_name: str, strict: bool = True) -> Any:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    params = (
        cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, 'DetectorParameters')
        else cv2.aruco.DetectorParameters_create()
    )
    if strict and hasattr(params, 'errorCorrectionRate'):
        params.errorCorrectionRate = 0.2
    if hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if hasattr(cv2.aruco, 'ArucoDetector'):
        return ('new', cv2.aruco.ArucoDetector(dictionary, params))
    return ('legacy', (dictionary, params))


def _detect(handle: Any, gray: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None]:
    kind, impl = handle
    if kind == 'new':
        corners, ids, _ = impl.detectMarkers(gray)
    else:
        dictionary, params = impl
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    return corners, ids


def probe_fallback_markers(
    gray: np.ndarray,
    detectors: dict[str, Any],
    min_area_px2: float = 400.0,
    min_perim_px: float = 80.0,
) -> list[tuple[str, int, np.ndarray]]:
    """Probe non-competition IDs or alternative dictionaries for diagnostic feedback."""
    found: list[tuple[str, int, np.ndarray]] = []
    for dict_name, handle in detectors.items():
        corners_list, ids = _detect(handle, gray)
        if ids is None or len(ids) == 0:
            continue
        for c, raw_id in zip(corners_list, ids.flatten()):
            mid = int(raw_id)
            if dict_name in ('DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250') and mid in COMPETITION_IDS:
                continue
            pts = c.reshape(4, 2).astype(np.float32)
            area = float(abs(cv2.contourArea(pts)))
            perim = float(cv2.arcLength(pts, True))
            if area < min_area_px2 or perim < min_perim_px:
                continue
            found.append((dict_name, mid, pts.astype(np.float64)))
        if found:
            break
    return found


class RealSenseArucoCheckNode(Node):
    """Bridges D415 V4L2 RGB frames to ROS 2 and subscribes to aruco_detector outputs."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__('realsense_d415_bridge')
        self.width = width
        self.height = height
        self.bridge = CvBridge()

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.img_pub = self.create_publisher(Image, '/camera/front/image_raw', sensor_qos)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/front/camera_info', sensor_qos)

        self.create_subscription(
            ArucoDetectionArray,
            '/aruco/front',
            self._on_detections,
            10,
        )
        self.create_subscription(
            Image,
            '/aruco/front/image_annotated',
            self._on_annotated,
            10,
        )

        self.lock = threading.Lock()
        self.latest_det_msg: ArucoDetectionArray | None = None
        self.latest_det_wall_s: float = 0.0
        self.latest_ann_bgr: np.ndarray | None = None
        self.latest_ann_wall_s: float = 0.0
        self.det_msg_count: int = 0

    def publish_frame(self, frame_bgr: np.ndarray) -> None:
        now_msg = self.get_clock().now().to_msg()
        h, w = frame_bgr.shape[:2]
        fx, fy, cx, cy = D415_FACTORY_INTRINSICS.get(
            (w, h),
            (608.343139648438 * (w / 640.0), 606.73193359375 * (h / 480.0), w / 2.0, h / 2.0),
        )

        img_msg = self.bridge.cv2_to_imgmsg(frame_bgr, encoding='bgr8')
        img_msg.header.stamp = now_msg
        img_msg.header.frame_id = 'camera_front_optical_frame'

        info_msg = CameraInfo()
        info_msg.header = img_msg.header
        info_msg.width = w
        info_msg.height = h
        info_msg.distortion_model = 'plumb_bob'
        info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info_msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info_msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

        self.info_pub.publish(info_msg)
        self.img_pub.publish(img_msg)

    def _on_detections(self, msg: ArucoDetectionArray) -> None:
        with self.lock:
            self.latest_det_msg = msg
            self.latest_det_wall_s = time.monotonic()
            self.det_msg_count += 1

    def _on_annotated(self, msg: Image) -> None:
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return
        with self.lock:
            self.latest_ann_bgr = bgr
            self.latest_ann_wall_s = time.monotonic()


def _format_detection_summary(det: Any) -> str:
    role = det.semantic_role or ROLE_FALLBACK.get(det.id, 'known')
    range_str = f'{det.distance_m:.2f}m err={det.reprojection_error_px:.1f}px' if det.pose_valid else '2D-only'
    return f'ID {det.id} ({role}) {range_str} q={det.quality:.2f}'


def draw_hud(
    canvas: np.ndarray,
    det_msg: ArucoDetectionArray | None,
    det_age_s: float,
    fallback_hits: list[tuple[str, int, np.ndarray]],
    fps: float,
    marker_size_m: float,
    device_path: str,
) -> np.ndarray:
    """Render concise detection telemetry and mobile fallback hints onto the preview frame."""
    h, w = canvas.shape[:2]
    out = canvas.copy()

    for dict_name, mid, pts in fallback_hits:
        poly = pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [poly], True, (0, 220, 255), 2)
        cx, cy = int(round(float(np.mean(pts[:, 0])))), int(round(float(np.mean(pts[:, 1]))))
        cv2.putText(
            out,
            f'{dict_name} ID {mid}',
            (max(8, cx - 70), max(22, cy - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 255),
            2,
        )

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)

    node_ready = det_msg is not None and det_age_s < 1.5
    n_det = len(det_msg.detections) if (node_ready and det_msg is not None) else 0
    if not node_ready:
        status_text = (
            f'RealSense D415 ({os.path.basename(device_path)}) '
            f'| Waiting for ROS 2 aruco_detector... | {fps:.1f} FPS'
        )
        status_color = (0, 180, 255)
    elif n_det > 0:
        ids_str = ', '.join(_format_detection_summary(d) for d in det_msg.detections)
        status_text = f'DETECTED [{n_det}]: {ids_str}'
        status_color = (90, 245, 130)
    elif fallback_hits:
        dname, mid, _ = fallback_hits[0]
        status_text = f'OTHER ARUCO DETECTED: {dname} ID {mid} (tankbot expects DICT_4X4_50 IDs [0,1,2,3])'
        status_color = (0, 220, 255)
    else:
        status_text = f'RealSense D415 Live | Searching DICT_4X4_50 [0,1,2,3] | {fps:.1f} FPS'
        status_color = (230, 235, 240)

    cv2.putText(out, status_text[:115], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2)
    sub_text = (
        f'ROS2 /aruco/front calibrated={det_msg.calibrated if det_msg else False} '
        f'| size_ref={marker_size_m:.3f}m | Press S=screenshot, Q/Esc=quit'
    )
    cv2.putText(out, sub_text[:120], (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 195, 205), 1)
    return out


def main() -> int:
    default_save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captures')
    parser = argparse.ArgumentParser(description='Live RealSense D415 ArUco check via tankbot_start_zone')
    parser.add_argument('--device', default='', help='Video device path (auto-detected if empty)')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument(
        '--marker-size-m',
        type=float,
        default=0.05,
        help='Assumed marker black square width in meters (0.05m mobile test; 0.20m competition A4 print)',
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=0.0,
        help='Optional auto-exit timeout in seconds (0 = run until Q/Esc/close)',
    )
    parser.add_argument('--no-gui', action='store_true', help='Run headless without OpenCV window')
    parser.add_argument('--save-dir', default=default_save_dir)
    args = parser.parse_args()

    device = find_realsense_rgb_device(args.device)
    if not device:
        print(
            'ERROR: No Intel RealSense RGB camera found under /dev/v4l/by-id/. '
            'Connect the RealSense camera or pass --device /dev/videoX.',
            file=sys.stderr,
        )
        return 1
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f'ERROR: Failed to open RealSense RGB device {device}', file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'[realsense_check] Opened {device} at {actual_w}x{actual_h}')

    detector_cmd = [
        'ros2', 'run', 'tankbot_start_zone', 'aruco_detector',
        '--ros-args',
        '-p', 'markers.dictionary:=DICT_4X4_50',
        '-p', f'markers.default_size_m:={args.marker_size_m}',
        '-p', 'markers.known_ids:=[0,1,2,3]',
        '-p', 'markers.filter_unknown_ids:=true',
        '-p', 'markers.target_exit_id:=2',
        '-p', 'cameras.rear.enabled:=false',
        '-p', 'cameras.front.qos_reliability:=best_effort',
        '-p', 'cameras.front.publish_annotated:=true',
    ]
    det_proc = subprocess.Popen(
        detector_cmd,
        start_new_session=True,
    )
    print(f'[realsense_check] Started tankbot_start_zone aruco_detector (pid={det_proc.pid})')

    rclpy.init()
    node = RealSenseArucoCheckNode(actual_w, actual_h)
    executor_stop = threading.Event()

    def _spin_loop() -> None:
        while rclpy.ok() and not executor_stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)

    spin_thread = threading.Thread(target=_spin_loop, daemon=True)
    spin_thread.start()

    fallback_detectors = {name: _make_detector(name) for name in FALLBACK_DICTS}
    win_name = 'Team ORION Tankbot — RealSense D415 ArUco Check'
    if not args.no_gui:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(actual_w, 1280), min(actual_h, 720))

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    start_s = time.monotonic()
    last_log_s = 0.0
    fps_est = 0.0
    last_frame_s = start_s
    frame_idx = 0
    cached_fallback: list[tuple[str, int, np.ndarray]] = []
    last_det_signature: tuple[tuple[int, ...], str] | None = None

    try:
        while not stop_requested:
            if args.duration > 0.0 and (time.monotonic() - start_s) >= args.duration:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            now_s = time.monotonic()
            dt = max(now_s - last_frame_s, 1e-4)
            fps_est = 0.85 * fps_est + 0.15 * (1.0 / dt) if fps_est > 0 else (1.0 / dt)
            last_frame_s = now_s
            frame_idx += 1

            node.publish_frame(frame)

            with node.lock:
                det_msg = node.latest_det_msg
                det_age_s = now_s - node.latest_det_wall_s if node.latest_det_msg is not None else 999.0
                ann_bgr = (
                    node.latest_ann_bgr.copy()
                    if (node.latest_ann_bgr is not None and (now_s - node.latest_ann_wall_s) < 1.0)
                    else None
                )
                det_count = node.det_msg_count

            has_primary = det_msg is not None and det_age_s < 1.0 and len(det_msg.detections) > 0
            if not has_primary and frame_idx % 5 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                cached_fallback = probe_fallback_markers(gray, fallback_detectors)
            elif has_primary:
                cached_fallback = []

            cur_ids = tuple(d.id for d in det_msg.detections) if (det_msg and det_age_s < 1.0) else ()
            fb_label = f'{cached_fallback[0][0]}:{cached_fallback[0][1]}' if cached_fallback else ''
            sig = (cur_ids, fb_label)
            if sig != last_det_signature or (cur_ids and now_s - last_log_s >= 1.0) or (now_s - last_log_s >= 3.0):
                last_det_signature = sig
                last_log_s = now_s
                if cur_ids and det_msg is not None:
                    details = ', '.join(
                        (
                            f'id={d.id} role={d.semantic_role or ROLE_FALLBACK.get(d.id, "known")} '
                            f'cx={d.centroid_px.x:.1f} cy={d.centroid_px.y:.1f} '
                            + (
                                f'dist={d.distance_m:.3f}m reproj={d.reprojection_error_px:.2f}px '
                                if d.pose_valid
                                else 'pose=2D-only '
                            )
                            + f'quality={d.quality:.2f}'
                        )
                        for d in det_msg.detections
                    )
                    print(f'[DETECTED ROS2 /aruco/front] msgs={det_count} {details}', flush=True)
                elif cached_fallback:
                    dname, mid, _ = cached_fallback[0]
                    print(
                        f'[OTHER ARUCO] Detected {dname} ID={mid} (filtered/ignored by DICT_4X4_50 [0,1,2,3])',
                        flush=True,
                    )
                elif det_msg is not None:
                    print(f'[SCANNING] msgs={det_count} note="{det_msg.diagnostic_note}" fps={fps_est:.1f}', flush=True)

            if not args.no_gui:
                base_img = ann_bgr if ann_bgr is not None else frame
                hud_img = draw_hud(
                    base_img, det_msg, det_age_s, cached_fallback, fps_est, args.marker_size_m, device
                )
                cv2.imshow(win_name, hud_img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    break
                if key in (ord('s'), ord('S')):
                    os.makedirs(args.save_dir, exist_ok=True)
                    out_path = os.path.join(args.save_dir, f'capture_{int(time.time())}.png')
                    cv2.imwrite(out_path, hud_img)
                    print(f'[SCREENSHOT] Saved {out_path}', flush=True)
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                time.sleep(0.01)
    finally:
        executor_stop.set()
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)
        try:
            pgid = os.getpgid(det_proc.pid)
            os.killpg(pgid, signal.SIGINT)
            det_proc.wait(timeout=2.5)
        except Exception:
            try:
                os.killpg(os.getpgid(det_proc.pid), signal.SIGTERM)
                det_proc.wait(timeout=1.5)
            except Exception:
                try:
                    os.killpg(os.getpgid(det_proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        print('[realsense_check] Shutdown complete.', flush=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
