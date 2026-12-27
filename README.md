# Team ORION Tankbot — Starting-Zone Autonomy (`tankbot_ws`)

ROS 2 (`Lyrical`) starting-zone autonomy workspace for the Caterpillar Autonomy Challenge Tankbot.

## Contents

- `src/tankbot_start_zone_msgs/`: ROS 2 custom message and service interfaces (`ArucoDetection`, `ArucoDetectionArray`, `LandmarkEstimate`, `LandmarkMap`, `ExitReference`, `StartZoneStatus`, `CheckClearance.srv`).
- `src/tankbot_start_zone/`: Dual-camera ArUco detector, relative landmark mapper, visual alignment controller, blind-spot recovery assessor, exit-reference verifier, teammate navigation/clearance/arbitration interface, 11-state FSM manager, configs, launch files, and unit tests. See [src/tankbot_start_zone/README.md](src/tankbot_start_zone/README.md).
- `aruco_markers/`: Deterministic OpenCV `DICT_4X4_50` (`200 × 200 mm`) printable PNGs, 4-page A4 vector PDF (`Tankbot_ArUco_Markers_A4.pdf`), generator script, and printing instructions. See [aruco_markers/README.md](aruco_markers/README.md).
- `aruco_markers_png/`: Clean `1200 × 1200 px` square `DICT_4X4_50` marker-only PNG images (`ID_0_North.png`, `ID_1_West.png`, `ID_2_East.png`, `ID_3_South.png`) with a pure white quiet zone and no text labels, suited for mobile-screen detection tests.
- `tools/`: Bench-test helper (`realsense_aruco_check.py`, `run_realsense_check.sh`) to verify live ArUco detection with an Intel RealSense D415 USB camera via V4L2 and factory intrinsics against the `tankbot_start_zone` `aruco_detector` node.

## Safety Default

Physical motor motion is **disabled by default** (`dry_run: true`, `allow_autonomous_motion: false` in `src/tankbot_start_zone/config/start_zone.yaml` and `src/tankbot_start_zone/launch/start_zone.launch.py`) until camera calibration, mounting transformations, encoder/IMU/costmap integration, command arbitration, and emergency-stop circuits are verified.

## Quick Build & Test

```bash
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
pytest src/tankbot_start_zone/test -v
```

## Live RealSense D415 Bench Check

Connect an Intel RealSense D415 via USB and run:

```bash
./tools/run_realsense_check.sh                # 0.05 m mobile-screen marker size estimate
./tools/run_realsense_check.sh --marker-size-m 0.20  # 0.20 m printed A4 markers
```

Press `S` in the preview window to save a screenshot under `tools/captures/`, or `Q` / `Esc` to exit.
