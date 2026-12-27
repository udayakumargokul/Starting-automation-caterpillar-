# Team ORION Tankbot — Starting-Zone Autonomy (`tankbot_ws`)

ROS 2 (`Lyrical`) starting-zone autonomy workspace for the Caterpillar Autonomy Challenge Tankbot.

## Contents

- `src/tankbot_start_zone_msgs/`: ROS 2 custom message and service interfaces (`ArucoDetection`, `ArucoDetectionArray`, `LandmarkEstimate`, `LandmarkMap`, `ExitReference`, `StartZoneStatus`, `CheckClearance.srv`).
- `src/tankbot_start_zone/`: Dual-camera ArUco detector, relative landmark mapper, visual alignment controller, blind-spot recovery assessor, exit-reference verifier, teammate navigation/clearance/arbitration interface, 11-state FSM manager, configs, launch files, and unit tests. See [src/tankbot_start_zone/README.md](src/tankbot_start_zone/README.md).
- `aruco_markers/`: Deterministic OpenCV `DICT_4X4_50` (`200 × 200 mm`) printable PNGs, 4-page A4 vector PDF (`Tankbot_ArUco_Markers_A4.pdf`), generator script, and printing instructions. See [aruco_markers/README.md](aruco_markers/README.md).

## Safety Default

Physical motor motion is **disabled by default** (`dry_run: true`, `allow_autonomous_motion: false` in `src/tankbot_start_zone/config/start_zone.yaml` and `src/tankbot_start_zone/launch/start_zone.launch.py`) until camera calibration, mounting transformations, encoder/IMU/costmap integration, command arbitration, and emergency-stop circuits are verified.

## Quick Build & Test

```bash
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
pytest src/tankbot_start_zone/test -v
```
