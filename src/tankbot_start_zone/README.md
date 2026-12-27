# `tankbot_start_zone` — Team ORION Tankbot Starting-Zone Autonomy Module

Production ROS 2 (`Lyrical`) starting-zone autonomy package for the physical Caterpillar Autonomy Challenge Tankbot. Coordinates dual-camera ArUco perception, relative local landmark mapping, visual alignment, blind-spot recovery assessment, exit-reference verification, and controlled handover to the obstacle-zone navigation system.

---

## 1. Architecture & Teammate Integration

`tankbot_start_zone` coordinates starting-zone initialization while reusing the team's existing kinematics, ESP32-S3/Cytron MDDS30 drive layer, BNO055 IMU driver, encoder odometry/EKF, obstacle detection, local costmap inflation, clearance checking, and trajectory planner/controller. It does not duplicate hardware drivers, kinematics, or motor control loops.

```text
  /camera/front/image_raw (+ camera_info) ──┐
                                            ├──► [aruco_detector] ──► /aruco/front, /aruco/rear
  /camera/rear/image_raw  (+ camera_info) ──┘           │              (+ /aruco/*/detections, annotated)
                                                        ▼
  /odom + /imu/data + TF2 ────────────────────► [landmark_mapper] ──► /landmark_map (+ RViz MarkerArray)
                                                        │
                                                        ▼
  /safety/estop + /control/owner +              [start_zone_manager]
  /local_costmap/costmap + /navigate_to_pose ◄──────────┤
                                                        ├──► /start_zone/status (StartZoneStatus + /diagnostics)
                                                        ├──► /start_zone/exit_reference (ExitReference)
                                                        ├──► /start_zone/goal_pose (PoseStamped)
                                                        ├──► /start_zone/ready (std_msgs/Bool)
                                                        └──► /cmd_vel_start_zone (gated, dry_run=true default)
```

### Finite-State Machine (`StartZoneManagerNode`)

Explicit 11-state FSM:
- `INITIALIZE`: verify live camera streams, calibration policy, extrinsics policy, and E-stop state.
- `OBSERVE`: wait for fresh valid observations of known ArUco markers on front/rear cameras.
- `LOCALIZE`: verify local relative landmark mapping in `start_zone_local` (`is_absolute_arena_frame = false`).
- `RECOVERY_ASSESSMENT`: assess bounded blind-spot recovery when neither camera detects a known marker.
- `ALIGN`: centre target marker (default ID `2`) in the **front camera** (using rear target observations and directional marker hints for search guidance) and verify robot standstill.
- `VERIFY_EXIT_REFERENCE`: distinguish `UNAVAILABLE`, `MARKER_IDENTIFIED`, `RELATIVE_LOCALIZED`, `VISUALLY_ALIGNED`, and `VERIFIED_EXIT_POSE`.
- `PLAN_REQUEST`: verify navigation interface availability, request exclusive command ownership if needed, and submit exit goal or local bearing reference.
- `EXECUTE_MONITOR`: monitor bounded recovery or exit execution with continuous odometry, clearance, and E-stop supervision.
- `HANDOVER`: enforce safe stop (if configured), release motion ownership, notify `/navigation/handover`, and publish `/start_zone/ready = true`.
- `FAILURE`: zero motion demand, release ownership, publish explicit `fault_reason`, and hold `/start_zone/ready = false`.
- `STOPPED`: entered on E-stop, `/start_zone/stop`, or operator-controlled initialization fallback (`/start_zone/set_operator_assist`).

---

## 2. Workspace Structure

```text
tankbot_ws/
├── aruco_markers/
│   ├── ID_0_North.png
│   ├── ID_1_West.png
│   ├── ID_2_East.png
│   ├── ID_3_South.png
│   ├── Tankbot_ArUco_Markers_A4.pdf
│   ├── generate_markers.py
│   └── README.md
└── src/
    ├── tankbot_start_zone_msgs/
    │   ├── CMakeLists.txt
    │   ├── package.xml
    │   ├── msg/
    │   │   ├── ArucoDetection.msg
    │   │   ├── ArucoDetectionArray.msg
    │   │   ├── ExitReference.msg
    │   │   ├── LandmarkEstimate.msg
    │   │   ├── LandmarkMap.msg
    │   │   └── StartZoneStatus.msg
    │   └── srv/
    │       └── CheckClearance.srv
    └── tankbot_start_zone/
        ├── README.md
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── resource/tankbot_start_zone
        ├── config/
        │   ├── cameras.yaml
        │   ├── markers.yaml
        │   └── start_zone.yaml
        ├── launch/
        │   └── start_zone.launch.py
        ├── tankbot_start_zone/
        │   ├── __init__.py
        │   ├── aruco_detector.py
        │   ├── exit_reference.py
        │   ├── geometry_utils.py
        │   ├── landmark_mapper.py
        │   ├── models.py
        │   ├── navigation_interface.py
        │   ├── recovery_assessment.py
        │   ├── start_zone_manager.py
        │   └── visual_alignment.py
        └── test/
            ├── test_aruco_detector.py
            ├── test_exit_reference.py
            ├── test_landmark_mapper.py
            ├── test_navigation_interface.py
            ├── test_recovery_assessment.py
            ├── test_start_zone_manager.py
            └── test_visual_alignment.py
```

---

## 3. Dependencies

- **ROS 2 Lyrical** (`/opt/ros/lyrical`): `rclpy`, `std_msgs`, `std_srvs`, `sensor_msgs`, `geometry_msgs`, `nav_msgs`, `vision_msgs`, `visualization_msgs`, `diagnostic_msgs`, `nav2_msgs`, `builtin_interfaces`, `tf2_ros`, `cv_bridge`, `rosidl_default_generators`, `tankbot_start_zone_msgs`.
- **Python packages:** `numpy`, `opencv-python` (`cv2.aruco`), `PyYAML`, `pytest`.

---

## 4. Build & Unit Test Instructions

```bash
source /opt/ros/lyrical/setup.bash
cd /home/gokul/.gemini/antigravity/scratch/tankbot_ws
colcon build --symlink-install
source install/setup.bash
```

Run unit tests:
```bash
pytest src/tankbot_start_zone/test -v
# Or via colcon:
colcon test --packages-select tankbot_start_zone
colcon test-result --all --verbose
```

---

## 5. Hardware Bring-Up & Stationary Observation Mode

By default, `config/start_zone.yaml` and `launch/start_zone.launch.py` start in **observation-only (`dry_run:=true`, `allow_autonomous_motion:=false`)** mode with zero motor actuation:

```bash
source /opt/ros/lyrical/setup.bash
source /home/gokul/.gemini/antigravity/scratch/tankbot_ws/install/setup.bash
ros2 launch tankbot_start_zone start_zone.launch.py
```

Inspect live perception, mapping, and diagnostics while stationary:
```bash
ros2 topic echo /aruco/front
ros2 topic echo /aruco/rear
ros2 topic echo /landmark_map
ros2 topic echo /start_zone/status
ros2 topic echo /start_zone/ready
```

---

## 6. Safety Interlocks, Hardware Integration & Commissioning Checklist

1. **Exclusive Command Ownership:** `start_zone_manager` publishes velocity demands only on `/cmd_vel_start_zone` (for `twist_mux` or the team's command arbiter) and only when `dry_run=false`, `allow_autonomous_motion=true`, `/safety/estop` is clear, fresh onboard `/odom` and clearance checks pass, and ownership is granted via `/control/request_ownership`.
2. **Existing V1 / ESP32-S3 Integration:** Retain the existing single-owner `650 ms` motion lease watchdog, `350 ms` status freshness check, and physical E-stop circuit on the ESP32-S3 / Cytron MDDS30 hardware controller.
3. **Competition Compliance:**
   - **No GPS / No Compass:** BNO055 MUST operate with magnetometer/compass disabled or subtracted (`imu.ignore_magnetometer: true`).
   - **No Wall Sensing:** Clearance relies exclusively on the teammate obstacle/costmap clearance interfaces (`/local_costmap/costmap`, `/navigation/clearance_status`, `/navigation/check_clearance`).
   - **Operator Initialization Fallback:** For rulebook-permitted remote positioning inside the starting zone prior to hands-free autonomy:
     ```bash
     ros2 service call /start_zone/set_operator_assist std_srvs/srv/SetBool "{data: true}"
     # Position robot manually, cease manual input, then start hands-free mode:
     ros2 service call /start_zone/start_autonomy std_srvs/srv/Trigger {}
     ```

### Unresolved Physical Measurements & Arena References Required Before Enabling Motion

1. **Camera Hardware & Intrinsic Calibration:** Confirm front/rear camera drivers, image topics, and supply valid calibrated `CameraInfo` (`calibration_confirmed: true` in `config/cameras.yaml`).
2. **Camera & IMU Mounting Transformations:** Measure `base_link → camera_front_link`, `base_link → camera_rear_link`, and `imu_link` extrinsics (publish via URDF/`robot_state_publisher` or update `cameras.yaml` and set `extrinsics_confirmed: true`).
3. **Teammate ROS 2 Interfaces:** Verify topic/service/action names in `config/start_zone.yaml` against teammate nodes (`/odom`, `/imu/data`, `/local_costmap/costmap`, `/navigation/check_clearance`, `/control/request_ownership`, `/safety/estop`, `/navigate_to_pose`, `/navigation/handover`).
4. **Tracked Drive Pitch Diameter & Encoder Scale:** Confirm effective drive sprocket pitch diameter (`8 cm` nominal) and `35,380` counts/geared-rev calibration in teammate odometry.
5. **Marker Geometry & Exit Reference:** Confirm printed marker size (`default_size_m`), judge-approved starting-zone positions (`<= 0.60 m` height), and either verified marker-to-exit offset (`exit_offset_confirmed: true`) or planner local-reference capability (`planner_supports_local_reference: true`).
6. **Sand-Arena Tuning:** Validate alignment PID gains, static-friction minimum angular speed (`0.655 m` track separation), standstill velocity thresholds, and safety clearance margin on the sand testbed.
