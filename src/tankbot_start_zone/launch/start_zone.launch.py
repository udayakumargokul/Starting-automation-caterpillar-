"""Production launch file for the Tankbot starting-zone autonomy pipeline (dry_run=true default)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('tankbot_start_zone')
    default_markers = os.path.join(pkg_share, 'config', 'markers.yaml')
    default_cameras = os.path.join(pkg_share, 'config', 'cameras.yaml')
    default_start_zone = os.path.join(pkg_share, 'config', 'start_zone.yaml')

    markers_cfg = LaunchConfiguration('markers_config')
    cameras_cfg = LaunchConfiguration('cameras_config')
    start_zone_cfg = LaunchConfiguration('start_zone_config')
    dry_run = LaunchConfiguration('dry_run')
    allow_autonomous_motion = LaunchConfiguration('allow_autonomous_motion')

    return LaunchDescription(
        [
            DeclareLaunchArgument('markers_config', default_value=default_markers),
            DeclareLaunchArgument('cameras_config', default_value=default_cameras),
            DeclareLaunchArgument('start_zone_config', default_value=default_start_zone),
            DeclareLaunchArgument(
                'dry_run',
                default_value='true',
                description='Observation-only default; disables autonomous velocity/goal commands.',
            ),
            DeclareLaunchArgument(
                'allow_autonomous_motion',
                default_value='false',
                description='Explicit hardware gate required alongside dry_run=false after commissioning.',
            ),
            Node(
                package='tankbot_start_zone',
                executable='aruco_detector',
                name='aruco_detector',
                output='screen',
                parameters=[
                    markers_cfg,
                    cameras_cfg,
                    start_zone_cfg,
                    {'markers_config_file': markers_cfg},
                ],
            ),
            Node(
                package='tankbot_start_zone',
                executable='landmark_mapper',
                name='landmark_mapper',
                output='screen',
                parameters=[
                    markers_cfg,
                    cameras_cfg,
                    start_zone_cfg,
                    {'markers_config_file': markers_cfg},
                ],
            ),
            Node(
                package='tankbot_start_zone',
                executable='start_zone_manager',
                name='start_zone_manager',
                output='screen',
                parameters=[
                    markers_cfg,
                    cameras_cfg,
                    start_zone_cfg,
                    {
                        'markers_config_file': markers_cfg,
                        'dry_run': dry_run,
                        'allow_autonomous_motion': allow_autonomous_motion,
                    },
                ],
            ),
        ]
    )
