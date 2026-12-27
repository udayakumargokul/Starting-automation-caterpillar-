from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'tankbot_start_zone'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    extras_require={'test': ['pytest']},
    zip_safe=True,
    maintainer='Team ORION',
    maintainer_email='orion-robotics@example.com',
    description='Starting-zone autonomy module for Team ORION Tankbot.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'aruco_detector = tankbot_start_zone.aruco_detector:main',
            'landmark_mapper = tankbot_start_zone.landmark_mapper:main',
            'start_zone_manager = tankbot_start_zone.start_zone_manager:main',
        ],
    },
)
