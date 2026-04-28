import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('leg_tracker')

    params = {
        'forest_file': os.path.join(pkg_share, 'config', 'trained_leg_detector_res=0.33.yaml'),
        'scan_topic': '/scan',
        'fixed_frame': 'base_link',
        'scan_frequency': 10.0,
    }

    return LaunchDescription([
        Node(
            package='leg_tracker',
            executable='detect_leg_clusters',
            name='detect_leg_clusters',
            output='screen',
            parameters=[params],
        ),
        Node(
            package='leg_tracker',
            executable='joint_leg_tracker',
            name='joint_leg_tracker',
            output='screen',
            parameters=[params],
        ),
        Node(
            package='leg_tracker',
            executable='local_occupancy_grid_mapping',
            name='local_occupancy_grid_mapping',
            output='screen',
            parameters=[params],
        ),
    ])
