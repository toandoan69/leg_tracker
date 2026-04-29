import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('leg_tracker')

    params = {
        'forest_file': os.path.join(pkg_share, 'config', 'trained_leg_detector_res=0.33.yaml'),
        'scan_topic': '/scan',
        'fixed_frame': 'laser',
        'scan_frequency': 25.0,
        'desired_angle_increment': 0.00576, # 0.33 degree (from trained model)
        'detection_threshold': 0.5,
        'max_detect_distance': 5.0,
        'max_leg_pairing_dist': 0.6,
        'dist_travelled_together_to_initiate_leg_pair': 0.2,
        'scan_angle_min': -0.5236,
        'scan_angle_max':  0.5236,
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
            executable='individual_leg_tracker.py',
            name='individual_leg_tracker',
            output='screen',
            parameters=[params],
        ),
    ])
