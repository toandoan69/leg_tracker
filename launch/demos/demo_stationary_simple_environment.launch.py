import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('leg_tracker')

    params = {
        'forest_file': os.path.join(pkg_share, 'config', 'trained_leg_detector_res=0.33.yaml'),
        'scan_topic': '/scan',
        'fixed_frame': 'laser',
        'scan_frequency': 10.0,
        'use_sim_time': True,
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
            executable='joint_leg_tracker.py',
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
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', os.path.join(pkg_share, 'rosbags', 'demos', 'rviz',
                                          'demo_stationary_simple_environment.rviz')],
            parameters=[{'use_sim_time': True}],
        ),
        ExecuteProcess(
            cmd=[
                'ros2', 'bag', 'play',
                '--delay', '4',
                '--rate', '1.0',
                '--start-offset', '0',
                '--clock', '200',
                os.path.join(pkg_share, 'rosbags', 'demos',
                             'demo_stationary_simple_environment'),
            ],
            output='screen',
        ),
    ])
