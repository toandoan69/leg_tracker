import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('leg_tracker')
    bags_base = os.path.join(pkg_share, 'rosbags', 'training_scans_res=0.33')

    save_file = os.path.join(pkg_share, 'config', 'trained_leg_detector_res=0.33.yaml')
    pos_scan_topic = '/training_scan'
    neg_scan_topics = ['/left_scan', '/right_scan', '/rear_scan']

    pos_bags = [
        os.path.join(bags_base, f'positive_{i}_extracted.bag')
        for i in [1, 2, 3, 4, 6, 7]
    ]
    neg_bags = [
        os.path.join(bags_base, f'negative_{i}.bag')
        for i in [1, 2, 3, 4, 9]
    ]

    # Build argument list: --pos bag topic ... --neg bag topic ... --save_file file
    args = []
    for bag in pos_bags:
        args += ['--pos', bag, pos_scan_topic]
    for bag in neg_bags:
        for topic in neg_scan_topics:
            args += ['--neg', bag, topic]
    args += ['--save_file', save_file]

    return LaunchDescription([
        Node(
            package='leg_tracker',
            executable='train_leg_detector',
            name='train_leg_detector',
            output='screen',
            arguments=args,
        ),
    ])
