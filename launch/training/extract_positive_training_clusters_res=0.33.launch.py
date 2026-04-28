import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('leg_tracker')
    bags_base = os.path.join(pkg_share, 'rosbags', 'training_scans_res=0.33')

    global_params = {
        'min_points_per_cluster': 3,
        'cluster_dist_euclid': 0.13,
    }

    def make_node(index, bag_in, bag_out, scan_topic, laser_frame,
                  min_angle, max_angle, max_dist):
        return Node(
            package='leg_tracker',
            executable='extract_positive_training_clusters',
            name=f'extract_positive_training_clusters{index}',
            output='screen',
            parameters=[{
                **global_params,
                'load_bag_file': os.path.join(bags_base, 'positive_not_extracted', bag_in),
                'save_bag_file': os.path.join(bags_base, bag_out),
                'scan_topic': scan_topic,
                'laser_frame': laser_frame,
                'min_angle': float(min_angle),
                'max_angle': float(max_angle),
                'max_dist': float(max_dist),
            }],
        )

    return LaunchDescription([
        make_node(1, 'positive_1.bag', 'positive_1_extracted.bag',
                  'right_scan', 'right_laser', -15, 15, 5),
        make_node(2, 'positive_2.bag', 'positive_2_extracted.bag',
                  'right_scan', 'right_laser', -15, 15, 5),
        make_node(3, 'positive_3.bag', 'positive_3_extracted.bag',
                  'right_scan', 'right_laser', -15, 15, 5),
        make_node(4, 'positive_4.bag', 'positive_4_extracted.bag',
                  'right_scan', 'right_laser', -15, 10, 5),
        make_node(5, 'positive_6.bag', 'positive_6_extracted.bag',
                  '/rear_scan', 'rear_laser', -15, 15, 5),
        make_node(6, 'positive_7.bag', 'positive_7_extracted.bag',
                  '/rear_scan', 'rear_laser', -15, 15, 5),
    ])
