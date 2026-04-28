#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.time import Time as RclpyTime
from rclpy.duration import Duration

# Custom messages
from leg_tracker.msg import Person, PersonArray, Leg, LegArray

# ROS messages
from visualization_msgs.msg import Marker
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid

# Standard python modules
import numpy as np
import random
import math
from scipy.optimize import linear_sum_assignment
import scipy.stats
import scipy.spatial
from geometry_msgs.msg import PointStamped, Point
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 - registers PointStamped transform support
import copy
import timeit

# External modules
from pykalman import KalmanFilter  # To install: http://pykalman.github.io/#installation


class DetectedCluster:
    """
    A detected scan cluster. Not yet associated to an existing track.
    """
    def __init__(self, pos_x, pos_y, confidence, in_free_space):
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.confidence = confidence
        self.in_free_space = in_free_space
        self.in_free_space_bool = None


class ObjectTracked:
    """
    A tracked object. Could be a person leg, entire person or any arbitrary object.
    """
    new_leg_id_num = 1

    def __init__(self, x, y, now, confidence, is_person, in_free_space, node):
        self.id_num = ObjectTracked.new_leg_id_num
        ObjectTracked.new_leg_id_num += 1
        self.colour = (random.random(), random.random(), random.random())
        self.last_seen = now
        self.seen_in_current_scan = True
        self.times_seen = 1
        self.confidence = confidence
        self.dist_travelled = 0.
        self.is_person = is_person
        self.deleted = False
        self.in_free_space = in_free_space

        scan_frequency = node.get_parameter("scan_frequency").get_parameter_value().double_value
        delta_t = 1. / scan_frequency
        if scan_frequency > 7.49 and scan_frequency < 7.51:
            std_process_noise = 0.06666
        elif scan_frequency > 9.99 and scan_frequency < 10.01:
            std_process_noise = 0.05
        elif scan_frequency > 14.99 and scan_frequency < 15.01:
            std_process_noise = 0.03333
        else:
            node.get_logger().warn(
                "Scan frequency needs to be 7.5, 10 or 15 or process noise needs retuning")
            std_process_noise = 0.05

        std_pos = std_process_noise
        std_vel = std_process_noise
        std_obs = 0.1
        var_pos = std_pos ** 2
        var_vel = std_vel ** 2
        var_obs_local = std_obs ** 2
        self.var_obs = (std_obs + 0.4) ** 2

        self.filtered_state_means = np.array([x, y, 0, 0])
        self.pos_x = x
        self.pos_y = y
        self.vel_x = 0
        self.vel_y = 0
        self.filtered_state_covariances = 0.5 * np.eye(4)

        transition_matrix = np.array([[1, 0, delta_t, 0],
                                      [0, 1, 0, delta_t],
                                      [0, 0, 1, 0],
                                      [0, 0, 0, 1]])
        observation_matrix = np.array([[1, 0, 0, 0],
                                       [0, 1, 0, 0]])
        transition_covariance = np.array([[var_pos, 0, 0, 0],
                                          [0, var_pos, 0, 0],
                                          [0, 0, var_vel, 0],
                                          [0, 0, 0, var_vel]])
        observation_covariance = var_obs_local * np.eye(2)

        self.kf = KalmanFilter(
            transition_matrices=transition_matrix,
            observation_matrices=observation_matrix,
            transition_covariance=transition_covariance,
            observation_covariance=observation_covariance,
        )

    def update(self, observations):
        self.filtered_state_means, self.filtered_state_covariances = (
            self.kf.filter_update(
                self.filtered_state_means,
                self.filtered_state_covariances,
                observations
            )
        )
        delta_dist_travelled = (
            (self.pos_x - self.filtered_state_means[0]) ** 2 +
            (self.pos_y - self.filtered_state_means[1]) ** 2
        ) ** (1. / 2.)
        if delta_dist_travelled > 0.01:
            self.dist_travelled += delta_dist_travelled
        self.pos_x = self.filtered_state_means[0]
        self.pos_y = self.filtered_state_means[1]
        self.vel_x = self.filtered_state_means[2]
        self.vel_y = self.filtered_state_means[3]


class KalmanMultiTracker(Node):
    """
    Tracker for tracking all the people and objects
    """
    max_cost = 9999999

    def __init__(self):
        super().__init__('multi_person_tracker')
        self.objects_tracked = []
        self.potential_leg_pairs = set()
        self.potential_leg_pair_initial_dist_travelled = {}
        self.people_tracked = []
        self.prev_track_marker_id = 0
        self.prev_person_marker_id = 0
        self.prev_time = None
        self.local_map = None
        self.new_local_map_received = True
        random.seed(1)

        # Declare parameters
        self.declare_parameter("fixed_frame", "odom")
        self.declare_parameter("max_leg_pairing_dist", 0.8)
        self.declare_parameter("confidence_threshold_to_maintain_track", 0.1)
        self.declare_parameter("publish_occluded", True)
        self.declare_parameter("publish_people_frame", "odom")
        self.declare_parameter("use_scan_header_stamp_for_tfs", False)
        self.declare_parameter("display_detected_people", False)
        self.declare_parameter("dist_travelled_together_to_initiate_leg_pair", 0.5)
        self.declare_parameter("scan_topic", "scan")
        self.declare_parameter("scan_frequency", 7.5)
        self.declare_parameter("in_free_space_threshold", 0.06)
        self.declare_parameter("confidence_percentile", 0.90)
        self.declare_parameter("max_std", 0.9)

        self.fixed_frame = self.get_parameter("fixed_frame").get_parameter_value().string_value
        self.max_leg_pairing_dist = self.get_parameter("max_leg_pairing_dist").get_parameter_value().double_value
        self.confidence_threshold_to_maintain_track = self.get_parameter("confidence_threshold_to_maintain_track").get_parameter_value().double_value
        self.publish_occluded = self.get_parameter("publish_occluded").get_parameter_value().bool_value
        self.publish_people_frame = self.get_parameter("publish_people_frame").get_parameter_value().string_value
        if self.publish_people_frame == "odom":
            self.publish_people_frame = self.fixed_frame
        self.use_scan_header_stamp_for_tfs = self.get_parameter("use_scan_header_stamp_for_tfs").get_parameter_value().bool_value
        self.publish_detected_people = self.get_parameter("display_detected_people").get_parameter_value().bool_value
        self.dist_travelled_together_to_initiate_leg_pair = self.get_parameter("dist_travelled_together_to_initiate_leg_pair").get_parameter_value().double_value
        self.scan_frequency = self.get_parameter("scan_frequency").get_parameter_value().double_value
        self.in_free_space_threshold = self.get_parameter("in_free_space_threshold").get_parameter_value().double_value
        self.confidence_percentile = self.get_parameter("confidence_percentile").get_parameter_value().double_value
        self.max_std = self.get_parameter("max_std").get_parameter_value().double_value

        self.mahalanobis_dist_gate = scipy.stats.norm.ppf(
            1.0 - (1.0 - self.confidence_percentile) / 2., 0, 1.0)
        self.max_cov = self.max_std ** 2

        # tf2
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Publishers
        self.people_tracked_pub = self.create_publisher(PersonArray, 'people_tracked', 300)
        self.people_detected_pub = self.create_publisher(PersonArray, 'people_detected', 300)
        self.marker_pub = self.create_publisher(Marker, 'visualization_marker', 300)
        self.non_leg_clusters_pub = self.create_publisher(LegArray, 'non_leg_clusters', 300)

        # Subscribers
        self.detected_clusters_sub = self.create_subscription(
            LegArray, 'detected_leg_clusters', self.detected_clusters_callback, 10)
        self.local_map_sub = self.create_subscription(
            OccupancyGrid, 'local_map', self.local_map_callback, 10)

    def local_map_callback(self, map_msg):
        self.local_map = map_msg
        self.new_local_map_received = True

    def how_much_in_free_space(self, x, y):
        if self.local_map is None:
            return self.in_free_space_threshold * 2
        map_x = int(round(
            (x - self.local_map.info.origin.position.x) / self.local_map.info.resolution))
        map_y = int(round(
            (y - self.local_map.info.origin.position.y) / self.local_map.info.resolution))
        total = 0
        kernel_size = 2
        for i in range(map_x - kernel_size, map_x + kernel_size):
            for j in range(map_y - kernel_size, map_y + kernel_size):
                if i + j * self.local_map.info.height < len(self.local_map.data):
                    total += self.local_map.data[i + j * self.local_map.info.height]
                else:
                    return self.in_free_space_threshold * 2
        percent = total / (((2. * kernel_size + 1) ** 2.) * 100.)
        return percent

    def match_detections_to_tracks_GNN(self, objects_tracked, objects_detected):
        matched_tracks = {}
        match_dist = []
        eligable_detections = []
        for detect in objects_detected:
            at_least_one_track_in_range = False
            new_row = []
            for track in objects_tracked:
                if track.is_person and not detect.in_free_space_bool:
                    cost = self.max_cost
                else:
                    cov = track.filtered_state_covariances[0][0] + track.var_obs
                    mahalanobis_dist = math.sqrt(
                        ((detect.pos_x - track.pos_x) ** 2 +
                         (detect.pos_y - track.pos_y) ** 2) / cov)
                    if mahalanobis_dist < self.mahalanobis_dist_gate:
                        cost = mahalanobis_dist
                        at_least_one_track_in_range = True
                    else:
                        cost = self.max_cost
                new_row.append(cost)
            if at_least_one_track_in_range:
                match_dist.append(new_row)
                eligable_detections.append(detect)

        if match_dist:
            elig_detect_indexes, track_indexes = linear_sum_assignment(match_dist)
            for elig_detect_idx, track_idx in zip(elig_detect_indexes, track_indexes):
                if match_dist[elig_detect_idx][track_idx] < self.mahalanobis_dist_gate:
                    detect = eligable_detections[elig_detect_idx]
                    track = objects_tracked[track_idx]
                    matched_tracks[track] = detect
        return matched_tracks

    def detected_clusters_callback(self, detected_clusters_msg):
        if self.use_scan_header_stamp_for_tfs:
            wait_iters = 0
            while not self.new_local_map_received and wait_iters < 10:
                import time
                time.sleep(0.1)
                wait_iters += 1
            if wait_iters >= 10:
                self.get_logger().info("no new local_map received. Continuing anyways")
            else:
                self.new_local_map_received = False

        now = detected_clusters_msg.header.stamp

        detected_clusters = []
        detected_clusters_set = set()
        for cluster in detected_clusters_msg.legs:
            new_detected_cluster = DetectedCluster(
                cluster.position.x,
                cluster.position.y,
                cluster.confidence,
                in_free_space=self.how_much_in_free_space(
                    cluster.position.x, cluster.position.y)
            )
            if new_detected_cluster.in_free_space < self.in_free_space_threshold:
                new_detected_cluster.in_free_space_bool = True
            else:
                new_detected_cluster.in_free_space_bool = False
            detected_clusters.append(new_detected_cluster)
            detected_clusters_set.add(new_detected_cluster)

        # Propagate existing tracks
        to_duplicate = set()
        propogated = copy.deepcopy(self.objects_tracked)
        for propogated_track in propogated:
            propogated_track.update(np.ma.masked_array(np.array([0, 0]), mask=[1, 1]))
            if propogated_track.is_person:
                to_duplicate.add(propogated_track)

        # Duplicate tracks of people so they can be matched twice
        duplicates = {}
        for propogated_track in to_duplicate:
            propogated.append(copy.deepcopy(propogated_track))
            duplicates[propogated_track] = propogated[-1]

        matched_tracks = self.match_detections_to_tracks_GNN(propogated, detected_clusters)

        # Publish non-human clusters
        non_legs_msg = LegArray()
        non_legs_msg.header = detected_clusters_msg.header
        leg_clusters = set()
        for track, detect in matched_tracks.items():
            if track.is_person:
                leg_clusters.add(detect)
        non_leg_clusters = detected_clusters_set.difference(leg_clusters)
        for detect in non_leg_clusters:
            non_leg = Leg()
            non_leg.position = Point(x=detect.pos_x, y=detect.pos_y, z=0.0)
            non_leg.confidence = 1.0
            non_legs_msg.legs.append(non_leg)
        self.non_leg_clusters_pub.publish(non_legs_msg)

        # Update all tracks with new observations
        tracks_to_delete = set()
        for idx, track in enumerate(self.objects_tracked):
            propogated_track = propogated[idx]
            if propogated_track.is_person:
                if propogated_track in matched_tracks and duplicates[propogated_track] in matched_tracks:
                    md_1 = matched_tracks[propogated_track]
                    md_2 = matched_tracks[duplicates[propogated_track]]
                    matched_detection = DetectedCluster(
                        (md_1.pos_x + md_2.pos_x) / 2.,
                        (md_1.pos_y + md_2.pos_y) / 2.,
                        (md_1.confidence + md_2.confidence) / 2.,
                        (md_1.in_free_space + md_2.in_free_space) / 2.)
                elif propogated_track in matched_tracks:
                    md_1 = matched_tracks[propogated_track]
                    md_2 = duplicates[propogated_track]
                    matched_detection = DetectedCluster(
                        (md_1.pos_x + md_2.pos_x) / 2.,
                        (md_1.pos_y + md_2.pos_y) / 2.,
                        md_1.confidence, md_1.in_free_space)
                elif duplicates[propogated_track] in matched_tracks:
                    md_1 = matched_tracks[duplicates[propogated_track]]
                    md_2 = propogated_track
                    matched_detection = DetectedCluster(
                        (md_1.pos_x + md_2.pos_x) / 2.,
                        (md_1.pos_y + md_2.pos_y) / 2.,
                        md_1.confidence, md_1.in_free_space)
                else:
                    matched_detection = None
            else:
                if propogated_track in matched_tracks:
                    matched_detection = matched_tracks[propogated_track]
                else:
                    matched_detection = None

            if matched_detection:
                observations = np.array([matched_detection.pos_x, matched_detection.pos_y])
                track.in_free_space = (0.8 * track.in_free_space +
                                       0.2 * matched_detection.in_free_space)
                track.confidence = (0.95 * track.confidence +
                                    0.05 * matched_detection.confidence)
                track.times_seen += 1
                track.last_seen = now
                track.seen_in_current_scan = True
            else:
                observations = np.ma.masked_array(np.array([0, 0]), mask=[1, 1])
                track.seen_in_current_scan = False

            track.update(observations)

            if track.is_person and track.confidence < self.confidence_threshold_to_maintain_track:
                tracks_to_delete.add(track)
            else:
                cov = track.filtered_state_covariances[0][0] + track.var_obs
                if cov > self.max_cov:
                    tracks_to_delete.add(track)

        for track in tracks_to_delete:
            track.deleted = True
            self.objects_tracked.remove(track)

        for detect in detected_clusters:
            if detect not in matched_tracks.values():
                self.objects_tracked.append(
                    ObjectTracked(detect.pos_x, detect.pos_y, now,
                                  detect.confidence, is_person=False,
                                  in_free_space=detect.in_free_space, node=self))

        # Leg pairing
        for track_1 in self.objects_tracked:
            for track_2 in self.objects_tracked:
                if (track_1 != track_2
                        and track_1.id_num > track_2.id_num
                        and (not track_1.is_person or not track_2.is_person)
                        and (track_1, track_2) not in self.potential_leg_pairs):
                    self.potential_leg_pairs.add((track_1, track_2))
                    self.potential_leg_pair_initial_dist_travelled[(track_1, track_2)] = (
                        track_1.dist_travelled, track_2.dist_travelled)

        potential_leg_pairs_list = list(self.potential_leg_pairs)
        potential_leg_pairs_list.sort(key=lambda tup: (tup[0].id_num, tup[1].id_num))

        leg_pairs_to_delete = set()
        for track_1, track_2 in potential_leg_pairs_list:
            dist = ((track_1.pos_x - track_2.pos_x) ** 2 +
                    (track_1.pos_y - track_2.pos_y) ** 2) ** (1. / 2.)
            if (dist > self.max_leg_pairing_dist
                    or track_1.deleted or track_2.deleted
                    or (track_1.is_person and track_2.is_person)
                    or track_1.confidence < self.confidence_threshold_to_maintain_track
                    or track_2.confidence < self.confidence_threshold_to_maintain_track):
                leg_pairs_to_delete.add((track_1, track_2))
                continue

            if track_1.seen_in_current_scan and track_2.seen_in_current_scan:
                track_1_initial_dist, track_2_initial_dist = \
                    self.potential_leg_pair_initial_dist_travelled[(track_1, track_2)]
                dist_travelled = min(
                    track_1.dist_travelled - track_1_initial_dist,
                    track_2.dist_travelled - track_2_initial_dist)
                if (dist_travelled > self.dist_travelled_together_to_initiate_leg_pair
                        and (track_1.in_free_space < self.in_free_space_threshold
                             or track_2.in_free_space < self.in_free_space_threshold)):
                    if not track_1.is_person and not track_2.is_person:
                        self.objects_tracked.append(
                            ObjectTracked(
                                (track_1.pos_x + track_2.pos_x) / 2.,
                                (track_1.pos_y + track_2.pos_y) / 2.,
                                now,
                                (track_1.confidence + track_2.confidence) / 2.,
                                is_person=True, in_free_space=0., node=self))
                        track_1.deleted = True
                        track_2.deleted = True
                        self.objects_tracked.remove(track_1)
                        self.objects_tracked.remove(track_2)
                    elif track_1.is_person:
                        track_2.deleted = True
                        self.objects_tracked.remove(track_2)
                    else:
                        track_1.deleted = True
                        self.objects_tracked.remove(track_1)
                    leg_pairs_to_delete.add((track_1, track_2))

        for leg_pair in leg_pairs_to_delete:
            self.potential_leg_pairs.remove(leg_pair)

        self.publish_tracked_objects(now)
        self.publish_tracked_people(now)

    def _get_tf_time(self, stamp):
        """Return the appropriate tf lookup time."""
        if self.use_scan_header_stamp_for_tfs:
            return stamp
        else:
            return RclpyTime()  # time=0 => latest

    def _transform_point(self, x, y, source_frame, target_frame, stamp):
        """Transform a 2D point from source_frame to target_frame. Returns (x,y) or None."""
        ps = PointStamped()
        ps.header.frame_id = source_frame
        ps.header.stamp = stamp
        ps.point.x = float(x)
        ps.point.y = float(y)
        ps.point.z = 0.0
        try:
            ps_out = self.tf_buffer.transform(ps, target_frame)
            return ps_out.point.x, ps_out.point.y
        except Exception:
            return None

    def publish_tracked_objects(self, now):
        # Determine tf availability
        tf_time = self._get_tf_time(now)
        try:
            if self.use_scan_header_stamp_for_tfs:
                self.tf_buffer.lookup_transform(
                    self.publish_people_frame, self.fixed_frame, tf_time,
                    timeout=Duration(seconds=1.0))
            transform_available = self.tf_buffer.can_transform(
                self.publish_people_frame, self.fixed_frame, tf_time)
        except Exception:
            transform_available = False

        marker_id = 0
        if not transform_available:
            self.get_logger().info(
                "Person tracker: tf not available. Not publishing people")
        else:
            for track in self.objects_tracked:
                if track.is_person:
                    continue
                if self.publish_occluded or track.seen_in_current_scan:
                    result = self._transform_point(
                        track.pos_x, track.pos_y,
                        self.fixed_frame, self.publish_people_frame, tf_time)
                    if result is None:
                        continue
                    tx, ty = result

                    marker = Marker()
                    marker.header.frame_id = self.publish_people_frame
                    marker.header.stamp = now
                    marker.ns = "objects_tracked"
                    if track.in_free_space < self.in_free_space_threshold:
                        marker.color.r = track.colour[0]
                        marker.color.g = track.colour[1]
                        marker.color.b = track.colour[2]
                    else:
                        marker.color.r = 0.0
                        marker.color.g = 0.0
                        marker.color.b = 0.0
                    marker.color.a = 1.0
                    marker.pose.position.x = tx
                    marker.pose.position.y = ty
                    marker.id = marker_id
                    marker_id += 1
                    marker.type = Marker.CYLINDER
                    marker.scale.x = 0.05
                    marker.scale.y = 0.05
                    marker.scale.z = 0.2
                    marker.pose.position.z = 0.15
                    self.marker_pub.publish(marker)

        # Clear previously published track markers
        for m_id in range(marker_id, self.prev_track_marker_id):
            marker = Marker()
            marker.header.stamp = now
            marker.header.frame_id = self.publish_people_frame
            marker.ns = "objects_tracked"
            marker.id = m_id
            marker.action = Marker.DELETE
            self.marker_pub.publish(marker)
        self.prev_track_marker_id = marker_id

    def publish_tracked_people(self, now):
        people_tracked_msg = PersonArray()
        people_tracked_msg.header.stamp = now
        people_tracked_msg.header.frame_id = self.publish_people_frame
        marker_id = 0

        tf_time = self._get_tf_time(now)
        try:
            transform_available = self.tf_buffer.can_transform(
                self.publish_people_frame, self.fixed_frame, tf_time)
        except Exception:
            transform_available = False

        if not transform_available:
            self.get_logger().info(
                "Person tracker: tf not available. Not publishing people")
        else:
            for person in self.objects_tracked:
                if person.is_person:
                    if self.publish_occluded or person.seen_in_current_scan:
                        result = self._transform_point(
                            person.pos_x, person.pos_y,
                            self.fixed_frame, self.publish_people_frame, tf_time)
                        if result is None:
                            self.get_logger().error(
                                "Not publishing people: no transform fixed->publish frame")
                            continue
                        tx, ty = result

                        # Publish to people_tracked topic
                        new_person = Person()
                        new_person.pose.position.x = tx
                        new_person.pose.position.y = ty
                        yaw = math.atan2(person.vel_y, person.vel_x)
                        # Simple quaternion for yaw
                        new_person.pose.orientation.z = math.sin(yaw / 2.0)
                        new_person.pose.orientation.w = math.cos(yaw / 2.0)
                        new_person.id = person.id_num
                        people_tracked_msg.people.append(new_person)

                        # Compute marker alpha based on time since last seen
                        now_rclpy = RclpyTime(
                            nanoseconds=now.nanosec + now.sec * 10**9)
                        last_seen_rclpy = RclpyTime(
                            nanoseconds=person.last_seen.nanosec +
                            person.last_seen.sec * 10**9)
                        time_since_seen = (now_rclpy - last_seen_rclpy).nanoseconds * 1e-9
                        alpha = max(0.0, 1.0 - time_since_seen / 3.0) + 0.1

                        marker = Marker()
                        marker.header.frame_id = self.publish_people_frame
                        marker.header.stamp = now
                        marker.ns = "People_tracked"
                        marker.color.r = person.colour[0]
                        marker.color.g = person.colour[1]
                        marker.color.b = person.colour[2]
                        marker.color.a = alpha
                        marker.pose.position.x = tx
                        marker.pose.position.y = ty

                        # Cylinder for body
                        marker.id = marker_id
                        marker_id += 1
                        marker.type = Marker.CYLINDER
                        marker.scale.x = 0.2
                        marker.scale.y = 0.2
                        marker.scale.z = 1.2
                        marker.pose.position.z = 0.8
                        self.marker_pub.publish(marker)

                        # Sphere for head
                        marker.type = Marker.SPHERE
                        marker.scale.x = 0.2
                        marker.scale.y = 0.2
                        marker.scale.z = 0.2
                        marker.pose.position.z = 1.5
                        marker.id = marker_id
                        marker_id += 1
                        self.marker_pub.publish(marker)

                        # Text ID
                        marker.color.r = 1.0
                        marker.color.g = 1.0
                        marker.color.b = 1.0
                        marker.color.a = 1.0
                        marker.id = marker_id
                        marker_id += 1
                        marker.type = Marker.TEXT_VIEW_FACING
                        marker.text = str(person.id_num)
                        marker.scale.z = 0.2
                        marker.pose.position.z = 1.7
                        self.marker_pub.publish(marker)

                        # Arrow for velocity
                        marker.color.r = person.colour[0]
                        marker.color.g = person.colour[1]
                        marker.color.b = person.colour[2]
                        marker.color.a = alpha
                        start_point = Point(x=tx, y=ty, z=0.1)
                        end_point = Point(
                            x=tx + 0.5 * person.vel_x,
                            y=ty + 0.5 * person.vel_y,
                            z=0.1)
                        marker.pose.position.x = 0.0
                        marker.pose.position.y = 0.0
                        marker.pose.position.z = 0.1
                        marker.id = marker_id
                        marker_id += 1
                        marker.type = Marker.ARROW
                        marker.points = [start_point, end_point]
                        marker.scale.x = 0.05
                        marker.scale.y = 0.1
                        marker.scale.z = 0.2
                        self.marker_pub.publish(marker)

                        # Confidence ellipse
                        cov = person.filtered_state_covariances[0][0] + person.var_obs
                        std = cov ** (1. / 2.)
                        gate_dist_euclid = scipy.stats.norm.ppf(
                            1.0 - (1.0 - self.confidence_percentile) / 2., 0, std)
                        marker.pose.position.x = tx
                        marker.pose.position.y = ty
                        marker.type = Marker.SPHERE
                        marker.scale.x = 2 * gate_dist_euclid
                        marker.scale.y = 2 * gate_dist_euclid
                        marker.scale.z = 0.01
                        marker.color.r = person.colour[0]
                        marker.color.g = person.colour[1]
                        marker.color.b = person.colour[2]
                        marker.color.a = 0.1
                        marker.pose.position.z = 0.0
                        marker.id = marker_id
                        marker_id += 1
                        self.marker_pub.publish(marker)

        # Clear previously published people markers
        for m_id in range(marker_id, self.prev_person_marker_id):
            marker = Marker()
            marker.header.stamp = now
            marker.header.frame_id = self.publish_people_frame
            marker.ns = "People_tracked"
            marker.id = m_id
            marker.action = Marker.DELETE
            self.marker_pub.publish(marker)
        self.prev_person_marker_id = marker_id

        self.people_tracked_pub.publish(people_tracked_msg)


def main(args=None):
    rclpy.init(args=args)
    node = KalmanMultiTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
