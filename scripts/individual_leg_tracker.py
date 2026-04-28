#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.time import Time as RclpyTime
from rclpy.duration import Duration

from leg_tracker.msg import Person, PersonArray, Leg, LegArray, TargetPose
from visualization_msgs.msg import Marker
from geometry_msgs.msg import PoseStamped
from pykalman import KalmanFilter
import numpy as np
import random
from collections import deque
import math
import scipy.stats
import scipy.spatial
from geometry_msgs.msg import PointStamped
import tf2_ros
import tf2_geometry_msgs  # noqa: F401
import copy


class DetectedCluster:
    """A detected scan cluster. Not yet associated to an existing track."""
    def __init__(self, pos_x, pos_y, confidence):
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.confidence = confidence


class TrackedPerson:
    """A tracked person."""
    new_person_id_num = 1

    def __init__(self, leg_1, leg_2):
        self.leg_1 = leg_1
        self.leg_2 = leg_2
        self.id_num = TrackedPerson.new_person_id_num
        self.colour = (random.random(), random.random(), random.random())
        TrackedPerson.new_person_id_num += 1


class PotentialLegPair:
    """A potential (not yet validated) person/pair of legs."""
    def __init__(self, leg_1, leg_2):
        self.leg_1 = leg_1
        self.leg_2 = leg_2
        self.leg_1_initial_dist_travelled = leg_1.dist_travelled
        self.leg_2_initial_dist_travelled = leg_2.dist_travelled
        self.validated_person = False


class ObjectTracked:
    """A tracked object (leg or person)."""
    new_leg_id_num = 1

    def __init__(self, x, y, now, confidence, node):
        self.id_num = ObjectTracked.new_leg_id_num
        ObjectTracked.new_leg_id_num += 1
        self.colour = (random.random(), random.random(), random.random())
        self.last_seen = now
        self.seen_in_current_scan = True
        self.times_seen = 1
        self.confidence = confidence
        self.dist_travelled = 0.
        self.person = None
        self.deleted = False

        scan_frequency = node.get_parameter("scan_frequency").get_parameter_value().double_value
        delta_t = 1. / scan_frequency
        if scan_frequency > 7 and scan_frequency < 8:
            std_process_noise = 0.06666
        elif scan_frequency > 9 and scan_frequency < 11:
            std_process_noise = 0.05
        elif scan_frequency > 14 and scan_frequency < 16:
            std_process_noise = 0.03333
        elif scan_frequency > 20 and scan_frequency < 30:
            std_process_noise = 0.02
        else:
            node.get_logger().warn(
                "Scan frequency needs to be 7.5, 10, 15 or 25 or process noise needs retuning")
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
    """Tracker for tracking all the people and objects (individual leg version)."""
    max_cost = 9999999

    def __init__(self):
        super().__init__('multi_person_tracker')
        self.objects_tracked = []
        self.potential_leg_pairs = set()
        self.potential_leg_pair_initial_dist_travelled = {}
        self.people_tracked = []
        self.prev_track_marker_id = 0
        self.prev_person_marker_id = 0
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
        self.declare_parameter("scan_frequency", 7.5)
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
        self.target_pose_pub = self.create_publisher(TargetPose, '/follow_me/target_pose', 10)

        # Follow-me state: track the first closest person
        self.follow_target_id = None

        # Subscribers
        self.detected_clusters_sub = self.create_subscription(
            LegArray, 'detected_leg_clusters', self.detected_clusters_callback, 10)

    def _get_tf_time(self, stamp):
        if self.use_scan_header_stamp_for_tfs:
            return stamp
        return RclpyTime()

    def _transform_point(self, x, y, source_frame, target_frame, stamp):
        ps = PointStamped()
        ps.header.frame_id = source_frame
        ps.header.stamp = stamp.to_msg() if hasattr(stamp, 'to_msg') else stamp
        ps.point.x = float(x)
        ps.point.y = float(y)
        ps.point.z = 0.0
        try:
            ps_out = self.tf_buffer.transform(ps, target_frame)
            return ps_out.point.x, ps_out.point.y
        except Exception:
            return None

    def match_detections_to_tracks_global_nearest_neighbour(self, objects_tracked, objects_detected):
        matched_tracks = {}
        match_dist = []
        eligable_detections = []
        for detect in objects_detected:
            at_least_one_track_in_range = False
            new_row = []
            for track in objects_tracked:
                cov = track.filtered_state_covariances[0][0] + track.var_obs
                mahalanobis_dist = math.sqrt(
                    ((detect.pos_x - track.pos_x) ** 2 +
                     (detect.pos_y - track.pos_y) ** 2) / cov)
                if mahalanobis_dist < self.mahalanobis_dist_gate:
                    new_row.append(mahalanobis_dist)
                    at_least_one_track_in_range = True
                else:
                    new_row.append(self.max_cost)
            if at_least_one_track_in_range:
                match_dist.append(new_row)
                eligable_detections.append(detect)

        if match_dist:
            from scipy.optimize import linear_sum_assignment
            elig_detect_indexes, track_indexes = linear_sum_assignment(match_dist)
            for elig_detect_idx, track_idx in zip(elig_detect_indexes, track_indexes):
                if match_dist[elig_detect_idx][track_idx] < self.mahalanobis_dist_gate:
                    detect = eligable_detections[elig_detect_idx]
                    track = objects_tracked[track_idx]
                    matched_tracks[track] = detect
        return matched_tracks

    def detected_clusters_callback(self, detected_clusters_msg):
        now = detected_clusters_msg.header.stamp

        detected_clusters = []
        for cluster in detected_clusters_msg.legs:
            detected_clusters.append(
                DetectedCluster(cluster.position.x, cluster.position.y, cluster.confidence))

        # Propagate existing tracks
        propogated = copy.deepcopy(self.objects_tracked)
        for track in propogated:
            track.update(np.ma.masked_array(np.array([0, 0]), mask=[1, 1]))

        matched_tracks = self.match_detections_to_tracks_global_nearest_neighbour(
            propogated, detected_clusters)

        # Update tracks
        tracks_to_delete = set()
        for idx, propogated_track in enumerate(propogated):
            track = self.objects_tracked[idx]
            if propogated_track in matched_tracks:
                matched_detection = matched_tracks[propogated_track]
                observations = np.array([matched_detection.pos_x, matched_detection.pos_y])
                track.confidence = (0.95 * track.confidence +
                                    0.05 * matched_detection.confidence)
                track.times_seen += 1
                track.last_seen = now
                track.seen_in_current_scan = True
            else:
                observations = np.ma.masked_array(np.array([0, 0]), mask=[1, 1])
                track.seen_in_current_scan = False

            track.update(observations)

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
                                  detect.confidence, node=self))

        # Leg pairing
        for track_1 in self.objects_tracked:
            for track_2 in self.objects_tracked:
                if (track_1 != track_2
                        and track_1.id_num > track_2.id_num
                        and not track_1.person and not track_2.person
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
                    or track_1.person or track_2.person
                    or track_1.deleted or track_2.deleted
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
                if dist_travelled > self.dist_travelled_together_to_initiate_leg_pair:
                    self.people_tracked.append(TrackedPerson(track_1, track_2))
                    track_1.person = self.people_tracked[-1]
                    track_2.person = self.people_tracked[-1]
                    leg_pairs_to_delete.add((track_1, track_2))

        for leg_pair in leg_pairs_to_delete:
            self.potential_leg_pairs.remove(leg_pair)

        # Update tracked people
        people_to_delete = set()
        for person in self.people_tracked:
            if person.leg_1.deleted or person.leg_2.deleted:
                people_to_delete.add(person)
                continue
            dist = ((person.leg_1.pos_x - person.leg_2.pos_x) ** 2 +
                    (person.leg_1.pos_y - person.leg_2.pos_y) ** 2) ** (1. / 2.)
            if (dist > 2. * self.max_leg_pairing_dist
                    or person.leg_1.confidence < self.confidence_threshold_to_maintain_track
                    or person.leg_2.confidence < self.confidence_threshold_to_maintain_track):
                people_to_delete.add(person)
                if (person.leg_1.confidence < self.confidence_threshold_to_maintain_track
                        or person.leg_2.confidence < self.confidence_threshold_to_maintain_track):
                    self.get_logger().info("deleting due to low confidence")

        for person in people_to_delete:
            person.leg_1.person = None
            person.leg_2.person = None
            person.leg_1 = None
            person.leg_2 = None
            self.people_tracked.remove(person)

        self.publish_tracked_objects(now)
        self.publish_tracked_people(now)
        self.publish_target_pose(now)

    def publish_tracked_objects(self, now):
        tf_time = self._get_tf_time(now)
        try:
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
                    marker.color.r = track.colour[0]
                    marker.color.g = track.colour[1]
                    marker.color.b = track.colour[2]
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
            for person in self.people_tracked:
                leg_1 = person.leg_1
                leg_2 = person.leg_2
                if self.publish_occluded or leg_1.seen_in_current_scan or leg_2.seen_in_current_scan:
                    result = self._transform_point(
                        (leg_1.pos_x + leg_2.pos_x) / 2.,
                        (leg_1.pos_y + leg_2.pos_y) / 2.,
                        self.fixed_frame, self.publish_people_frame, tf_time)
                    if result is None:
                        self.get_logger().error(
                            "Not publishing people: no transform fixed->publish frame")
                        continue
                    tx, ty = result

                    new_person = Person()
                    new_person.pose.position.x = tx
                    new_person.pose.position.y = ty
                    new_person.id = person.id_num
                    people_tracked_msg.people.append(new_person)

                    now_rclpy = RclpyTime(
                        nanoseconds=now.nanosec + now.sec * 10**9)
                    last_seen_rclpy = RclpyTime(
                        nanoseconds=leg_1.last_seen.nanosec + leg_1.last_seen.sec * 10**9)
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

                    for i in range(2):  # body + head
                        marker.id = marker_id
                        marker_id += 1
                        if i == 0:
                            marker.type = Marker.CYLINDER
                            marker.scale.x = 0.2
                            marker.scale.y = 0.2
                            marker.scale.z = 1.2
                            marker.pose.position.z = 0.8
                        else:
                            marker.type = Marker.SPHERE
                            marker.scale.x = 0.2
                            marker.scale.y = 0.2
                            marker.scale.z = 0.2
                            marker.pose.position.z = 1.5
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

    def publish_target_pose(self, now):
        """Publish target pose for follow_me. Tracks the first detected closest person."""
        tf_time = self._get_tf_time(now)

        # Build dict of currently tracked people: id -> (x, y)
        current_people = {}
        for person in self.people_tracked:
            leg_1 = person.leg_1
            leg_2 = person.leg_2
            if leg_1 is None or leg_2 is None:
                continue
            if self.publish_occluded or leg_1.seen_in_current_scan or leg_2.seen_in_current_scan:
                result = self._transform_point(
                    (leg_1.pos_x + leg_2.pos_x) / 2.,
                    (leg_1.pos_y + leg_2.pos_y) / 2.,
                    self.fixed_frame, self.publish_people_frame, tf_time)
                if result is not None:
                    current_people[person.id_num] = result

        msg = TargetPose()

        # If no target yet, pick the closest person
        if self.follow_target_id is None:
            if current_people:
                closest_id = min(current_people,
                                 key=lambda pid: current_people[pid][0] ** 2 + current_people[pid][1] ** 2)
                self.follow_target_id = closest_id

        # Publish
        if self.follow_target_id is not None and self.follow_target_id in current_people:
            tx, ty = current_people[self.follow_target_id]
            msg.lost = False
            msg.id = self.follow_target_id
            pose_s = PoseStamped()
            pose_s.header.stamp = now
            pose_s.header.frame_id = self.publish_people_frame
            pose_s.pose.position.x = tx
            pose_s.pose.position.y = ty
            pose_s.pose.position.z = 0.0
            pose_s.pose.orientation.w = 1.0
            msg.pose = pose_s
        elif self.follow_target_id is not None:
            # Target person lost
            msg.lost = True
            msg.id = self.follow_target_id
            pose_s = PoseStamped()
            pose_s.header.stamp = now
            pose_s.header.frame_id = self.publish_people_frame
            pose_s.pose.orientation.w = 1.0
            msg.pose = pose_s
        else:
            # No target at all
            msg.lost = True
            msg.id = 0
            pose_s = PoseStamped()
            pose_s.header.stamp = now
            pose_s.header.frame_id = self.publish_people_frame
            pose_s.pose.orientation.w = 1.0
            msg.pose = pose_s

        self.target_pose_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = KalmanMultiTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
