/*********************************************************************
* Software License Agreement (BSD License)
* 
*  Copyright (c) 2008, Willow Garage, Inc.
*  All rights reserved.
* 
*  Redistribution and use in source and binary forms, with or without
*  modification, are permitted provided that the following conditions
*  are met:
* 
*   * Redistributions of source code must retain the above copyright
*     notice, this list of conditions and the following disclaimer.
*   * Redistributions in binary form must reproduce the above
*     copyright notice, this list of conditions and the following
*     disclaimer in the documentation and/or other materials provided
*     with the distribution.
*   * Neither the name of the Willow Garage nor the names of its
*     contributors may be used to endorse or promote products derived
*     from this software without specific prior written permission.
* 
*  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
*  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
*  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
*  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
*  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
*  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
*  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
*  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
*  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
*  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
*  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
*  POSSIBILITY OF SUCH DAMAGE.
*********************************************************************/
// ROS2
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <visualization_msgs/msg/marker.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>

// OpenCV
#include <opencv2/core/core.hpp>
#include <opencv2/ml/ml.hpp>
#include <opencv2/ml.hpp>

// Local headers
#include <leg_tracker/laser_processor.h>
#include <leg_tracker/cluster_features.h>

// Custom messages
#include <leg_tracker/msg/leg.hpp>
#include <leg_tracker/msg/leg_array.hpp>

#include <set>
#include <string>
#include <memory>

using std::placeholders::_1;


/**
* @brief Detects clusters in laser scan with leg-like shapes
*/
class DetectLegClusters : public rclcpp::Node
{
public:
  /**
  * @brief Constructor
  */
  DetectLegClusters()
  : Node("detect_leg_clusters"),
    scan_num_(0),
    num_prev_markers_published_(0)
  {
    // Declare parameters with defaults
    this->declare_parameter<std::string>("forest_file", "");
    this->declare_parameter<std::string>("scan_topic", "scan");
    this->declare_parameter<std::string>("fixed_frame", "odom");
    this->declare_parameter<double>("detection_threshold", -1.0);
    this->declare_parameter<double>("cluster_dist_euclid", 0.13);
    this->declare_parameter<int>("min_points_per_cluster", 3);
    this->declare_parameter<double>("max_detect_distance", 10.0);
    this->declare_parameter<double>("marker_display_lifetime", 0.2);
    this->declare_parameter<bool>("use_scan_header_stamp_for_tfs", false);
    this->declare_parameter<int>("max_detected_clusters", -1);
    this->declare_parameter<double>("desired_angle_increment", 0.0);
    this->declare_parameter<double>("scan_angle_min", -M_PI / 6.0);  // -30 degrees
    this->declare_parameter<double>("scan_angle_max",  M_PI / 6.0);  //  30 degrees

    // Get parameters
    std::string forest_file = this->get_parameter("forest_file").as_string();
    std::string scan_topic  = this->get_parameter("scan_topic").as_string();
    fixed_frame_             = this->get_parameter("fixed_frame").as_string();
    detection_threshold_     = this->get_parameter("detection_threshold").as_double();
    cluster_dist_euclid_     = this->get_parameter("cluster_dist_euclid").as_double();
    min_points_per_cluster_  = this->get_parameter("min_points_per_cluster").as_int();
    max_detect_distance_     = this->get_parameter("max_detect_distance").as_double();
    marker_display_lifetime_ = this->get_parameter("marker_display_lifetime").as_double();
    use_scan_header_stamp_for_tfs_ = this->get_parameter("use_scan_header_stamp_for_tfs").as_bool();
    max_detected_clusters_   = this->get_parameter("max_detected_clusters").as_int();
    desired_angle_increment_ = this->get_parameter("desired_angle_increment").as_double();
    scan_angle_min_          = this->get_parameter("scan_angle_min").as_double();
    scan_angle_max_          = this->get_parameter("scan_angle_max").as_double();

    RCLCPP_INFO(this->get_logger(), "forest_file: %s", forest_file.c_str());
    RCLCPP_INFO(this->get_logger(), "scan_topic: %s", scan_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "fixed_frame: %s", fixed_frame_.c_str());
    RCLCPP_INFO(this->get_logger(), "detection_threshold: %.2f", detection_threshold_);
    RCLCPP_INFO(this->get_logger(), "cluster_dist_euclid: %.2f", cluster_dist_euclid_);
    RCLCPP_INFO(this->get_logger(), "min_points_per_cluster: %d", min_points_per_cluster_);
    RCLCPP_INFO(this->get_logger(), "max_detect_distance: %.2f", max_detect_distance_);
    RCLCPP_INFO(this->get_logger(), "marker_display_lifetime: %.2f", marker_display_lifetime_);
    RCLCPP_INFO(this->get_logger(), "use_scan_header_stamp_for_tfs: %d", use_scan_header_stamp_for_tfs_);
    RCLCPP_INFO(this->get_logger(), "max_detected_clusters: %d", max_detected_clusters_);
    RCLCPP_INFO(this->get_logger(), "desired_angle_increment: %.4f rad (%.2f deg)", desired_angle_increment_, desired_angle_increment_ * 180.0 / M_PI);
    RCLCPP_INFO(this->get_logger(), "scan_angle_min: %.4f rad (%.2f deg)", scan_angle_min_, scan_angle_min_ * 180.0 / M_PI);
    RCLCPP_INFO(this->get_logger(), "scan_angle_max: %.4f rad (%.2f deg)", scan_angle_max_, scan_angle_max_ * 180.0 / M_PI);

    if (forest_file.empty()) {
      RCLCPP_ERROR(this->get_logger(), "ERROR! Could not get random forest filename");
    }

    // Load random forest
    forest_ = cv::ml::StatModel::load<cv::ml::RTrees>(forest_file);
    feat_count_ = forest_->getVarCount();

    // Setup tf2
    tf_buffer_   = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // ROS subscribers + publishers
    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic, 10, std::bind(&DetectLegClusters::laserCallback, this, _1));
    markers_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
      "visualization_marker", 20);
    detected_leg_clusters_pub_ = this->create_publisher<leg_tracker::msg::LegArray>(
      "detected_leg_clusters", 20);
  }

private:
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  cv::Ptr<cv::ml::RTrees> forest_ = cv::ml::RTrees::create();

  int feat_count_;
  ClusterFeatures cf_;

  int scan_num_;
  bool use_scan_header_stamp_for_tfs_;

  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr markers_pub_;
  rclcpp::Publisher<leg_tracker::msg::LegArray>::SharedPtr detected_leg_clusters_pub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;

  std::string fixed_frame_;
  double detection_threshold_;
  double cluster_dist_euclid_;
  int min_points_per_cluster_;
  double max_detect_distance_;
  double marker_display_lifetime_;
  int max_detected_clusters_;
  int num_prev_markers_published_;
  double desired_angle_increment_;
  double scan_angle_min_;
  double scan_angle_max_;


  /**
  * @brief Comparison class to order Legs according to their relative distance to the laser scanner
  */
  class CompareLegs
  {
  public:
    bool operator()(const leg_tracker::msg::Leg & a, const leg_tracker::msg::Leg & b) const
    {
      float rel_dist_a = pow(a.position.x * a.position.x + a.position.y * a.position.y, 1. / 2.);
      float rel_dist_b = pow(b.position.x * b.position.x + b.position.y * b.position.y, 1. / 2.);
      return rel_dist_a < rel_dist_b;
    }
  };


  /**
  * @brief Clusters the scan, predicts confidence that each cluster is a human leg, publishes results
  */
  void laserCallback(const sensor_msgs::msg::LaserScan::SharedPtr scan)
  {
    laser_processor::ScanProcessor processor(*scan, desired_angle_increment_,
                                             scan_angle_min_, scan_angle_max_);
    processor.splitConnected(cluster_dist_euclid_);
    processor.removeLessThan(min_points_per_cluster_);

    cv::Mat tmp_mat(1, feat_count_, CV_32FC1);

    leg_tracker::msg::LegArray detected_leg_clusters;
    detected_leg_clusters.header.frame_id = scan->header.frame_id;
    detected_leg_clusters.header.stamp    = scan->header.stamp;

    bool transform_available;

    if (use_scan_header_stamp_for_tfs_) {
      try {
        tf_buffer_->lookupTransform(
          fixed_frame_, scan->header.frame_id,
          tf2_ros::fromMsg(scan->header.stamp),
          tf2::durationFromSec(1.0));
        transform_available = true;
      } catch (tf2::TransformException & ex) {
        RCLCPP_INFO(this->get_logger(), "Detect_leg_clusters: No tf available: %s", ex.what());
        transform_available = false;
      }
    } else {
      transform_available = tf_buffer_->canTransform(
        fixed_frame_, scan->header.frame_id, tf2::TimePointZero);
    }

    std::set<leg_tracker::msg::Leg, CompareLegs> leg_set;

    if (!transform_available) {
      RCLCPP_INFO(this->get_logger(), "Not publishing detected leg clusters because no tf was available");
    } else {
      for (auto cluster = processor.getClusters().begin();
        cluster != processor.getClusters().end(); ++cluster)
      {
        tf2::Vector3 cluster_pos = (*cluster)->getPosition();
        float rel_dist = pow(
          cluster_pos.x() * cluster_pos.x() + cluster_pos.y() * cluster_pos.y(), 1. / 2.);

        if (rel_dist < max_detect_distance_) {
          std::vector<float> f = cf_.calcClusterFeatures(*cluster, *scan);
          for (int k = 0; k < feat_count_; k++) {
            tmp_mat.at<float>(k) = static_cast<float>(f[k]);
          }

          cv::Mat result;
          forest_->getVotes(tmp_mat, result, 0);
          int positive_votes = result.at<int>(1, 1);
          int negative_votes = result.at<int>(1, 0);
          float probability_of_leg =
            positive_votes / static_cast<double>(positive_votes + negative_votes);

          if (probability_of_leg > detection_threshold_) {
            geometry_msgs::msg::PointStamped ps_in, ps_out;
            ps_in.header.frame_id = scan->header.frame_id;
            if (use_scan_header_stamp_for_tfs_) {
              ps_in.header.stamp = scan->header.stamp;
            } else {
              ps_in.header.stamp = rclcpp::Time(0, 0, this->get_clock()->get_clock_type());
            }
            ps_in.point.x = cluster_pos.x();
            ps_in.point.y = cluster_pos.y();
            ps_in.point.z = 0.0;

            try {
              tf_buffer_->transform(ps_in, ps_out, fixed_frame_);
            } catch (tf2::TransformException & ex) {
              RCLCPP_ERROR(this->get_logger(), "%s", ex.what());
              continue;
            }

            leg_tracker::msg::Leg new_leg;
            new_leg.position.x = ps_out.point.x;
            new_leg.position.y = ps_out.point.y;
            new_leg.confidence = probability_of_leg;
            leg_set.insert(new_leg);
          }
        }
      }
    }

    // Publish legs ordered closest-to-furthest
    int clusters_published_counter = 0;
    int id_num = 1;
    for (auto it = leg_set.begin(); it != leg_set.end(); ++it) {
      leg_tracker::msg::Leg leg = *it;
      detected_leg_clusters.legs.push_back(leg);
      clusters_published_counter++;

      visualization_msgs::msg::Marker m;
      m.header.stamp    = scan->header.stamp;
      m.header.frame_id = fixed_frame_;
      m.ns   = "LEGS";
      m.id   = id_num++;
      m.type = visualization_msgs::msg::Marker::SPHERE;
      m.pose.position.x = leg.position.x;
      m.pose.position.y = leg.position.y;
      m.pose.position.z = 0.2;
      m.scale.x = 0.13;
      m.scale.y = 0.13;
      m.scale.z = 0.13;
      m.color.a = 1;
      m.color.r = 0;
      m.color.g = leg.confidence;
      m.color.b = leg.confidence;
      m.lifetime = rclcpp::Duration::from_seconds(marker_display_lifetime_);
      markers_pub_->publish(m);

      if (clusters_published_counter == max_detected_clusters_) {
        break;
      }
    }

    // Clear remaining markers in Rviz
    for (int id_num_diff = num_prev_markers_published_ - id_num; id_num_diff > 0; id_num_diff--) {
      visualization_msgs::msg::Marker m;
      m.header.stamp    = scan->header.stamp;
      m.header.frame_id = fixed_frame_;
      m.ns     = "LEGS";
      m.id     = id_num_diff + id_num;
      m.action = visualization_msgs::msg::Marker::DELETE;
      markers_pub_->publish(m);
    }
    num_prev_markers_published_ = id_num;

    detected_leg_clusters_pub_->publish(detected_leg_clusters);
  }
};


int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DetectLegClusters>());
  rclcpp::shutdown();
  return 0;
}

