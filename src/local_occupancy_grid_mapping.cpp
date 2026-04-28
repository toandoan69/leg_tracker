
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.h>

// ROS messages
#include <sensor_msgs/msg/laser_scan.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/time_synchronizer.h>

// Custom messages
#include <leg_tracker/msg/leg.hpp>
#include <leg_tracker/msg/leg_array.hpp>

#include <leg_tracker/laser_processor.h>

#include <functional>
#include <memory>
#include <vector>
#include <cmath>
#include <string>

using std::placeholders::_1;
using std::placeholders::_2;


/**
* @basic A simple 'local' occupancy grid map that maps everything except tracked humans
*
* Maps a small area around the robot. The occupied areas on the map are all non-human obstacles.
*/
class OccupancyGridMapping : public rclcpp::Node
{
public:

  /**
  * @basic Constructor
  */
  OccupancyGridMapping()
  : Node("occupancy_grid_mapping"),
    grid_centre_pos_found_(false),
    scan_sub_(this, "scan"),
    non_leg_clusters_sub_(this, "non_leg_clusters"),
    sync_(scan_sub_, non_leg_clusters_sub_, 100)
  {
    this->declare_parameter<std::string>("fixed_frame", "odom");
    this->declare_parameter<std::string>("base_frame", "base_link");
    this->declare_parameter<std::string>("scan_topic", "scan");
    this->declare_parameter<std::string>("local_map_topic", "local_map");
    this->declare_parameter<double>("local_map_resolution", 0.05);
    this->declare_parameter<int>("local_map_cells_per_side", 400);
    this->declare_parameter<bool>("invalid_measurements_are_free_space", false);
    this->declare_parameter<bool>("unseen_is_freespace", true);
    this->declare_parameter<bool>("use_scan_header_stamp_for_tfs", false);
    this->declare_parameter<double>("shift_threshold", 1.0);
    this->declare_parameter<double>("reliable_inf_range", 5.0);
    this->declare_parameter<double>("cluster_dist_euclid", 0.13);
    this->declare_parameter<int>("min_points_per_cluster", 3);

    fixed_frame_  = this->get_parameter("fixed_frame").as_string();
    base_frame_   = this->get_parameter("base_frame").as_string();
    std::string scan_topic       = this->get_parameter("scan_topic").as_string();
    std::string local_map_topic  = this->get_parameter("local_map_topic").as_string();
    resolution_   = this->get_parameter("local_map_resolution").as_double();
    width_        = this->get_parameter("local_map_cells_per_side").as_int();
    invalid_measurements_are_free_space_ = this->get_parameter("invalid_measurements_are_free_space").as_bool();
    unseen_is_freespace_ = this->get_parameter("unseen_is_freespace").as_bool();
    use_scan_header_stamp_for_tfs_ = this->get_parameter("use_scan_header_stamp_for_tfs").as_bool();
    shift_threshold_    = this->get_parameter("shift_threshold").as_double();
    reliable_inf_range_ = this->get_parameter("reliable_inf_range").as_double();
    cluster_dist_euclid_    = this->get_parameter("cluster_dist_euclid").as_double();
    min_points_per_cluster_ = this->get_parameter("min_points_per_cluster").as_int();

    // Re-subscribe with the actual scan topic (constructor already used "scan")
    // For simplicity, we use fixed topic names since ROS2 remapping handles this at launch
    (void)scan_topic;  // resolved via node remapping / launch

    // Initialize map (log-odds)
    l0_    = logit(UNKNOWN);
    l_min_ = logit(MIN_PROB);
    l_max_ = logit(MAX_PROB);
    l_.resize(width_ * width_);
    for (int i = 0; i < width_; i++) {
      for (int j = 0; j < width_; j++) {
        l_[i + width_ * j] = unseen_is_freespace_ ? l_min_ : l0_;
      }
    }

    sync_.registerCallback(
      std::bind(&OccupancyGridMapping::laserAndLegCallback, this, _1, _2));

    map_pub_     = this->create_publisher<nav_msgs::msg::OccupancyGrid>(local_map_topic, 10);
    markers_pub_ = this->create_publisher<visualization_msgs::msg::Marker>("visualization_marker", 20);

    tf_buffer_   = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
  }


private:
  static constexpr double ALPHA      = 0.2;
  static constexpr double BETA       = 0.1;
  static constexpr double OBSTACLE   = 0.7;
  static constexpr double FREE_SPACE = 0.4;
  static constexpr double UNKNOWN    = 0.5;
  static constexpr double MIN_PROB   = 0.001;
  static constexpr double MAX_PROB   = 1.0 - 0.001;

  std::string fixed_frame_;
  std::string base_frame_;

  message_filters::Subscriber<sensor_msgs::msg::LaserScan> scan_sub_;
  message_filters::Subscriber<leg_tracker::msg::LegArray> non_leg_clusters_sub_;
  message_filters::TimeSynchronizer<sensor_msgs::msg::LaserScan, leg_tracker::msg::LegArray> sync_;

  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr markers_pub_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  double l0_;
  std::vector<double> l_;
  double l_min_;
  double l_max_;

  double resolution_;
  int width_;

  bool grid_centre_pos_found_;
  double grid_centre_pos_x_{0.0};
  double grid_centre_pos_y_{0.0};
  double shift_threshold_;

  bool invalid_measurements_are_free_space_;
  double reliable_inf_range_;
  bool use_scan_header_stamp_for_tfs_;
  bool unseen_is_freespace_;

  double cluster_dist_euclid_;
  int min_points_per_cluster_;


  /**
  * @brief Coordinated callback for both laser scan message and a non_leg_clusters message
  */
  void laserAndLegCallback(
    const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan_msg,
    const leg_tracker::msg::LegArray::ConstSharedPtr & non_leg_clusters)
  {
    bool transform_available;

    if (use_scan_header_stamp_for_tfs_) {
      try {
        tf_buffer_->lookupTransform(
          fixed_frame_, scan_msg->header.frame_id,
          tf2_ros::fromMsg(scan_msg->header.stamp),
          tf2::durationFromSec(1.0));
        transform_available = true;
      } catch (tf2::TransformException & ex) {
        RCLCPP_INFO(this->get_logger(), "Local map: No tf available: %s", ex.what());
        transform_available = false;
      }
    } else {
      transform_available = tf_buffer_->canTransform(
        fixed_frame_, scan_msg->header.frame_id, tf2::TimePointZero);
    }

    if (!transform_available) {
      return;
    }

    // Transform tracked legs back into the laser frame
    std::vector<std::pair<double, double>> non_legs;
    for (const auto & leg : non_leg_clusters->legs) {
      geometry_msgs::msg::PointStamped ps_in, ps_out;
      ps_in.header.frame_id = fixed_frame_;
      if (use_scan_header_stamp_for_tfs_) {
        ps_in.header.stamp = scan_msg->header.stamp;
      } else {
        ps_in.header.stamp = rclcpp::Time(0, 0, this->get_clock()->get_clock_type());
      }
      ps_in.point.x = leg.position.x;
      ps_in.point.y = leg.position.y;
      ps_in.point.z = 0.0;
      try {
        tf_buffer_->transform(ps_in, ps_out, scan_msg->header.frame_id);
        non_legs.push_back({ps_out.point.x, ps_out.point.y});
      } catch (tf2::TransformException & ex) {
        RCLCPP_ERROR(this->get_logger(), "Local map tf error: %s", ex.what());
      }
    }

    // Determine which scan samples correspond to humans
    std::vector<bool> is_sample_human(scan_msg->ranges.size(), false);
    sensor_msgs::msg::LaserScan scan = *scan_msg;
    laser_processor::ScanProcessor processor(scan);
    processor.splitConnected(cluster_dist_euclid_);
    processor.removeLessThan(min_points_per_cluster_);

    for (auto c_iter = processor.getClusters().begin();
      c_iter != processor.getClusters().end(); ++c_iter)
    {
      bool is_cluster_human = true;
      tf2::Vector3 c_pos = (*c_iter)->getPosition();

      for (auto non_leg = non_legs.begin(); non_leg != non_legs.end(); ++non_leg) {
        double dist = sqrt(
          pow(c_pos.x() - non_leg->first, 2) + pow(c_pos.y() - non_leg->second, 2));
        if (dist < 0.1) {
          non_legs.erase(non_leg);
          is_cluster_human = false;
          break;
        }
      }

      for (auto s_iter = (*c_iter)->begin(); s_iter != (*c_iter)->end(); ++s_iter) {
        is_sample_human[(*s_iter)->index] = is_cluster_human;
      }
    }

    // Get the pose of the laser in the fixed frame
    geometry_msgs::msg::PoseStamped init_pose, laser_pose_fixed_frame;
    init_pose.header.frame_id = scan.header.frame_id;
    if (use_scan_header_stamp_for_tfs_) {
      init_pose.header.stamp = scan_msg->header.stamp;
    } else {
      init_pose.header.stamp = rclcpp::Time(0, 0, this->get_clock()->get_clock_type());
    }
    init_pose.pose.orientation.w = 1.0;  // yaw = 0

    bool transform_successful;
    try {
      tf_buffer_->transform(init_pose, laser_pose_fixed_frame, fixed_frame_);
      transform_successful = true;
    } catch (tf2::TransformException & ex) {
      RCLCPP_ERROR(this->get_logger(), "Local map tf error: %s", ex.what());
      transform_successful = false;
    }

    if (!transform_successful) {
      return;
    }

    double laser_x   = laser_pose_fixed_frame.pose.position.x;
    double laser_y   = laser_pose_fixed_frame.pose.position.y;
    double laser_yaw = tf2::getYaw(laser_pose_fixed_frame.pose.orientation);

    if (!grid_centre_pos_found_) {
      grid_centre_pos_found_ = true;
      grid_centre_pos_x_ = laser_x;
      grid_centre_pos_y_ = laser_y;
    }

    // Shift the local grid if the laser has moved far enough
    if (sqrt(pow(grid_centre_pos_x_ - laser_x, 2) + pow(grid_centre_pos_y_ - laser_y, 2)) > shift_threshold_) {
      int translate_x = -(int)round((grid_centre_pos_x_ - laser_x) / resolution_);
      int translate_y = -(int)round((grid_centre_pos_y_ - laser_y) / resolution_);

      std::vector<double> l_translated(width_ * width_);
      for (int i = 0; i < width_; i++) {
        for (int j = 0; j < width_; j++) {
          int ti = i + translate_x;
          int tj = j + translate_y;
          if (ti >= 0 && ti < width_ && tj >= 0 && tj < width_) {
            l_translated[i + width_ * j] = l_[ti + width_ * tj];
          } else {
            l_translated[i + width_ * j] = unseen_is_freespace_ ? l_min_ : l0_;
          }
        }
      }
      l_ = l_translated;
      grid_centre_pos_x_ = laser_x;
      grid_centre_pos_y_ = laser_y;
    }

    // Update the local occupancy grid with the new scan
    for (int i = 0; i < width_; i++) {
      for (int j = 0; j < width_; j++) {
        double m_update;

        double dist  = sqrt(
          pow(i * resolution_ + grid_centre_pos_x_ - (width_ / 2.0) * resolution_ - laser_x, 2.0) +
          pow(j * resolution_ + grid_centre_pos_y_ - (width_ / 2.0) * resolution_ - laser_y, 2.0));
        double angle = betweenPIandNegPI(
          atan2(j * resolution_ + grid_centre_pos_y_ - (width_ / 2.0) * resolution_ - laser_y,
                i * resolution_ + grid_centre_pos_x_ - (width_ / 2.0) * resolution_ - laser_x) - laser_yaw);
        bool is_human;

        if (angle > scan.angle_min - scan.angle_increment / 2.0 &&
          angle < scan.angle_max + scan.angle_increment / 2.0)
        {
          double closest_beam_angle = round(angle / scan.angle_increment) * scan.angle_increment;
          int idx_without_bounds_check =
            (int)round(angle / scan.angle_increment) + (int)scan.ranges.size() / 2;
          int closest_beam_idx = std::max(
            0, std::min(static_cast<int>(scan.ranges.size() - 1), idx_without_bounds_check));
          is_human = is_sample_human[closest_beam_idx];

          bool valid_measurement;
          float r = scan.ranges[closest_beam_idx];
          if (scan.range_min <= r && r <= scan.range_max) {
            valid_measurement = true;
          } else if (!std::isfinite(r) && r < 0) {
            valid_measurement = false;
          } else if (!std::isfinite(r) && r > 0) {
            valid_measurement = true;
          } else if (std::isnan(r)) {
            valid_measurement = false;
          } else {
            valid_measurement = false;
          }

          if (valid_measurement) {
            double dist_rel  = dist - r;
            double angle_rel = angle - closest_beam_angle;
            if (dist > scan.range_max ||
              dist > r + ALPHA / 2.0 ||
              fabs(angle_rel) > BETA / 2.0 ||
              (!std::isfinite(r) && dist > reliable_inf_range_))
            {
              m_update = UNKNOWN;
            } else if (r < scan.range_max && fabs(dist_rel) < ALPHA / 2.0 && !is_human) {
              m_update = OBSTACLE;
            } else {
              m_update = FREE_SPACE;
            }
          } else {
            m_update = invalid_measurements_are_free_space_ ? FREE_SPACE : UNKNOWN;
          }
        } else {
          m_update = UNKNOWN;
        }

        l_[i + width_ * j] = l_[i + width_ * j] + logit(m_update) - l0_;
        if (l_[i + width_ * j] < l_min_) {
          l_[i + width_ * j] = l_min_;
        } else if (l_[i + width_ * j] > l_max_) {
          l_[i + width_ * j] = l_max_;
        }
      }
    }

    // Publish occupancy grid
    nav_msgs::msg::OccupancyGrid m_msg;
    m_msg.header.stamp    = scan_msg->header.stamp;
    m_msg.header.frame_id = fixed_frame_;
    m_msg.info.resolution = resolution_;
    m_msg.info.width  = width_;
    m_msg.info.height = width_;
    m_msg.info.origin.position.x = grid_centre_pos_x_ - (width_ / 2.0) * resolution_;
    m_msg.info.origin.position.y = grid_centre_pos_y_ - (width_ / 2.0) * resolution_;
    for (int i = 0; i < width_; i++) {
      for (int j = 0; j < width_; j++) {
        m_msg.data.push_back(static_cast<int8_t>(inverseLogit(l_[width_ * i + j]) * 100));
      }
    }
    map_pub_->publish(m_msg);
  }


  double logit(double p) { return log(p / (1.0 - p)); }

  double inverseLogit(double p) { return exp(p) / (1.0 + exp(p)); }

  double betweenPIandNegPI(double angle_in)
  {
    double between_0_and_2PI = fmod(angle_in, 2 * M_PI);
    if (between_0_and_2PI < M_PI) {
      return between_0_and_2PI;
    } else {
      return between_0_and_2PI - 2 * M_PI;
    }
  }
};


int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OccupancyGridMapping>());
  rclcpp::shutdown();
  return 0;
}
