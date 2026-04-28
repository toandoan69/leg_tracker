#include <rclcpp/rclcpp.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rclcpp/serialization.hpp>

// ROS messages
#include <sensor_msgs/msg/laser_scan.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

// Custom messages
#include <leg_tracker/laser_processor.h>
#include <leg_tracker/cluster_features.h>

#include <cmath>
#include <string>
#include <vector>

#define PI 3.14159265

/**
* @brief Extract positive training scan clusters from a rosbag 
*
* Reads in a rosbag, finds all scan clusters lying within user-specified bounding box (or alternatively min/max angles), 
* marks those clusters as positive examples and saves the result to a new rosbag
* Used to quickly get positive examples for training the leg detector. 
*/
class ExtractPositiveTrainingClusters
{
public:

  /**
  * @brief Constructor
  */
  ExtractPositiveTrainingClusters()
  {
    // Use a temporary node to read parameters
    auto node = rclcpp::Node::make_shared("extract_positive_training_clusters");

    // Required parameters
    node->declare_parameter<std::string>("load_bag_file", "");
    node->declare_parameter<std::string>("save_bag_file", "");
    node->declare_parameter<std::string>("scan_topic", "");
    node->declare_parameter<std::string>("laser_frame", "");
    node->declare_parameter<double>("cluster_dist_euclid", 0.13);
    node->declare_parameter<int>("min_points_per_cluster", 3);
    node->declare_parameter<double>("x_min", 0.0);
    node->declare_parameter<double>("x_max", 0.0);
    node->declare_parameter<double>("y_min", 0.0);
    node->declare_parameter<double>("y_max", 0.0);
    node->declare_parameter<double>("min_angle", 0.0);
    node->declare_parameter<double>("max_angle", 0.0);
    node->declare_parameter<double>("max_dist", 0.0);

    load_bag_file_ = node->get_parameter("load_bag_file").as_string();
    save_bag_file_ = node->get_parameter("save_bag_file").as_string();
    scan_topic_    = node->get_parameter("scan_topic").as_string();
    laser_frame_   = node->get_parameter("laser_frame").as_string();

    if (load_bag_file_.empty()) {
      RCLCPP_ERROR(node->get_logger(), "Couldn't get load_bag_file param");
    }
    if (save_bag_file_.empty()) {
      RCLCPP_ERROR(node->get_logger(), "Couldn't get save_bag_file param");
    }
    if (scan_topic_.empty()) {
      RCLCPP_ERROR(node->get_logger(), "Couldn't get scan_topic param");
    }
    if (laser_frame_.empty()) {
      RCLCPP_ERROR(node->get_logger(), "Couldn't get laser_frame param");
    }

    cluster_dist_euclid_    = node->get_parameter("cluster_dist_euclid").as_double();
    min_points_per_cluster_ = node->get_parameter("min_points_per_cluster").as_int();

    double x_min = node->get_parameter("x_min").as_double();
    double x_max = node->get_parameter("x_max").as_double();
    double y_min = node->get_parameter("y_min").as_double();
    double y_max = node->get_parameter("y_max").as_double();

    bool has_bbox = (x_min != 0.0 || x_max != 0.0 || y_min != 0.0 || y_max != 0.0);
    if (has_bbox) {
      use_bounding_box_ = true;
      x_min_ = x_min; x_max_ = x_max;
      y_min_ = y_min; y_max_ = y_max;
    } else {
      use_bounding_box_ = false;
      RCLCPP_INFO(node->get_logger(),
        "Couldn't get bounding box. Assuming min/max scan angle + max_dist instead.");
    }

    min_angle_ = node->get_parameter("min_angle").as_double();
    max_angle_ = node->get_parameter("max_angle").as_double();
    max_dist_  = node->get_parameter("max_dist").as_double();

    printf("\nROS parameters: \n");
    printf("cluster_dist_euclid:%.2fm \n", cluster_dist_euclid_);
    printf("min_points_per_cluster:%i \n", min_points_per_cluster_);
    printf("\n");
  }

  /**
  * @brief Extract the positive clusters and record their position with a leg_cluster_positions message
  */
  void extract()
  {
    // Open rosbag for reading
    rosbag2_cpp::Reader reader;
    rosbag2_storage::StorageOptions storage_options_load;
    storage_options_load.uri = load_bag_file_;
    reader.open(storage_options_load);

    // Open rosbag for writing
    rosbag2_cpp::Writer writer;
    rosbag2_storage::StorageOptions storage_options_save;
    storage_options_save.uri = save_bag_file_;
    writer.open(storage_options_save);

    // Create topics in the writer
    {
      rosbag2_storage::TopicMetadata tm;
      tm.serialization_format = "cdr";
      tm.name = "/leg_cluster_positions";
      tm.type = "geometry_msgs/msg/PoseArray";
      writer.create_topic(tm);
    }
    {
      rosbag2_storage::TopicMetadata tm;
      tm.serialization_format = "cdr";
      tm.name = "/training_scan";
      tm.type = "sensor_msgs/msg/LaserScan";
      writer.create_topic(tm);
    }
    {
      rosbag2_storage::TopicMetadata tm;
      tm.serialization_format = "cdr";
      tm.name = "/visualization_marker_array";
      tm.type = "visualization_msgs/msg/MarkerArray";
      writer.create_topic(tm);
    }

    rclcpp::Serialization<sensor_msgs::msg::LaserScan> scan_serializer;

    while (reader.has_next()) {
      auto bag_message = reader.read_next();

      if (bag_message->topic_name != scan_topic_) {
        continue;
      }

      rclcpp::SerializedMessage serialized_msg(*bag_message->serialized_data);
      sensor_msgs::msg::LaserScan scan;
      scan_serializer.deserialize_message(&serialized_msg, &scan);

      // Process scan
      laser_processor::ScanProcessor processor(scan);
      processor.splitConnected(cluster_dist_euclid_);
      processor.removeLessThan(min_points_per_cluster_);

      geometry_msgs::msg::PoseArray leg_cluster_positions;
      leg_cluster_positions.header.frame_id = laser_frame_;

      for (auto i = processor.getClusters().begin();
        i != processor.getClusters().end(); ++i)
      {
        tf2::Vector3 cluster_position = (*i)->getPosition();
        double x_pos    = cluster_position.x();
        double y_pos    = cluster_position.y();
        double angle    = atan2(y_pos, x_pos) * 180.0 / PI;
        double dist_abs = sqrt(x_pos * x_pos + y_pos * y_pos);

        bool in_bounding_box = use_bounding_box_ &&
          x_pos > x_min_ && x_pos < x_max_ && y_pos > y_min_ && y_pos < y_max_;
        bool in_arc = !use_bounding_box_ &&
          angle > min_angle_ && angle < max_angle_ && dist_abs < max_dist_;

        if (in_bounding_box || in_arc) {
          geometry_msgs::msg::Pose new_leg_cluster_position;
          new_leg_cluster_position.position.x = x_pos;
          new_leg_cluster_position.position.y = y_pos;
          leg_cluster_positions.poses.push_back(new_leg_cluster_position);
        }
      }

      if (!leg_cluster_positions.poses.empty()) {
        rclcpp::Time now(bag_message->time_stamp);

        writer.write(leg_cluster_positions, "/leg_cluster_positions", now);
        writer.write(scan, "/training_scan", now);

        visualization_msgs::msg::MarkerArray ma;
        for (size_t i = 0; i < leg_cluster_positions.poses.size(); i++) {
          visualization_msgs::msg::Marker m;
          m.header.frame_id = "laser_frame";
          m.ns   = "LEGS";
          m.id   = static_cast<int>(i);
          m.type = visualization_msgs::msg::Marker::SPHERE;
          m.pose.position.x = leg_cluster_positions.poses[i].position.x;
          m.pose.position.y = leg_cluster_positions.poses[i].position.y;
          m.pose.position.z = 0.1;
          m.scale.x = 0.2;
          m.scale.y = 0.2;
          m.scale.z = 0.2;
          m.color.a = 1.0;
          m.color.b = 0.0;
          m.color.r = 1.0;
          m.lifetime = rclcpp::Duration::from_seconds(0.2);
          ma.markers.push_back(m);
        }
        writer.write(ma, "/visualization_marker_array", now);
      }
    }
  }

private:
  std::string laser_frame_;
  std::string scan_topic_;

  std::string save_bag_file_;
  std::string load_bag_file_;

  double cluster_dist_euclid_;
  int min_points_per_cluster_;

  // to describe bounding box containing positive clusters
  bool use_bounding_box_{false};
  double x_min_{0.0};
  double x_max_{0.0};
  double y_min_{0.0};
  double y_max_{0.0};

  // to describe scan angles containing positive clusters
  double min_angle_{0.0};
  double max_angle_{0.0};
  double max_dist_{0.0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  ExtractPositiveTrainingClusters eptc;
  eptc.extract();
  printf("Finished successfully!\n");
  rclcpp::shutdown();
  return 0;
}

