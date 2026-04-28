cmake_minimum_required(VERSION 3.8)
project(leg_tracker)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)

find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)
find_package(OpenCV 4 REQUIRED)

# Generate custom messages
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Person.msg"
  "msg/PersonArray.msg"
  "msg/Leg.msg"
  "msg/LegArray.msg"
  "msg/TargetPose.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

# Get the typesupport target needed to link against generated messages
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

include_directories(include)

# ---------------------------------------------------------------------------
# detect_leg_clusters
# ---------------------------------------------------------------------------
add_executable(detect_leg_clusters
  src/detect_leg_clusters.cpp
  src/laser_processor.cpp
  src/cluster_features.cpp
)
ament_target_dependencies(detect_leg_clusters
  rclcpp sensor_msgs geometry_msgs visualization_msgs
  tf2 tf2_ros tf2_geometry_msgs
)
target_link_libraries(detect_leg_clusters
  ${OpenCV_LIBS}
  "${cpp_typesupport_target}"
)

# ---------------------------------------------------------------------------
# local_occupancy_grid_mapping
# ---------------------------------------------------------------------------
add_executable(local_occupancy_grid_mapping
  src/local_occupancy_grid_mapping.cpp
  src/laser_processor.cpp
)
ament_target_dependencies(local_occupancy_grid_mapping
  rclcpp sensor_msgs geometry_msgs nav_msgs visualization_msgs
  tf2 tf2_ros tf2_geometry_msgs message_filters
)
target_link_libraries(local_occupancy_grid_mapping
  "${cpp_typesupport_target}"
)

# ---------------------------------------------------------------------------
# extract_positive_training_clusters
# ---------------------------------------------------------------------------
add_executable(extract_positive_training_clusters
  src/extract_positive_training_clusters.cpp
  src/laser_processor.cpp
)
ament_target_dependencies(extract_positive_training_clusters
  rclcpp sensor_msgs geometry_msgs visualization_msgs
  tf2 tf2_ros
  rosbag2_cpp rosbag2_storage
)
target_link_libraries(extract_positive_training_clusters
  "${cpp_typesupport_target}"
)

# ---------------------------------------------------------------------------
# train_leg_detector
# ---------------------------------------------------------------------------
add_executable(train_leg_detector
  src/train_leg_detector.cpp
  src/laser_processor.cpp
  src/cluster_features.cpp
)
ament_target_dependencies(train_leg_detector
  rclcpp sensor_msgs geometry_msgs tf2
  rosbag2_cpp rosbag2_storage
)
target_link_libraries(train_leg_detector
  ${OpenCV_LIBS}
  "${cpp_typesupport_target}"
)

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS
  detect_leg_clusters
  local_occupancy_grid_mapping
  extract_positive_training_clusters
  train_leg_detector
  DESTINATION lib/${PROJECT_NAME}
)

# Install Python scripts
install(PROGRAMS
  scripts/joint_leg_tracker.py
  scripts/individual_leg_tracker.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install launch, config, urdf directories
install(DIRECTORY
  launch
  config
  urdf
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
