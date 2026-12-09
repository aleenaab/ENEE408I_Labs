cmake_minimum_required(VERSION 3.0.2)
project(evader)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  message_generation
)

# Installs the pure-Python logic in src/evader (must come before generate_messages).
catkin_python_setup()

add_message_files(
  FILES
  BallDetection.msg
  BallTrack.msg
  BallTrackArray.msg
  EvadeStatus.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  CATKIN_DEPENDS message_runtime rospy std_msgs geometry_msgs sensor_msgs
)

catkin_install_python(
  PROGRAMS
    scripts/camera_publisher.py
    scripts/ball_detector.py
    scripts/lidar_detector.py
    scripts/ball_tracker.py
    scripts/evader_brain.py
    scripts/mouse_follow_bridge.py
    scripts/ball_seeker.py
    tools/hsv_tuner.py
    tools/measure_dynamics.py
    tools/range_check.py
    tools/sim_dodge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
