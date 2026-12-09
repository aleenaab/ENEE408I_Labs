cmake_minimum_required(VERSION 3.0.2)
project(turtlebot_ball_tail)
find_package(catkin REQUIRED COMPONENTS rospy cv_bridge geometry_msgs nav_msgs sensor_msgs std_msgs std_srvs)
catkin_package()
catkin_install_python(PROGRAMS scripts/ball_tail.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
# Catkin's devel-space executable is a relay, so copy the helper beside it too.
configure_file(scripts/tail_core.py
  ${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}/tail_core.py COPYONLY)
install(FILES scripts/tail_core.py DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
