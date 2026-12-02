# One tracked ball, predicted to header.stamp.
# header.frame_id = odom (a fixed world frame, so the robot's own motion does not leak into the velocity)

uint8 SOURCE_CAMERA=1
uint8 SOURCE_LIDAR=2

Header header
uint32 id
bool confirmed                  # enough consistent hits to trust
bool moving                     # speed clearly above zero (see tracker/moving_speed)

geometry_msgs/Point position    # m (z = 0)
geometry_msgs/Vector3 velocity  # m/s (z = 0)
float64[16] covariance          # row-major 4x4 covariance of [px, py, vx, vy]

float32 speed                   # |velocity| (m/s)
float32 speed_sigma             # 1-sigma uncertainty of speed (m/s)
float32 age                     # s since the track started
float32 time_since_update       # s since the newest measurement used
uint32 hits                     # measurements used so far
uint8 sources                   # bitmask of SOURCE_* that have contributed
