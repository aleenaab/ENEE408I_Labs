# One ball measurement from a single sensor frame.
# header.stamp    = time the sensor captured the data (image or scan time, NOT publish time)
# header.frame_id = frame of `position` (normally base_footprint: x forward, y left, z up, origin on the floor)

uint8 SOURCE_CAMERA=0
uint8 SOURCE_LIDAR=1

Header header
uint8 source

geometry_msgs/Point position    # ball center (m)
float64[9] covariance           # row-major 3x3 covariance of position (m^2)

float32 range                   # fused horizontal distance sensor -> ball center (m)
float32 bearing                 # atan2(y, x) of position in header.frame_id (rad)

# Camera-only diagnostics (NaN when not available)
float32 range_size              # horizontal range from the ball's apparent size (m)
float32 range_ground            # horizontal range from the floor-contact ray (m)
float32 radius_px               # apparent radius in the image (px)
float32 score                   # detector confidence-ish score (higher is better)
