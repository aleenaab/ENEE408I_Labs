# evader: ENEE408I Group 5 evading robot (ROS 1 Noetic)

The catkin package for the TurtleBot3 Burger that sees an incoming ball, dodges it, and returns home.
The design is in `../../Evader_System_Outline.md`. **So far this covers milestones M0 to M3: package setup, the camera and LiDAR ball detectors, the tracker that fuses them, and the calibration and measurement tools.** The threat assessment, escape planner and state machine (`evader_brain`) come next.

## What's here

| Path | What it is |
|---|---|
| `scripts/camera_publisher.py` | Webcam → `/camera/image_raw` + `/camera/camera_info`. 320×240 at 30 fps MJPG, 1-frame buffer, optional v4l2 exposure controls |
| `scripts/ball_detector.py` | Red-ball detector → `/evade/cam_det` (`evader/BallDetection` in `base_footprint`), with annotated `/evade/debug_image` |
| `src/evader/vision.py` | Detection and 3D ranging logic, no ROS (so it's unit-testable) |
| `scripts/lidar_detector.py` | Learns the static room from the first scans, then reports new ball-sized objects → `/evade/lidar_det` (same message type, in `odom`) |
| `scripts/ball_tracker.py` | Kalman tracker fusing both detectors → `/evade/tracks` (`evader/BallTrackArray` in `odom`), plus rviz markers |
| `src/evader/lidar.py`, `src/evader/tracking.py` | Their logic, no ROS |
| `src/evader/geometry.py` | Transform helpers, no ROS |
| `msg/BallDetection.msg` | One ball measurement with covariance, from either sensor |
| `msg/BallTrack.msg`, `msg/BallTrackArray.msg` | Tracked ball: position, velocity, 4×4 covariance, `confirmed`, `moving` |
| `launch/perception.launch` | Camera, both detectors, tracker, camera-mount TF. **The robot does not move** |
| `config/evader.yaml` | Every threshold, loaded into `/evade/...` |
| `config/camera_intrinsics.yaml` | **Placeholder.** Replace it with your calibration |
| `tools/hsv_tuner.py` | Trackbar HSV tuner (no ROS; runs on a laptop) |
| `tools/range_check.py` | Ball at taped distances → range error and `radius_bias_px` |
| `tools/measure_dynamics.py` | ROS 1 replacement for `test_move.py`. Logs `/odom` and reports top speed, turn rate, delay, acceleration, braking and dodge time |
| `test/test_vision.py`, `test_lidar.py`, `test_tracker.py` | 41 unit tests on synthetic images, ray-cast scans and simulated rolls |

### How the detector estimates range (there's no depth camera)

1. **Bearing** comes from the ball's center pixel.
2. **Range from size:** a sphere with known diameter D and apparent radius r px is at distance d = (D/2) / sin(atan(r/f)).
3. **Range from floor contact:** the ray through the ball's lowest pixel hits the floor right under the ball. This uses the camera's mounted height and tilt.
4. The two ranges are averaged, each weighted by how certain it is (inverse variance). If they disagree by more than 3σ, the detector keeps the more confident one and logs a warning, which usually means the ball diameter or the camera tilt is wrong.
5. The published covariance is long along the line of sight and narrow across it. The Kalman tracker will use it as R.

On synthetic frames the fused range is within about 5% from 0.5 m to 4 m. Real accuracy depends on steps 3–6 below.

### How the LiDAR detector works

1. For the first ~2 s (10 scans) it records everything it sees into a 5 cm grid in the `odom` frame. That's the **background**: walls, furniture, table legs. **Keep people and balls out of view during that time**, or relearn it with `rostopic pub -1 /evade/reset_background std_msgs/Empty`. If the robot moves while learning, it starts over.
2. Each new scan is compared with the background. Points in cells that were empty before are **foreground**. Because the grid is in `odom`, this keeps working while the robot dodges.
3. Neighbouring foreground beams are grouped. A group is kept only if its angular width and depth match a ball of the configured diameter at that distance, so large objects and walls are rejected.
4. The ball center is the closest point plus one radius, refined with a circle fit when there are 4 or more points.
5. Anything that sits still for ~5 s becomes background too (a parked ball, a moved chair). The camera still sees it.
6. **Timing:** the LDS-01 driver stamps a scan when the 0.2 s rotation *ends*, so each beam is back-dated to when it was actually measured (`beam_timing: end`). Without this, a 1 m/s ball would be placed up to 20 cm off.

In simulation with up to 3% range noise, it finds the ball 95–100% of the time out to 3.5 m, with center error from 0.5 to 8 cm and no false detections in an empty room.

### How the tracker works

- Every detection is converted to `odom` (using TF at its capture time) and fed to a constant-velocity Kalman filter. The state is `[x, y, vx, vy]`, and each sensor's measurement comes with its own covariance.
- A detection that doesn't fit an existing track starts a tentative one. **3 consistent hits within 0.7 s** confirm it, which takes about 0.1 s with the camera and 0.4 s with the LiDAR alone. One-off false detections never confirm.
- **Late measurements:** LiDAR detections arrive after newer camera frames have already been used. Each track keeps the last second of measurements and replays them in capture-time order. This gives exactly the same result as if everything had arrived on time (there's a test for it).
- `moving` is true only when the speed is above 0.15 m/s *and* clearly above its own uncertainty, so a static red object never counts.
- Simulated accuracy with pessimistic 3–5% camera noise: velocity error about 0.1 m/s RMS and confirmation within 0.15 s. The covariance stays conservative: it overstates the error rather than understating it, which is the safe side for threat decisions.

## Install on the Pi (one time)

```bash
sudo apt install ros-noetic-cv-bridge ros-noetic-web-video-server v4l-utils python3-opencv python3-yaml
cd ~ && git clone https://github.com/aleenaab/ENEE408I_Labs.git      # or git pull if already cloned
ln -s ~/ENEE408I_Labs/evader ~/catkin_ws/src/evader
chmod +x ~/ENEE408I_Labs/evader/scripts/*.py ~/ENEE408I_Labs/evader/tools/*.py
cd ~/catkin_ws && catkin_make && source devel/setup.bash
```

If you copy files from Windows instead of using git, make sure they have LF line endings (`sed -i 's/\r$//' file.py`), or the `#!/usr/bin/env python3` line breaks.

## Bring-up checklist (do these in order)

**1. Camera works at 30 fps**
```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext      # confirm MJPG 320x240 @ 30 fps exists
roslaunch evader perception.launch bringup:=true web_video:=true
```
Look for `camera: 29.x fps (320x240)` and `ball_detector: ... ms/frame` in the log. If the fps is low in a dim room, auto-exposure is lengthening the frames. Fix exposure with, for example,
`v4l2_controls:="exposure_auto=1,exposure_absolute=80"`. Names vary by camera, so check `v4l2-ctl -d /dev/video0 --list-ctrls`.

**2. Calibrate the camera** (this replaces the guessed `f = 554`). Print a checkerboard and run this on the laptop:
```bash
rosrun camera_calibration cameracalibrator.py --size 8x6 --square 0.025 image:=/camera/image_raw camera:=/camera
```
`--size` counts **inner** corners and `--square` is in meters. Move the board until CALIBRATE lights up, then click CALIBRATE and SAVE. Extract `/tmp/calibrationdata.tar.gz` and copy `ost.yaml` over `config/camera_intrinsics.yaml`.

**3. Tune the red thresholds** in the real room, on the laptop:
```bash
python3 tools/hsv_tuner.py --url "http://ROBOT_IP:8080/stream?topic=/camera/image_raw&type=mjpeg"
```
Click the ball to print its HSV, then adjust the sliders until only the ball is white in the mask. Put other red things in view and make sure they're rejected. Press `s` and paste the result into `config/evader.yaml`.

**4. Measure the ball and the camera mount.** Set `ball/diameter` in `evader.yaml`. Measure the camera lens position from `base_footprint` (the floor point under the middle of the wheel axle; x forward, y left, z up) and its downward tilt. Pass them as launch args:
```bash
roslaunch evader perception.launch mount_x:=0.0 mount_y:=0.05 mount_z:=0.20 mount_yaw:=1.5708 mount_pitch:=0.10
```
For the sideways stance, `mount_yaw` = +1.5708 if the camera looks left and −1.5708 if it looks right. Check by putting the ball on the left of the robot: `rostopic echo /evade/cam_det` should show **positive y**.

**5. Calibrate ranging.** Put the ball at 3 or more taped distances between 0.5 and 3.5 m:
```bash
rosrun evader range_check.py
```
Set the printed `radius_bias_px` in `evader.yaml`. If it warns that the scale k is far from 1, redo step 2 or re-measure the ball first.
**Done when:** the fused range is within ±10% from 0.5 to 3 m (milestone M1).

**6. Check that the LiDAR sees the ball.** The LiDAR detector needs the `odom → base_scan` transform. `perception.launch` starts the TurtleBot's `robot_state_publisher` for it (`state_publisher:=false` turns that off). If the log says `no TF odom <- base_scan`, that part isn't running. Start perception with the area clear, then roll or place the ball 0.5–3 m away:
```bash
rostopic echo /evade/lidar_det/range
```
In rviz (fixed frame `odom`), add LaserScan `/scan`, Map `/evade/lidar_background` and MarkerArray `/evade/lidar_markers`. The ball should get a green disc, and anything rejected shows as gray points. If the ball is never detected, it's probably too short for the scan plane (it needs to be taller than about 0.18 m). If detections flicker, raise `gap_sigmas` or `depth_sigmas`.

**7. Check the tracker.** Add MarkerArray `/evade/track_markers` in rviz. Roll the ball past the robot: a sphere, a velocity arrow and a 3 s predicted path should follow it, turning orange when `moving`. In a terminal:
```bash
rostopic echo /evade/tracks/tracks[0]/speed
```
Compare the speed with a phone video of the ball crossing two tape lines 1 m apart.
- If LiDAR-only and camera-only positions of the same moving ball disagree systematically, adjust `scan_time_offset`.
- If the speed jitters too much, lower `tracker/accel_noise`. If the track is slow to notice a stop or bounce, raise it.

**Done when:** the speed is within ±15% of the video, and static red objects never show `moving: True` (milestone M3).

**8. Measure the robot's dynamics** to replace the Week 9 stopwatch numbers. Leave about 1 m of free space in front and behind:
```bash
rosrun evader measure_dynamics.py                                 # all tests (~2 min)
rosrun evader measure_dynamics.py _tests:=dodge _dodge_repeats:=5 # just the 0.25 m dodge
```
It prints a table and saves `~/evader_logs/dynamics_*.yaml`. Commit that file, because the escape planner will read `v_max`, `w_max`, `linear_delay`, `linear_accel` and `dodge_time` from it. The 100% angular test also answers the open question of whether the 6.3 s full rotation was measured at the maximum command.

## Topics (so far)

| Topic | Type | Notes |
|---|---|---|
| `/camera/image_raw`, `/camera/camera_info` | sensor_msgs | Stamped at capture |
| `/evade/cam_det` | evader/BallDetection | Ball center in `base_footprint`, with covariance; stamp = image time |
| `/evade/debug_image` | sensor_msgs/Image | About 5 Hz, only while subscribed. The old `camera_viewer.py` reads `/evade/detection_image`, so change its URL topic to `/evade/debug_image` |
| `/scan` | sensor_msgs/LaserScan | From turtlebot3_robot.launch |
| `/evade/lidar_det` | evader/BallDetection | Ball center in `odom`; stamp = when that beam was measured |
| `/evade/lidar_background` | nav_msgs/OccupancyGrid | Latched; the learned static room |
| `/evade/lidar_markers`, `/evade/track_markers` | visualization_msgs/MarkerArray | Only while subscribed |
| `/evade/reset_background` | std_msgs/Empty | Publish to relearn the room |
| `/evade/tracks` | evader/BallTrackArray | Confirmed tracks in `odom`, predicted to "now", at 30 Hz. **This is what the brain will consume** |

## Tests (laptop, no ROS needed)

```bash
pip install numpy opencv-python pyyaml
python3 evader/test/test_vision.py
python3 evader/test/test_lidar.py
python3 evader/test/test_tracker.py
```
