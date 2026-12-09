# evader: ENEE408I Group 5 evading robot (ROS 1 Noetic)

The catkin package for the TurtleBot3 Burger that sees an incoming ball, dodges it, and returns home.
The design is in `../../Evader_System_Outline.md`. **This covers milestones M0 to M5: the camera and LiDAR ball detectors, the tracker that fuses them, and the decision layer (`evader_brain`).** The decision layer covers threat assessment, the escape planner, the motion controller, the return home and LiDAR re-alignment. The calibration, measurement and simulation tools are here too. The shield hardware and its servo node (M6) come next; the brain already publishes when to deploy it.

## What's here

| Path | What it is |
|---|---|
| `scripts/camera_publisher.py` | Webcam → `/camera/image_raw` + `/camera/camera_info`. 320×240 at 30 fps MJPG, 1-frame buffer, optional v4l2 exposure controls |
| `scripts/ball_detector.py` | Red-ball detector, one per camera → `/evade/cam_det` (`evader/BallDetection` in `base_footprint`), with annotated `/front/debug_image`, `/back/debug_image` |
| `src/evader/vision.py` | Detection and 3D ranging logic, no ROS (so it's unit-testable) |
| `scripts/lidar_detector.py` | Learns the static room from the first scans, then reports new ball-sized objects → `/evade/lidar_det` (same message type, in `odom`) |
| `scripts/ball_tracker.py` | Kalman tracker fusing both detectors → `/evade/tracks` (`evader/BallTrackArray` in `odom`), plus rviz markers |
| `src/evader/lidar.py`, `src/evader/tracking.py` | Their logic, no ROS |
| `src/evader/geometry.py` | Transform helpers, no ROS |
| `msg/BallDetection.msg` | One ball measurement with covariance, from either sensor |
| `msg/BallTrack.msg`, `msg/BallTrackArray.msg` | Tracked ball: position, velocity, 4×4 covariance, `confirmed`, `moving` |
| `scripts/evader_brain.py` | The decision layer → `/cmd_vel`, `/evade/status`, `/evade/shield_cmd`. **Starts disarmed (dry run)** |
| `src/evader/brain.py` | State machine: INIT, IDLE/TRACKING, DODGING/DEFENDING, HOLDING, RETURNING, ALIGNING, FAULT, DISABLED |
| `src/evader/threat.py` | Will a ball come too close, and when? |
| `src/evader/planner.py` | Picks the dodge: simulates ~25 candidate moves against the predicted ball and the LiDAR obstacles |
| `src/evader/motion.py` | Robot dynamics model and the closed-loop controller (the same code is used for planning and driving) |
| `src/evader/icp.py` | Scan matching against the home scan, to undo odometry drift |
| `src/evader/sim.py` | Closed-loop simulator: room, ball, sensors and robot around the real tracker and brain |
| `msg/EvadeStatus.msg` | What the brain is thinking: state, threat, plan, clearances, home |
| `launch/camera.launch` | One camera: mount TF, webcam publisher and its ball detector, in its own namespace |
| `launch/perception.launch` | Front camera (back camera optional, `back:=true`), tracker (LiDAR ball detection optional). **The robot does not move** |
| `launch/evader.launch` | Everything: perception + `evader_brain` |
| `config/evader.yaml` | Every threshold, loaded into `/evade/...` |
| `config/camera_intrinsics.yaml` | **Placeholder.** Replace it with your calibration |
| `tools/hsv_tuner.py` | Trackbar HSV tuner (no ROS; runs on a laptop) |
| `tools/range_check.py` | Ball at taped distances → range error and `radius_bias_px` |
| `tools/measure_dynamics.py` | ROS 1 replacement for `test_move.py`. Logs `/odom` and reports top speed, turn rate, delay, acceleration, braking and dodge time |
| `tools/sim_dodge.py` | Simulated dodge success rate vs ball speed (no ROS). Use it to compare settings before trying them on the robot |
| `test/test_*.py` | 71 tests: synthetic images, ray-cast scans, simulated rolls, planner cases, closed-loop dodges |

### How the detector estimates range (there's no depth camera)

1. **Bearing** comes from the ball's center pixel.
2. **Range from size:** a sphere with known diameter D and apparent radius r px is at distance d = (D/2) / sin(atan(r/f)).
3. **Range from floor contact:** the ray through the ball's lowest pixel hits the floor right under the ball. This uses the camera's mounted height and tilt.
4. The two ranges are averaged, each weighted by how certain it is (inverse variance). If they disagree by more than 3σ, the detector keeps the more confident one and logs a warning, which usually means the ball diameter or the camera tilt is wrong.
5. The published covariance is long along the line of sight and narrow across it. The Kalman tracker will use it as R.

On synthetic frames the fused range is within about 5% from 0.5 m to 4 m. Real accuracy depends on steps 3–6 below.

### How the LiDAR detector works

1. For the first ~3 s (25 scans) it records everything it sees into a 5 cm grid in the `odom` frame. That's the **background**: walls, furniture, table legs. **Keep people and balls out of view during that time**, or relearn it with `rostopic pub -1 /evade/reset_background std_msgs/Empty`. If the robot moves while learning, it starts over.
2. Each new scan is compared with the background. Points in cells that were empty before are **foreground**. Because the grid is in `odom`, this keeps working while the robot dodges.
3. Neighbouring foreground beams are grouped. A group is kept only if its angular width and depth match a ball of the configured diameter at that distance, so large objects and walls are rejected.
4. The ball center is the closest point plus one radius, refined with a circle fit when there are 4 or more points.
5. Things that stay put become background too: a parked ball, a moved chair, or the flickering edge of a table leg. Each cell keeps a decaying hit score (`learn_decay`, `learn_score`). A rolling ball only hits each cell once or twice, so it never gets absorbed. The camera still sees a parked ball.
6. **Timing:** the driver stamps a scan when the rotation *ends*, so each beam is back-dated to when it was actually measured (`beam_timing: end`). The rotation period is measured from the scans; our robot's LiDAR runs at about 9 Hz.
7. **Turning:** at 2.4 rad/s the robot turns about 15° during one scan. Each beam is placed using the robot's pose interpolated between the first and last beam (de-skew). While the robot moves fast, the background gets one extra cell of padding, and nothing new is learned.
8. Returns closer than 0.22 m (`min_range`) are ignored, because they're usually the robot's own mounts.

In simulation with up to 3% range noise, it finds the ball 95–100% of the time out to 3.5 m, with center error from 0.5 to 8 cm and no false detections in an empty room.

### How the tracker works

- Every detection is converted to `odom` (using TF at its capture time) and fed to a constant-velocity Kalman filter. The state is `[x, y, vx, vy]`, and each sensor's measurement comes with its own covariance.
- A detection that doesn't fit an existing track starts a tentative one. **3 consistent hits within 0.7 s** confirm it, which takes about 0.1 s with the camera and 0.4 s with the LiDAR alone. One-off false detections never confirm.
- **Late measurements:** LiDAR detections arrive after newer camera frames have already been used. Each track keeps the last second of measurements and replays them in capture-time order. This gives exactly the same result as if everything had arrived on time (there's a test for it).
- `moving` is true only when the speed is above 0.15 m/s *and* clearly above its own uncertainty, so a static red object never counts.
- Simulated accuracy with pessimistic 3–5% camera noise: velocity error about 0.1 m/s RMS and confirmation within 0.15 s. The covariance stays conservative: it overstates the error rather than understating it, which is the safe side for threat decisions.

### How the brain decides

1. **Threat:** for every moving track it predicts the ball's path 5 s ahead and checks whether the ball comes within *robot radius + ball radius + 5 cm*. That radius is widened by 2σ of the *sideways* uncertainty of the prediction, up to 15 cm more. Sideways uncertainty decides whether the ball misses; along-track uncertainty only changes when it arrives. A threat seen in 2 consecutive cycles (0.1 s) triggers a dodge.
2. **Plan:** it simulates about 25 moves with the measured robot dynamics and the same controller that will drive them. The moves are straight forward/back by 0.25–0.65 m, turn 45° or 90° then drive, arcs, or just stopping. Each is checked every 50 ms against the ball's predicted position at that same moment and against the current LiDAR points. The end point must stay within 1 m of home. After the move ends, the robot is assumed to stay put while the ball is followed for 8 s, so backing straight away from a ball isn't mistaken for safe.
3. **Commit:** at the start the ball's direction is only known to a few degrees, which means about ±0.3 m at the robot. The robot is slow (0.19 m/s, about 1 rad/s), so reversing costs more than it gains. Once a dodge has a direction, the brain keeps going that way. It only reverses if it has moved less than 8 cm, every same-way move is predicted to make contact, and the alternative is fully safe. In simulation this mattered more than anything else.
4. **Defend:** if no move keeps the safety margins, the ball's speed estimate is confident, and contact is still predicted, it goes to DEFENDING. It publishes `/evade/shield_cmd true` and still makes its best escape.
5. **Hold and return:** it waits at the safe spot for at least 1 s, until no ball's path crosses the way home and the LiDAR shows the way clear. Then it drives back (in reverse if home is behind it) and turns to the home heading.
6. **Re-align:** at home it matches the current LiDAR scan against the one taken at startup. If it's more than 3 cm or 3° off, it corrects its idea of home and moves there. After about 10 cm of accumulated corrections it asks the LiDAR detector to relearn its background.
7. **Safety, always on:** forward/back motion stops if anything is within 5 cm of the robot in the travel direction. Stale odometry, scans or tracks put it in FAULT with zero velocity. If the brain crashes, it sends a stop. Ctrl+C sends a stop. When disarmed it never publishes `/cmd_vel`.

### Simulation results (`tools/sim_dodge.py`)

The real tracker and brain run against simulated sensors. Balls are rolled at the robot from 2.6–3.2 m, aimed within ±5 cm, using **our robot's measured speeds** (0.20 m/s, 2.4 rad/s). Figures are from 60 trials per speed (30 for "any direction"):

| Ball speed | 0.5 | 0.9 | 1.3 | 1.6 | 2.0 m/s |
|---|---|---|---|---|---|
| From the camera side (±25°) | 100% | 100% | 98% | 85% | 27% |
| From any direction | 100% | 90% | 50% | | |

The shield deploys on almost every ball the robot can't dodge.

- The robot comes home to within about 2 cm every time.
- A static ball never triggered a dodge, and a ball passing 0.9 m wide was ignored.
- Balls from straight ahead or behind are much harder. Only the 5 Hz LiDAR sees them, and a forward/back dodge doesn't get out of their path, so the robot has to turn at ~1 rad/s. This is why the outline recommends the sideways stance with the camera facing the ball's lane.

The simulated sensors are idealised: no lighting problems, missed detections or wheel slip. **Real success rates will be lower.** Use the tool to compare settings, not to promise numbers.

## Two cameras: front and back

The robot now uses **two identical webcams**, one looking forward and one looking backward, each with its own detector. Both feed `/evade/cam_det`, and the tracker fuses them into one track per ball. **LiDAR ball detection is off by default** (`lidar:=true` turns it back on). The LiDAR still runs: the brain uses it to stop before hitting something and to re-align at home. `use_scan:=false` ignores it completely, but then there are no obstacle checks.

**Find the two cameras.** Each webcam shows up as two `/dev/video` nodes; use the first of each pair:
```bash
v4l2-ctl --list-devices
ls -l /dev/v4l/by-path/
```
Identical webcams can swap numbers after a reboot. The `/dev/v4l/by-path/...-video-index0` names are tied to the USB port and never swap, so use those once you know which port is which. Then launch:
```bash
roslaunch evader perception.launch front_device:=/dev/v4l/by-path/<front port>-video-index0
```
The team now runs with **only the front camera**, which is the default. A rear camera can be added with `back:=true back_device:=/dev/v4l/by-path/<back port>-video-index0`. The defaults are `front_device:=0` (and `back_device:=2`). Check that each camera is the one you think: hold the ball in front of the robot and `rostopic echo /evade/cam_det/position` should show **positive x**. Behind the robot it should show negative x.

**Measure each mount** and pass it in: `front_x front_z front_pitch` and `back_x back_z back_pitch`. They're measured from `base_footprint`, the floor point under the wheel axle centre (x forward, z up). The back camera's x is negative.

**What two cameras can and can't see.** In simulation, with no LiDAR ball detection, 40 trials per speed:

| Ball comes from | 0.5 m/s | 0.9 m/s | 1.3 m/s |
|---|---|---|---|
| In front (±25°) | 98% | 95% | 80% |
| Behind (±25°) | 98% | 98% | 75% |
| The side | **0%** | **0%** | **0%** |
| Any direction | 35% | 35% | 28% |
| Any direction, front+back cameras **+ LiDAR** | 100% | 90% | 55% |

Two ~60° webcams cover about 120° of the 360° around the robot. Balls from the sides are never seen without the LiDAR. Wider-angle webcams, a third and fourth camera facing left and right, or LiDAR ball detection as a backup (`lidar:=true`) would close that gap.

**Losing sight while dodging.** To dodge a ball coming from the front or back, the robot turns. That points both cameras away from the ball. The brain keeps predicting a threatening ball it can no longer see until its path has gone past home (`ghost_duration`, `ghost_max`). It also keeps treating it as moving, so it doesn't drive home into the ball's path.

## Ball seeker: find the red ball and drive to it

A separate behaviour in the same package (`launch/seek.launch`, `scripts/ball_seeker.py`, logic in `src/evader/seeker.py`). **Only the front camera** decides where the ball is and whether it has been reached. The LiDAR is just a bumper:

1. **Search:** it spins in place to look around. If nothing turns up, it drives about 0.8 m toward open space it hasn't searched from yet, and spins again. It stays within 2 m of where it started (`seeker/area_radius`).
2. **Confirm:** it believes a detection only after the same spot is seen 3 times within 0.6 s, so stray red specks don't send it off.
3. **Approach:** it turns to face the ball, drives toward it and slows down near it. It **stops about 16 cm in front of the ball** (`seeker/target_distance` = 0.38 m centre to centre), facing it. At that distance the whole 22 cm ball still fits in the camera's view.
4. **Obstacles (LiDAR bumper):** it slows down for anything ahead and stops 12 cm before it. Nothing the LiDAR sees is ever ignored or taken for the ball. If something other than the ball is in the way, it sidesteps toward the open side and looks for the ball again. **The LiDAR only sees things taller than about 18 cm** (its scan height). Low boxes, chair feet and bags are invisible to it, so keep them out of the area.
5. **Lost / moved:** if the ball moves away (for more than 1 s), it follows. If it loses sight of the ball far away, it turns toward where the ball was last seen, then searches again.
6. **Arrival:** only when the **camera** sees the ball right in front of it (within 15°, in a frame less than 0.4 s old) at the stopping distance. If the camera loses the ball in the last few centimetres, it drives the rest on odometry and then **checks**. It looks for 1 s, backs up 20 cm if needed so the whole ball is in view, and only says "reached" if the camera sees the ball close. Otherwise it searches again. It **beeps** (the TurtleBot's built-in buzzer), logs `*** REACHED THE BALL: N cm in front of it ***`, sets `/seeker/arrived` to true, and stays there. The motor board stops sending odometry for ~2.5 s while it beeps; the seeker just holds still through that (`beep:=false` turns the beep off).
7. **Run `turtlebot3_robot.launch` only once.** A second copy makes ROS shut one of them down ("new node registered with same name"), and the robot loses odometry or the LiDAR.

**Fixes from the robot runs on 2026-12-09:**
- Earlier versions let the LiDAR "confirm" the ball. It took chair legs and boxes near the ball for the ball, "arrived" at them, and skipped them in its obstacle check, so it drove into them. Now the LiDAR never moves the ball estimate.
- The arrival beep freezes the motor board's odometry for ~2.5 s. The seeker holds still through that instead of resetting.
- It ignores other red blobs while it's chasing a ball. If a bogus detection drags the estimate off, it moves back to where the detections keep landing.
- Once it arrives, it only leaves if the camera sees the ball move away (for 1 s). If the camera stops seeing it for 3 s, it checks (backs up and looks), and searches again if the ball is gone. It beeps once per ball spot.

**Run it** (window 1: `roscore`, window 2: `roslaunch turtlebot3_bringup turtlebot3_robot.launch`):
```bash
roslaunch evader seek.launch front_device:=0
```
It starts moving **3 s after launch**. Pause or resume it from another window:
```bash
rostopic pub -1 /seeker/enable std_msgs/Bool false     # pause (true = resume)
rostopic echo /seeker/state                            # SEARCH_SPIN, SEARCH_MOVE, APPROACH, DETOUR, FINAL, CHECK, ARRIVED, LOST
rostopic echo /seeker/ball                             # where it thinks the ball is (robot frame)
```
**If it stops short of the ball or drives too close, the camera is misjudging distance** (it isn't calibrated yet). Check it: put the ball 0.5 m and 1.0 m in front of the camera, and compare with `rostopic echo -n 5 /evade/cam_det/range`. Calibrate the camera (bring-up steps 2 and 5), or adjust `seeker/target_distance` in `config/evader.yaml`. Don't go much below 0.36, or the ball no longer fits in the camera's view.

Ctrl+C always stops it. The launch defaults match the front camera as mounted on 2026-12-08 (on its side, turned ~8° left, tilted ~8° down). If you remount it upright and facing straight ahead, add `front_roll:=0 front_yaw:=0 front_pitch:=0.1`. `start_enabled:=false` starts it paused. `use_scan:=false` runs without the LiDAR, which means no obstacle avoidance.

**Simulation** (`test/test_seeker.py`, 10 noise seeds per case; the simulated camera can't see through obstacles): it reached the ball and stopped facing it 10/10 times for each of these:
- ball straight ahead: ~14 s
- ball behind it: ~14 s
- ball to the side: ~15 s
- ball behind a box: ~23 s
- ball beyond camera range: ~2 min of searching
- clutter (posts and legs) around the ball, with the detector missing 40% of frames. The old LiDAR-confirmed version "reached" a post 0.8 m from the ball here
- camera distance 30% off, 40% missed frames, bogus far detections, and a camera that can't see closer than 0.45 m

It never touched the ball or a wall. With no ball, or with the ball picked up during the approach, it never said "reached".

## Micromouse follows the TurtleBot

The TurtleBot seeks the ball with its front camera (above) and the micromouse follows it by **repeating its moves**. Code: `scripts/mouse_leader.py` (on the Pi), `src/evader/mouse_link.py` (logic, tested in `test/test_mouse_follow.py`), `firmware/mouse_follower/` (the mouse), `launch/seek_mouse.launch`, `config/mouse_follow.yaml`. This replaces the earlier `mouse_bridge.py`, `evader_minimouse 2/` and `ball_tail_demo 2/` versions. Don't run those at the same time, because they all use UDP port 5005.

**How it works.**
- 20 times a second, the TurtleBot reads its own odometry and sends the mouse two numbers over Wi-Fi (UDP): **how far it has driven** and **which way it is facing**.
- The mouse remembers which way the TurtleBot faced at each distance and does the same moves itself 0.45 m of driving later:
  - When it has driven 1.2 m, it faces the way the TurtleBot faced at 1.2 m.
  - It drives only until it is 0.45 m (of travel) behind the TurtleBot, so it moves when the TurtleBot moves and stops when it stops.
  - A spin in place by the TurtleBot is replayed as a spin in place at the same spot, so the mouse turns where the TurtleBot turned and stays on its track.
  - It never reverses. If the TurtleBot backs up, the mouse waits until it has driven forward again.
- The TurtleBot keeps the pair together:
  - It slows down when the mouse is more than 8 cm behind, and waits at 25 cm.
  - It waits whenever it hasn't heard from the mouse for 0.5 s, for example on a hotspot hiccup. Both continue when packets come back.
  - After 5 s of silence the run ends, and both robots stop.
  - It never backs up to within 30 cm of the mouse.
- The TurtleBot is capped at 0.12 m/s in this mode. Keep that below the mouse's top speed.

**The mouse doesn't measure its moves.** It has no encoders, so its distance and heading come from the wheel speeds it commands. It can't feel slip or a weak motor. In simulation, with the wheels matched to within 1%, it stays 0.35–0.47 m behind (target 0.45), even with 20% of packets lost. At 3% mismatch it drifts to 0.57 m. At 7% it ends up over 1 m off within 20 s. **So the calibration below, especially the straight-line trim, is essential.**

**1. Mouse firmware** (Arduino IDE, board: Heltec WiFi Kit 32):
1. Copy `firmware/mouse_follower/wifi_secrets.example.h` to `wifi_secrets.h` in the same folder, and enter the hotspot name and password. It's git-ignored, so the password never goes to GitHub.
2. `PI_IP` in `mouse_follower.ino` is the TurtleBot's address, `172.20.10.6`.
3. Upload with `CALIBRATED = false`. Open Serial Monitor at 115200 and type letters with the mouse on the floor:
   - `a` / `b`: each wheel alone should drive forward. If one drives backward, set `LEFT_SIGN`/`RIGHT_SIGN` to -1. M1 must be the left wheel.
   - `1`: drives 1 s at `PWM_SLOW`. Measure the distance in metres and put it in `MPS_SLOW`.
   - `2`: drives 1 s at `PWM_FAST`. Measure into `MPS_FAST`. **If it curves**, lower the trim of the faster (outside) wheel, for example `RIGHT_TRIM = 0.97` if it curves left. Repeat until it drifts less than about 3 cm sideways.
   - `l`: spins 1 s. Put the degrees turned into `SPIN_DEG_PER_S`.
4. Set `CALIBRATED = true` and upload again. Serial should show `Connected. Mouse IP: 172.20.10.7`.

**2. Run** (on the Pi; window 1 `roscore`, window 2 `roslaunch turtlebot3_bringup turtlebot3_robot.launch`):
1. Put the mouse **0.45 m (centre to centre) straight behind** the TurtleBot, facing the same way, and switch it on.
2. Run:
```bash
roslaunch evader seek_mouse.launch                 # mouse_ip:=auto if the hotspot gave the mouse another IP
```
It arms itself as soon as it hears the mouse (`mouse acknowledged the start; following`), and the TurtleBot starts seeking 3 s after launch.
```bash
rostopic echo /mouse_follow/status                     # FOLLOWING / WAITING: ... / STOPPED: why
rostopic echo /mouse_follow/separation                 # distance between them along the track (m)
rostopic pub -1 /mouse_follow/stop std_msgs/Empty      # stop both
rostopic pub -1 /mouse_follow/arm std_msgs/Empty       # new run (put them back in formation first)
```
If you measured a different starting distance, pass `gap:=0.5`. Other settings are in `config/mouse_follow.yaml`.

**Protocol** (ASCII over UDP; Pi port 5005, mouse port 5006):
- Pi to mouse: `reset,boot,session,gap`, then `move,boot,session,seq,s,h,v` (TurtleBot distance driven plus gap, heading relative to the start, speed), and `stop,boot`.
- Mouse to Pi, 20 Hz: `mouse,boot,tseq,session,ack,s,x,y,yaw,state` (its own distance, dead-reckoned pose, state).
- A random boot id and session id stop stale packets from a previous run, or a rebooted mouse, from moving anything.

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

**1. Cameras work**
```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext      # confirm MJPG 320x240 @ 30 fps exists
roslaunch evader perception.launch front_device:=0
```
For each camera, look for `camera: ... fps (320x240)` and `ball_detector[front]: ...` / `ball_detector[back]: ...` lines in the log. If the fps is low in a dim room, auto-exposure is lengthening the frames. Fix exposure with, for example,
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

**4. Measure the ball and the camera mounts.** Set `ball/diameter` in `evader.yaml`. Measure each camera lens position from `base_footprint` (the floor point under the middle of the wheel axle; x forward, y left, z up) and its downward tilt. Pass them as launch args:
```bash
roslaunch evader perception.launch front_x:=0.06 front_z:=0.20 front_pitch:=0.10 back_x:=-0.09 back_z:=0.20 back_pitch:=0.10
```
Check: a ball in front of the robot gives **positive x** in `rostopic echo /evade/cam_det/position`, and a ball behind gives negative x.

**5. Calibrate ranging.** Put the ball at 3 or more taped distances between 0.5 and 3.5 m:
```bash
rosrun evader range_check.py
```
Set the printed `radius_bias_px` in `evader.yaml`. If it warns that the scale k is far from 1, redo step 2 or re-measure the ball first.
**Done when:** the fused range is within ±10% from 0.5 to 3 m (milestone M1).

**6. Check that the LiDAR sees the ball.** The LiDAR detector needs the `odom → base_scan` transform. `perception.launch` publishes the Burger's fixed LiDAR position itself (`scan_tf`), so no URDF or `xacro` is needed. If you also run `turtlebot3_remote.launch` (robot_state_publisher) anywhere, pass `scan_tf:=false`, or `base_scan` will have two parents. If the log says `no TF odom <- base_scan`, `turtlebot3_robot.launch` probably isn't running (it provides `odom`). Start perception with the area clear, then roll or place the ball 0.5–3 m away:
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
It prints a table and saves `~/evader_logs/dynamics_*.yaml`. Commit that file, then pass it to the brain with `dynamics_file:=...` (step 9) or copy the numbers into the `robot:` section of `evader.yaml`. The 100% angular test also answers the open question of whether the 6.3 s full rotation was measured at the maximum command. Re-run `python3 tools/sim_dodge.py --dynamics <that file>` afterwards to see what the real numbers mean for dodge rates.

**9. Dry run.** Start everything. The robot starts **disarmed**: it detects, tracks and plans, but never drives.
```bash
roslaunch evader evader.launch front_device:=0
rostopic echo /evade/status          # on the laptop
```
Keep the area clear and the robot still for the first ~2 s while it learns the LiDAR background and captures home. Roll balls at it. The log should say `[dry run] would dodge: back_0.35 ...`, and in rviz MarkerArray `/evade/plan_markers` shows the planned path and safe spot. Also check that a ball rolled well past the robot, or a red object sitting still, does **not** produce a plan. On the Pi, watch for `control step took ... ms` warnings. The design budget is 50 ms per step.

**10. Armed.** Clear about 1 m around the robot, keep a hand near the keyboard, and arm it:
```bash
rostopic pub -1 /evade/enable std_msgs/Bool true      # disarm: ... false   (Ctrl+C on the launch also stops it)
```
Start with slow rolls (0.3–0.5 m/s) from the camera side and increase the speed. Each cycle should go `DODGING → HOLDING → RETURNING → ALIGNING → IDLE` and end within a few cm of the start. Record trials with `rosbag record /evade/status /evade/tracks /odom /scan` for the report's success-rate-vs-speed plot (milestone M7).

### Tuning the brain

| Symptom | Try |
|---|---|
| Dodges balls that would clearly miss | Lower `threat/margin` or `threat/max_inflation` |
| Reacts too late | Lower `brain/trigger_count` to 1. Check the camera fps and the tracker confirmation time |
| Hesitates or switches direction | Raise `brain/commit_tolerance`. Lower `brain/reverse_window` |
| Bumps furniture while dodging | Raise `planner/obstacle_margin` |
| Wanders too far | Lower `planner/leash` or remove the 0.65 entry from `planner/drive_distances` |
| Never comes home (`waiting: ...` in the log) | The way home looks blocked: check `/evade/plan_markers` and the LiDAR. Lower `brain/clear_margin` |
| Home drifts over many cycles | Make sure `brain/icp_enabled` is true and there are walls within ~3 m for the scan matching |

| Phantom LiDAR tracks (`track N confirmed ... from lidar` with no ball around) | Restart with the area clear for 3 s. Raise `lidar_detector/background_dilate` to 2. Lower `learn_score`. Raise `brain/lidar_only_min_age` |
| `control step took ... ms` warnings | Normal right after startup. If frequent, lower `planner/ball_horizon` or remove candidates (`planner/drive_distances`, `arc_durations`) |

Always re-run `python3 tools/sim_dodge.py --set group.key=value` with a change before trying it on the robot.

**First real run (2026-12-04):** the full loop worked: dodge, hold, return, and ICP re-alignment within 1–2 cm. The run exposed LiDAR phantoms (9 Hz LiDAR, smear while turning, flickering furniture), Pi planning spikes up to 280 ms, and an uncalibrated camera. The first two are fixed in code. The camera needs bring-up steps 2–5.

## Topics

| Topic | Type | Notes |
|---|---|---|
| `/camera/image_raw`, `/camera/camera_info` | sensor_msgs | Stamped at capture |
| `/evade/cam_det` | evader/BallDetection | Ball center in `base_footprint`, with covariance; stamp = image time |
| `/front/camera/image_raw`, `/back/camera/image_raw` | sensor_msgs/Image | Each camera's frames |
| `/front/debug_image`, `/back/debug_image` | sensor_msgs/Image | Annotated view, 15 Hz, only while subscribed |
| `/scan` | sensor_msgs/LaserScan | From turtlebot3_robot.launch |
| `/evade/lidar_det` | evader/BallDetection | Ball center in `odom`; stamp = when that beam was measured |
| `/evade/lidar_background` | nav_msgs/OccupancyGrid | Latched; the learned static room |
| `/evade/lidar_markers`, `/evade/track_markers` | visualization_msgs/MarkerArray | Only while subscribed |
| `/evade/reset_background` | std_msgs/Empty | Publish to relearn the room |
| `/evade/tracks` | evader/BallTrackArray | Confirmed tracks in `odom`, predicted to "now", at 30 Hz. The brain's input |
| `/evade/enable` | std_msgs/Bool | Arm (`true`) or disarm (`false`) the brain |
| `/cmd_vel` | geometry_msgs/Twist | From the brain at 20 Hz, **only while armed** |
| `/evade/status` | evader/EvadeStatus | Every cycle: state, threat, plan, clearances, home, command |
| `/evade/state` | std_msgs/String | Latched, on change |
| `/evade/shield_cmd` | std_msgs/Bool | Latched: deploy (`true`) or retract the deflector. For the M6 servo node |
| `/evade/plan_markers` | visualization_msgs/MarkerArray | Planned path, safe spot, home, state text (only while subscribed) |

## Tests (laptop, no ROS needed)

```bash
pip install numpy opencv-python pyyaml
python3 evader/test/test_vision.py
python3 evader/test/test_lidar.py
python3 evader/test/test_tracker.py
python3 evader/test/test_planning.py
python3 evader/test/test_brain.py          # closed-loop dodges in the simulator, ~5 s
python3 evader/test/test_seeker.py         # ball seeker in the simulator, ~2 s
python3 evader/tools/sim_dodge.py --trials 10   # success-rate table, ~1 min
```
