TURTLEBOT3 RED-BALL LEADER + HELTEC MICROMOUSE FOLLOWER
===================================================

This is code for a short, supervised demonstration using ROS 1 Noetic and
Arduino-ESP32. It is not hardware-validated autonomous navigation.

Known from your messages and sketch:
  - TurtleBot3 with a regular USB camera; ROS 1 Noetic.
  - Heltec WiFi Kit 32 / ESP32, four motor inputs: 13, 12, 25, 14.
  - The mouse has NO encoders in the supplied code.
  - The supplied example uses PWM 120, estimates 0.15 m/s, and uses 250 ms per
    90-degree turn. Those are calibration examples, not verified specifications.

Still unconfirmed: TurtleBot3 variant/footprint, camera model/topic/mount, motor
driver model, left/right wiring, actual motor speeds, and any additional mouse
sensors. This code assumes the existing four-input motor driver interface works.

What it does
------------
1. TurtleBot subscribes to USB images, /odom, and /scan.
2. It finds the largest roughly circular red image region, turns to centre it,
   and approaches slowly. Before the first detection it searches by rotating.
3. At arming, it maps odometry into a shared "mouse_start" coordinate system.
4. It sends its position/yaw AND a waypoint a configured path distance behind
   it to the mouse over UDP, at approximately 20 Hz.
5. The mouse turns toward that waypoint, drives forward, and stops near it.
   It reports its ESTIMATED position to the Pi at approximately 10 Hz.
6. The TurtleBot pauses if the estimated mouse position falls too far behind.

This follows a trailing point on the recent path, rather than chasing the
TurtleBot's current centre. It reduces corner cutting, but a point-chasing
controller does not guarantee that every wheel follows the same track.

Critical limitation
-------------------
The mouse integrates commanded motor time. It cannot see wheel slip, stalls,
motor imbalance, battery effects, or being picked up. Its reported pose is NOT
a position measurement. A perfect simulation cannot validate this assumption.
Expect errors to accumulate, especially during short turns. Use a short clear
route and a generous gap. Reliable sustained following needs feedback: e.g.
wheel encoders plus relative visual localization, or an overhead tracking camera
reporting both robots' measured poses. Sending the leader's position alone does
not tell the mouse its own actual position.

The USB camera provides no depth here. The ball stop threshold is apparent
diameter / image width, not metres. Other round red objects can be mistaken for
the ball. There is no obstacle avoidance planner or ball-position mapping.
The laser check simply stops the run. It can miss low objects and does not cover
the mouse; the mouse has no obstacle sensor in this implementation.

Files
-----
  turtlebot_ball_tail/       Catkin package for the TurtleBot/Pi
    scripts/ball_tail.py     ROS node, red detection, control, UDP communication
    scripts/tail_core.py     Frame conversion, breadcrumb target, packet parsing
    config/demo.yaml         Speeds, topics, stop distances, run limits
    launch/demo.launch       Launch file; starts DISARMED
  mouse_follower/            Arduino sketch folder; keep both files together
    mouse_follower.ino       WiFi, pins, PWM, calibration, firmware loop
    follower_core.h          Position estimate, target following, watchdog
  tests/                    Local geometry/controller checks and simulation

Do not run the old mouse_bridge.py alongside this package: both bind UDP 5005.
Disable the old evader, navigation, teleop, and any other /cmd_vel publisher.
This node publishes zero velocity even when disarmed. It must be the only
velocity controller, or be routed through an explicitly configured command mux.
There is no /evade/enable or "go" auto-arm in this version.

1. Configure and calibrate the mouse
-----------------------------------
Open mouse_follower/mouse_follower.ino in Arduino IDE with follower_core.h in
the same sketch directory. Select the actual Heltec WiFi Kit 32 board/revision
you own. The code provides the Arduino-ESP32 2.x channel PWM API and 3.x pin PWM
API branches. It has not been compiled against an installed ESP32 board package
in this workspace. GPIO12 remains a strapping pin, as noted in your original
sketch; if the motor board prevents booting, check that hardware connection.

Edit WIFI_SSID, WIFI_PASS, and PI_IP (the machine that will run ball_tail.py).
Both devices must be on the same reachable WiFi network, without client isolation.
UDP is bidirectional: Pi port 5005, mouse port 5006. Use DHCP reservations if possible.

Leave CALIBRATED=false for initial calibration. This disables all UDP following.
Open the serial monitor at 115200 baud. Commands are individual lowercase letters:

  f  Both wheels forward at SPEED for 500 ms, then stop.
  l  Left wheel backward, right wheel forward for 250 ms, then stop.
  s  Stop calibration motion immediately.

Verify directions first with wheels raised. M1 must be the LEFT motor, M2 RIGHT.
Swap motor pin pairs if needed; LEFT_SIGN and RIGHT_SIGN may individually be -1
to reverse a wheel. Positive yaw must physically turn counterclockwise.
Your original turn() routine had the opposite motor sign under its M1-left
assumption; this version uses left-backwards/right-forwards for positive yaw.

On the test floor, measure several short calibration moves:
  MPS = forward distance in metres / 0.5 seconds.
  MS_PER_90 = 250.0 * 90.0 / measured left-turn angle in degrees.
For example, a 60-degree turn in the 250 ms test means MS_PER_90=375.0.
Use the same SPEED for calibration and following; repeat after changing SPEED.
If left/right drift or turn asymmetry is large, fix/calibrate the drivetrain
before following. This open-loop controller cannot correct that drift itself.

Set CALIBRATED=true, upload again, then read the mouse's IP from Serial.
There are no serial movement commands in this normal mode. The robot waits
for the ROS reset/arm handshake. A WiFi failure never starts autonomous motion.

2. Install the ROS package
--------------------------
On the TurtleBot Pi (or the ROS computer controlling it), copy the
turtlebot_ball_tail folder into ~/catkin_ws/src/.

In a ROS Noetic shell:

  sudo apt-get install ros-noetic-cv-bridge ros-noetic-usb-cam python3-opencv python3-numpy
  cd ~/catkin_ws
  catkin_make
  source devel/setup.bash

Keep the TurtleBot3 base bringup and LDS laser driver running using your existing
working robot setup. If the ROS master is on a different machine, retain the
working ROS_MASTER_URI and ROS network settings. The camera and this node can
both run on the Pi; a remote ROS viewer is optional.

If your USB camera is not already publishing images, an example startup is:

  rosrun usb_cam usb_cam_node _video_device:=/dev/video0 _pixel_format:=yuyv _image_width:=640 _image_height:=480 _framerate:=15

/dev/video0 and yuyv are examples: use the device and format supported by your
camera. Do not launch a second driver if one already owns the camera.

Inspect the actual topics before launching:

  rostopic list
  rostopic hz /odom
  rostopic hz /scan
  rostopic hz /usb_cam/image_raw
  rostopic info /cmd_vel

The image input must be sensor_msgs/Image, not CompressedImage. Pass your raw
image topic to the launch file. /odom must be nav_msgs/Odometry and the command
topic geometry_msgs/Twist. Adjust odom_topic/cmd_vel_topic in demo.yaml if needed.

Mount the camera rigidly facing forward, image upright and not mirrored. Aim it
so the ball remains visible near the floor. The controller assumes image right
means the robot should turn right. The LaserScan zero angle must point forwards
in the base frame (the standard TurtleBot3 mounting); no extra scan TF lookup
is implemented.

3. Start, inspect, then arm
--------------------------
With both robots stationary, start the node (substitute the real mouse IP):

  roslaunch turtlebot_ball_tail demo.launch mouse_ip:=192.168.1.60 image_topic:=/usb_cam/image_raw start_gap:=0.45

The default topics /mouse/state and /mouse/pose are still published. /mouse/state
now contains the new telemetry protocol, not the previous random/state packets.
/mouse/pose is only published while its shared frame is established; it is the
mouse's open-loop estimate with an arrival timestamp, NOT localization in /odom.
No TF transform is broadcast by this demo.

Inspect the detector and status while DISARMED:

  rosrun rqt_image_view rqt_image_view
  rostopic echo /ball_tail/status
  rostopic echo /mouse/state

In rqt_image_view choose /ball_tail/debug_image. A green circle should consistently
outline the red ball. Test under the actual lighting; edit the HSV bounds in
on_image() if needed. Red crosses the ends of OpenCV's hue range, so two ranges
are combined. The detector selects the largest qualifying red region.

Set stop_diameter_ratio in demo.yaml using an image of the ball at your desired
standoff: measured ball diameter in pixels / image width in pixels. The default
0.25 means one quarter of image width; it does NOT mean 25 cm. Calibration is
specific to ball size, camera lens, mounting and framing. The scan may stop the
robot earlier if it sees the ball or another obstacle.

Measure start_gap between the two robots' kinematic centres (approximately the
midpoint between the drive wheels), NOT between bumpers. Start both parallel:

  mouse (0,0,0) ---- measured gap ---- TurtleBot (gap,0,0) ---> forward

Default: 0.45 m. Choose a larger gap if robot dimensions need it. Configure
min_separation and the firmware MIN_SEPARATION consistently; they must exceed
the combined body extents plus a margin. Scan distances are measured from the
laser and also need to fit the actual TurtleBot3 variant/footprint.

Arm only after placement and calibration:

  rosservice call /ball_tail/arm "{}"

Arming captures the current TurtleBot odometry and resets the mouse estimate to
zero using a new run session. Both stay stopped until the reset is acknowledged.
For this prototype the initial separation and requested trailing path distance
are the same start_gap parameter. There is no automatic initial localization.

Stop both robots:

  rosservice call /ball_tail/stop "{}"

After ANY stop, loss of tracking, or restart, manually reposition both robots
to the specified start formation before arming again. Every arm resets the frame.

4. Limits and fault behaviour
-----------------------------
Defaults: TurtleBot 0.05 m/s, at most 0.35 rad/s, 2 m travel, 45 seconds total,
20 seconds initial search. The mouse uses the calibrated fixed SPEED, turning
in place then driving rather than making uncalibrated variable-PWM curves.

The ROS node stops both robots and requires rearming on missing/stale camera,
odometry, telemetry or required scan; ball loss after first acquisition; ball
size threshold; near obstacle; estimated near-collision; odometry discontinuity;
mouse reboot/session loss; or run limit. The mouse independently stops and clears
its session if valid commands disappear for over 500 ms or WiFi disconnects.
Commands have boot/session IDs and sequence numbers; duplicate/reordered target
commands do not refresh the watchdog. Reset retries do not erase an active pose.
All timers for network watchdogs use elapsed local time, not synchronized clocks.

The mouse catch-up pause is based on its estimated pose. It cannot detect an
actual stalled mouse whose open-loop estimate says it moved. Both the distance
guard and waypoint follower inherit that limitation.

Verify the TurtleBot base's own command-velocity timeout with wheels raised:
kill the controller during a commanded motion and confirm the base stops.
A ROS process that has crashed cannot publish a stop; that needs the base's
independent watchdog. Also test mouse WiFi loss with wheels raised. Keep a
physical stop/power control reachable for the first floor tests.

The default requires /scan. A missing scan is a setup issue to resolve; setting
require_scan=false removes that obstacle stop entirely. There is no map, global
planner, recovery manoeuvre, cliff detection or emergency-stop circuit here.

5. Verification supplied with this package
-----------------------------------------
From the ball_tail_demo directory:

  python3 -m unittest discover -s tests -v
  g++ -std=c++11 -Wall -Wextra -Werror -pedantic tests/test_follower.cpp -o /tmp/test_follower
  /tmp/test_follower

Locally passed: 16 Python geometry/protocol/controller tests (ROS APIs mocked),
and compiled C++ controller checks for direction, timeout, reconnect/session
handling, packet ordering, invalid input, and an ideal-model straight-path run.
The simulated final lag error over a 1 m path was about 2.65 cm, consistent with
the 2.5 cm waypoint tolerance. This is a model result, not measured accuracy.

Not validated here: ROS/catkin runtime, real OpenCV camera detection, ESP32 board
compilation/upload, motor-driver electrical behaviour, or either physical robot.

Implementation references
-------------------------
OpenCV HSV colour thresholding:
https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
Espressif Arduino-ESP32 PWM API changes:
https://docs.espressif.com/projects/arduino-esp32/en/latest/migration_guides/2.x_to_3.0.html
TurtleBot3 operation documentation (select the ROS 1 / Noetic instructions):
https://emanual.robotis.com/docs/en/platform/turtlebot3/basic_operation/
