"""ROS-independent geometry and UDP validation. Distances: metres; angles: radians."""
import math
from collections import deque


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def mouse_frame(pose, origin, gap):
    """At arming, mouse=(0,0,0), TurtleBot=(gap,0,0)."""
    x, y, yaw = pose
    ox, oy, oyaw = origin
    dx, dy = x - ox, y - oy
    c, s = math.cos(oyaw), math.sin(oyaw)
    return gap + c * dx + s * dy, -s * dx + c * dy, wrap(yaw - oyaw)


class Trail:
    """Interpolate a target `gap` metres behind along the leader's recent path."""
    def __init__(self, gap):
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError("gap must be positive")
        self.gap = gap
        self.points = deque([(0.0, 0.0, 0.0), (gap, 0.0, gap)])

    def update(self, x, y):
        lx, ly, total = self.points[-1]
        distance = math.hypot(x - lx, y - ly)
        # Ignore sub-5mm odometry jitter, including rotations in place.
        if distance >= 0.005:
            total += distance
            self.points.append((x, y, total))
        target_s = total - self.gap
        while len(self.points) > 2 and self.points[1][2] <= target_s:
            self.points.popleft()
        a, b = self.points[0], self.points[1]
        f = max(0.0, min(1.0, (target_s - a[2]) / (b[2] - a[2])))
        return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])


def parse_mouse(data):
    """mouse,boot,telemetry_sequence,session,last_command_sequence,x,y,yaw"""
    fields = data.decode("ascii").strip().split(",")
    if len(fields) != 8 or fields[0] != "mouse":
        raise ValueError("wrong telemetry format")
    ints = [int(v) for v in fields[1:5]]
    pose = tuple(float(v) for v in fields[5:])
    if any(v < 0 or v > 0xffffffff for v in ints) or ints[0] == 0:
        raise ValueError("invalid counter")
    if not all(math.isfinite(v) for v in pose):
        raise ValueError("non-finite pose")
    if max(abs(pose[0]), abs(pose[1])) > 1000 or abs(pose[2]) > math.pi + 0.01:
        raise ValueError("pose out of bounds")
    return tuple(ints) + (pose,)


def ball_command(ball, max_v, max_w, stop_ratio):
    """ball=(normalised horizontal error, apparent diameter/image width)."""
    error, diameter = ball
    if diameter >= stop_ratio:
        return 0.0, 0.0
    w = max(-max_w, min(max_w, -0.8 * error))
    v = max_v * min(1.0, max(0.0, (stop_ratio - diameter) / (0.5 * stop_ratio)))
    if abs(error) > 0.25:
        v = 0.0
    return v, w
