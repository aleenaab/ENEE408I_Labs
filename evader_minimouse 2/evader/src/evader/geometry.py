"""Small rigid-transform helpers (numpy only, no tf dependency).

Conventions match ROS: quaternions are (x, y, z, w); Euler angles are
yaw-pitch-roll applied as Z then Y then X (same as static_transform_publisher).
A 4x4 matrix T_a_b maps points expressed in frame b into frame a.
"""
import math

import numpy as np


def wrap_angle(angle):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quat_to_matrix(x, y, z, w):
    """3x3 rotation matrix from a unit quaternion (x, y, z, w)."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ])


def euler_to_matrix(yaw, pitch, roll):
    """3x3 rotation for yaw (about z), then pitch (about new y), then roll (about new x)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def make_transform(rotation, translation):
    """4x4 homogeneous transform from a 3x3 rotation and a 3-vector translation."""
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


def transform_from_msg(transform):
    """4x4 matrix from a geometry_msgs/Transform (duck-typed, so no ROS import needed)."""
    q = transform.rotation
    p = transform.translation
    return make_transform(quat_to_matrix(q.x, q.y, q.z, q.w), [p.x, p.y, p.z])


def apply(t, point):
    """Transform a 3D point with a 4x4 matrix."""
    return t[:3, :3] @ np.asarray(point, dtype=float) + t[:3, 3]


# Rotation from a camera body frame (x forward, y left, z up) to the
# camera optical frame (x right, y down, z forward), as REP-103 defines it.
# static_transform_publisher args for camera_link -> camera_optical_frame: 0 0 0 -1.5708 0 -1.5708
R_LINK_OPTICAL = euler_to_matrix(-math.pi / 2.0, 0.0, -math.pi / 2.0)


def camera_mount_transform(x, y, z, yaw, pitch, roll=0.0):
    """T_base_optical for a camera mounted at (x, y, z) with body yaw/pitch/roll.

    Positive pitch tilts the camera DOWN (rotation about the left-pointing y axis).
    yaw = +pi/2 means the camera looks to the robot's left.
    """
    r_base_link = euler_to_matrix(yaw, pitch, roll)
    return make_transform(r_base_link @ R_LINK_OPTICAL, [x, y, z])
