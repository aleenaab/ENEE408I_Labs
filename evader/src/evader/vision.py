"""Camera-side ball detection and 3D position estimation (OpenCV + numpy, no ROS).

Pipeline (one frame):
    detect_ball(bgr, params)                 -> BallCandidate in pixels
    estimate_position(candidate, camera, T)  -> BallEstimate in the robot frame

Range comes from two independent cues, fused by inverse variance:
  * size:   the ball's known diameter vs. its apparent radius in pixels
  * ground: the ray through the ball's lowest pixel hits the floor at the
            contact point (only valid for a ball rolling on the floor)
Bearing always comes from the ball's centre pixel.
"""
import math
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class DetectorParams:
    hsv_ranges: List[List[int]] = field(default_factory=lambda: [
        [0, 100, 70, 10, 255, 255],
        [170, 100, 70, 179, 255, 255],
    ])
    blur_ksize: int = 5
    morph_ksize: int = 5
    min_area_px: float = 30.0
    min_fill_ratio: float = 0.45
    min_circularity: float = 0.40
    roi_top_fraction: float = 0.0
    # A red blob bigger than this fraction of the image that fails the shape test is a ball right
    # in front of the lens (cut off by the frame edges). Smaller blobs inside it are pieces of that
    # same ball (split by its grooves or highlights), not a small far-away ball, so they are dropped.
    big_blob_fraction: float = 0.08

    @classmethod
    def from_dict(cls, values):
        """Build from a (possibly partial) dict such as rospy.get_param('/evade/camera_detector')."""
        known = {k: v for k, v in (values or {}).items() if k in cls.__dataclass_fields__}
        params = cls(**known)
        params.hsv_ranges = [[int(x) for x in row] for row in params.hsv_ranges]
        return params


@dataclass
class NoiseParams:
    pixel_sigma: float = 1.0
    radius_rel_sigma: float = 0.03
    bearing_sigma_deg: float = 0.5
    tilt_sigma_deg: float = 0.5
    max_range: float = 5.0
    # The mask edge (lens blur, Gaussian blur, inclusive HSV thresholds) makes the blob
    # ~1 px wider than the true silhouette. That constant offset matters at long range
    # (1 px of a 10 px radius = 10% range error), so it is subtracted before ranging.
    # Calibrate it with tools/range_check.py.
    radius_bias_px: float = 1.0

    @classmethod
    def from_dict(cls, values):
        known = {k: float(v) for k, v in (values or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #
class PinholeCamera:
    """Intrinsics + distortion; converts pixels to rays in the optical frame."""

    def __init__(self, fx, fy, cx, cy, width, height, dist=None, calibrated=True):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=float).ravel()
        self.calibrated = calibrated
        self.k = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        self._has_dist = bool(np.any(np.abs(self.dist) > 1e-9))

    @property
    def f(self):
        return 0.5 * (self.fx + self.fy)

    @classmethod
    def from_fov(cls, width, height, hfov_deg):
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(fx, fx, width / 2.0, height / 2.0, width, height, calibrated=False)

    @classmethod
    def from_camera_info(cls, info):
        """From a sensor_msgs/CameraInfo (duck-typed)."""
        k = list(info.K)
        return cls(k[0], k[4], k[2], k[5], info.width, info.height, dist=list(info.D))

    def scaled_to(self, width, height):
        """Same camera at a different image resolution (calibration done at another size)."""
        if width == self.width and height == self.height:
            return self
        sx, sy = width / float(self.width), height / float(self.height)
        return PinholeCamera(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy,
                             width, height, self.dist, self.calibrated)

    def pixel_to_ray(self, u, v):
        """Ray (x, y, 1) in the optical frame (x right, y down, z forward) through pixel (u, v)."""
        if self._has_dist:
            pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
            xn, yn = cv2.undistortPoints(pts, self.k, self.dist)[0, 0]
        else:
            xn, yn = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        return np.array([xn, yn, 1.0])

    def project(self, point_optical):
        """Pixel of a 3D point in the optical frame (no distortion; used by tests/tools)."""
        x, y, z = point_optical
        return self.fx * x / z + self.cx, self.fy * y / z + self.cy


# --------------------------------------------------------------------------- #
# 2D detection
# --------------------------------------------------------------------------- #
@dataclass
class BallCandidate:
    u: float               # centre pixel (enclosing circle)
    v: float
    radius: float          # enclosing-circle radius (px)
    area: float            # contour area (px^2)
    fill_ratio: float      # area / (pi r^2)
    circularity: float     # 4 pi A / P^2
    touches_edge: bool     # circle is cut off by the image border -> size cue unreliable
    score: float


def _odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


def make_mask(bgr, params):
    """Binary mask of ball-coloured pixels."""
    img = bgr
    if params.blur_ksize and params.blur_ksize > 1:
        k = _odd(params.blur_ksize)
        img = cv2.GaussianBlur(img, (k, k), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = None
    for h_lo, s_lo, v_lo, h_hi, s_hi, v_hi in params.hsv_ranges:
        band = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
        mask = band if mask is None else cv2.bitwise_or(mask, band)
    if params.morph_ksize and params.morph_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(params.morph_ksize),) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if params.roi_top_fraction > 0.0:
        mask[: int(mask.shape[0] * params.roi_top_fraction), :] = 0
    return mask


def find_candidates(mask, params):
    """All ball-shaped blobs in the mask, best first."""
    height, width = mask.shape[:2]
    # [-2] works with both OpenCV 3 (3 return values) and 4+ (2 return values).
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    candidates = []
    big_rejected = []                       # bounding boxes of huge blobs that failed the shape test
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < params.min_area_px:
            continue
        (u, v), radius = cv2.minEnclosingCircle(contour)
        if radius < 1.0:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
        fill = area / (math.pi * radius * radius)
        if fill < params.min_fill_ratio or circularity < params.min_circularity:
            if area > params.big_blob_fraction * width * height:
                big_rejected.append(cv2.boundingRect(contour))
            continue
        touches = (u - radius < 1.0 or v - radius < 1.0
                   or u + radius > width - 2.0 or v + radius > height - 2.0)
        candidates.append(BallCandidate(
            u=float(u), v=float(v), radius=float(radius), area=float(area),
            fill_ratio=float(fill), circularity=float(circularity),
            touches_edge=bool(touches), score=float(area * fill),
        ))
    if big_rejected:
        margin = 10
        candidates = [c for c in candidates
                      if not any(x - margin <= c.u <= x + w + margin and y - margin <= c.v <= y + h + margin
                                 for x, y, w, h in big_rejected)]
    # Prefer blobs fully inside the frame: a whole round blob is far more likely to be the ball than
    # something large cut off by the edge (a red chair or bag at the side of the view).
    candidates.sort(key=lambda c: (not c.touches_edge, c.score), reverse=True)
    return candidates


def detect_ball(bgr, params):
    """Returns (best candidate or None, mask, all candidates)."""
    mask = make_mask(bgr, params)
    candidates = find_candidates(mask, params)
    return (candidates[0] if candidates else None), mask, candidates


# --------------------------------------------------------------------------- #
# 3D estimation
# --------------------------------------------------------------------------- #
@dataclass
class BallEstimate:
    position: np.ndarray        # (3,) ball centre in the target frame
    covariance: np.ndarray      # (3, 3)
    range: float                # fused horizontal range camera -> ball (m)
    range_sigma: float
    bearing: float              # atan2(y, x) of position in the target frame
    range_size: float = float("nan")
    range_ground: float = float("nan")
    cues_disagree: bool = False


def corrected_radius(cand, noise):
    """Apparent radius with the mask-edge bias removed (px)."""
    return max(cand.radius - noise.radius_bias_px, 0.5)


def _range_from_size(cand, camera, ball_radius, noise):
    """Euclidean distance camera -> ball centre from apparent size, and its sigma."""
    if cand.touches_edge:
        return None
    radius_px = corrected_radius(cand, noise)
    # A sphere of radius R at distance d subtends a half-angle asin(R/d);
    # its image radius is f*tan(that angle). Invert: d = R / sin(atan(r_px / f)).
    half_angle = math.atan(radius_px / camera.f)
    if half_angle <= 1e-6:
        return None
    dist = ball_radius / math.sin(half_angle)
    sigma_r_px = math.hypot(noise.pixel_sigma, noise.radius_rel_sigma * radius_px)
    sigma = dist * sigma_r_px / radius_px
    return dist, sigma


def _range_from_ground(cand, camera, t_target_optical, noise):
    """Floor point under the ball from the ray through its lowest pixel.

    For a camera above the ball's centre, the ray grazing the bottom of the
    silhouette hits the floor within ~r*phi/2 of the contact point (a few mm),
    so it is a good stand-in for the point directly under the ball centre.
    Returns (contact_xy, horizontal_range, sigma) or None.
    """
    rot, origin = t_target_optical[:3, :3], t_target_optical[:3, 3]
    if origin[2] <= 0.0:
        return None
    # The ball's lowest point is along "world down" as it appears in the image. For an upright
    # camera that is straight down the picture; for one mounted on its side it is sideways.
    down = rot.T @ np.array([0.0, 0.0, -1.0])            # world down in the optical frame
    d2 = np.array([down[0], down[1]])
    if np.hypot(*d2) < 1e-6:
        return None                                      # camera looks straight down
    d2 /= np.hypot(*d2)
    r = corrected_radius(cand, noise)
    u_bottom, v_bottom = cand.u + r * d2[0], cand.v + r * d2[1]
    if not (1.0 <= u_bottom <= camera.width - 2.0 and 1.0 <= v_bottom <= camera.height - 2.0):
        return None                                      # lowest point is outside the frame
    direction = rot @ camera.pixel_to_ray(u_bottom, v_bottom)
    if direction[2] >= -1e-6:
        return None                                  # ray does not point at the floor
    s = -origin[2] / direction[2]
    contact = origin + s * direction
    horiz = math.hypot(contact[0] - origin[0], contact[1] - origin[1])
    phi = math.atan2(-direction[2], math.hypot(direction[0], direction[1]))  # depression angle
    sigma_phi = math.hypot(noise.pixel_sigma / camera.f, math.radians(noise.tilt_sigma_deg))
    sigma = origin[2] / (math.sin(phi) ** 2) * sigma_phi
    return contact[:2], horiz, sigma


def estimate_position(cand, camera, t_target_optical, ball_diameter, noise, on_floor=True):
    """Ball centre (and covariance) in the target frame, or None if no cue is usable.

    t_target_optical: 4x4 transform from the camera optical frame to the target
    frame (e.g. base_footprint, whose z = 0 is the floor).
    """
    radius_m = 0.5 * ball_diameter
    rot, origin = t_target_optical[:3, :3], t_target_optical[:3, 3]

    centre_dir = rot @ camera.pixel_to_ray(cand.u, cand.v)
    centre_dir /= np.linalg.norm(centre_dir)
    horiz_norm = math.hypot(centre_dir[0], centre_dir[1])
    if horiz_norm < 1e-6:
        return None
    h = np.array([centre_dir[0], centre_dir[1]]) / horiz_norm   # horizontal bearing unit vector
    n = np.array([-h[1], h[0]])                                 # perpendicular

    estimates = []    # (horizontal range, sigma)
    range_size = range_ground = float("nan")

    size = _range_from_size(cand, camera, radius_m, noise)
    if size is not None:
        dist, sigma = size
        range_size = dist * horiz_norm
        estimates.append((range_size, sigma * horiz_norm))

    if on_floor:
        ground = _range_from_ground(cand, camera, t_target_optical, noise)
        if ground is not None:
            _, range_ground, sigma = ground
            estimates.append((range_ground, sigma))

    if not estimates:
        return None

    disagree = False
    if len(estimates) == 2:
        (r1, s1), (r2, s2) = estimates
        if abs(r1 - r2) > 3.0 * math.hypot(s1, s2):
            # Cues contradict (bad tilt calibration, partial occlusion, ball in the air):
            # keep only the more confident one rather than averaging two wrong-ish answers.
            disagree = True
            estimates = [min(estimates, key=lambda e: e[1])]

    weights = [1.0 / (s * s) for _, s in estimates]
    rng = sum(w * r for w, (r, _) in zip(weights, estimates)) / sum(weights)
    sigma_rng = math.sqrt(1.0 / sum(weights))
    if not (0.0 < rng <= noise.max_range):
        return None

    xy = origin[:2] + rng * h
    z = radius_m if on_floor else origin[2] + centre_dir[2] / horiz_norm * rng
    sigma_bearing = math.hypot(noise.pixel_sigma / camera.f, math.radians(noise.bearing_sigma_deg))
    sigma_tan = rng * sigma_bearing
    cov_xy = sigma_rng ** 2 * np.outer(h, h) + sigma_tan ** 2 * np.outer(n, n)
    cov = np.zeros((3, 3))
    cov[:2, :2] = cov_xy
    cov[2, 2] = 0.01 ** 2 if on_floor else sigma_rng ** 2

    position = np.array([xy[0], xy[1], z])
    return BallEstimate(
        position=position, covariance=cov, range=rng, range_sigma=sigma_rng,
        bearing=math.atan2(position[1], position[0]),
        range_size=range_size, range_ground=range_ground, cues_disagree=disagree,
    )


def expected_radius_px(distance, ball_radius, f):
    """Image radius (px) of a sphere at Euclidean distance `distance` from the camera."""
    return f * math.tan(math.asin(min(ball_radius / distance, 1.0)))


def fit_radius_model(distances, radii_px, ball_radius, f):
    """Fit measured radius = k * expected + bias from samples at known distances.

    Returns (k, bias). k should be ~1; if it is not, the focal length or the
    ball diameter is wrong. With a single distance only the bias is fitted (k = 1).
    """
    expected = np.array([expected_radius_px(d, ball_radius, f) for d in distances])
    measured = np.asarray(radii_px, dtype=float)
    if len(set(np.round(expected, 3))) < 2:
        return 1.0, float(np.mean(measured - expected))
    a = np.vstack([expected, np.ones_like(expected)]).T
    (k, bias), *_ = np.linalg.lstsq(a, measured, rcond=None)
    return float(k), float(bias)


# --------------------------------------------------------------------------- #
# Debug drawing
# --------------------------------------------------------------------------- #
def draw_overlay(bgr, cand, estimate, status_text="", others=()):
    """Annotate a frame in place: green = chosen ball, yellow = other candidates."""
    for other in others:
        cv2.circle(bgr, (int(other.u), int(other.v)), int(other.radius), (0, 255, 255), 1)
    if cand is not None:
        centre = (int(round(cand.u)), int(round(cand.v)))
        cv2.circle(bgr, centre, int(round(cand.radius)), (0, 255, 0), 2)
        cv2.circle(bgr, centre, 3, (255, 0, 0), -1)
        if estimate is not None:
            label = "%.2fm %+.0fdeg" % (estimate.range, math.degrees(estimate.bearing))
            cv2.putText(bgr, label, (centre[0] - 40, max(centre[1] - int(cand.radius) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    if status_text:
        cv2.putText(bgr, status_text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return bgr
