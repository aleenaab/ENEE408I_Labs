"""Ball tracking: constant-velocity Kalman filter + multi-target track management (numpy, no ROS).

State, in the odom frame:  x = [px, py, vx, vy]
Measurements:              z = [px, py] from the camera (30 Hz) or the LiDAR (5 Hz), each with its own R

Two things make this more than a textbook KF:

1. Out-of-order measurements. Each detection is stamped with its capture time, but
   the LiDAR's arrive up to ~0.2 s late, after newer camera frames were already
   used. Each track keeps the last `history_window` seconds of measurements plus an
   "anchor" state from just before them; a late measurement is inserted in time
   order and the window is replayed. Results are identical to processing in order.

2. Several tracks. Detections that do not fit an existing track start a tentative
   track; it is confirmed after `confirm_hits` hits within `confirm_window` seconds.
   One-off false detections never confirm, and a static red object gets a track
   with ~zero speed (the threat stage ignores it).
"""
import bisect
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
SOURCE_CAMERA = 1
SOURCE_LIDAR = 2


@dataclass
class TrackerParams:
    accel_noise: float = 0.2          # q, white-acceleration spectral density (m^2/s^3); 0.1-0.5 works
    init_speed_sigma: float = 2.0     # m/s, velocity uncertainty of a new track
    min_meas_sigma: float = 0.01      # m, floor added to every measurement covariance
    gate: float = 13.8                # chi-square 2 dof (99.9 %) Mahalanobis gate
    confirm_hits: int = 3
    confirm_window: float = 0.7       # s (LiDAR-only needs 3 scans = 0.4 s, plus one missed scan)
    tentative_timeout: float = 0.45   # s without a hit before a tentative track is dropped (> 2 scans)
    confirmed_timeout: float = 0.8    # s without a hit before a confirmed track is dropped
    history_window: float = 1.0       # s of measurements kept for out-of-order replay
    max_tracks: int = 8
    merge_distance: float = 0.15      # m, duplicate tracks closer than this are merged
    moving_speed: float = 0.15        # m/s, a track is "moving" above this speed ...
    moving_sigmas: float = 1.5        # ... and when the speed is this many sigmas above zero
                                      # (sim: 1.5 lets LiDAR-only balls trigger in time with no false alarms
                                      #  from static balls; 1.0 caused false alarms)

    @classmethod
    def from_dict(cls, values):
        known = {}
        for key, value in (values or {}).items():
            if key in cls.__dataclass_fields__:
                known[key] = type(getattr(cls, key))(value)
        return cls(**known)


# --------------------------------------------------------------------------- #
# Kalman filter
# --------------------------------------------------------------------------- #
def transition(dt):
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    return f


def process_noise(dt, q):
    dt = abs(dt)
    a, b, c = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
    return q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])


class KalmanCV:
    def __init__(self, x, p, t, q):
        self.x = np.asarray(x, dtype=float).copy()
        self.p = np.asarray(p, dtype=float).copy()
        self.t = float(t)
        self.q = q

    def copy(self):
        return KalmanCV(self.x, self.p, self.t, self.q)

    def predicted(self, t):
        """(x, P) at time t without changing the filter. Works backwards too (P only grows)."""
        dt = t - self.t
        f = transition(dt)
        return f @ self.x, f @ self.p @ f.T + process_noise(dt, self.q)

    def predict(self, t):
        if t > self.t:
            self.x, self.p = self.predicted(t)
            self.t = t

    def update(self, z, r):
        """Standard KF update (Joseph form). Returns the normalised innovation squared."""
        y = np.asarray(z, dtype=float) - H @ self.x
        s = H @ self.p @ H.T + r
        s_inv = np.linalg.inv(s)
        k = self.p @ H.T @ s_inv
        self.x = self.x + k @ y
        i_kh = np.eye(4) - k @ H
        self.p = i_kh @ self.p @ i_kh.T + k @ r @ k.T
        return float(y @ s_inv @ y)


# --------------------------------------------------------------------------- #
# Tracks
# --------------------------------------------------------------------------- #
@dataclass
class Measurement:
    t: float                  # capture time (s)
    z: np.ndarray             # (2,) position in odom
    r: np.ndarray             # (2, 2) covariance in odom
    source: int = SOURCE_CAMERA

    def __lt__(self, other):  # for bisect
        return self.t < other.t


class Track:
    def __init__(self, track_id, meas, params):
        self.id = track_id
        self.params = params
        p0 = np.zeros((4, 4))
        p0[:2, :2] = meas.r
        p0[2, 2] = p0[3, 3] = params.init_speed_sigma ** 2
        # The anchor already contains the first measurement; history holds later ones.
        self.anchor = KalmanCV([meas.z[0], meas.z[1], 0.0, 0.0], p0, meas.t, params.accel_noise)
        self.kf = self.anchor.copy()
        self.history: List[Measurement] = []
        self.created = meas.t
        self.last_update = meas.t
        self.hits = 1
        self.sources = meas.source
        self.confirmed = params.confirm_hits <= 1
        self.last_nis = 0.0
        self.replays = 0
        self._seen = {(meas.source, round(meas.t, 6))}

    # -- association helpers ------------------------------------------------
    def mahalanobis2(self, meas):
        x, p = self.kf.predicted(meas.t)
        y = meas.z - H @ x
        s = H @ p @ H.T + meas.r
        return float(y @ np.linalg.solve(s, y))

    def has_measurement(self, meas):
        """True if this track already used a detection from the same sensor frame."""
        return (meas.source, round(meas.t, 6)) in self._seen

    # -- updates --------------------------------------------------------------
    def add(self, meas):
        if meas.t < self.anchor.t:
            return False                                  # older than everything we keep: drop
        self._seen.add((meas.source, round(meas.t, 6)))
        if meas.t >= self.kf.t:
            self.history.append(meas)
            self.kf.predict(meas.t)
            self.last_nis = self.kf.update(meas.z, meas.r)
        else:
            bisect.insort(self.history, meas)             # late arrival: replay in time order
            self.kf = self.anchor.copy()
            for m in self.history:
                self.kf.predict(m.t)
                self.kf.update(m.z, m.r)
            self.replays += 1
        self.hits += 1
        self.sources |= meas.source
        self.last_update = max(self.last_update, meas.t)
        if not self.confirmed and self.hits >= self.params.confirm_hits \
                and self.last_update - self.created <= self.params.confirm_window:
            self.confirmed = True
        self._trim()
        return True

    def _trim(self):
        """Fold measurements older than the history window into the anchor."""
        horizon = self.kf.t - self.params.history_window
        while self.history and self.history[0].t < horizon:
            m = self.history.pop(0)
            self.anchor.predict(m.t)
            self.anchor.update(m.z, m.r)
        if len(self._seen) > 200:
            self._seen = {k for k in self._seen if k[1] >= horizon}

    # -- outputs ---------------------------------------------------------------
    def state(self, t):
        """(x, P) predicted to time t (never moves the filter backwards)."""
        if t <= self.kf.t:
            return self.kf.x.copy(), self.kf.p.copy()
        return self.kf.predicted(t)

    def speed_stats(self, t):
        x, p = self.state(t)
        v = x[2:]
        speed = float(np.hypot(*v))
        if speed < 1e-9:
            sigma = math.sqrt(0.5 * (p[2, 2] + p[3, 3]))
        else:
            u = v / speed
            sigma = math.sqrt(max(float(u @ p[2:, 2:] @ u), 0.0))
        return speed, sigma

    def is_moving(self, t):
        speed, sigma = self.speed_stats(t)
        return speed > self.params.moving_speed and speed > self.params.moving_sigmas * sigma

    def predict_path(self, t, horizon, step):
        """Predicted positions (constant velocity) from t to t + horizon."""
        x, _ = self.state(t)
        times = np.arange(0.0, horizon + 1e-9, step)
        return np.stack([x[0] + x[2] * times, x[1] + x[3] * times], axis=1)


# --------------------------------------------------------------------------- #
# Multi-target tracker
# --------------------------------------------------------------------------- #
class MultiTracker:
    def __init__(self, params=None):
        self.params = params or TrackerParams()
        self.tracks: List[Track] = []
        self.next_id = 1
        self.dropped_late = 0

    def add_measurement(self, meas: Measurement) -> Optional[int]:
        """Associate (or start a track). Returns the track id used, or None."""
        p = self.params
        r = np.asarray(meas.r, dtype=float) + (p.min_meas_sigma ** 2) * np.eye(2)
        meas = Measurement(meas.t, np.asarray(meas.z, dtype=float), r, meas.source)

        best, best_key = None, None
        for track in self.tracks:
            if track.has_measurement(meas) or meas.t < track.anchor.t:
                continue
            d2 = track.mahalanobis2(meas)
            if d2 > p.gate:
                continue
            key = (not track.confirmed, d2)                # prefer confirmed tracks
            if best_key is None or key < best_key:
                best, best_key = track, key
        if best is not None:
            best.add(meas)
            return best.id
        if len(self.tracks) >= p.max_tracks:
            # Make room only by evicting a tentative track; never drop a confirmed one.
            tentative = [t for t in self.tracks if not t.confirmed]
            if not tentative:
                return None
            self.tracks.remove(min(tentative, key=lambda t: t.last_update))
        track = Track(self.next_id, meas, p)
        self.next_id += 1
        self.tracks.append(track)
        return track.id

    def prune(self, now):
        p = self.params
        keep = []
        for track in self.tracks:
            idle = now - track.last_update
            if track.confirmed:
                if idle <= p.confirmed_timeout:
                    keep.append(track)
            elif idle <= p.tentative_timeout and now - track.created <= p.confirm_window + p.tentative_timeout:
                keep.append(track)
        # Merge duplicates (e.g. camera and LiDAR briefly disagreeing started two tracks).
        keep.sort(key=lambda t: (not t.confirmed, -t.hits))
        merged = []
        for track in keep:
            xt, _ = track.state(now)
            if any(np.hypot(*(xt[:2] - other.state(now)[0][:2])) < p.merge_distance for other in merged):
                continue
            merged.append(track)
        self.tracks = merged

    def confirmed(self):
        return [t for t in self.tracks if t.confirmed]
