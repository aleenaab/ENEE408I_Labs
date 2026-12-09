#pragma once
// Micromouse follower: REPLAY THE TURTLEBOT'S MOVES, `gap` m of travel later.
// The TurtleBot sends how far it has driven (s) and which way it faces (h). The mouse remembers the
// heading at each distance; when it has driven d metres it faces the way the TurtleBot faced at d,
// and it drives only until it is `gap` m (of travel) behind the TurtleBot. Host-testable (no
// Arduino dependencies). Its own distance and heading are DEAD-RECKONED from the commanded wheel
// speeds (no encoders), not measured.
//
// This is the C++ twin of evader.mouse_link.MouseFollower (evader/src/evader/mouse_link.py), which
// the simulation tests (evader/test/test_mouse_follow.py) exercise. KEEP THE TWO IN STEP.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace tail {
constexpr float PI_F = 3.14159265358979323846f;
inline float wrap(float a) { return std::atan2(std::sin(a), std::cos(a)); }

// Telemetry states (same numbers as mouse_link.py)
enum State : int { IDLE = 0, FOLLOW = 1, HOLD = 2, TOO_CLOSE = 3, NO_LINK = 4, FAULT = 5 };

struct Calibration {            // measured in the sketch's calibration mode
  int pwmSlow; float mpsSlow;   // straight-line speed at two PWM levels
  int pwmFast; float mpsFast;
  float spinDegPerS;            // spinning in place at pwmFast
  float track() const { return 2.0f * mpsFast / (spinDegPerS * PI_F / 180.0f); }
  // Wheel speed (one of the quantised values) -> signed PWM 0..255.
  int pwm(float v) const {
    if (v == 0.0f) return 0;
    float slope = (mpsFast - mpsSlow) / float(pwmFast - pwmSlow);
    float duty = pwmSlow + (std::fabs(v) - mpsSlow) / slope;
    if (duty < pwmSlow) duty = float(pwmSlow);
    if (duty > 255.0f) duty = 255.0f;
    int d = int(duty + 0.5f);
    return v > 0 ? d : -d;
  }
};

struct Follower {
  static constexpr uint32_t LINK_HOLD_MS = 300, LINK_LOST_MS = 5000;
  static constexpr float MIN_SEPARATION = 0.25f;   // m along the track; same as ROS min_separation
  static constexpr float MAX_BEHIND = 1.0f;
  static constexpr float AT_PLACE = 0.02f, RESUME = 0.05f;
  static constexpr float LEADER_MOVING = 0.02f;
  static constexpr float LOOKAHEAD = 0.02f;        // turn this much before the TurtleBot's turn spot
  static constexpr float SPACING = 0.005f;         // m between remembered headings
  static constexpr int PATH_MAX = 256;             // >= 1.3 m of track
  static constexpr float SPIN_START = 0.5f, SPIN_END = 0.1f;
  static constexpr float K_D = 1.5f, K_H = 3.0f;

  Calibration cal;
  uint32_t boot, session = 0, retired = 0, sequence = 0, lastPacket = 0;
  float gap = 0.45f;               // sent by the TurtleBot when a run starts
  float s = 0, x = 0, y = 0, yaw = 0;
  float leaderS = 0, leaderV = 0;
  float pathS[PATH_MAX], pathH[PATH_MAX];   // TurtleBot distance -> its heading there
  int pathN = 0;
  bool haveMove = false, fault = false, holding = false, spinning = false;
  float vl = 0, vr = 0;            // wheel speeds (m/s) being driven
  int state = IDLE;

  Follower(uint32_t bootId, const Calibration& c) : cal(c), boot(bootId) { zero(); }

  void zero() {
    s = x = y = yaw = 0;
    leaderS = leaderV = 0;
    pathS[0] = pathH[0] = 0;
    pathN = 1;
    haveMove = fault = holding = spinning = false;
    vl = vr = 0;
  }

  void stop() {
    vl = vr = 0;
    haveMove = fault = holding = spinning = false;
    if (session) retired = session;
    session = 0;
    state = IDLE;
  }

  float quantise(float v) const {   // 0, or between the two calibration speeds
    float a = std::fabs(v);
    if (a < 0.5f * cal.mpsSlow) return 0.0f;
    if (a < cal.mpsSlow) a = cal.mpsSlow;
    if (a > cal.mpsFast) a = cal.mpsFast;
    return v > 0 ? a : -a;
  }

  // Exact differential-drive integration of the wheel speeds being driven.
  void integrate(float dt) {
    float v = 0.5f * (vl + vr);
    float w = (vr - vl) / cal.track();
    s += v * dt;
    if (std::fabs(w) < 1e-6f) {
      x += v * std::cos(yaw) * dt;
      y += v * std::sin(yaw) * dt;
    } else {
      x += v / w * (std::sin(yaw + w * dt) - std::sin(yaw));
      y -= v / w * (std::cos(yaw + w * dt) - std::cos(yaw));
    }
    yaw = wrap(yaw + w * dt);
  }

  void dropFirst() {
    std::memmove(pathS, pathS + 1, sizeof(float) * (pathN - 1));
    std::memmove(pathH, pathH + 1, sizeof(float) * (pathN - 1));
    --pathN;
  }

  // Record that the TurtleBot faced h when it had driven ls.
  void remember(float ls, float h) {
    while (pathN > 1 && pathS[pathN - 1] > ls + 0.001f) --pathN;   // it backed up: forget that stretch
    if (ls - pathS[pathN - 1] >= SPACING) {
      if (pathN >= PATH_MAX) dropFirst();
      pathS[pathN] = ls;
      pathH[pathN] = h;
      ++pathN;
    } else if (pathN > 1) {
      pathH[pathN - 1] = h;                                         // same spot (spinning)
    }
  }

  // The TurtleBot's heading when it had driven q: the last remembered one at or before q.
  float headingAt(float q) {
    while (pathN > 1 && pathS[1] <= s) dropFirst();                 // forget what we have passed
    float h = pathH[0];
    for (int i = 0; i < pathN && pathS[i] <= q; ++i) h = pathH[i];
    return h;
  }

  bool packet(const char* text, uint32_t now) {
    unsigned b = 0, ss = 0, q = 0;
    int n = -1;
    if (std::sscanf(text, "stop,%u%n", &b, &n) == 1 && n >= 0 && text[n] == '\0') {
      if (b != boot) return false;
      stop();
      return true;
    }
    float g = 0;
    n = -1;
    if (std::sscanf(text, "reset,%u,%u,%f%n", &b, &ss, &g, &n) == 3 && n >= 0 && text[n] == '\0') {
      if (b != boot || !ss || ss == retired || !(g >= 0.1f && g <= 2.0f)) return false;
      if (session == ss) return true;   // a retry must not zero a moving mouse
      if (session != 0) return false;   // the current run must be stopped first
      session = ss;
      sequence = 0;
      gap = g;
      zero();
      lastPacket = now;
      return true;
    }
    float ls, lh, lv;
    n = -1;
    if (std::sscanf(text, "move,%u,%u,%u,%f,%f,%f%n", &b, &ss, &q, &ls, &lh, &lv, &n) != 6 ||
        n < 0 || text[n] != '\0') return false;
    if (b != boot || !session || ss != session || q <= sequence) return false;
    if (!std::isfinite(ls) || !std::isfinite(lh) || !std::isfinite(lv)) return false;
    if (std::fabs(ls) > 10000 || std::fabs(lh) > PI_F + 0.01f || lv < 0.0f || lv >= 2.0f) return false;
    leaderS = ls;
    leaderV = lv;
    remember(ls, lh);
    sequence = q;
    lastPacket = now;
    haveMove = true;
    return true;
  }

  void control(uint32_t now, bool connected) {
    vl = vr = 0;
    if (!session) { state = IDLE; return; }
    if (fault) { state = FAULT; return; }
    uint32_t age = now - lastPacket;
    if (!connected || age > LINK_HOLD_MS) {
      state = NO_LINK;
      if (age > LINK_LOST_MS) stop();    // the run is over; the TurtleBot must re-arm
      return;
    }
    if (!haveMove) { state = HOLD; return; }
    if (leaderS - s < MIN_SEPARATION) { state = TOO_CLOSE; return; }
    float behind = leaderS - gap - s;    // how far to drive to reach our place
    if (behind > MAX_BEHIND) { fault = true; state = FAULT; return; }
    float err = wrap(headingAt(s + LOOKAHEAD) - yaw);
    bool moving = leaderV > LEADER_MOVING;
    if (behind < -AT_PLACE || (!moving && behind < AT_PLACE)) holding = true;   // wait; never reverse
    else if (behind > RESUME || moving) holding = false;
    if (holding) { spinning = false; state = HOLD; return; }
    state = FOLLOW;
    if (std::fabs(err) > SPIN_START) spinning = true;
    else if (std::fabs(err) < SPIN_END) spinning = false;
    if (spinning) {                      // the TurtleBot turned here: turn the same way
      float sp = err > 0 ? cal.mpsSlow : -cal.mpsSlow;
      vl = -sp; vr = sp;
      return;
    }
    float vMax = cal.mpsFast, wMax = 2.0f * vMax / cal.track();
    float v = leaderV + K_D * behind;
    if (v < 0) v = 0;
    if (v > vMax) v = vMax;
    float w = K_H * err;
    if (w > wMax) w = wMax;
    if (w < -wMax) w = -wMax;
    float l = v - 0.5f * w * cal.track(), r = v + 0.5f * w * cal.track();
    float m = std::fmax(std::fabs(l), std::fabs(r));
    if (m > vMax) { l *= vMax / m; r *= vMax / m; }
    vl = quantise(l);
    vr = quantise(r);
  }

  int telemetry(char* out, size_t size, uint32_t tseq) const {
    return std::snprintf(out, size, "mouse,%lu,%lu,%lu,%lu,%.4f,%.4f,%.4f,%.4f,%d",
                         (unsigned long)boot, (unsigned long)tseq, (unsigned long)session,
                         (unsigned long)sequence, s, x, y, yaw, state);
  }
};
}  // namespace tail
