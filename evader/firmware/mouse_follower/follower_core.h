#pragma once
// Micromouse follower: drive to the slot the TurtleBot sends, `gap` m behind it along its path.
// Host-testable (no Arduino dependencies). The pose is DEAD-RECKONED from the commanded wheel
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
  static constexpr float MIN_SEPARATION = 0.28f;   // centre to centre; same as ROS min_separation
  static constexpr float MAX_ERROR = 1.0f;
  static constexpr float AT_SLOT = 0.04f, RESUME = 0.07f, OVERSHOOT = 0.15f;
  static constexpr float LEADER_MOVING = 0.02f;
  static constexpr float SPIN_START = 0.6f, SPIN_END = 0.15f;
  static constexpr float K_D = 1.5f, K_H = 3.0f;

  Calibration cal;
  uint32_t boot, session = 0, retired = 0, sequence = 0, lastPacket = 0;
  float x = 0, y = 0, yaw = 0;
  float leaderX = 0, leaderY = 0, leaderYaw = 0, leaderV = 0;
  float slotX = 0, slotY = 0, carrotX = 0, carrotY = 0;
  bool haveTarget = false, fault = false, holding = false, spinning = false;
  float vl = 0, vr = 0;           // wheel speeds (m/s) being driven
  int state = IDLE;

  Follower(uint32_t bootId, const Calibration& c) : cal(c), boot(bootId) {}

  void stop() {
    vl = vr = 0;
    haveTarget = fault = holding = spinning = false;
    if (session) retired = session;
    session = 0;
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
    if (std::fabs(w) < 1e-6f) {
      x += v * std::cos(yaw) * dt;
      y += v * std::sin(yaw) * dt;
    } else {
      x += v / w * (std::sin(yaw + w * dt) - std::sin(yaw));
      y -= v / w * (std::cos(yaw + w * dt) - std::cos(yaw));
    }
    yaw = wrap(yaw + w * dt);
  }

  bool packet(const char* text, uint32_t now) {
    unsigned b = 0, s = 0, q = 0;
    int n = -1;
    if (std::sscanf(text, "stop,%u%n", &b, &n) == 1 && n >= 0 && text[n] == '\0') {
      if (b != boot) return false;
      stop();
      return true;
    }
    n = -1;
    if (std::sscanf(text, "reset,%u,%u%n", &b, &s, &n) == 2 && n >= 0 && text[n] == '\0') {
      if (b != boot || !s || s == retired) return false;
      if (session == s) return true;   // a retry must not zero a moving mouse
      if (session != 0) return false;  // the current run must be stopped first
      session = s;
      sequence = 0;
      x = y = yaw = 0;
      vl = vr = 0;
      haveTarget = fault = holding = spinning = false;
      lastPacket = now;
      return true;
    }
    float lx, ly, lyaw, lv, sx, sy, cx, cy;
    n = -1;
    if (std::sscanf(text, "target,%u,%u,%u,%f,%f,%f,%f,%f,%f,%f,%f%n",
                    &b, &s, &q, &lx, &ly, &lyaw, &lv, &sx, &sy, &cx, &cy, &n) != 11 ||
        n < 0 || text[n] != '\0') return false;
    if (b != boot || !session || s != session || q <= sequence) return false;
    const float vals[8] = {lx, ly, lyaw, lv, sx, sy, cx, cy};
    for (float v : vals) if (!std::isfinite(v)) return false;
    if (std::fabs(lx) > 1000 || std::fabs(ly) > 1000 || std::fabs(sx) > 1000 || std::fabs(sy) > 1000 ||
        std::fabs(cx) > 1000 || std::fabs(cy) > 1000 || std::fabs(lyaw) > PI_F + 0.01f ||
        lv < 0.0f || lv >= 2.0f) return false;
    leaderX = lx; leaderY = ly; leaderYaw = lyaw; leaderV = lv;
    slotX = sx; slotY = sy; carrotX = cx; carrotY = cy;
    sequence = q;
    lastPacket = now;
    haveTarget = true;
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
    if (!haveTarget) { state = HOLD; return; }
    if (std::hypot(leaderX - x, leaderY - y) < MIN_SEPARATION) { state = TOO_CLOSE; return; }
    float dx = slotX - x, dy = slotY - y;
    float d = std::hypot(dx, dy);
    if (d > MAX_ERROR) { fault = true; state = FAULT; return; }
    float ahead = dx * std::cos(yaw) + dy * std::sin(yaw);   // slot distance along our heading
    float cx = carrotX - x, cy = carrotY - y;
    float err = std::hypot(cx, cy) > 0.02f ? wrap(std::atan2(cy, cx) - yaw) : 0.0f;
    bool moving = leaderV > LEADER_MOVING;
    bool behind = ahead < -AT_SLOT && d < OVERSHOOT;          // slot behind us: never reverse, wait
    if (behind || (!moving && d < AT_SLOT)) holding = true;   // at the slot and the TurtleBot stopped
    else if (d > RESUME || (moving && ahead > 0.0f)) holding = false;
    if (holding) { spinning = false; state = HOLD; return; }
    state = FOLLOW;
    if (std::fabs(err) > SPIN_START) spinning = true;
    else if (std::fabs(err) < SPIN_END) spinning = false;
    if (spinning) {
      float s = err > 0 ? cal.mpsSlow : -cal.mpsSlow;
      vl = -s; vr = s;
      return;
    }
    float vMax = cal.mpsFast, wMax = 2.0f * vMax / cal.track();
    float v = leaderV + K_D * ahead;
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
    return std::snprintf(out, size, "mouse,%lu,%lu,%lu,%lu,%.4f,%.4f,%.4f,%d",
                         (unsigned long)boot, (unsigned long)tseq, (unsigned long)session,
                         (unsigned long)sequence, x, y, yaw, state);
  }
};
}  // namespace tail
