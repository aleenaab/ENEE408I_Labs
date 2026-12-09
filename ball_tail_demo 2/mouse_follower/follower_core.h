#pragma once
// Host-testable motion model; no Arduino dependencies. No measured localization!
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace tail {
constexpr float PI_F = 3.14159265358979323846f;
inline float wrap(float a) { return std::atan2(std::sin(a), std::cos(a)); }

struct Follower {
  uint32_t boot, session = 0, retiredSession = 0, sequence = 0, lastPacket = 0;
  float x = 0, y = 0, yaw = 0, leaderX = 0, leaderY = 0, targetX = 0, targetY = 0;
  float mps, turnRate, minSeparation;
  int pwm, left = 0, right = 0;
  bool haveTarget = false, aligning = true;
  static constexpr uint32_t TIMEOUT_MS = 500;

  Follower(uint32_t bootId, float speedMps, float radiansPerSecond,
           int motorPwm, float separation)
      : boot(bootId), mps(speedMps), turnRate(radiansPerSecond),
        minSeparation(separation), pwm(motorPwm) {}

  void stop() {
    left = right = 0;
    haveTarget = false;
    if (session) retiredSession = session;
    session = 0;
  }

  // Exact differential-drive integration of the COMMAND, not encoder odometry.
  void integrate(float dt) {
    float v = mps * (left + right) / (2.0f * pwm);
    float w = turnRate * (right - left) / (2.0f * pwm);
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
      if (b != boot || !s || s == retiredSession) return false;
      if (session == s) return true;  // Retries MUST NOT zero a moving mouse.
      if (session != 0) return false; // Explicit stop needed before a new run.
      session = s;
      sequence = 0;
      x = y = yaw = 0;
      left = right = 0;
      haveTarget = false;
      aligning = true;
      lastPacket = now;
      return true;
    }
    float lx, ly, heading, tx, ty;
    n = -1;
    if (std::sscanf(text, "target,%u,%u,%u,%f,%f,%f,%f,%f%n",
                    &b, &s, &q, &lx, &ly, &heading, &tx, &ty, &n) != 8 ||
        n < 0 || text[n] != '\0') return false;
    if (b != boot || !session || s != session || q <= sequence) return false;
    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(heading) ||
        !std::isfinite(tx) || !std::isfinite(ty) ||
        std::fabs(lx) > 1000 || std::fabs(ly) > 1000 ||
        std::fabs(tx) > 1000 || std::fabs(ty) > 1000 || std::fabs(heading) > PI_F + 0.01f)
      return false;
    leaderX = lx; leaderY = ly;
    targetX = tx; targetY = ty;
    sequence = q;
    lastPacket = now;
    haveTarget = true;
    return true;
  }

  void control(uint32_t now, bool connected) {
    if (!connected || (session && uint32_t(now - lastPacket) > TIMEOUT_MS)) {
      stop();
      return;
    }
    left = right = 0;
    if (!session || !haveTarget) return;
    float separation = std::hypot(leaderX - x, leaderY - y);
    float dx = targetX - x, dy = targetY - y;
    float distance = std::hypot(dx, dy);
    if (separation < minSeparation || distance > 0.8f) {
      stop();  // Latch stopped until a fresh frame-reset session.
      return;
    }
    if (distance <= 0.025f) {
      aligning = true;
      return;
    }
    float error = wrap(std::atan2(dy, dx) - yaw);
    if (std::fabs(error) > 0.30f) aligning = true;
    if (aligning && std::fabs(error) <= 0.10f) aligning = false;
    // Fixed calibrated PWM, turn then drive: avoids inventing a linear PWM/speed model.
    if (aligning) {
      left = error > 0 ? -pwm : pwm;
      right = -left; // positive yaw = CCW, left backwards / right forwards.
    } else {
      left = right = pwm;
    }
  }
};
}  // namespace tail
