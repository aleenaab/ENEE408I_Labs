#include "../mouse_follower/follower_core.h"
#include <cassert>
#include <iostream>

tail::Follower make() { return tail::Follower(42, 0.15f, 6.2831853f, 120, 0.28f); }

int main() {
  auto f = make();
  f.control(0, true);
  assert(f.left == 0 && f.right == 0);
  assert(!f.packet("target,42,7,1,1,0,0,0.2,0", 1)); // Must reset first.
  assert(!f.packet("reset,41,7", 1)); // Different robot boot ID.
  assert(f.packet("reset,42,7", 1));
  assert(f.packet("target,42,7,1,1,0,0,0.2,0", 10));
  f.control(10, true);
  assert(f.left == 120 && f.right == 120);
  f.integrate(0.5f);
  assert(std::fabs(f.x - 0.075f) < 1e-6f);
  assert(f.packet("reset,42,7", 20)); // Duplicate reset doesn't erase pose.
  assert(std::fabs(f.x - 0.075f) < 1e-6f);
  assert(!f.packet("target,42,7,1,1,0,0,0.3,0", 30)); // Duplicate command.
  assert(!f.packet("target,42,7,0,1,0,0,0.3,0", 30)); // Reordered command.
  assert(!f.packet("target,42,7,2,1,0,0,nan,0", 30));
  assert(!f.packet("target,42,7,2,1,0,0,0.3,0,junk", 30));
  f.control(511, true);
  assert(f.session == 0 && f.left == 0 && f.right == 0);
  assert(!f.packet("reset,42,7", 512)); // Retired run can't restart.
  assert(!f.packet("target,42,7,2,1,0,0,0.3,0", 513));

  assert(f.packet("reset,42,8", 520));
  assert(f.packet("target,42,8,1,1,1,0,0,0.2", 530));
  f.control(530, true);
  assert(f.left == -120 && f.right == 120); // Positive yaw is a left turn.
  f.integrate(0.25f);
  assert(std::fabs(f.yaw - tail::PI_F/2) < 1e-5f);
  f.control(540, true);
  assert(f.left == 120 && f.right == 120);
  f.control(541, false);
  assert(f.session == 0 && f.left == 0 && f.right == 0);

  auto close = make();
  assert(close.packet("reset,42,9", 0));
  assert(close.packet("target,42,9,1,0.2,0,0,0.1,0", 1));
  close.control(1, true);
  assert(close.session == 0); // Estimated separation guard.

  auto wrap = make();
  assert(wrap.packet("reset,42,10", UINT32_MAX - 100));
  assert(wrap.packet("target,42,10,1,1,0,0,0.2,0", UINT32_MAX - 100));
  wrap.control(200, true); // millis() wrap must not cause a false timeout.
  assert(wrap.session == 10);
  wrap.control(401, true);
  assert(wrap.session == 0);

  // End-to-end ideal-model straight-path simulation: 0.45m lag over 1m travel.
  auto sim = make();
  assert(sim.packet("reset,42,11", 0));
  for (uint32_t t = 0; t <= 20000; t += 5) {
    if (t % 50 == 0) {
      float tx = 0.05f * t / 1000.0f;
      char command[160];
      std::snprintf(command, sizeof(command), "target,42,11,%u,%.5f,0,0,%.5f,0",
                    t/50+1, tx+0.45f, tx);
      assert(sim.packet(command, t));
    }
    sim.control(t, true);
    sim.integrate(0.005f);
  }
  assert(std::fabs(sim.x - 1.0f) < 0.035f);
  assert(std::fabs(sim.y) < 1e-6f);
  std::cout << "Follower checks passed; ideal-model 1m trail error = "
            << 1.0f - sim.x << " m\n";
}
