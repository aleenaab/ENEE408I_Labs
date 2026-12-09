// Micromouse that follows the TurtleBot (Heltec WiFi Kit 32 / ESP32, 4-input motor driver).
//
// The TurtleBot (mouse_leader.py on its Pi) sends, 20x a second over UDP, how far it has driven and
// which way it is facing. The mouse REPLAYS THOSE MOVES 0.45 m of travel later: it turns where the
// TurtleBot turned, drives when it drives and stops when it stops. Its own distance and heading
// come from the wheel speeds it commands (no encoders), so CALIBRATE IT (below) before following.
//
// Files in this folder: mouse_follower.ino, follower_core.h, wifi_secrets.h (yours; copy
// wifi_secrets.example.h to wifi_secrets.h and fill it in; it is not committed to GitHub).
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_arduino_version.h>
#include <esp_system.h>
#include "follower_core.h"
#include "wifi_secrets.h"   // WIFI_SSID, WIFI_PASS

const char* PI_IP = "172.20.10.6";        // the TurtleBot's Pi (hostname -I on the Pi)
constexpr uint16_t PI_PORT = 5005, MOUSE_PORT = 5006;

// ---- Motors: from the adapter schematic. M1 must be the LEFT wheel, M2 the RIGHT. ----
constexpr int M1_IN_1 = 13, M1_IN_2 = 12, M2_IN_1 = 25, M2_IN_2 = 14;
constexpr int LEFT_SIGN = 1, RIGHT_SIGN = 1;   // -1 if that wheel turns backwards on 'a' / 'b'
constexpr int PWM_HZ = 20000, PWM_BITS = 8;

// ---- CALIBRATION: measure these on the floor you will use (calibration mode, below) ----
constexpr int   PWM_SLOW = 100;        constexpr float MPS_SLOW = 0.10f;   // MEASURE with '1'
constexpr int   PWM_FAST = 160;        constexpr float MPS_FAST = 0.20f;   // MEASURE with '2'
constexpr float SPIN_DEG_PER_S = 360.0f;                                   // MEASURE with 'l'
constexpr float LEFT_TRIM = 1.00f, RIGHT_TRIM = 1.00f;   // make '2' drive STRAIGHT (see below)
constexpr bool  CALIBRATED = false;    // set true once the numbers above are measured
// Calibration mode (CALIBRATED=false), Serial Monitor at 115200, type a letter + Enter:
//   a / b  left / right wheel alone, forward 0.5 s     (check wiring: M1 = left, both forward)
//   1      straight 1 s at PWM_SLOW: MPS_SLOW = metres driven
//   2      straight 1 s at PWM_FAST: MPS_FAST = metres driven. If it curves, lower the trim of the
//          OUTSIDE wheel (e.g. curves left -> right wheel too fast -> RIGHT_TRIM = 0.97) and repeat
//          until it drifts less than ~3 cm sideways. This matters: a 2% mismatch alone puts the
//          mouse tens of cm off after a minute, because it can't sense that it is turning.
//   l / r  spin left / right 1 s at PWM_FAST: SPIN_DEG_PER_S = degrees turned
//   s      stop
// ----------------------------------------------------------------------------------------

WiFiUDP udp;
IPAddress piAddress;
const tail::Calibration CAL{PWM_SLOW, MPS_SLOW, PWM_FAST, MPS_FAST, SPIN_DEG_PER_S};
tail::Follower follower(1, CAL);
const int PINS[4] = {M1_IN_1, M1_IN_2, M2_IN_1, M2_IN_2};
uint32_t lastTick = 0, lastSend = 0, lastReconnect = 0, telemetrySequence = 0;
bool udpReady = false;

bool pwmAttachAll() {
  for (int channel = 0; channel < 4; ++channel) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    if (!ledcAttach(PINS[channel], PWM_HZ, PWM_BITS)) return false;
    ledcWrite(PINS[channel], 0);
#else
    if (ledcSetup(channel, PWM_HZ, PWM_BITS) == 0) return false;
    ledcAttachPin(PINS[channel], channel);
    ledcWrite(channel, 0);
#endif
  }
  return true;
}

void pwmWrite(int pin, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  for (int channel = 0; channel < 4; ++channel)
    if (PINS[channel] == pin) ledcWrite(channel, duty);
#endif
}

void setMotor(int in1, int in2, int duty) {
  duty = constrain(duty, -255, 255);
  if (duty >= 0) { pwmWrite(in2, 0); pwmWrite(in1, duty); }   // clear the other leg first
  else { pwmWrite(in1, 0); pwmWrite(in2, -duty); }
}

void driveDuty(int left, int right) {         // signed PWM, trims applied
  setMotor(M1_IN_1, M1_IN_2, LEFT_SIGN * int(left * LEFT_TRIM));
  setMotor(M2_IN_1, M2_IN_2, RIGHT_SIGN * int(right * RIGHT_TRIM));
}

void applyFollower() { driveDuty(CAL.pwm(follower.vl), CAL.pwm(follower.vr)); }

void setup() {
  Serial.begin(115200);
  for (int pin : PINS) { pinMode(pin, OUTPUT); digitalWrite(pin, LOW); }
  if (!pwmAttachAll() || !piAddress.fromString(PI_IP)) {
    Serial.println("PWM or PI_IP configuration failed; halted.");
    while (true) delay(1000);
  }
  driveDuty(0, 0);
  follower.boot = esp_random();
  if (!follower.boot) follower.boot = 1;
  if (!CALIBRATED) {
    Serial.println("CALIBRATION MODE (following disabled). a/b wheel test, 1/2 straight 1 s, "
                   "l/r spin 1 s, s stop.");
    return;
  }
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);              // power save adds 100+ ms latency
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  lastTick = millis();
  Serial.printf("Following. Track %.3f m. Connecting to %s; TurtleBot at %s\n",
                CAL.track(), WIFI_SSID, PI_IP);
}

void calibrationLoop() {
  static uint32_t started = 0, duration = 0;
  if (duration && uint32_t(millis() - started) >= duration) { driveDuty(0, 0); duration = 0; }
  while (Serial.available()) {
    char c = Serial.read();
    int l = 0, r = 0;
    uint32_t ms = 0;
    switch (c) {
      case 's': driveDuty(0, 0); duration = 0; continue;
      case 'a': l = PWM_SLOW; ms = 500; break;
      case 'b': r = PWM_SLOW; ms = 500; break;
      case '1': l = r = PWM_SLOW; ms = 1000; break;
      case '2': l = r = PWM_FAST; ms = 1000; break;
      case 'l': l = -PWM_FAST; r = PWM_FAST; ms = 1000; break;
      case 'r': l = PWM_FAST; r = -PWM_FAST; ms = 1000; break;
      default: continue;
    }
    if (duration) continue;          // finish the current move first
    Serial.printf("'%c': left %d, right %d for %lu ms\n", c, l, r, (unsigned long)ms);
    driveDuty(l, r);
    started = millis();
    duration = ms;
  }
  delay(5);
}

void loop() {
  if (!CALIBRATED) { calibrationLoop(); return; }
  uint32_t now = millis();
  follower.integrate((now - lastTick) / 1000.0f);   // the wheels ran at vl/vr since the last tick
  lastTick = now;
  bool connected = WiFi.status() == WL_CONNECTED;
  follower.control(now, connected);                 // watchdog first (stale target -> stop)
  applyFollower();

  if (!connected) {
    if (udpReady) { udp.stop(); udpReady = false; }
    if (now - lastReconnect > 5000) { lastReconnect = now; WiFi.reconnect(); }
    delay(5);
    return;
  }
  if (!udpReady) {
    udpReady = udp.begin(MOUSE_PORT) != 0;
    if (!udpReady) { delay(5); return; }
    Serial.print("Connected. Mouse IP: ");
    Serial.println(WiFi.localIP());
  }
  for (int count = 0; count < 8; ++count) {         // bounded: never starve the control loop
    int size = udp.parsePacket();
    if (size <= 0) break;
    if (size >= 192 || udp.remoteIP() != piAddress || udp.remotePort() != PI_PORT) {
      while (udp.available()) udp.read();
      continue;
    }
    char packet[192];
    int length = udp.read(packet, sizeof(packet) - 1);
    if (length != size || length < 0) continue;
    packet[length] = '\0';
    if (std::strlen(packet) != static_cast<size_t>(length)) continue;
    follower.packet(packet, millis());
  }
  follower.control(millis(), connected);
  applyFollower();

  if (now - lastSend >= 50) {                       // telemetry 20 Hz
    lastSend = now;
    char packet[192];
    follower.telemetry(packet, sizeof(packet), ++telemetrySequence);
    udp.beginPacket(piAddress, PI_PORT);
    udp.print(packet);
    udp.endPacket();
  }
  delay(5);
}
