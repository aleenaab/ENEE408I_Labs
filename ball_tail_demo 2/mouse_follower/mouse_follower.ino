// Heltec WiFi Kit 32, four-input motor driver from the supplied sketch.
// Short, open-loop demonstration. Pose is estimated, NEVER measured.
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_arduino_version.h>
#include <esp_system.h>
#include "follower_core.h"

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* PI_IP = "192.168.1.50"; // Machine actually running ball_tail.py.
constexpr uint16_t PI_PORT = 5005;
constexpr uint16_t MOUSE_PORT = 5006;

// From your attachment. Verify that M1 is left and M2 is right.
constexpr int M1_IN_1 = 13, M1_IN_2 = 12, M2_IN_1 = 25, M2_IN_2 = 14;
constexpr int LEFT_SIGN = 1, RIGHT_SIGN = 1;  // Set -1 if that wheel runs backwards.
constexpr int SPEED = 120;  // Same PWM used for all calibration and movement.
constexpr int PWM_HZ = 20000, PWM_BITS = 8;

// Inherited example values, NOT confirmed specifications. Measure on your floor.
constexpr float MPS = 0.15f;
constexpr float MS_PER_90 = 250.0f;
constexpr float TURN_RATE = (tail::PI_F / 2.0f) / (MS_PER_90 / 1000.0f);
constexpr float MIN_SEPARATION = 0.28f; // Centre to centre; match ROS config.
constexpr bool CALIBRATED = false; // Change after verifying directions and measuring.

WiFiUDP udp;
IPAddress piAddress;
tail::Follower follower(1, MPS, TURN_RATE, SPEED, MIN_SEPARATION);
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
  // Clear the opposite leg BEFORE driving the requested direction.
  duty = constrain(duty, -255, 255);
  if (duty >= 0) { pwmWrite(in2, 0); pwmWrite(in1, duty); }
  else { pwmWrite(in1, 0); pwmWrite(in2, -duty); }
}

void applyMotors() {
  setMotor(M1_IN_1, M1_IN_2, LEFT_SIGN * follower.left);
  setMotor(M2_IN_1, M2_IN_2, RIGHT_SIGN * follower.right);
}

void setup() {
  Serial.begin(115200);
  for (int pin : PINS) { pinMode(pin, OUTPUT); digitalWrite(pin, LOW); }
  if (!pwmAttachAll() || !piAddress.fromString(PI_IP)) {
    Serial.println("PWM or PI_IP configuration failed; halted.");
    while (true) delay(1000);
  }
  applyMotors();
  follower.boot = esp_random();
  if (!follower.boot) follower.boot = 1;
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  lastTick = millis();
  Serial.println(CALIBRATED ? "Waiting for ROS arm/reset." :
    "Calibration only: f=forward 500ms, l=left 250ms, s=stop. ROS motion disabled.");
}

void calibrationLoop() {
  // Intentional local Serial commands only; no UDP commands in calibration mode.
  static uint32_t started = 0, duration = 0;
  if (duration && uint32_t(millis() - started) >= duration) {
    follower.left = follower.right = 0;
    duration = 0;
  }
  for (int i = 0; i < 8 && Serial.available(); ++i) {
    char c = Serial.read();
    if (c == 's') {
      follower.left = follower.right = 0;
      duration = 0;
    } else if (!duration && (c == 'f' || c == 'l')) {
      follower.left = c == 'f' ? SPEED : -SPEED;
      follower.right = SPEED;
      duration = c == 'f' ? 500 : 250;
      started = millis();
    }
  }
  applyMotors();
  delay(5);
}

void loop() {
  if (!CALIBRATED) { calibrationLoop(); return; }
  uint32_t now = millis();
  uint32_t elapsed = now - lastTick;
  lastTick = now;
  follower.integrate(elapsed / 1000.0f);
  bool connected = WiFi.status() == WL_CONNECTED;
  // Check the watchdog BEFORE accepting queued packets after a stall.
  follower.control(now, connected && CALIBRATED);
  if (elapsed > 100) follower.stop(); // Unexpected control-loop stall requires rearming.
  applyMotors();

  if (!connected) {
    if (udpReady) { udp.stop(); udpReady = false; }
    if (now - lastReconnect > 5000) { lastReconnect = now; WiFi.reconnect(); }
    delay(5);
    return;
  }
  if (!udpReady) {
    udpReady = udp.begin(MOUSE_PORT) != 0;
    if (!udpReady) { delay(5); return; }
    Serial.print("Mouse IP (put this in demo.yaml): ");
    Serial.println(WiFi.localIP());
  }
  for (int count = 0; count < 8; ++count) {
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
    if (CALIBRATED) follower.packet(packet, millis());
  }
  follower.control(millis(), connected && CALIBRATED);
  applyMotors();

  if (now - lastSend >= 100) {
    lastSend = now;
    char packet[192];
    snprintf(packet, sizeof(packet), "mouse,%lu,%lu,%lu,%lu,%.5f,%.5f,%.5f",
             (unsigned long)follower.boot, (unsigned long)++telemetrySequence,
             (unsigned long)follower.session, (unsigned long)follower.sequence,
             follower.x, follower.y, follower.yaw);
    udp.beginPacket(piAddress, PI_PORT);
    udp.print(packet);
    udp.endPacket();
  }
  delay(5);
}
