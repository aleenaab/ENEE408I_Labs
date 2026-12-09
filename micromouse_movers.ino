// Micromouse movers: RANDOM or PREDICTABLE. Timed, open loop (no encoders).
// Set MODE, fill in the 4 motor pins from your board, then flash.

#define RANDOM_MODE      0
#define PREDICTABLE_MODE 1
#define MODE RANDOM_MODE

#include <WiFi.h>
#include <WiFiUdp.h>

// ---- WiFi / bridge settings: FILL IN ----
const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* PI_IP     = "192.168.1.50";   // TurtleBot Pi's IP (run `hostname -I` on the Pi)
const int   PI_PORT   = 5005;
const char* MOUSE_ID  = "random";         // name this robot: "random" or "predictable"
// -----------------------------------------

WiFiUDP udp;
bool wifiOk = false;

// Send a text packet to the Pi. Safe to call even if WiFi failed.
void sendMsg(const String& msg) {
  if (!wifiOk || WiFi.status() != WL_CONNECTED) return;
  udp.beginPacket(PI_IP, PI_PORT);
  udp.print(msg);
  udp.endPacket();
}

// ---- Heltec WiFi Kit 32 GPIOs, read from the adapter schematic ----
const int M1_IN_1 = 13;
const int M1_IN_2 = 12;   // GPIO12 is a boot strapping pin; if it won't boot, unplug motor board and retry
const int M2_IN_1 = 25;
const int M2_IN_2 = 14;
// -----------------------------------------------------------------

const int SPEED   = 120;     // 0-255. Keep low for first tests.
const int PWM_HZ  = 20000;
const int PWM_BITS = 8;

void pwmAttach(int pin) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(pin, PWM_HZ, PWM_BITS);
#else
  static int ch = 0;
  ledcSetup(ch, PWM_HZ, PWM_BITS);
  ledcAttachPin(pin, ch);
  ch++;
#endif
}

void pwmWrite(int pin, int duty) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  static int pins[4] = {M1_IN_1, M1_IN_2, M2_IN_1, M2_IN_2};
  for (int i = 0; i < 4; i++) if (pins[i] == pin) ledcWrite(i, duty);
#endif
}

// speed in -255..255. Positive = forward on that motor.
void setMotor(int in1, int in2, int s) {
  s = constrain(s, -255, 255);
  if (s >= 0) { pwmWrite(in1, s);  pwmWrite(in2, 0); }
  else        { pwmWrite(in1, 0);  pwmWrite(in2, -s); }
}

void drive(int left, int right) {
  setMotor(M1_IN_1, M1_IN_2, left);
  setMotor(M2_IN_1, M2_IN_2, right);
}

void stopMotors() { drive(0, 0); }

// ---- Dead-reckoned pose (estimated from commanded motion, NOT measured) ----
// Frame: origin = where the mouse was switched on, +x = the way it faced, theta in radians, CCW positive.
// Assumes M1 is the LEFT wheel. If turns are mirrored, swap the sign of TURN_RATE.
const float MPS = 0.15;          // MEASURE: m/s at SPEED. Drive 1 s forward, measure the distance.
const int   MS_PER_90 = 250;     // Calibrate so one 90 degree turn is exactly 90 degrees.
const float TURN_RATE = (PI / 2.0) / (MS_PER_90 / 1000.0);   // rad/s
float px = 0, py = 0, th = 0;

void sendPose() {
  sendMsg(String("pose,") + MOUSE_ID + "," + millis() + "," +
          String(px, 3) + "," + String(py, 3) + "," + String(th, 3));
}

// Wait ms while integrating the pose (v m/s forward, w rad/s turning) and sending it at 10 Hz.
void moveFor(int ms, float v, float w) {
  unsigned long start = millis(), last = start, lastSend = 0;
  while (millis() - start < (unsigned long)ms) {
    delay(10);
    unsigned long now = millis();
    float dt = (now - last) / 1000.0;
    last = now;
    th += w * dt;
    px += v * cos(th) * dt;
    py += v * sin(th) * dt;
    if (now - lastSend >= 100) { lastSend = now; sendPose(); }
  }
}

void forward(int ms)  { drive(SPEED, SPEED);   moveFor(ms,  MPS, 0); stopMotors(); moveFor(150, 0, 0); }
void backward(int ms) { drive(-SPEED, -SPEED); moveFor(ms, -MPS, 0); stopMotors(); moveFor(150, 0, 0); }
void turn(int deg) {
  int ms = abs(deg) * MS_PER_90 / 90;
  if (deg >= 0) { drive(SPEED, -SPEED); moveFor(ms, 0,  TURN_RATE); }
  else          { drive(-SPEED, SPEED); moveFor(ms, 0, -TURN_RATE); }
  stopMotors(); moveFor(150, 0, 0);
}

void setup() {
  Serial.begin(115200);
  if (M1_IN_1 < 0 || M1_IN_2 < 0 || M2_IN_1 < 0 || M2_IN_2 < 0) {
    while (true) { Serial.println("Set motor pins first!"); delay(1000); }
  }
  pwmAttach(M1_IN_1); pwmAttach(M1_IN_2);
  pwmAttach(M2_IN_1); pwmAttach(M2_IN_2);
  stopMotors();
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 8000) delay(200);
  wifiOk = (WiFi.status() == WL_CONNECTED);   // if false, robot still runs, just silent
  Serial.println(wifiOk ? WiFi.localIP().toString() : "WiFi failed");
  randomSeed(esp_random());   // ESP32 hardware RNG. On a Nano use analogRead(A7).
  moveFor(3000, 0, 0);        // time to put it down (pose streams at 0,0,0)
  sendMsg(String("go,") + MOUSE_ID + "," + millis());
}

void loop() {
#if MODE == RANDOM_MODE
  int ms = random(500, 2000);
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",forward," + ms);
  forward(ms);
  int deg = random(-180, 181);
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",turn," + deg);
  turn(deg);
#else
  // Predictable: out, spin 180, back, spin back. Repeats forever.
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",forward,1500");
  forward(1500);
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",turn,180");
  turn(180);
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",forward,1500");
  forward(1500);
  sendMsg(String("state,") + MOUSE_ID + "," + millis() + ",turn,-180");
  turn(-180);
#endif
}
