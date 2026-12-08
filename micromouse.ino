#define RANDOM_MODE      0
#define PREDICTABLE_MODE 1
#define MODE RANDOM_MODE

const int M1_IN_1 = 13;
const int M1_IN_2 = 12;
const int M2_IN_1 = 25;
const int M2_IN_2 = 14;

const int SPEED   = 120;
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

void forward(int ms)  { drive(SPEED, SPEED);   delay(ms); stopMotors(); delay(150); }
void backward(int ms) { drive(-SPEED, -SPEED); delay(ms); stopMotors(); delay(150); }
// Spin in place. Calibrate MS_PER_90 so one call turns exactly 90 degrees.
const int MS_PER_90 = 250;
void turn(int deg) {
  int ms = abs(deg) * MS_PER_90 / 90;
  if (deg >= 0) drive(SPEED, -SPEED); else drive(-SPEED, SPEED);
  delay(ms); stopMotors(); delay(150);
}

void setup() {
  Serial.begin(115200);
  if (M1_IN_1 < 0 || M1_IN_2 < 0 || M2_IN_1 < 0 || M2_IN_2 < 0) {
    while (true) { Serial.println("Set motor pins first!"); delay(1000); }
  }
  pwmAttach(M1_IN_1); pwmAttach(M1_IN_2);
  pwmAttach(M2_IN_1); pwmAttach(M2_IN_2);
  stopMotors();
  randomSeed(esp_random());
  delay(3000);
}

void loop() {
#if MODE == RANDOM_MODE
  forward(random(500, 2000));
  turn(random(-180, 181));
#else
  forward(1500);
  turn(180);
  forward(1500);
  turn(-180);
#endif
}