/*
  제스처 큐브 리모컨 — Arduino Nano 33 BLE Rev2 펌웨어 (cube_arduino.ino의 IMU 부분만 바꾼 판)
  MPU6050 대신 보드에 붙어 있는 BMI270을 쓴다. Serial 규칙(2.6)은 UNO 판과 한 글자도 같다:
    D,ms,ax,ay,az,gx,gy,gz   int16, 100Hz, MPU6050 ±8g / ±1000°/s와 같은 눈금 (1g = 4096, 1°/s = 32.8)
    L,값  B,상태  A,대상  E,대상,이유  I,내용   /   C,LED|SERVO|BEEP|PING
  → collect.py · dataset.py · realtime.py를 안 고치고 그대로 쓴다.

  다른 점
    - 배선 없음: IMU는 보드 안(내부 I2C Wire1, 0x68). 보드를 큐브 한가운데에 면과 나란히 붙인다
    - 스위치 D2 ↔ GND (수집할 때만), LED D6, 부저 D8, 서보 D9, 조도 A0 — 핀 번호는 UNO 판과 같음
    - 3.3V 보드: 서보 전원은 5V 핀이 아니라 따로 (Nano 33 BLE의 5V 핀은 VUSB 점퍼를 납땜해야 나옴)
    - USB 포트를 열 때 보드가 재시작하지 않아서, 포트가 새로 열릴 때마다 I,BOOT·I,IMU·B 줄을 다시 보낸다
    - 라이브러리 기본 범위(±4g / ±2000°/s)를 레지스터로 ±8g / ±1000°/s로 바꾸고 되읽어 확인한다.
      바꾸기 실패면 기본 범위 그대로 쓰고 I,IMU 줄에 적는다 (눈금은 어느 쪽이든 맞게 바꿔서 보냄)
*/
#include <Arduino_BMI270_BMM150.h>
#include <Wire.h>
#include <Servo.h>

const uint8_t PIN_LIGHT = A0;
const uint8_t PIN_SWITCH = 2;
const uint8_t PIN_BACKUP_LED = 6;
const uint8_t PIN_BUZZER = 8;
const uint8_t PIN_SERVO = 9;

const uint8_t BMI_ADDR = 0x68;
const uint32_t IMU_PERIOD_US = 10000;     // 100Hz
const uint32_t LIGHT_PERIOD_MS = 200;     // 5Hz
const uint32_t DEBOUNCE_MS = 20;
const uint8_t SERVO_START_ANGLE = 90;
const uint32_t IMU_RETRY_MS = 1000;

Servo blind;

// ---------------- BMI270 ----------------
bool imuOk = false;
uint32_t lastImuRetry = 0;
float accScale = 1.0f, gyrScale = 1.0f;   // 라이브러리 값(기본 범위 가정) → 실제 g·°/s
int accRangeG = 4, gyrRangeDps = 2000;

int bmiRead8(uint8_t reg) {
  Wire1.beginTransmission(BMI_ADDR);
  Wire1.write(reg);
  if (Wire1.endTransmission(false) != 0) return -1;
  if (Wire1.requestFrom(BMI_ADDR, (uint8_t)1) != 1) return -1;
  return Wire1.read();
}

bool bmiWrite8(uint8_t reg, uint8_t val) {
  Wire1.beginTransmission(BMI_ADDR);
  Wire1.write(reg);
  Wire1.write(val);
  bool ok = Wire1.endTransmission() == 0;
  delayMicroseconds(1000);                // 저전력 모드에서도 다음 쓰기까지 450µs 이상
  return ok;
}

void imuStart() {
  imuOk = IMU.begin();
  accScale = gyrScale = 1.0f; accRangeG = 4; gyrRangeDps = 2000;
  if (imuOk) {
    // ACC_RANGE(0x41) 0x02 = ±8g, GYR_RANGE(0x43) 0x01 = ±1000°/s
    if (bmiWrite8(0x41, 0x02) && (bmiRead8(0x41) & 0x03) == 0x02) { accScale = 2.0f; accRangeG = 8; }
    if (bmiWrite8(0x43, 0x01) && (bmiRead8(0x43) & 0x07) == 0x01) { gyrScale = 0.5f; gyrRangeDps = 1000; }
  }
}

void imuInfo() {
  Serial.print(F("I,IMU,"));
  if (imuOk) {
    Serial.print(F("ok,who=0x"));
    Serial.print(bmiRead8(0x00), HEX);    // BMI270 칩 ID 0x24
    Serial.print(F(",acc=")); Serial.print(accRangeG);
    Serial.print(F("g,gyr=")); Serial.println(gyrRangeDps);
  } else {
    Serial.println(F("not_found"));
  }
}

int16_t toRaw(float v, float lsb) {
  float r = v * lsb;
  if (r > 32767.0f) r = 32767.0f;
  if (r < -32768.0f) r = -32768.0f;
  return (int16_t)lroundf(r);
}

bool imuRead(int16_t v[6]) {
  float ax, ay, az, gx, gy, gz;
  if (!IMU.readAcceleration(ax, ay, az)) return false;
  if (!IMU.readGyroscope(gx, gy, gz)) return false;
  v[0] = toRaw(ax * accScale, 4096.0f); v[1] = toRaw(ay * accScale, 4096.0f); v[2] = toRaw(az * accScale, 4096.0f);
  v[3] = toRaw(gx * gyrScale, 32.8f);   v[4] = toRaw(gy * gyrScale, 32.8f);   v[5] = toRaw(gz * gyrScale, 32.8f);
  return true;
}

// ---------------- 부저 패턴 (비차단) ----------------
const uint16_t PAT_CONFIRM[] = {80, 0};
const uint16_t PAT_ALERT[] = {200, 150, 200, 150, 200, 0};
const uint16_t *pattern = nullptr;
uint8_t patIdx = 0;
uint32_t patSince = 0;

void beepStart(const uint16_t *p) { pattern = p; patIdx = 0; patSince = millis(); digitalWrite(PIN_BUZZER, HIGH); }
void beepStop() { pattern = nullptr; digitalWrite(PIN_BUZZER, LOW); }
void beepUpdate() {
  if (!pattern) return;
  if (millis() - patSince < pattern[patIdx]) return;
  patSince = millis();
  patIdx++;
  if (pattern[patIdx] == 0) { beepStop(); return; }
  digitalWrite(PIN_BUZZER, (patIdx % 2 == 0) ? HIGH : LOW);
}

// ---------------- 명령 처리 ----------------
char cmdBuf[40];
uint8_t cmdLen = 0;
bool cmdOverflow = false;

void reply(const char *head, const char *target, const char *reason = nullptr) {
  Serial.print(head);
  Serial.print(target);
  if (reason) { Serial.print(','); Serial.print(reason); }
  Serial.println();
}

bool parseInt(const char *s, long lo, long hi, long &out) {
  if (!s || !*s) return false;
  char *end;
  long v = strtol(s, &end, 10);
  if (*end != '\0' || v < lo || v > hi) return false;
  out = v;
  return true;
}

void handleCommand(char *line) {
  char *head = strtok(line, ",");
  char *target = strtok(nullptr, ",");
  char *arg = strtok(nullptr, ",");
  if (!head || strcmp(head, "C") != 0 || !target) { reply("E,", "CMD", "BAD_FORMAT"); return; }
  long v;
  if (strcmp(target, "PING") == 0) {
    reply("A,", "PING");
  } else if (strcmp(target, "LED") == 0) {
    if (!parseInt(arg, 0, 100, v)) { reply("E,", "LED", "RANGE"); return; }
    analogWrite(PIN_BACKUP_LED, (int)(v * 255 / 100));
    reply("A,", "LED");
  } else if (strcmp(target, "SERVO") == 0) {
    if (!parseInt(arg, 0, 180, v)) { reply("E,", "SERVO", "RANGE"); return; }
    blind.write((int)v);
    reply("A,", "SERVO");
  } else if (strcmp(target, "BEEP") == 0) {
    if (arg && strcmp(arg, "confirm") == 0) beepStart(PAT_CONFIRM);
    else if (arg && strcmp(arg, "alert") == 0) beepStart(PAT_ALERT);
    else if (arg && strcmp(arg, "off") == 0) beepStop();
    else { reply("E,", "BEEP", "BAD_PATTERN"); return; }
    reply("A,", "BEEP");
  } else {
    reply("E,", target, "UNKNOWN_TARGET");
  }
}

void readCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (cmdOverflow) reply("E,", "CMD", "TOO_LONG");
      else if (cmdLen) { cmdBuf[cmdLen] = '\0'; handleCommand(cmdBuf); }
      cmdLen = 0;
      cmdOverflow = false;
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    } else {
      cmdOverflow = true;
    }
  }
}

// ---------------- 스위치 (디바운스) ----------------
int swStable = HIGH, swLast = HIGH;
uint32_t swChanged = 0;

void readSwitch() {
  int r = digitalRead(PIN_SWITCH);
  if (r != swLast) { swLast = r; swChanged = millis(); }
  if (r != swStable && millis() - swChanged >= DEBOUNCE_MS) {
    swStable = r;
    Serial.print("B,");
    Serial.println(swStable == LOW ? 1 : 0);
  }
}

// ---------------- setup / loop ----------------
uint32_t nextImu = 0, lastLight = 0;
bool wasOpen = false;

void hello() {
  Serial.println("I,BOOT,cube_nano33ble v1");
  imuInfo();
  Serial.print("B,");
  Serial.println(swStable == LOW ? 1 : 0);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_SWITCH, INPUT_PULLUP);
  pinMode(PIN_BACKUP_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogWrite(PIN_BACKUP_LED, 0);
  digitalWrite(PIN_BUZZER, LOW);
  blind.attach(PIN_SERVO);
  blind.write(SERVO_START_ANGLE);
  imuStart();
  swStable = swLast = digitalRead(PIN_SWITCH);
  nextImu = micros();
  lastLight = millis();
}

void loop() {
  bool open = (bool)Serial;               // USB 포트가 열려 있나 (DTR)
  if (open && !wasOpen) hello();
  wasOpen = open;

  readCommands();
  readSwitch();
  beepUpdate();

  uint32_t now = micros();
  if ((int32_t)(now - nextImu) >= 0) {
    nextImu += IMU_PERIOD_US;
    if ((int32_t)(now - nextImu) > (int32_t)IMU_PERIOD_US * 10) nextImu = now + IMU_PERIOD_US;
    if (imuOk) {
      int16_t v[6];
      uint32_t ms = millis();
      if (imuRead(v)) {
        // mbed USB 시리얼은 print 한 번마다 따로 보내서 느리다(줄마다 15번 → 91Hz) → 한 줄을 모아 한 번에
        char buf[64];
        int n = snprintf(buf, sizeof(buf), "D,%lu,%d,%d,%d,%d,%d,%d\r\n", (unsigned long)ms, v[0], v[1], v[2], v[3], v[4], v[5]);
        Serial.write((const uint8_t *)buf, n);
      } else {
        imuOk = false;
        lastImuRetry = millis();
        Serial.println("E,IMU,READ_FAIL");
      }
    } else if (millis() - lastImuRetry >= IMU_RETRY_MS) {
      lastImuRetry = millis();
      imuStart();
      imuInfo();
    }
  }

  if (millis() - lastLight >= LIGHT_PERIOD_MS) {
    lastLight += LIGHT_PERIOD_MS;
    char buf[16];
    int n = snprintf(buf, sizeof(buf), "L,%d\r\n", analogRead(PIN_LIGHT));
    Serial.write((const uint8_t *)buf, n);
  }
}
