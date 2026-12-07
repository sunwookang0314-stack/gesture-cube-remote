/*
  제스처 큐브 리모컨 — Arduino UNO 펌웨어
  기준: docs/AIoT_기말프로젝트_방향성_최종.md 2.5(핀), 2.6(Serial 규칙)

  핀
    MPU6050(GY-521)  SDA A4, SCL A5, VCC 5V, GND   (I2C 0x68, AD0 미연결)
    조도센서(CdS)     A0 (10kΩ 분압)
    스위치           D2 (INPUT_PULLUP, 누르면 LOW)   ※ 11주차 배선의 D6에서 옮김
    LED(백업 조명)    D6 (PWM)                       ※ 평소 조명은 BLE 무드등 — 이 LED는 BLE가 안 될 때만
    부저(능동)        D8 (트랜지스터 구동 권장)
    서보(블라인드)     D9                             ※ Servo 라이브러리가 D9·D10 PWM을 막으므로 LED를 D10에 두지 않음

  Serial 115200, 한 줄 = 한 메시지, 맨 앞 머리표로 종류 구분
    Arduino → PC
      D,ms,ax,ay,az,gx,gy,gz   IMU 원시 int16, 100Hz 고정 (±8g / ±1000°/s, 단위 변환은 Python)
      L,값                     조도 0~1023, 5Hz
      B,상태                   스위치 1=누름 0=뗌 (바뀔 때만)
      A,대상                   명령 응답(ACK)
      E,대상,이유              오류 (ASCII)
      I,내용                   부팅·상태 정보 (2.6 표에 없는 추가 머리표, 사람이 보는 용도)
    PC → Arduino
      C,LED,0~100              백업 LED 밝기
      C,SERVO,0~180            서보 각도 (블라인드 열기/닫기 각도는 Python 설정)
      C,BEEP,confirm|alert|off 부저 패턴
      C,PING                   연결 확인 → A,PING

  delay() 금지: 모든 동작은 millis()/micros() 기반 비차단 (부저 패턴 중에도 IMU 100Hz 유지)
*/
#include <Wire.h>
#include <Servo.h>

// ---------------- 핀·설정 ----------------
const uint8_t PIN_LIGHT = A0;
const uint8_t PIN_SWITCH = 2;
const uint8_t PIN_LED = 6;
const uint8_t PIN_BUZZER = 8;
const uint8_t PIN_SERVO = 9;

const uint8_t MPU_ADDR = 0x68;
const uint32_t IMU_PERIOD_US = 10000;     // 100Hz
const uint32_t LIGHT_PERIOD_MS = 200;     // 5Hz
const uint32_t DEBOUNCE_MS = 20;
const uint8_t SERVO_START_ANGLE = 90;     // 전원 켤 때 각도. 실제 열림/닫힘 각도는 리허설에서 맞춰 Python 설정에 둔다
const uint32_t IMU_RETRY_MS = 1000;       // 센서가 빠졌을 때 다시 붙여 보는 간격

Servo blind;

// ---------------- MPU6050 ----------------
bool imuOk = false;
uint32_t lastImuRetry = 0;

bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

int mpuWhoAmI() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

bool mpuInit() {
  bool ok = mpuWrite(0x6B, 0x01)     // PWR_MGMT_1: 깨우기, 자이로 X축 PLL 클럭(내부 8MHz보다 안정)
         && mpuWrite(0x1A, 0x03)     // CONFIG: DLPF 44Hz — 100Hz 샘플의 앨리어싱 방지
         && mpuWrite(0x19, 0x00)     // SMPLRT_DIV 0: 센서 값을 1kHz로 갱신 → 10ms마다 읽을 때 늘 1ms 안의 새 값
                                     //   (100Hz로 두면 센서 시계와 Arduino 시계가 조금만 어긋나도 같은 값을 두 번 읽거나 하나를 건너뜀,
                                     //    ms 칸은 Arduino 시각이라 끊김 검사에도 안 잡힘)
         && mpuWrite(0x1B, 0x10)     // GYRO_CONFIG: ±1000°/s (2.6)
         && mpuWrite(0x1C, 0x10);    // ACCEL_CONFIG: ±8g (2.6)
  return ok;
}

// 14바이트(가속도 3, 온도, 자이로 3)를 읽어 온도는 버림
bool mpuRead(int16_t v[6]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  int16_t raw[7];
  for (uint8_t i = 0; i < 7; i++) {
    uint8_t hi = Wire.read(), lo = Wire.read();
    raw[i] = (int16_t)((hi << 8) | lo);
  }
  v[0] = raw[0]; v[1] = raw[1]; v[2] = raw[2];
  v[3] = raw[4]; v[4] = raw[5]; v[5] = raw[6];
  return true;
}

void imuStart() {
  int who = mpuWhoAmI();
  imuOk = (who >= 0) && mpuInit();
  Serial.print(F("I,IMU,"));
  if (imuOk) {
    Serial.print(F("ok,who=0x"));
    Serial.println(who, HEX);       // 정품 0x68. 호환품은 0x70·0x72 등이 나올 수 있음 — 값만 잘 나오면 사용 가능
  } else {
    Serial.println(F("not_found"));
  }
  if (Wire.getWireTimeoutFlag()) Wire.clearWireTimeoutFlag();
}

// ---------------- 부저 패턴 (비차단) ----------------
// 켜짐/꺼짐 시간(ms)을 번갈아 적고 0으로 끝냄
const uint16_t PAT_CONFIRM[] = {80, 0};
const uint16_t PAT_ALERT[] = {200, 150, 200, 150, 200, 0};
const uint16_t *pattern = nullptr;
uint8_t patIdx = 0;
uint32_t patSince = 0;

void beepStart(const uint16_t *p) {
  pattern = p;
  patIdx = 0;
  patSince = millis();
  digitalWrite(PIN_BUZZER, HIGH);
}

void beepStop() {
  pattern = nullptr;
  digitalWrite(PIN_BUZZER, LOW);
}

void beepUpdate() {
  if (!pattern) return;
  if (millis() - patSince < pattern[patIdx]) return;
  patSince = millis();
  patIdx++;
  if (pattern[patIdx] == 0) { beepStop(); return; }
  digitalWrite(PIN_BUZZER, (patIdx % 2 == 0) ? HIGH : LOW);   // 짝수 칸 = 켜짐
}

// ---------------- 명령 처리 ----------------
char cmdBuf[40];
uint8_t cmdLen = 0;
bool cmdOverflow = false;

void reply(const __FlashStringHelper *head, const char *target, const __FlashStringHelper *reason = nullptr) {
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
  // "C,대상,값" 을 쉼표로 나눔
  char *head = strtok(line, ",");
  char *target = strtok(nullptr, ",");
  char *arg = strtok(nullptr, ",");
  if (!head || strcmp(head, "C") != 0 || !target) { reply(F("E,"), "CMD", F("BAD_FORMAT")); return; }

  long v;
  if (strcmp(target, "PING") == 0) {
    reply(F("A,"), "PING");
  } else if (strcmp(target, "LED") == 0) {
    if (!parseInt(arg, 0, 100, v)) { reply(F("E,"), "LED", F("RANGE")); return; }
    analogWrite(PIN_LED, (int)(v * 255 / 100));
    reply(F("A,"), "LED");
  } else if (strcmp(target, "SERVO") == 0) {
    if (!parseInt(arg, 0, 180, v)) { reply(F("E,"), "SERVO", F("RANGE")); return; }
    blind.write((int)v);
    reply(F("A,"), "SERVO");
  } else if (strcmp(target, "BEEP") == 0) {
    if (arg && strcmp(arg, "confirm") == 0) beepStart(PAT_CONFIRM);
    else if (arg && strcmp(arg, "alert") == 0) beepStart(PAT_ALERT);
    else if (arg && strcmp(arg, "off") == 0) beepStop();
    else { reply(F("E,"), "BEEP", F("BAD_PATTERN")); return; }
    reply(F("A,"), "BEEP");
  } else {
    reply(F("E,"), target, F("UNKNOWN_TARGET"));
  }
}

void readCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (cmdOverflow) reply(F("E,"), "CMD", F("TOO_LONG"));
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
    Serial.print(F("B,"));
    Serial.println(swStable == LOW ? 1 : 0);
  }
}

// ---------------- setup / loop ----------------
uint32_t nextImu = 0, lastLight = 0;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_SWITCH, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogWrite(PIN_LED, 0);
  digitalWrite(PIN_BUZZER, LOW);
  blind.attach(PIN_SERVO);
  blind.write(SERVO_START_ANGLE);

  Wire.begin();
  Wire.setClock(100000);                // 큐브까지 1m 선이라 400kHz 대신 기본 100kHz (14바이트 약 1.6ms)
  Wire.setWireTimeout(3000, true);      // 3ms 안에 안 끝나면 버스 리셋 — 접촉 불량에 멈추지 않게 (2.5)

  Serial.println(F("I,BOOT,cube_arduino v1"));
  imuStart();
  swStable = swLast = digitalRead(PIN_SWITCH);
  Serial.print(F("B,"));
  Serial.println(swStable == LOW ? 1 : 0);
  nextImu = micros();
}

void loop() {
  readCommands();
  readSwitch();
  beepUpdate();

  // IMU 100Hz: 예정 시각 기준으로 다음 시각을 잡아 평균 주기를 정확히 10ms로 유지
  uint32_t now = micros();
  if ((int32_t)(now - nextImu) >= 0) {
    nextImu += IMU_PERIOD_US;
    if ((int32_t)(now - nextImu) > (int32_t)IMU_PERIOD_US * 10) nextImu = now + IMU_PERIOD_US;   // 크게 밀리면 따라잡지 않고 다시 맞춤
    if (imuOk) {
      int16_t v[6];
      uint32_t ms = millis();
      if (mpuRead(v)) {
        Serial.print(F("D,")); Serial.print(ms);
        for (uint8_t i = 0; i < 6; i++) { Serial.print(','); Serial.print(v[i]); }
        Serial.println();
      } else {
        imuOk = false;
        lastImuRetry = millis();
        Serial.println(F("E,IMU,READ_FAIL"));
        if (Wire.getWireTimeoutFlag()) Wire.clearWireTimeoutFlag();
      }
    } else if (millis() - lastImuRetry >= IMU_RETRY_MS) {
      lastImuRetry = millis();
      imuStart();                         // 선이 다시 붙으면 자동 복구
    }
  }

  if (millis() - lastLight >= LIGHT_PERIOD_MS) {
    lastLight += LIGHT_PERIOD_MS;
    Serial.print(F("L,"));
    Serial.println(analogRead(PIN_LIGHT));
  }
}
