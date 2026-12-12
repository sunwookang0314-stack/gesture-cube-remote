/*
  제스처 큐브 리모컨 — Arduino UNO 펌웨어
  기준: docs/AIoT_기말프로젝트_방향성_최종.md 2.5(핀), 2.6(Serial 규칙)

  핀
    MPU6050(GY-521)  SDA A4, SCL A5, VCC 5V, GND   (I2C 0x68, AD0 미연결)
    ★ 12/10 배선(트랜지스터 없음, LED 4개를 핀에 하나씩)에 맞춘 판 — 원본(v2)과 다른 곳은 LED·스위치·스피커 핀과 A0
    조도센서(CdS)     A0 — 지금 배선엔 없음. LIGHT_SENSOR=false면 A0를 내부 풀업으로 묶어 늘 밝음(약 1023)으로 보냄
    스위치           D7 (INPUT_PULLUP, 누르면 LOW)   ※ D2를 LED가 써서 옮김. 스위치는 나노 쪽이라 여긴 비어 있음 (늘 B,0)
    LED 램프          D2·D3·D4·D5 → 저항 → LED 하나씩 → GND   ※ 무드등 = 이 램프 (C,LED,0~100, 네 개가 같이 밝아짐)
    부저(능동)        D8 → 저항 → 부저 + , 부저 − → GND
    (서보는 뺐음 12/9 — 블라인드는 허브에서 상태만 바꾸는 가상 장치. D9 비어 있음, Servo 라이브러리도 필요 없음)
    음성 스피커       D12 → 1kΩ → 스피커 RX, 스피커 TX → D11, BUSY → D10   (DFRobot DFR1173, UART 9600)   ※ D3~D5를 LED가 써서 옮김. 지금 배선엔 없음
                     ※ D11은 배선만 해 두고 읽지 않음 (SoftwareSerial 수신 인터럽트가 IMU 타이밍을 흔들지 않게)

  Serial 115200, 한 줄 = 한 메시지, 맨 앞 머리표로 종류 구분
    Arduino → PC
      D,ms,ax,ay,az,gx,gy,gz   IMU 원시 int16, 100Hz 고정 (±8g / ±1000°/s, 단위 변환은 Python)
      L,값                     조도 0~1023, 5Hz
      B,상태                   스위치 1=누름 0=뗌 (바뀔 때만)
      P,상태                   스피커 1=재생 중 0=멈춤 (BUSY 핀, 바뀔 때만) — 마이크 소리 인식을 만들면 재생 중 멈추는 데 씀 (연동 예정)
      A,대상                   명령 응답(ACK)
      E,대상,이유              오류 (ASCII)
      I,내용                   부팅·상태 정보 (2.6 표에 없는 추가 머리표, 사람이 보는 용도)
    PC → Arduino
      C,LED,0~100              LED 램프 밝기 (네 개 같이)
      C,BEEP,confirm|alert|off 부저 패턴
      C,VOICE,1~999|stop       음성 파일 재생(파일 번호) / 멈춤 → 스피커로 패킷을 다 보낸 뒤 A,VOICE (약 10ms, 재생 끝은 P,0으로 앎)
      C,VOL,0~30               스피커 음량 → 다 보낸 뒤 A,VOL
                               ※ ACK 전에 다음 명령을 보내면 그 바이트가 사라질 수 있음 → 꼭 ACK를 기다림
      C,PING                   연결 확인 → A,PING

  delay() 금지: 모든 동작은 millis()/micros() 기반 비차단 (부저 패턴 중에도 IMU 100Hz 유지)
*/
#include <Wire.h>
#include <SoftwareSerial.h>

// ---------------- 핀·설정 ----------------
const uint8_t PIN_LIGHT = A0;
const bool LIGHT_SENSOR = false;           // 조도센서를 다시 달면 true (false면 A0가 떠서 값이 흔들리지 않게 내부 풀업 → 약 1023 = 밝음)
const uint8_t PIN_SWITCH = 7;
const uint8_t LED_MASK = 0b00111100;       // LED 핀 D2·D3·D4·D5 (UNO의 D0~D7 = PORTD 0~7번 비트). 핀을 바꾸면 이 비트만 고침
const uint8_t PIN_BUZZER = 8;
const uint8_t PIN_VOICE_BUSY = 10;         // 스피커 BUSY: 재생 중 LOW
const uint8_t PIN_VOICE_RX = 11;           // ← 스피커 TX (읽지 않음)
const uint8_t PIN_VOICE_TX = 12;           // → 1kΩ → 스피커 RX

const uint8_t MPU_ADDR = 0x68;
const uint32_t IMU_PERIOD_US = 10000;     // 100Hz
const uint32_t LIGHT_PERIOD_MS = 200;     // 5Hz
const uint32_t DEBOUNCE_MS = 20;
const uint32_t IMU_RETRY_MS = 1000;       // 센서가 빠졌을 때 다시 붙여 보는 간격

SoftwareSerial voice(PIN_VOICE_RX, PIN_VOICE_TX);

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

void imuStart(bool retry) {
  int who = mpuWhoAmI();
  imuOk = (who >= 0) && mpuInit();
  if (retry && !imuOk) {            // 다시 붙여 보기 실패는 안 찍음 (센서 없는 보드에서 1초마다 줄이 쌓이지 않게). 빠진 순간은 E,IMU,READ_FAIL
    if (Wire.getWireTimeoutFlag()) Wire.clearWireTimeoutFlag();
    return;
  }
  Serial.print(F("I,IMU,"));
  if (imuOk) {
    Serial.print(F("ok,who=0x"));
    Serial.println(who, HEX);       // 정품 0x68. 호환품은 0x70·0x72 등이 나올 수 있음 — 값만 잘 나오면 사용 가능
  } else {
    Serial.println(F("not_found"));
  }
  if (Wire.getWireTimeoutFlag()) Wire.clearWireTimeoutFlag();
}

// ---------------- LED 4개 밝기 (소프트웨어 PWM) ----------------
// D2·D4는 PWM 핀이 아니라 analogWrite를 못 쓴다 → Timer2가 0.1ms마다 인터럽트를 걸고,
// 100칸(10ms = 100Hz) 중 앞의 ledDuty칸 동안만 네 핀을 같이 켠다. loop가 바빠도 밝기가 안 흔들림
// Timer2를 쓰는 다른 기능(D3·D11 analogWrite, tone())은 이 펌웨어에 없음 — 부저는 능동이라 digitalWrite
volatile uint8_t ledDuty = 0;              // 0~100 (C,LED 값 그대로)

ISR(TIMER2_COMPA_vect) {
  static uint8_t tick = 0;
  if (tick < ledDuty) PORTD |= LED_MASK; else PORTD &= ~LED_MASK;
  if (++tick >= 100) tick = 0;
}

void ledBegin() {
  DDRD |= LED_MASK;                        // 네 핀 출력
  TCCR2A = _BV(WGM21);                     // CTC: OCR2A까지 세고 0으로
  TCCR2B = _BV(CS21);                      // 분주 8 → 16MHz / 8 = 2MHz
  OCR2A = 199;                             // 2MHz / 200 = 10kHz (0.1ms)
  TIMSK2 = _BV(OCIE2A);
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

// ---------------- 음성 스피커 (비차단) ----------------
// DFRobot_SerialMP3 라이브러리는 보낸 뒤 delay(10) + ACK를 최대 1초 기다려서 쓰지 않고, 같은 패킷을 직접 보낸다.
//   7E 명령 00 02 값H 값L EF   (재생 0x03 파일 번호, 음량 0x06, 멈춤 0x16)
// SoftwareSerial 송신은 1바이트(약 1ms) 동안 인터럽트를 막으므로 loop 한 바퀴에 1바이트씩만 보냄
//   → 패킷 하나(7바이트)가 약 7번의 loop에 나뉘어 나가고, IMU 100Hz 주기는 최대 1ms만 흔들림
// 인터럽트가 막힌 1ms 동안 PC(115200bps)에서 오는 바이트는 수신 버퍼(2바이트)를 넘으면 사라진다 (PR #13 찬희 리뷰)
//   → A,VOICE / A,VOL은 패킷의 마지막 바이트를 보낸 뒤에 보냄. hub는 ACK를 받아야 다음 명령을 보내므로
//     패킷을 보내는 동안엔 PC에서 아무것도 안 옴. 한 번에 패킷 하나만 (보내는 중에 또 오면 E,…,BUSY)
void reply(const __FlashStringHelper *head, const char *target, const __FlashStringHelper *reason = nullptr);   // 아래 명령 처리부에 있음
const uint8_t VOICE_PLAY = 0x03, VOICE_VOLUME = 0x06, VOICE_STOP = 0x16;
uint8_t vpkt[7];
uint8_t vpos = 7;                          // 7 = 보낼 것 없음
const char *vackTarget = nullptr;          // 다 보내면 A,<이것>

bool voiceSend(uint8_t cmd, uint16_t val, const char *ackTarget) {
  if (vpos < 7) return false;
  const uint8_t p[7] = {0x7E, cmd, 0x00, 0x02, (uint8_t)(val >> 8), (uint8_t)(val & 0xFF), 0xEF};
  memcpy(vpkt, p, 7);
  vpos = 0;
  vackTarget = ackTarget;
  return true;
}

void voiceUpdate() {
  if (vpos >= 7) return;
  voice.write(vpkt[vpos++]);
  if (vpos == 7) reply(F("A,"), vackTarget);
}

// BUSY 핀 (디바운스, 바뀔 때만 P줄). 스피커를 안 꽂았으면 풀업 때문에 늘 P,0
int busyStable = HIGH, busyLast = HIGH;
uint32_t busyChanged = 0;

void readVoiceBusy() {
  int r = digitalRead(PIN_VOICE_BUSY);
  if (r != busyLast) { busyLast = r; busyChanged = millis(); }
  if (r != busyStable && millis() - busyChanged >= DEBOUNCE_MS) {
    busyStable = r;
    Serial.print(F("P,"));
    Serial.println(busyStable == LOW ? 1 : 0);
  }
}

// ---------------- 명령 처리 ----------------
char cmdBuf[40];
uint8_t cmdLen = 0;
bool cmdOverflow = false;

void reply(const __FlashStringHelper *head, const char *target, const __FlashStringHelper *reason) {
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
    ledDuty = (uint8_t)v;
    reply(F("A,"), "LED");
  } else if (strcmp(target, "BEEP") == 0) {
    if (arg && strcmp(arg, "confirm") == 0) beepStart(PAT_CONFIRM);
    else if (arg && strcmp(arg, "alert") == 0) beepStart(PAT_ALERT);
    else if (arg && strcmp(arg, "off") == 0) beepStop();
    else { reply(F("E,"), "BEEP", F("BAD_PATTERN")); return; }
    reply(F("A,"), "BEEP");
  } else if (strcmp(target, "VOICE") == 0) {
    bool ok;
    if (arg && strcmp(arg, "stop") == 0) ok = voiceSend(VOICE_STOP, 0, "VOICE");
    else if (parseInt(arg, 1, 999, v)) ok = voiceSend(VOICE_PLAY, (uint16_t)v, "VOICE");
    else { reply(F("E,"), "VOICE", F("RANGE")); return; }
    if (!ok) reply(F("E,"), "VOICE", F("BUSY"));
    // A,VOICE는 voiceUpdate()가 패킷을 다 보낸 뒤에
  } else if (strcmp(target, "VOL") == 0) {
    if (!parseInt(arg, 0, 30, v)) { reply(F("E,"), "VOL", F("RANGE")); return; }
    if (!voiceSend(VOICE_VOLUME, (uint16_t)v, "VOL")) reply(F("E,"), "VOL", F("BUSY"));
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
  if (!LIGHT_SENSOR) pinMode(PIN_LIGHT, INPUT_PULLUP);
  ledBegin();
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);
  pinMode(PIN_VOICE_BUSY, INPUT_PULLUP);
  voice.begin(9600);
  voice.stopListening();                // 수신 인터럽트 끔 — 보내기만 함

  Wire.begin();
  Wire.setClock(100000);                // 큐브까지 1m 선이라 400kHz 대신 기본 100kHz (14바이트 약 1.6ms)
  Wire.setWireTimeout(3000, true);      // 3ms 안에 안 끝나면 버스 리셋 — 접촉 불량에 멈추지 않게 (2.5)

  Serial.println(F("I,BOOT,cube_arduino v2-led4"));
  imuStart(false);                  // 부팅 때는 ok든 not_found든 한 번 찍음 (허브가 이 줄로 부팅 끝을 앎)
  swStable = swLast = digitalRead(PIN_SWITCH);
  Serial.print(F("B,"));
  Serial.println(swStable == LOW ? 1 : 0);
  busyStable = busyLast = digitalRead(PIN_VOICE_BUSY);
  Serial.print(F("P,"));
  Serial.println(busyStable == LOW ? 1 : 0);
  nextImu = micros();
}

void loop() {
  readCommands();
  readSwitch();
  beepUpdate();
  readVoiceBusy();
  voiceUpdate();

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
      imuStart(true);                     // 선이 다시 붙으면 자동 복구 (I,IMU,ok는 붙었을 때만 찍힘)
    }
  }

  if (millis() - lastLight >= LIGHT_PERIOD_MS) {
    lastLight += LIGHT_PERIOD_MS;
    Serial.print(F("L,"));
    Serial.println(analogRead(PIN_LIGHT));
  }
}
