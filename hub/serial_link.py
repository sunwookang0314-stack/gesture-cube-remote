"""Arduino Serial 연결 (방향성 문서 2.6). 읽는 스레드 하나가 머리표별로 나눈다.

    link = SerialLink("/dev/ttyACM0")
    link.start(on_imu)                  # on_imu(t, raw6) — D줄마다 (100Hz), 읽는 스레드에서 불림
    err = link.command("SERVO", 90)     # A,SERVO를 받으면 None, E,SERVO,코드면 "코드", 1초 안에 없으면 "ack_timeout"
    link.light_raw                      # 마지막 L 값 (0~1023, 5Hz)
    link.voice_playing                  # 마지막 P 값 — 스피커 재생 중이면 True (마이크 인식을 만들면 그동안 멈추는 데 연결 예정)

명령은 한 번에 하나만 보낸다 (메인 루프의 처리 스레드 하나만 부름). 응답을 기다리는 동안에도
읽는 스레드는 계속 D줄을 받으므로 IMU가 끊기지 않는다.
"""
import glob
import queue
import threading
import time

try:
    import serial
except ImportError:          # 가짜 모드(--fake)에서는 없어도 됨
    serial = None


def find_port():
    """젯슨 /dev/ttyACM*, 맥 /dev/cu.usbmodem*, 리눅스 /dev/ttyUSB* 중 첫 번째."""
    for pat in ("/dev/ttyACM*", "/dev/cu.usbmodem*", "/dev/ttyUSB*", "/dev/cu.usbserial*"):
        found = sorted(glob.glob(pat))
        if found:
            return found[0]
    return None


class SerialLink:
    def __init__(self, port="auto", baud=115200, ack_timeout=1.0, on_info=None):
        self.port = find_port() if port in (None, "auto") else port
        self.baud, self.ack_timeout = baud, ack_timeout
        self.on_info = on_info or (lambda line: None)    # I·E줄 (기록용)
        self.light_raw = None
        self.voice_playing = False
        self.imu_ok = threading.Event()
        self.booted = threading.Event()       # I,IMU 줄(ok든 not_found든)을 받음 = 부팅 끝, 명령 받을 준비
        self._acks = queue.Queue()
        self._lock = threading.Lock()
        self._ser = None
        self._stop = False
        self.bad_lines = 0

    def start(self, on_imu, wait_imu_sec=5.0):
        if serial is None:
            raise SystemExit("pyserial이 없다: pip install pyserial")
        if not self.port:
            raise SystemExit("Arduino 포트를 못 찾음 (config.json의 serial_port를 직접 적기)")
        self._ser = serial.Serial(self.port, self.baud, timeout=0.2)
        self._on_imu = on_imu
        threading.Thread(target=self._read_loop, daemon=True, name="serial-read").start()
        # 포트를 열면 UNO가 리셋됨 → I,IMU 줄을 기다린 뒤 시작 (2.6). IMU가 없는 보드(포트 두 개일 때 UNO)는 not_found로 옴
        if not self.booted.wait(wait_imu_sec):
            self.on_info(f"I,WARN,no_imu_line_in_{wait_imu_sec}s")
        return self

    def _read_loop(self):
        buf = b""
        while not self._stop:
            try:
                buf += self._ser.read(self._ser.in_waiting or 1)
            except Exception as e:               # USB가 빠짐
                if self._stop:                   # 끝낼 때 닫아서 난 것
                    return
                self.on_info(f"E,SERIAL,{type(e).__name__}")
                self._acks.put(("*", "SERIAL_LOST"))
                return
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                self._line(raw.decode("ascii", "replace").strip())

    def _line(self, line):
        p = line.split(",")
        try:
            if p[0] == "D" and len(p) == 8:
                self._on_imu(time.time(), [int(v) for v in p[2:8]])
                if not self.imu_ok.is_set():     # 인사 줄을 놓쳐도(이미 켜져 있던 나노 등) D줄이 오면 IMU는 살아 있음
                    self.imu_ok.set()
                    self.booted.set()
            elif p[0] == "L":
                self.light_raw = int(p[1])
            elif p[0] == "A":
                self._acks.put((p[1], None))
            elif p[0] == "E":
                self.on_info(line)
                self._acks.put((p[1], p[2] if len(p) > 2 else "ERROR"))
            elif p[0] == "I":
                self.on_info(line)
                if len(p) > 2 and p[1] == "IMU":
                    if p[2] == "ok":
                        self.imu_ok.set()
                    self.booted.set()
            elif p[0] == "P":
                self.voice_playing = p[1] == "1"
            elif p[0] == "B" or not line:
                pass
            else:
                self.bad_lines += 1
        except (ValueError, IndexError):
            self.bad_lines += 1

    def command(self, target, value=None):
        """C,대상[,값] 보내고 응답 기다림. 성공 None, 실패는 이유 문자열."""
        msg = f"C,{target}" + (f",{value}" if value is not None else "") + "\n"
        with self._lock:
            while not self._acks.empty():
                self._acks.get_nowait()
            try:
                self._ser.write(msg.encode("ascii"))
            except Exception as e:
                return f"serial_write:{type(e).__name__}"
            end = time.monotonic() + self.ack_timeout
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    return "ack_timeout"
                try:
                    tgt, err = self._acks.get(timeout=left)
                except queue.Empty:
                    return "ack_timeout"
                if tgt in (target, "CMD", "*"):          # E,CMD,BAD_FORMAT도 이 명령의 실패
                    return None if err is None else err.lower()
                if tgt == "IMU":                          # E,IMU,READ_FAIL은 명령 응답이 아님
                    continue

    def close(self):
        self._stop = True
        if self._ser:
            self._ser.close()
