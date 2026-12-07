"""다이얼 모드 (방향성 문서 3.4, 4.4-A P4).

밝기 = 시작 밝기 + 회전 각도 / deg_per_step   (0~100으로 자름)
  - 자이로는 각속도 → 시간으로 적분해서 각도
  - 회전축은 센서 z축이 아니라 **가속도로 구한 '위' 방향** → 큐브를 뒤집어도 같은 쪽으로 돌리면 같은 쪽으로 움직임
    (가만히 있을 때 가속도계는 위쪽으로 1g를 읽음. 위 방향 단위벡터 · 자이로 = 세상 기준 수직축 회전 속도)
  - 0이나 100에 닿은 뒤 반대로 돌리면 바로 반응하게, 각도가 아니라 밝기를 쌓는다

끝: 첫 회전 뒤 stop_sec 동안 안 돌림 / 시작하고 start_wait_sec 동안 회전 없음 / tap (메인 루프가 end("tap"))
"""
import threading

import numpy as np

ACC_LSB_PER_G = 4096.0
GYRO_LSB_PER_DPS = 32.8


class Dial:
    def __init__(self, cfg, on_end):
        self.deg_per_step = cfg["deg_per_step"]
        self.sign = cfg["sign"]
        self.rot_dps, self.deadband = cfg["rot_dps"], cfg["deadband_dps"]
        self.stop_sec, self.start_wait = cfg["stop_sec"], cfg["start_wait_sec"]
        self.on_end = on_end                  # on_end(reason, gen) — IMU 읽는 스레드에서 불림
        self._lock = threading.Lock()
        self.active = False
        self.level = 0
        self.gen = 0                          # 다이얼 세션 번호. 늦게 온 옛 세션의 종료가 새 세션을 끝내지 않게

    def start(self, level):
        """새 세션 시작. 세션 번호를 돌려준다."""
        with self._lock:
            self.gen += 1
            self.level_f = float(level)
            self.level = int(level)
            self.up = None
            self.t_last = self.t_start = None
            self.last_rot = None
            self.active = True
            return self.gen

    def end(self, reason, gen=None):
        """끝내기. 이미 끝났거나 gen이 지금 세션이 아니면 False (두 군데서 동시에 끝내도 한 번만 처리되게)."""
        with self._lock:
            if not self.active or (gen is not None and gen != self.gen):
                return False
            self.active = False
            self.reason = reason
            return True

    def push(self, t, raw6):
        if not self.active:
            return
        gen = self.gen                        # 이 샘플을 처리하는 동안 새 세션이 시작돼도 옛 세션 기준으로 끝냄
        acc = np.asarray(raw6[:3], dtype=float) / ACC_LSB_PER_G
        gyr = np.asarray(raw6[3:], dtype=float) / GYRO_LSB_PER_DPS
        if self.t_last is None:
            self.t_last = self.t_start = t
            self.up = acc
            return
        dt = min(max(t - self.t_last, 0.0), 0.05)            # 끊김이 있어도 한 번에 크게 튀지 않게
        self.t_last = t
        self.up = 0.98 * self.up + 0.02 * acc                 # 약 0.5초 저역 통과 → 돌리는 손 떨림은 걸러짐
        n = np.linalg.norm(self.up)
        if n < 0.3:                                           # 던지는 중 등 중력을 못 읽음
            return
        w = float(gyr @ (self.up / n))                        # 세상 기준 수직축 회전 속도 (°/s)
        if abs(w) > self.deadband:
            self.level_f = min(100.0, max(0.0, self.level_f + self.sign * w * dt / self.deg_per_step))
            self.level = int(round(self.level_f))
        if abs(w) > self.rot_dps:
            self.last_rot = t
        if self.last_rot is not None and t - self.last_rot >= self.stop_sec:
            reason = "still"
        elif self.last_rot is None and t - self.t_start >= self.start_wait:
            reason = "no_rotation"
        else:
            return
        if self.end(reason, gen):
            self.on_end(reason, gen)
