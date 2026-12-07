"""자동 분할 (방향성 문서 3.2·3.3). 수집 파일에서 학습 창을 자를 때와 시연 때 같은 Segmenter를 쓴다.

감지: |가속도 크기 - 정지 기준| > ACC_TH  또는  자이로 크기 > GYR_TH
  문서 3.3은 '가속도 크기 변화'만 적었지만, 다이얼처럼 돌리기(rotate)는 가속도 크기가 거의 안 변해서
  자이로 조건을 같이 둔다.
창: 감지 시점 PRE 샘플 전부터 WIN(150) 샘플. Segmenter(시연)·idle·폰 녹화는 창끼리 안 겹치고,
  스위치로 찍은 idle 아닌 동작만 누름마다 따로 잘라 겹칠 수 있다(cut_windows 참고).
쿨다운: idle이 아닌 동작이 인식되면 hold() → 창 끝에서 1.5초(150샘플) 동안 감지 안 함. 파일에서 창을 자를 때 쓰는
  샘플 수 기준이고, 시연(realtime.py)은 같은 1.5초를 실제 시간으로 잰다 (IMU가 잠깐 끊겨도 늘어나지 않게).
  시연 때는 LLM 응답·ACK가 끝날 때까지 paused=True로 둔다 (4.4-A P2).
"""
from collections import Counter, deque

import numpy as np

from imu import FS, WIN, to_units

ACC_TH = 0.25        # g
GYR_TH = 60.0        # °/s
PRE = 25             # 감지 0.25초 전부터 창을 연다 (동작 시작 부분이 잘리지 않게)
COOLDOWN = int(1.5 * FS)


class Segmenter:
    def __init__(self):
        self.buf = deque(maxlen=WIN)   # 창이 완성되는 순간 버퍼 = 그 창 전체
        self.n = 0                     # 지금까지 받은 샘플 수 (= 다음 샘플의 번호)
        self.start = None              # 열려 있는 창의 시작 번호
        self.trig = None               # 그 창을 연 감지 번호
        self.free = 0                  # 이 번호부터 새 창을 열 수 있다 (앞 창과 안 겹치게)
        self.resume = 0                # 쿨다운: 이 번호 전에는 감지 안 함
        self.paused = False            # LLM 응답·ACK 기다리는 동안 True
        self.ref = 1.0                 # 정지 때 가속도 크기 (센서 오차 보정용, 천천히 따라감)

    def moving(self, sample):
        acc, gyr = to_units(sample)
        dev = abs(float(np.linalg.norm(acc)) - self.ref)
        hit = dev > ACC_TH or float(np.linalg.norm(gyr)) > GYR_TH
        if not hit:
            self.ref += 0.02 * (float(np.linalg.norm(acc)) - self.ref)
        return hit

    def push(self, sample):
        """샘플(int16[6]) 하나를 넣는다. 창이 완성되면 (감지 번호, 시작 번호, 창 int16[150,6]), 아니면 None."""
        i = self.n
        self.n += 1
        self.buf.append(sample)
        hit = self.moving(sample)
        if self.start is None and hit and not self.paused and i >= self.resume:
            self.start = max(i - PRE, self.free, self.n - len(self.buf))
            self.trig = i
        if self.start is not None and self.n - self.start == WIN:
            win = np.array(self.buf, dtype=np.int16)
            out = (self.trig, self.start, win)
            self.free = self.resume = self.n
            self.start = self.trig = None
            return out
        return None

    def hold(self, samples=COOLDOWN):
        """idle이 아닌 동작을 인식했을 때 부른다: 지금부터 samples 동안 감지 안 함."""
        self.resume = max(self.resume, self.n + samples)


def cut_windows(raw, btn, label, switch=True, info=None):
    """수집 파일 하나 → [(시작 번호, 창 int16[150,6], 구간 번호)], 모두 label 라벨.
    구간 번호 = 몇 번째 누름에서 잘린 창인지 (train/val/test를 이 단위로 나눈다. 스위치 없는 파일은 창마다 다른 음수).

    idle이 아닌 동작 + 스위치: 누른 구간마다 창 하나. 그 동작의 움직임 시작 PRE 샘플 전부터 WIN이다(시연 때 쉬다가
    처음 감지한 창과 같은 자리). 움직임 시작 = 누름 안 첫 감지에서, 쉼이 JOIN 샘플 이하로 이어진 움직임의 맨 앞.
    앞 반복의 창과 겹쳐도 된다: 1.5초보다 빨리 반복하면 창끼리 안 겹치게 할 때 창이 앞 창 끝에 붙어 동작 중간부터
    잘리고 마지막 반복은 빠졌다. 버리는 경우 (info["drop"]에 이유별로 센다):
      움직임이 누르기 PRE 샘플 넘게 전에 시작함 / 움직임 시작 앞 PRE(double_tap은 LEAD) 샘플 안에 다른 움직임이 있음
      (두 번 두드리기를 누르기 전에 시작하면 둘째 탭만 든 창이 double_tap 라벨로 남는다) / 창이 파일 끝을 넘음 /
      앞 누름과 같은 움직임(동작 도중 스위치가 잠깐 떨어졌다 다시 눌림).
    info["delay"]에는 누름 시작 → 누름 안 첫 감지 샘플 수를 모은다. 0~3에 몰리면 누르는 충격이거나 누르면서 같이
    움직인 것이다. 스위치가 큐브에 붙어 있으면 누르는 충격이 움직임 시작으로 잡혀 늦게 시작한 동작 뒷부분이 잘리니 뗀다.
    idle + 스위치: 누른 구간 안에서 잘린 창을 전부 쓴다 (문서 3.2). 창끼리는 안 겹친다.
    switch=False(폰 녹화처럼 스위치 없는 파일)는 창 하나하나를 한 번의 동작으로 센다 (쿨다운은 시연과 같음).
    """
    btn = np.asarray(btn)
    press = np.diff(btn, prepend=0) == 1
    if switch and not press.any():
        raise ValueError("스위치를 한 번도 안 누른 수집 파일이다 (스위치 배선 D2 확인). 폰 녹화면 switch=False")
    seg_id = np.cumsum(press) * (btn == 1)          # 누른 구간마다 1, 2, 3 ... / 안 누름 0
    if switch and label != "idle":
        return _per_press(raw, seg_id, LEAD if label == "double_tap" else PRE, info if info is not None else {})
    seg, out = Segmenter(), []
    for s in raw:
        w = seg.push(s)
        if w is None:
            continue
        trig, start, win = w
        if not switch:
            if label != "idle":
                seg.hold()                           # 시연처럼 동작을 인식할 때마다 쿨다운
            out.append((start, win, -(trig + 1)))
        elif seg_id[trig]:
            out.append((start, win, int(seg_id[trig])))
    return out


JOIN = 10            # 감지 사이가 이 이하면 한 움직임으로 이어 본다
LEAD = 40            # double_tap: 움직임 시작 앞 0.4초(두드리기 간격보다 길게) 안에 다른 움직임이 있으면 버린다.
                     # 다른 동작은 PRE만 본다 (그보다 앞 움직임은 창 밖이라 창이 깨끗하다)


def _per_press(raw, seg_id, lead, info):
    s = Segmenter()
    hit = np.array([s.moving(x) for x in raw], bool)
    H = np.flatnonzero(hit)
    drop, delay = info.setdefault("drop", Counter()), info.setdefault("delay", [])
    out, prev = [], None
    for sid in range(1, int(seg_id.max()) + 1):
        idx = np.flatnonzero(seg_id == sid)
        on = idx[hit[idx]]
        if len(on) == 0:
            drop["누름 안에 움직임 없음"] += 1
            continue
        delay.append(int(on[0] - idx[0]))
        p = int(np.searchsorted(H, on[0]))
        while p > 0 and H[p] - H[p - 1] <= JOIN:
            p -= 1
        a, last, prev = int(H[p]), prev, int(H[p])
        start = max(a - PRE, 0)
        if a == last:
            drop["앞 누름과 같은 움직임"] += 1
        elif a < idx[0] - PRE:
            drop["누르기 0.25초 넘게 전에 움직임 시작"] += 1
        elif hit[max(a - lead, 0):a].any():
            drop[f"움직임 시작 앞 {lead / 100:g}초 안에 다른 움직임"] += 1
        elif start + WIN > len(raw):
            drop["창이 파일 끝을 넘음"] += 1
        else:
            out.append((start, np.asarray(raw[start:start + WIN], np.int16), sid))
    return out
