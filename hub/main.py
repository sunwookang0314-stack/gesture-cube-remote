"""메인 루프 — 큐브 동작·폰 명령·이벤트 → LLM 한 턴 → 장치 실행 → 보고 (방향성 문서 1장, 4.4-A P1~P9, 3.3, 3.4, 7장).

    python hub/main.py --fake                 # 부품·모델 없이: 키보드로 동작·명령 넣기 (아래 '키보드 입력')
    python hub/main.py --fake --script hub/demo_scenes.txt    # 시연 8장 2~10번을 자동으로
    python hub/main.py --check                # 초기화·점검만 하고 끝 (시연 8장 0번)
    python hub/main.py                        # 실물: Arduino(무드등 = D6 LED 램프 C,LED) + 선우 rec·run_turn + 찬희 mqtt_link
    python hub/main.py --gestures keys        # 실물 Arduino인데 동작 모델이 아직 없을 때 (동작은 키보드로)

부품은 따로따로 가짜로 바꿀 수 있다: --serial fake / --gestures keys / --llm rules / --light fake / --mqtt fake
팀원 모듈이 아직 없으면 경고를 찍고 가짜로 돈다.
  선우: gesture/realtime.py  GestureRecognizer().push(raw6) → None | {"gesture","conf","t"}, .paused
        llm/agent.py         run_turn(ctx, command, execute) → {"say","calls","state","ms"}
  조명: 기본은 UNO D6 LED 램프(config light_backend "serial" → C,LED,0~100). "module"이면 hub/light.py set(level) → None | 이유
  찬희: hub/mqtt_link.py     start(on_cmd), publish(topic, text)

키보드 입력 (--fake 또는 --gestures keys):
  shake / flip / tap / double_tap / rotate / idle [conf]   동작 (conf 기본 0.95)
  > 문장                                                  폰 명령 (cube/cmd로 온 것처럼)
  v (또는 mic) → (말하기)                                 음성 명령: USB 마이크 4초 녹음 → Whisper 받아쓰기 → 바로 폰 명령과 같은 길
  dark / bright                                           조도 (가짜 Arduino)
  night / day / now                                       시각 강제 (now = 실제 시계)
  upright                                                 지금 큐브 자세를 '바로 세움'으로 다시 기억 (config flip_sleep)
  turn 90 [초]                                            큐브를 수직축으로 돌리기 (다이얼 시험, 가짜 Arduino)
  flipcube                                                큐브 위아래 뒤집기 (가짜 Arduino)
  skip 분                                                 시계를 앞으로 (타이머·자동 확인 시험)
  lamp off / lamp on                                      무드등 연결 끊기 흉내 (가짜 무드등)
  wait 초 / state / quit
"""
import argparse
import array
import importlib
import inspect
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import wave
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "hub"), str(ROOT / "llm")]   # llm/rules.py가 cube_tools를 바로 import함

from llm.cube_tools import CONTEXT_KEYS, DEFAULT_MAPPING, MODE_PRESET, tool_result  # noqa: E402
from hub.dial import ACC_LSB_PER_G, Dial  # noqa: E402
from hub.stt import TranscriptionError, transcribe  # noqa: E402  (찬희 #43)

PRIO_CMD, PRIO_EVENT, PRIO_GESTURE = 0, 1, 2          # P3: 겹치면 명령 먼저
MODE_KO = {"study": "공부", "sleep": "수면", "away": "외출", "none": "없음"}
GESTURES_ALL = ["shake", "flip", "tap", "double_tap", "rotate", "idle"]
UP_COS, UP_HOLD = 0.7, 40                             # flip_sleep: 기준 방향(또는 그 반대)과 45° 안쪽이 0.4초 이어지면 그 방향으로 본다


def echo(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def initial_state():
    """시연 초기 상태 (8장 0번): 모드 none, 매핑 기본값, 조명 끔, 블라인드 열림 (타이머는 Hub.timer_end)."""
    return {"mode": "none", "light": 0, "blind": "open", "pending": None, "mapping": dict(DEFAULT_MAPPING)}


def voice_key(calls, say=""):
    """턴 결과 → config voice.files 키. 실패가 있으면 fail, 마지막 호출 (타이머 끄고 수면 모드 → set_mode:sleep).
    인자 하나짜리는 '이름:값'도 먼저 찾아봄. 호출 없이 말만 했으면 '이미 …'일 때만 already, 그 밖은 None(음성 없음)
    — "안녕"→"그건 제가 할 수 없어요", 소등 질문에 "아니"→"그대로 둘게요"에 '이미 그렇게 돼 있어요'가 나오지 않게."""
    if not calls:
        return "already" if say.lstrip().startswith("이미") else None
    if not all(r["ok"] for _, _, r in calls):
        return "fail"
    name, args, _ = calls[-1]
    if name == "set_light" and isinstance(args, dict) and args.get("level") == 0:
        return "light_off"
    vals = list(args.values()) if isinstance(args, dict) else []
    return f"{name}:{vals[0]}" if len(vals) == 1 and isinstance(vals[0], str) else name


class SerialLed:
    """무드등 (2.7): UNO D6 → NPN → LED 6개 램프. 밝기만 (C,LED,0~100, ACK = A,LED)."""
    def __init__(self, link):
        self.link = link

    def set(self, level, color=None):
        return self.link.command("LED", int(level))


class Hub:
    def __init__(self, cfg, link, light, mqtt, rec, run_turn, log_path):
        self.cfg, self.link, self.light, self.mqtt, self.rec, self.run_turn = cfg, link, light, mqtt, rec, run_turn
        self.topics = cfg["mqtt_topics"]
        self.q = queue.PriorityQueue()
        self._seq = itertools.count()
        self.busy = False
        self.stopped = False
        self.skew = 0.0                       # 'skip'으로 시계 앞당기기 (시험용)
        self.turn_t0 = None                   # 지금 턴의 입력 시각 (time.time) — 호출 로그 at_ms 기준
        self.force_tod = None
        self.state = initial_state()
        self.timer_end = None
        self.last_action = self.clock()
        self.last_idle_check = None
        self.pending_since = None
        self.dial = Dial(cfg["dial"], on_end=lambda reason, gen: self.put(PRIO_EVENT, ("dial_end", (gen, reason))))
        self.dial_session = 0                 # 지금(또는 마지막) 다이얼 세션 번호 — 옛 세션의 dial_end는 무시
        self.dial_closed_at = 0.0             # 다이얼을 마무리한 시각(time.time). 이보다 먼저 감지된 동작은 버림
        self.dial_sent, self.dial_sent_at = None, 0.0
        self.dial_open = False                # 다이얼을 시작했고 아직 마무리(finish_dial) 안 함
        self.dial_ok_level = 0                # 다이얼 중 마지막으로 쓰기에 성공한 밝기
        self.applied = {}                     # 이번 턴에 장치에 실제로 적용된 값 (부분 실패 때도 상태에 반영)
        self.imu_link = None                  # config imu_port가 있으면 IMU(D줄)만 받는 두 번째 링크 (나노)
        self.up = self.up_ref = None          # flip_sleep: 가속도로 본 '위' 방향(저역 통과), 허브를 켰을 때의 방향(= 바로 세움)
        self.up_n = self.side_n = 0
        self.side = "up"                      # 지금 큐브 방향 (up = 바로 세움, down = 뒤집힘)
        self.sleep_prev = None                # 뒤집어서 수면으로 들어가기 직전의 모드·조명·블라인드 (바로 세우면 되돌림)
        params = inspect.signature(run_turn).parameters
        self.turn_kw = {}                     # 선우 run_turn이 받는 것만 넘김
        if "timer_default_sec" in params:
            self.turn_kw["timer_default_sec"] = cfg["timer_default_sec"]
        if "url" in params and cfg.get("llm_url"):
            self.turn_kw["url"] = cfg["llm_url"].rstrip("/")
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.logf = open(log_path, "a", encoding="utf-8")
        self.log_path = log_path

    # ---------- 공통 ----------
    def clock(self):
        return time.time() + self.skew

    def log(self, kind, **kw):                # P9: 입력·context·호출·ACK·지연 전부 JSONL
        rec = {"t": round(self.clock(), 3), "kind": kind}
        if self.skew:                         # skip으로 시계를 앞당겼으면 실제 시각도 (tegrastats와 맞출 때 씀)
            rec["wall"] = round(time.time(), 3)
        self.logf.write(json.dumps({**rec, **kw}, ensure_ascii=False) + "\n")
        self.logf.flush()

    def put(self, prio, item):
        self.q.put((prio, next(self._seq), item))

    def wait_idle(self, timeout=30):
        end = time.time() + timeout
        while time.time() < end and (self.busy or not self.q.empty()):
            time.sleep(0.02)

    # ---------- 입력 ----------
    def track_up(self, acc):
        """큐브가 뒤집혀 있는지 본다 (config flip_sleep, 12/11 선우). Serial 읽는 스레드에서 100Hz.
        가만히 있을 때 가속도계는 위쪽으로 1g를 읽는다(dial.py와 같은 원리). 허브를 켠 뒤 큐브가 1초 가만히 있으면 그 방향을
        '바로 세움'으로 기억하고, 그 반대(또는 원래) 방향이 UP_HOLD 샘플 이어지면 orient 이벤트를 넣는다.
        12/10 실물 기록 4분(세게 흔들기·기울여 돌리기·세게 내려놓기 포함)에 돌렸을 때 뒤집기 5번의 10회만 잡혔다."""
        up = self.up = list(acc) if self.up is None else [0.95 * u + 0.05 * a for u, a in zip(self.up, acc)]
        ref = self.up_ref                     # upright(키보드 스레드)가 도중에 None으로 바꿔도 이 샘플은 읽어 둔 값으로 끝낸다
        if ref is None:                       # 기준 잡는 중: 가만히(크기 1g ± 15%, 저역 통과 값과 같은 방향) 100샘플 이어져야 잡는다
            a2, u2 = sum(a * a for a in acc) ** 0.5, sum(u * u for u in up) ** 0.5
            still = 0.85 * ACC_LSB_PER_G < a2 < 1.15 * ACC_LSB_PER_G and sum(a * u for a, u in zip(acc, up)) > 0.98 * a2 * u2
            self.up_n = self.up_n + 1 if still else 0
            if self.up_n >= 100:
                self.up_ref, self.side, self.side_n = tuple(up), "up", 0
                echo("   큐브 방향 기준을 잡음 — 지금 자세가 '바로 세움' (다르면 쓰는 자세로 가만히 두고 upright 입력)")
                if self.sleep_prev is not None:                   # 틀린 기준으로 들어가 있던 수면을 풀어 준다 (upright로 다시 잡은 경우)
                    self.put(PRIO_EVENT, ("orient", "up"))
            return
        n = (sum(u * u for u in up) * sum(r * r for r in ref)) ** 0.5
        c = sum(u * r for u, r in zip(up, ref)) / n if n else 0.0
        side = "down" if c < -UP_COS else "up" if c > UP_COS else None
        if side is None or side == self.side:
            self.side_n = 0
            return
        self.side_n += 1
        if self.side_n >= UP_HOLD:
            self.side, self.side_n = side, 0
            self.put(PRIO_EVENT, ("orient", side))

    def on_imu(self, t, raw6):                # Serial 읽는 스레드에서 100Hz로 불림
        if self.cfg.get("flip_sleep"):
            self.track_up(raw6[:3])
        if self.dial.active:
            self.dial.push(t, raw6)
        if self.rec is not None:
            ev = self.rec.push(raw6)
            if ev:
                self.put(PRIO_GESTURE, ("gesture", ev))

    def on_imu_lost(self):                    # IMU 링크 USB가 빠짐 (읽는 스레드에서). D줄이 안 오면 다이얼이 혼자 못 끝나서 여기서 끝냄
        gen = self.dial.gen
        if self.dial.active and self.dial.end("imu_lost", gen):
            self.put(PRIO_EVENT, ("dial_end", (gen, "imu_lost")))   # 처리 스레드가 finish_dial → dial_end 기록(reason imu_lost)

    def on_phone(self, text):                 # mqtt_link가 cube/cmd를 받으면
        self.put(PRIO_CMD, ("cmd", text))

    # ---------- 처리 스레드 (입력은 한 번에 하나, P3) ----------
    def run(self):
        while not self.stopped:
            try:
                _, _, item = self.q.get(timeout=0.05)
            except queue.Empty:
                item = None
            if item:
                self.busy = True
                try:
                    self.handle(item)
                except Exception as e:
                    echo(f"!! 처리 중 오류: {type(e).__name__}: {e}")
                    self.log("error", where=item[0], error=traceback.format_exc())
                finally:
                    self.busy = False
            self.tick()

    def handle(self, item):
        kind, val = item
        if kind == "gesture":
            self.on_gesture(val)
        elif kind in ("cmd", "voice"):
            self.on_command(val, source=kind)
        elif kind == "event" and val == "idle_check":
            if self.state["light"] > 0 and self.state["mode"] != "sleep" and not self.dial.active:
                self.turn(event="idle_check")
        elif kind == "orient":
            self.on_orient(val)
        elif kind == "dial_end":                                  # 이미 마무리했거나(명령이 먼저 처리) 옛 세션이면 무시
            gen, reason = val
            if self.dial_open and gen == self.dial_session:
                self.finish_dial(report=True, reason=reason)
            else:
                self.log("dial_end_stale", gen=gen, session=self.dial_session, reason=reason)

    def on_gesture(self, ev):
        g, conf = ev["gesture"], float(ev.get("conf", 1.0))
        t_det = ev.get("t")
        self.log("gesture", gesture=g, conf=round(conf, 3), dial=self.dial.active, t=t_det, got=round(time.time(), 3),   # got-t = 인식 대기(창 채우기+추론)
                 infer_ms=ev.get("infer_ms"))
        if t_det is not None and not self.dial_open and t_det < self.dial_closed_at:   # 다이얼 중(돌리는 손)에 감지된 늦은 결과
            echo(f"   ({g} — 다이얼 중 감지라 무시)")
            return
        if g == "idle":                                           # P1
            echo(f"   (idle {conf:.2f} — 무시)")
            return
        if g == "flip" and self.flip_sleep_on():                  # 수면 모드는 뒤집힌 '상태'로 정한다 → on_orient
            echo(f"   (flip {conf:.2f} — 수면 모드는 큐브 방향으로 정함, LLM 안 부름)")
            return
        if conf < self.cfg.get("conf_min_by", {}).get(g, self.cfg["conf_min"]):   # P1 (동작별 문턱이 있으면 그 값)
            echo(f"   인식 안 됨 ({g} conf {conf:.2f})")
            return
        if self.dial.active:                                      # P4: 다이얼 중엔 LLM에 안 보냄, tap은 종료
            if g == "tap" and self.dial.end("tap"):
                self.finish_dial(report=True, reason="tap")
            return
        if self.dial_open:                                        # 다이얼은 끝났는데 종료 이벤트가 아직 큐에 있음
            self.finish_dial(report=True, reason=getattr(self.dial, "reason", "still"))
        self.last_action = self.clock()
        echo(f"▶ 동작 {g} ({conf:.2f})")
        if conf < self.cfg["conf_min"] and hasattr(self.rec, "hold"):   # 인식기는 0.6 이상일 때만 쿨다운 1.5초를 건다 →
            self.rec.hold()                                             # conf_min_by로 더 낮게 통과한 동작은 여기서 건다
        # LLM 학습 데이터의 conf는 0.6~0.99다. 낮게 통과한 동작은 0.6으로 넘긴다 (실제 값은 위 gesture 로그에 있음)
        self.turn(gesture=g, conf=round(max(conf, self.cfg["conf_min"]), 2), t_in=ev.get("t"))

    def flip_sleep_on(self):                  # 폰으로 뒤집기의 뜻을 바꿨거나(remap) IMU 값이 아예 안 오면 예전처럼 LLM으로
        return bool(self.cfg.get("flip_sleep")) and self.up is not None and self.state["mapping"].get("flip") == "mode"

    def on_orient(self, side):
        """뒤집혀 있는 동안 수면 모드, 바로 세우면 들어가기 전 상태로 (12/11 선우). LLM을 거치지 않는다 —
        LLM 함수에는 모드를 끄는 것이 없고, v4는 뒤집기를 '시각·조도로 모드 고르기'로 학습했다.
        턴이 아니라서 call 로그는 안 남긴다(report_logs가 다음 턴의 호출로 붙인다). 결과는 flip_sleep·flip_wake·flip_fail로 남는다."""
        self.log("orient", side=side, mode=self.state["mode"])
        if not (self.flip_sleep_on() or (side == "up" and self.sleep_prev)):   # 뒤집힌 채 뒤집기 뜻을 바꿨어도 세우면 풀린다
            return
        if self.dial_open:                                        # 다이얼 중에 뒤집으면 다이얼을 먼저 끝냄 (on_command와 같음)
            self.dial.end("flip")
            self.finish_dial(report=False, reason="flip")
        self.last_action = self.clock()
        if side == "down":
            if self.state["mode"] == "sleep":                     # 폰 명령으로 이미 수면
                echo("   (큐브 뒤집힘 — 이미 수면 모드)")
                return
            echo("▶ 큐브 뒤집힘 → 수면 모드")
            prev, p = {k: self.state[k] for k in ("mode", "light", "blind")}, MODE_PRESET["sleep"]
            err = self.light.set(p["light"], color=self.cfg["mode_color"]["sleep"])
            if err:                                               # 조명이 안 바뀌었으면 상태도 그대로
                self.say("무드등이 응답하지 않아서 수면 모드로 바꾸지 못했어요.", kind="flip_fail", error=err)
                return
            self.state.update(p, mode="sleep")                    # 조명 10 + 가상 블라인드 닫힘 (LLM의 set_mode(sleep)와 같은 값)
            self.sleep_prev = prev
            self.mqtt.publish(self.topics["mode"], MODE_KO["sleep"])
            self.link.command("BEEP", "confirm")
            self.say("큐브를 뒤집어서 수면 모드로 전환했어요.", kind="flip_sleep", voice="set_mode:sleep")
            return
        if self.state["mode"] != "sleep":                         # 수면이 아닌데 바로 세움 (폰 명령으로 모드가 바뀌었음 등)
            self.sleep_prev = None
            return
        echo("▶ 큐브 바로 세움 → 수면 모드 해제")
        prev = self.sleep_prev or {"mode": "none", "light": self.state["light"], "blind": "open"}   # 폰 명령으로 들어온 수면: 조명은 그대로
        err = self.light.set(prev["light"], color=None if prev["light"] == 0 else self.cfg["mode_color"][prev["mode"]])
        if err:                                                   # sleep_prev는 남겨 둔다 → 다시 뒤집었다 세우면 같은 값으로 다시 시도
            self.say("무드등이 응답하지 않아서 수면 모드를 풀지 못했어요.", kind="flip_fail", error=err)
            return
        self.sleep_prev = None
        self.state.update(prev)
        if prev["light"] == 0:
            self.state["pending"] = None
        self.mqtt.publish(self.topics["mode"], MODE_KO[prev["mode"]])
        self.link.command("BEEP", "confirm")
        self.say(f"큐브를 바로 세워서 수면 모드를 해제했어요, 조명은 {prev['light'] or '꺼짐'}.", kind="flip_wake", voice=None)

    def on_command(self, text, source="cmd"):
        self.log("command", text=text, source="voice" if source == "voice" else "phone")
        echo(f"▶ {'음성' if source == 'voice' else '폰'} 명령: {text}")
        if self.dial_open:                                        # P4: 다이얼을 먼저 끝내고(보고 없이) 명령 처리
            self.dial.end("command")                              # IMU 스레드가 이미 끝냈어도(종료 이벤트가 큐에 대기) 여기서 마무리
            self.finish_dial(report=False, reason="command")      # → 큐의 dial_end는 나중에 무시됨
        self.last_action = self.clock()
        had_pending = self.state["pending"]
        self.turn(command=text)
        if had_pending:                                           # P5: 다음 명령 1개를 받으면 지움
            self.state["pending"] = None

    def finish_dial(self, report, reason=None):
        if not self.dial_open:
            return
        self.dial_open = False
        self.dial_closed_at = time.time()
        if self.rec is not None:                                  # 다이얼 동안 멈춰 둔 인식을 풀고 1.5초 쉼 (선우 realtime.py 약속)
            self.rec.paused = False
            if hasattr(self.rec, "hold"):
                self.rec.hold()
        want = self.dial.level
        err = self.light.set(want)                                # 3.4: 마지막 값은 반드시 한 번 더
        if not err:
            self.dial_ok_level = want
        level = self.dial_ok_level                                # 실패하면 마지막으로 성공한 밝기가 실제 상태
        self.state["light"] = level
        if level == 0:
            self.state["pending"] = None
        self.dial_sent = None
        echo(f"   다이얼 끝 ({reason}) → 밝기 {level}" + (f" (원하던 {want} 전송 실패: {err})" if err else ""))
        self.log("dial_end", reason=reason, level=level, want=want, error=err)
        if not report:
            return
        if err:                                                   # 실패는 LLM 없이 그대로 알림 (성공처럼 말하지 않게)
            self.say(f"무드등이 응답하지 않아 밝기를 {level}에서 멈췄어요.", kind="dial_fail", error=err)
            return
        echo("▶ 이벤트 dial_end")                                # L13: event dial_end로 LLM이 한 문장
        self.turn(event="dial_end")

    def say(self, text, kind, voice="fail", **kw):
        """LLM을 거치지 않는 보고 (장치 실패 등). 폰 cube/log + 화면 + 스피커(2.8) + 로그."""
        self.mqtt.publish(self.topics["log"], text)
        echo(f"   말: {text}")
        self.log(kind, say=text, voice=self.speak(voice), **kw)

    # ---------- LLM 한 턴 ----------
    def context(self, gesture=None, conf=None, event=None):
        now = self.clock()
        ctx = {**self.state, "gesture": gesture, "conf": conf, "event": event,
               "brightness": self.brightness(), "time_of_day": self.time_of_day(),
               "timer_left_min": self.timer_left_min(), "idle_min": int((now - self.last_action) // 60),
               "mapping": dict(self.state["mapping"])}
        return {k: ctx[k] for k in CONTEXT_KEYS}

    def brightness(self):                                          # P8
        raw = self.link.light_raw
        return "bright" if raw is None else ("dark" if raw < self.cfg["dark_below"] else "bright")

    def time_of_day(self):                                         # P8
        if self.force_tod:
            return self.force_tod
        h = datetime.fromtimestamp(self.clock()).hour
        return "night" if h >= self.cfg["night_from_hour"] or h < self.cfg["night_until_hour"] else "day"

    def timer_left_min(self):                                      # 5.1: 남은 분 올림, 최소 1
        if not self.timer_end:
            return None
        return max(1, -int(-(self.timer_end - self.clock()) // 60))

    def timer_left_sec_under_min(self):                            # 1분 미만이면 남은 초(올림, 최소 1), 아니면 None
        if not self.timer_end:                                     # (timer_default_sec 10처럼 짧은 타이머: LLM은 분 단위만 알아서 "1분"이라고 함)
            return None
        left = self.timer_end - self.clock()
        return max(1, -int(-left // 1)) if left < 60 else None

    def timer_left_text(self, left_min):                           # context 줄 표시용: "없음" / "8초" / "3분"
        if not left_min:
            return "없음"
        sec = self.timer_left_sec_under_min()
        return f"{sec}초" if sec else f"{left_min}분"

    def turn(self, gesture=None, conf=None, event=None, command="", t_in=None):
        ctx = self.context(gesture, conf, event)
        self.live = dict(ctx)
        echo(f"   context: {'어두움' if ctx['brightness'] == 'dark' else '밝음'}·{'밤' if ctx['time_of_day'] == 'night' else '낮'}, "
             f"모드 {MODE_KO[ctx['mode']]}, 조명 {ctx['light']}, "
             + ("" if self.cfg.get("hide_blind") else f"블라인드 {ctx['blind']}, ") +
             f"타이머 {self.timer_left_text(ctx['timer_left_min'])}"
             + (f", 대기 질문 {ctx['pending']}" if ctx["pending"] else ""))
        if self.rec is not None:
            self.rec.paused = True                                  # P2 뒷부분: LLM·ACK 끝날 때까지
        t0 = time.time()
        self.turn_t0 = t_in or t0
        self.applied = {}
        try:
            out = self.run_turn(ctx, command, self.execute, **self.turn_kw)
        except Exception as e:                                      # LLM 서버가 죽어도 루프는 계속
            self.log("error", where="run_turn", error=traceback.format_exc())
            out = {"say": f"(판단 실패: {type(e).__name__})", "calls": [], "state": ctx, "ms": None, "failed": True}
        calls = out["calls"]
        all_ok = bool(calls) and all(r["ok"] for _, _, r in calls)
        for k in ("mode", "light", "blind", "pending", "mapping"):
            self.state[k] = out["state"][k]
        self.state.update(self.applied)                             # 부분 실패: 실제로 바뀐 조명·블라인드는 반영
        if event == "idle_check" and any(n == "notify_phone" and r["ok"] for n, _, r in calls):
            self.state["pending"], self.pending_since = "light_off", self.clock()   # P5
        if self.state["light"] == 0:
            self.state["pending"] = None
        if any(n == "start_dial" and r["ok"] for n, _, r in calls):
            self.dial_session = self.dial.start(self.state["light"])
            self.dial_sent = self.dial_ok_level = self.state["light"]
            self.dial_open = True
        beep = self.link.command("BEEP", "confirm") if all_ok else "skip"   # P6: 호출이 모두 성공한 턴만 1번
        steps = out.get("steps") or []                              # 선우 agent: 단계별 모델 출력·서버 ms·실패 이유
        failed = out.get("failed") or any(st.get("error") for st in steps)   # LLM 요청 실패도 실패 음성
        voice = self.speak("fail" if failed else "dial_end" if event == "dial_end" else voice_key(calls, out["say"]))
        if self.rec is not None:
            self.rec.paused = self.dial_open                        # 다이얼 중엔 계속 멈춤 → finish_dial에서 풂
        say = out["say"]
        if self.cfg.get("hide_blind"):                              # 서보를 뺐다(12/9). 모델은 블라인드를 넣어 학습돼서 문장에서 그 부분만 지운다
            for w in (", 블라인드는 열림", ", 블라인드는 닫힘",     # 상태 문장 / 못 하는 요청 "조명과 블라인드, 타이머, …만" /
                      "과 블라인드", ", 블라인드"):                 # 인사 "조명, 블라인드, 타이머, …" (모델이 낸 원문은 로그 steps에 남는다)
                say = say.replace(w, "")
        sec = self.timer_left_sec_under_min()                       # 12/12 젯슨: 10초 타이머인데 "타이머는 1분 남았어요"라고 말함
        if sec:                                                     # LLM 입력(timer_left_min)은 그대로 두고 말만 초로 바꾼다
            say = re.sub(r"\d+분 남았어요", f"{sec}초 남았어요", say)
        self.mqtt.publish(self.topics["log"], say)                  # 7장 cube/log: 판단 이유·보고
        loop_ms = round((time.time() - (t_in or t0)) * 1000)
        echo(f"   말: {say}   (LLM {out.get('ms', '?')}ms · 전체 {loop_ms}ms)")
        self.log("turn", ctx=ctx, command=command, calls=[[n, a, r] for n, a, r in calls], say=say,
                 llm_ms=out.get("ms"), loop_ms=loop_ms, t_in=t_in, beep=beep, voice=voice, state=dict(self.state), steps=steps)
        self.turn_t0 = None

    def speak(self, key):
        """음성 스피커 (2.5·3.6): 결과 종류 → 미리 녹음한 파일 번호 → C,VOICE. 꺼져 있거나 파일이 없으면 None."""
        v = self.cfg.get("voice", {})
        if not key or not v.get("enabled"):
            return None
        files = v.get("files", {})
        n = files.get(key, files.get(key.split(":")[0]))           # set_mode:study 없으면 set_mode
        if n is None:
            return None
        err = self.link.command("VOICE", n)
        return {"key": key, "file": n, "error": err}

    def execute(self, name, args):
        """선우 run_turn이 함수마다 부름. 장치를 움직이고 ACK 확인 → 성공 None, 실패 이유 (도구 결과는 run_turn이 만듦)."""
        t0 = time.perf_counter()
        err = None
        light_mark = None                     # set_mode: 조명 ACK 직후 (ms, at_ms) — 발행 시간과 나눠 보려고
        try:
            if name in ("set_light", "change_light"):
                _, new = tool_result(name, args, self.live)
                err = self.light.set(new["light"])                  # 색은 그대로 (2.7)
                if not err:
                    self.applied["light"] = new["light"]
            elif name == "set_blind":                               # 서보는 뺐음(12/9): 블라인드는 상태만 바꾸는 가상 장치
                self.applied["blind"] = args["state"]               # LLM 함수는 그대로 (학습 데이터에 있음) — 상태·폰·로그에만 남음
            elif name == "set_mode":
                m, p = args["mode"], MODE_PRESET[args["mode"]]
                lerr = self.light.set(p["light"], color=None if p["light"] == 0 else self.cfg["mode_color"][m])
                light_mark = (round((time.perf_counter() - t0) * 1000, 1),
                              round((time.time() - self.turn_t0) * 1000) if self.turn_t0 else None)
                if not lerr:                                        # 하나만 성공해도 그 장치는 바뀐 것 → 상태에 반영
                    self.applied["light"] = self.live["light"] = p["light"]
                self.applied["blind"] = self.live["blind"] = p["blind"]   # 가상 블라인드 (서보 없음)
                err = lerr
                if not err:
                    if m == "away":
                        self.timer_end = None
                    self.sleep_prev = None                          # LLM이 모드를 바꿨으면 뒤집기 전 상태 기억은 버린다 (flip_sleep)
                    self.mqtt.publish(self.topics["mode"], MODE_KO[m])
            elif name == "start_timer":                              # P7: 인자 없으면 설정값
                sec = args["minutes"] * 60 if "minutes" in args else self.cfg["timer_default_sec"]
                self.timer_end = self.clock() + sec
            elif name == "stop_timer":
                self.timer_end = None
            elif name == "notify_phone":
                self.mqtt.publish(self.topics["alert"], args["message"])
            # get_status · start_dial · remap_gesture: 장치 없음 (다이얼은 턴이 끝난 뒤 시작)
        except Exception as e:
            err = f"{type(e).__name__}"
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if not err:
            _, self.live = tool_result(name, args, self.live, timer_default_sec=self.cfg["timer_default_sec"])
        echo(f"   {'✓' if not err else '✗'} {name}{json.dumps(args, ensure_ascii=False) if args else '()'}"
             f"  {ms}ms" + (f"  ({err})" if err else ""))
        at_ms = round((time.time() - self.turn_t0) * 1000) if self.turn_t0 else None   # 입력(동작 감지·명령)부터 이 장치 ACK까지
        extra = {"light_ms": light_mark[0], "light_at_ms": light_mark[1]} if light_mark else {}
        self.log("call", name=name, args=args, error=err, ms=ms, at_ms=at_ms, **extra)
        return err

    # ---------- 시간으로 생기는 일 ----------
    def tick(self):
        now = self.clock()
        if self.timer_end and now >= self.timer_end:                # P6: 타이머 끝 → alert + 폰
            self.timer_end = None
            echo("⏰ 타이머 끝 → 부저 alert + 폰 알림")
            self.link.command("BEEP", "alert")
            self.speak("timer_end")
            self.mqtt.publish(self.topics["alert"], "타이머가 끝났어요.")
            self.log("timer_end")
        if self.dial.active:                                        # 3.4: 초당 최대 send_hz번, 값이 바뀔 때만
            lvl = self.dial.level
            if lvl != self.dial_sent and time.monotonic() - self.dial_sent_at >= 1 / self.cfg["dial"]["send_hz"]:
                if not self.light.set(lvl):
                    self.dial_ok_level = lvl
                self.dial_sent, self.dial_sent_at = lvl, time.monotonic()
        if self.state["pending"] and self.pending_since and now - self.pending_since >= self.cfg["pending_timeout_min"] * 60:
            self.state["pending"] = None                            # P5: 10분 지나면 지움
            self.log("pending_expired")
        if (not self.dial.active and self.state["light"] > 0 and self.state["mode"] != "sleep"
                and self.state["pending"] is None and now - self.last_action >= self.cfg["idle_check_min"] * 60
                and (self.last_idle_check is None or now - self.last_idle_check >= self.cfg["idle_check_every_min"] * 60)):
            self.last_idle_check = now                              # P5: 1시간에 1번까지
            echo("▶ 이벤트 idle_check (오래 안 썼는데 불이 켜져 있음)")
            self.put(PRIO_EVENT, ("event", "idle_check"))


# ---------------- 초기화·점검 (8장 0번) ----------------
def reset_and_check(hub, llm_real, fallback=()):
    """fallback: 실물을 쓰려 했는데 모듈이 없어 대역으로 바뀐 것 → 시연 준비가 안 된 것이므로 FAIL.
    대역을 직접 고른 경우(--fake, --light fake 등)만 대역 결과를 통과로 친다."""
    cfg, rows = hub.cfg, []

    def row(name, ok, detail=""):
        rows.append((name, ok))
        echo(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f" — {detail}" if detail else ""))

    echo("초기화·점검")
    hub.state, hub.timer_end, hub.last_action = initial_state(), None, hub.clock()
    hub.last_idle_check = hub.pending_since = None
    err = hub.link.command("PING")
    row("Arduino 연결 (PING)", err is None, f"{getattr(hub.link, 'port', '?')}" + (f" {err}" if err else ""))
    imu_link = hub.imu_link or hub.link                            # 포트 두 개면 IMU는 나노에서
    imu_ev = getattr(imu_link, "imu_ok", None)
    row("IMU (I,IMU,ok)", imu_ev is None or imu_ev.is_set(),
        "가짜" if imu_ev is None else (f"IMU 포트 {getattr(imu_link, 'port', '?')}" if hub.imu_link else ""))
    if "light" in fallback:
        row("무드등 연결·끄기", False, "hub/light.py가 없어 가짜 무드등으로 바뀜 — 실물 점검 안 됨")
    else:
        conn = getattr(hub.light, "connect", None)
        err = conn() if conn else None
        err = err or hub.light.set(0)
        row("무드등 연결·끄기", err is None, err or type(hub.light).__name__)
    err = hub.link.command("BEEP", "off")
    row("부저 끄기 (BEEP ACK)", err is None, err or "")
    if cfg.get("voice", {}).get("enabled"):
        err = hub.link.command("VOL", cfg["voice"]["volume"])
        row("음성 스피커 음량 (VOL ACK)", err is None, err or f"{cfg['voice']['volume']}/30")
    if llm_real:
        url = cfg.get("llm_url", "http://127.0.0.1:8080").rstrip("/") + "/health"
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                row("LLM 서버", r.status == 200, url)
        except Exception as e:
            row("LLM 서버", False, f"{url} {type(e).__name__} — llama-server를 -m 로컬 경로로 먼저 띄우기")
    elif "llm" in fallback:
        row("LLM", False, "llm/agent.py가 없어 규칙 대역으로 바뀜 — 실물 점검 안 됨")
    else:
        row("LLM", True, "규칙 대역 (직접 고름)")
    if "gestures" in fallback:
        row("동작 인식", False, "gesture/realtime.py 또는 동작 모델(젯슨 엔진, 노트북 gesture/out/model.onnx)이 없어 키보드로 바뀜 — 실물 점검 안 됨"
            " (엔진 위치는 config gesture_model로 직접 줄 수 있음)")
    elif hub.rec is not None:
        mp = getattr(hub.rec, "model_path", None)
        engine = mp is not None and mp.suffix in (".engine", ".plan")
        on_jetson = Path("/etc/nv_tegra_release").exists()
        row("동작 인식", engine or not on_jetson,
            f"{mp} ({'TensorRT' if engine else 'onnxruntime CPU'})" if mp else "모델 경로 모름")
        if on_jetson and not engine:
            echo("       젯슨인데 TensorRT 엔진이 아니라 ONNX로 돎 — bench_trt.py 결과 fp16_b1.engine 경로를 config gesture_model에")
    if "mqtt" in fallback:
        row("MQTT", False, "hub/mqtt_link.py가 없어 가짜 MQTT로 바뀜 — 실물 점검 안 됨")
    elif type(hub.mqtt).__name__ == "FakeMQTT":
        row("MQTT", True, "가짜 (직접 고름)")
    else:                                                          # 찬희 mqtt_link: connected 속성 또는 is_connected()
        wait_ready = getattr(hub.mqtt, "wait_ready", None)
        if callable(wait_ready):
            ready = wait_ready(timeout=3)
            row("MQTT 브로커 연결·명령 구독", ready,
                "" if ready else "브로커 실행·주소·인증·명령 토픽 구독 권한 확인")
        else:
            f = getattr(hub.mqtt, "is_connected", None)
            conn = f() if callable(f) else getattr(hub.mqtt, "connected", None)
            row("MQTT 브로커 연결", conn is True,
                "" if conn else ("연결 안 됨 — mosquitto 실행·주소 확인" if conn is False
                                 else "연결 상태를 알 수 없음 (mqtt_link에 connected 속성 필요)"))
    now = datetime.now()
    row("젯슨 시각", now.year >= 2026, f"{now:%Y-%m-%d %H:%M} → {hub.time_of_day()} (젯슨은 부팅 때 시계가 밀림, 틀리면 sudo date -s)")
    raw = hub.link.light_raw
    row("조도", raw is not None, f"{raw} → {hub.brightness()} (기준 {cfg['dark_below']})")
    echo(f"  상태: 모드 none, 매핑 기본값, 조명 0, {'' if cfg.get('hide_blind') else '블라인드 열림, '}타이머 없음 · 로그 {hub.log_path}")
    hub.log("reset", rows=rows)
    return all(ok for _, ok in rows)


# ---------------- 음성 입력 (mic) ----------------
WHISPER_DIR = ROOT / "build" / "whisper"          # bash jetson/whisper_setup.sh 가 만든 곳
MIC_SEC = 4                                       # jetson/voice_check.py 와 같은 4초


def find_mic():
    """arecord -l 에서 USB 마이크 → 'plughw:카드,장치' (jetson/voice_check.py 와 같은 기준). 없으면 None."""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=10).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    for card, name, dev, rest in re.findall(r"^card (\d+): (.*?), device (\d+):(.*)$", out, flags=re.M):
        if "usb" in (name + rest).lower():
            return f"plughw:{card},{dev}"
    return None


def wav_loud_sec(path):
    """16kHz 16비트 모노 WAV에서 크기 1000을 넘는 샘플이 모두 몇 초인지."""
    with wave.open(str(path), "rb") as w:
        data = array.array("h", w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        data.byteswap()
    return sum(abs(v) > 1000 for v in data) / 16000


def console_mic(hub, voice):
    """v: 녹음 → 받아쓰기 → 받아쓴 글을 바로 폰 명령과 같은 길(LLM 한 턴)로."""
    if not voice:
        echo(f"   음성 입력 꺼짐: {WHISPER_DIR}에 whisper-cli·ggml-<모델>.bin이 없다 (bash jetson/whisper_setup.sh)")
        return
    device = voice["device"] or find_mic()
    if not device:
        echo("   마이크 없음: USB 마이크를 꽂는다 (arecord -l)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "mic.wav"
        echo(f"   ● {MIC_SEC}초 녹음 중 … 지금 말한다")
        try:
            r = subprocess.run(["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", "16000", "-c", "1",
                                "-d", str(MIC_SEC), str(wav)], capture_output=True, text=True, timeout=MIC_SEC + 10)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            echo(f"   녹음 실패: {type(e).__name__}")
            return
        if r.returncode != 0:
            echo(f"   녹음 실패: {r.stderr.strip() or r.returncode}")
            return
        # 말을 안 했으면 받아쓰지 않는다: 무음을 넘기면 Whisper가 "구독과 좋아요" 같은 글을 지어내 LLM까지 감.
        # 12/12 녹음: 문장 14개는 1000 넘는 소리가 0.26~1.02초, 말 없는 부분 잡음은 최댓값 102~547(최댓값 기준은 잡음이 넘음)
        loud = wav_loud_sec(wav)
        if loud < 0.1:
            echo(f"   말소리가 없다 (큰 소리 {loud:.2f}초) → 마이크 가까이에서 다시 v")
            return
        echo(f"   받아쓰는 중 ({voice['model'].stem.replace('ggml-', '')}) …")
        t0 = time.time()
        try:
            text = transcribe(wav, executable=voice["cli"], model=voice["model"]).strip()
        except TranscriptionError as e:
            echo(f"   받아쓰기 실패: {e}")
            return
    sec = time.time() - t0
    hub.log("voice", text=text, stt_sec=round(sec, 1))
    if not text:
        echo("   받아쓴 글이 비었다 → 다시 v")
        return
    echo(f"   받아쓴 글: {text!r}  ({sec:.1f}초) → 바로 실행")
    hub.put(PRIO_CMD, ("voice", text))                          # 확인(yes) 없이 폰 명령과 같은 길로


# ---------------- 키보드·대본 입력 ----------------
def console(hub, lines, fake_serial, fake_light, script, voice=None):
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if script:
            echo(f"$ {line}")
        w = line.split()
        try:
            if line.startswith(">"):
                hub.on_phone(line[1:].strip())
            elif w[0] in ("v", "mic"):
                console_mic(hub, voice)
            elif w[0] in GESTURES_ALL:
                conf = float(w[1]) if len(w) > 1 else 0.95
                hub.put(PRIO_GESTURE, ("gesture", {"gesture": w[0], "conf": conf, "t": time.time()}))
            elif w[0] in ("dark", "bright") and fake_serial:
                fake_serial.light_raw = 100 if w[0] == "dark" else 700
            elif w[0] in ("night", "day"):
                hub.force_tod = w[0]
            elif w[0] == "now":
                hub.force_tod = None
            elif w[0] == "upright":                               # 지금 자세를 '바로 세움'으로 다시 기억 (1초 뒤 잡힘)
                hub.up_ref, hub.up_n, hub.side = None, 0, "up"
            elif w[0] == "turn" and fake_serial:
                fake_serial.turn(float(w[1]), float(w[2]) if len(w) > 2 else 1.0)
            elif w[0] == "flipcube" and fake_serial:
                fake_serial.flip_cube()
            elif w[0] == "skip":
                hub.skew += float(w[1]) * 60
            elif w[0] == "lamp" and fake_light:
                fake_light.fail = w[1] == "off"
            elif w[0] == "wait":
                time.sleep(float(w[1]))
            elif w[0] == "state":
                hub.wait_idle()
                st = {k: v for k, v in hub.state.items() if not (k == "blind" and hub.cfg.get("hide_blind"))}
                echo(f"   상태 {st} · 타이머 {hub.timer_left_min()} · 다이얼 {hub.dial.active}")
            elif w[0] == "quit":
                break
            else:
                echo(f"   ? 모르는 입력 (dark·bright·turn·flipcube는 가짜 Arduino, lamp는 가짜 무드등에서만): {line}")
        except (IndexError, ValueError):
            echo(f"   ? 형식 오류: {line}")
        if script:
            time.sleep(0.05)
            hub.wait_idle()
    hub.stopped = True


def load(modname, attr=None):
    try:
        m = importlib.import_module(modname)
        return getattr(m, attr) if attr else m
    except ImportError as e:
        if e.name and modname.split(".")[-1] in e.name:
            return None
        raise


def main():
    t_launch = time.time()                   # 모델 로드 전 — 측정 정리(report_logs)가 허브 구간 시작으로 씀
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "hub" / "config.json"))
    ap.add_argument("--fake", action="store_true", help="전부 가짜 (부품·모델 없이)")
    ap.add_argument("--serial", help="포트 경로 또는 fake")
    ap.add_argument("--gestures", choices=["model", "keys"])
    ap.add_argument("--llm", choices=["agent", "rules"])
    ap.add_argument("--light", choices=["module", "serial", "fake"])
    ap.add_argument("--mqtt", choices=["module", "fake"])
    ap.add_argument("--script", help="키보드 입력 대신 파일의 줄을 차례로 넣고 끝냄")
    ap.add_argument("--check", action="store_true", help="초기화·점검만 하고 끝")
    ap.add_argument("--whisper", default="base", metavar="MODEL",
                    help="v 음성 입력의 Whisper 모델 (build/whisper/ggml-MODEL.bin, 기본 base · 12/12 측정 4.4초)")
    ap.add_argument("--mic", help="녹음 장치 (기본: arecord -l 의 USB 마이크, 예 plughw:2,0)")
    a = ap.parse_args()
    voice = None
    if (WHISPER_DIR / "whisper-cli").exists() and (WHISPER_DIR / f"ggml-{a.whisper}.bin").exists():
        voice = {"cli": WHISPER_DIR / "whisper-cli", "model": WHISPER_DIR / f"ggml-{a.whisper}.bin", "device": a.mic}
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.fake:
        a.serial, a.gestures, a.llm, a.light, a.mqtt = (a.serial or "fake", a.gestures or "keys", a.llm or "rules",
                                                       a.light or "fake", a.mqtt or "fake")
    from hub import fakes

    fallback = set()                         # 실물을 쓰려다 모듈이 없어 대역으로 바뀐 것 (--check에서 FAIL)
    # 동작 인식 (선우)
    rec = None
    if (a.gestures or "model") == "model":
        GR = load("gesture.realtime", "GestureRecognizer")
        if GR:
            try:
                rec = GR(cfg["gesture_model"]) if cfg.get("gesture_model") else GR()   # config에 경로가 없으면 realtime.py 기본 순서
            except Exception as e:           # 모델 파일(gesture/out/model.onnx, 젯슨 엔진)이 아직 없음 등
                echo(f"!! 동작 모델을 못 염 ({type(e).__name__}: {e}) → 동작은 키보드로")
                fallback.add("gestures")
        else:
            echo("!! gesture/realtime.py가 아직 없음 → 동작은 키보드로 (--gestures keys)")
            fallback.add("gestures")
    # 판단 (선우)
    run_turn, llm_real = fakes.rules_run_turn, False
    if (a.llm or "agent") == "agent":
        rt = load("llm.agent", "run_turn")
        if rt:
            run_turn, llm_real = rt, True
        else:
            echo("!! llm/agent.py가 아직 없음 → LLM 대신 정답 규칙(llm/rules.py)으로")
            fallback.add("llm")
    # Arduino
    fake_serial = None
    if (a.serial or cfg["serial_port"]) == "fake":
        link = fake_serial = fakes.FakeSerial(log=echo)
    imu_link = None
    if (a.serial or cfg["serial_port"]) != "fake":
        from hub.serial_link import SerialLink
        sp = a.serial or cfg["serial_port"]
        if cfg.get("imu_port"):          # 포트 두 개: auto는 /dev/ttyACM* 첫 번째라 두 링크가 같은 보드(나노)를 열 수 있음
            ip = cfg["imu_port"]
            if "auto" in (sp, ip) or os.path.realpath(sp) == os.path.realpath(ip):
                raise SystemExit(f"포트 두 개면 serial_port(UNO)·imu_port(나노) 둘 다 ls /dev/serial/by-id/ 이름으로, 서로 다르게 적기"
                                 f" (지금 serial_port={sp}, imu_port={ip})")
        link = SerialLink(sp, cfg["baud"], cfg["ack_timeout_sec"],
                          on_info=lambda line: echo(f"   [Arduino] {line}"))
        if cfg.get("imu_port"):          # 나노 경로: 큐브 안 나노는 IMU(D줄)만, 명령·조도는 UNO (serial_port)
            imu_link = SerialLink(cfg["imu_port"], cfg["baud"], cfg["ack_timeout_sec"],
                                  on_info=lambda line: echo(f"   [나노] {line}"))
    # 조명 (기본 UNO D6 LED 램프, module이면 hub/light.py)
    fake_light = None
    backend = a.light or ("serial" if cfg["light_backend"] == "serial" else "module")
    light = SerialLed(link) if backend == "serial" else (load("light") if backend == "module" else None)
    if light is None:
        if backend == "module":
            echo("!! hub/light.py가 아직 없음 → 가짜 무드등")
            fallback.add("light")
        light = fake_light = fakes.FakeLight(log=echo)
    # MQTT (찬희)
    mqtt = load("mqtt_link") if (a.mqtt or "module") == "module" else None
    mqtt_real = mqtt is not None
    if mqtt is None:
        if (a.mqtt or "module") == "module":
            echo("!! hub/mqtt_link.py가 아직 없음 → 가짜 MQTT (폰 명령은 키보드 '> 문장')")
            fallback.add("mqtt")
        mqtt = fakes.FakeMQTT(log=echo)

    log_path = ROOT / cfg["log_dir"] / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    hub = Hub(cfg, link, light, mqtt, rec, run_turn, log_path)
    hub.log("start", launch=round(t_launch, 3), utc_offset=time.localtime().tm_gmtoff / 3600, check=a.check)
    starting = link
    try:
        if imu_link:
            hub.imu_link = imu_link
            imu_link.on_lost = hub.on_imu_lost
            link.start(lambda t, raw6: None)  # UNO의 D줄은 안 씀 (MPU가 없으면 오지도 않음)
            starting = imu_link
            imu_link.start(hub.on_imu)
        else:
            link.on_lost = hub.on_imu_lost
            link.start(hub.on_imu)
    except Exception as e:                    # 포트가 없음·다른 프로그램이 열고 있음 (exclusive)
        echo(f"  FAIL {'IMU' if starting is imu_link else 'Arduino'} 포트 열기 — {starting.port}: {type(e).__name__}: {e}")
        echo("       ls /dev/serial/by-id/ 로 이름 확인, 시리얼 모니터·collect.py가 열고 있으면 닫기")
        link.close()
        hub.log("stop")
        hub.logf.close()
        sys.exit(1)
    try:
        if mqtt_real:
            mqtt.start(hub.on_phone, config=cfg)
        else:
            mqtt.start(hub.on_phone)
        ok = reset_and_check(hub, llm_real, fallback)
        if a.check:
            sys.exit(0 if ok else 1)

        keys = rec is None
        if a.script:
            lines = Path(a.script).read_text(encoding="utf-8").splitlines()
        elif (keys or fake_serial or fake_light or isinstance(mqtt, fakes.FakeMQTT)
              or (cfg.get("flip_sleep") and sys.stdin.isatty())):   # flip_sleep: 전부 실물이어도 upright를 칠 수 있게
            echo("키보드 입력 받는 중 (도움말: python hub/main.py -h)")
            lines = sys.stdin
        else:
            lines = None
        if lines is not None:
            threading.Thread(target=console, args=(hub, lines, fake_serial, fake_light, bool(a.script), voice), daemon=True).start()
        hub.run()
    except KeyboardInterrupt:
        if a.check:
            sys.exit(130)
    finally:
        hub.log("stop")                      # 허브 구간 끝 (report_logs가 tegrastats를 나눌 때)
        if mqtt_real:
            mqtt.stop()
        link.close()
        if imu_link:
            imu_link.close()
        if not a.check:
            echo(f"끝. 로그: {log_path}")


if __name__ == "__main__":
    main()
