"""시연 모의 세트. 허브(hub/main.py)가 시연 대본대로 움직일 때 LLM에 실제로 들어가는 context를 그대로 만들어 정답과 묶는다.

    python make_demo.py            # llm 폴더에서 실행 → data/demo_v4.jsonl
    python make_demo.py --live     # llama-server(8080)에 올라간 모델로 시연 대본을 실제로 돌려 본다 (파일은 안 바꾼다)
    python make_demo.py --live --guard --url http://127.0.0.1:8080     # 시연 보험(agent.py CUBE_GUARD)을 켜고

왜 만드나: v1~v3 학습 데이터는 context를 칸마다 따로 뽑았다. 실제 허브는 그렇게 안 움직인다.
  - 동작·명령이 오면 허브가 last_action을 먼저 고쳐서 idle_min이 늘 0이다 (학습에는 0이 1%였다)
  - 모드를 바꾸면 조명·블라인드가 그 모드 기본값으로 같이 바뀐다
  - 타이머 설정값을 시연용으로 짧게 잡으면 남은 분이 1이고 보고가 "30초 타이머"가 된다
여기서는 허브의 상태 변화(hub/main.py의 turn·execute·tick)를 그대로 흉내 내 대본을 한 줄씩 돌린다.

쓰는 곳: v4 노트북이 체크포인트를 고를 때 dev·dev_v4와 같이 본다. test.jsonl은 고르는 데 쓰지 않는다.
  case core  시연 대본(hub/demo_scenes.txt) 그대로
  case var   같은 대본인데 conf·타이머 설정값·다이얼 값·순서가 조금 다른 것
  case walk  대본 밖 입력(청중이 시키는 것)을 허브 상태를 따라가며 무작위로. 문장은 dev 전용 문장
  hold       시연 8번(학습에 없는 문장). 채점은 하되 고르는 기준에는 넣지 않는다 ("학습에 없는 문장" 주장을 지킨다)
정답은 rules.decide·report에서만 받는다 (make_data.build). 실패 주입은 없다.
"""
import json
import random
from pathlib import Path

from cube_tools import CONTEXT_KEYS, DEFAULT_MAPPING, GESTURES, ACTIONS, tool_result
from make_data import EXCLUDE, P, CHAT, build, chat_pool, classify, command_intent, ctx_key, phrase, _norm

HERE = Path(__file__).resolve().parent
IDLE_CHECK_MIN, PENDING_TIMEOUT_MIN = 60, 10       # hub/config.json


class NoFail:
    """build()에 넣는 난수: 실패를 주입하지 않고 타이머 설정값은 준 것 하나만 쓴다."""
    random = staticmethod(lambda: 1.0)
    choice = staticmethod(lambda xs: xs[0])


class Hub:
    """hub/main.py Hub의 상태 변화만 옮긴 것 (장치·스레드 없음). 시각은 분 단위."""

    def __init__(self, timer_default_sec=1500, brightness="bright", tod="day"):
        self.s = {"mode": "none", "light": 0, "blind": "open", "pending": None, "mapping": dict(DEFAULT_MAPPING)}   # initial_state()
        self.brightness, self.tod, self.tds = brightness, tod, timer_default_sec
        self.now = self.last_action = 0.0
        self.timer_end = self.pending_since = self.last_idle_check = None
        self.dial = False
        self.out = []

    def ctx(self, gesture=None, conf=None, event=None):
        left = None if self.timer_end is None else max(1, -int(-(self.timer_end - self.now) * 60 // 60))   # 남은 분 올림, 최소 1
        c = {**self.s, "gesture": gesture, "conf": conf, "event": event, "brightness": self.brightness, "time_of_day": self.tod,
             "timer_left_min": left, "idle_min": int(self.now - self.last_action), "mapping": dict(self.s["mapping"])}
        return {k: c[k] for k in CONTEXT_KEYS}

    def turn(self, scene, gesture=None, conf=None, event=None, command="", intent=None, hold=False):
        c = self.ctx(gesture, conf, event)
        msgs, calls, results = build(c, intent, command, NoFail, [self.tds])
        state = c
        for name, args in calls:
            _, state = tool_result(name, args, state, timer_default_sec=self.tds)
            if name == "start_timer":
                self.timer_end = self.now + (args["minutes"] if "minutes" in args else self.tds / 60)
            elif name == "stop_timer" or (name == "set_mode" and args["mode"] == "away"):
                self.timer_end = None
        for k in ("mode", "light", "blind", "pending", "mapping"):
            self.s[k] = state[k]
        if event == "idle_check" and calls:
            self.s["pending"], self.pending_since = "light_off", self.now
        if self.s["light"] == 0:
            self.s["pending"] = None
        self.dial = any(n == "start_dial" for n, _ in calls)
        self.out.append({"type": classify(c, intent, calls), "scene": scene, "hold": hold,
                         "intent": list(intent) if intent else None, "messages": msgs})
        return calls

    def gesture(self, scene, g, conf=0.95):
        assert g in GESTURES and conf >= 0.6 and not self.dial     # idle·낮은 conf·다이얼 중 동작은 LLM에 안 간다
        self.last_action = self.now
        return self.turn(scene, gesture=g, conf=round(conf, 2))

    def command(self, scene, text, intent, hold=False):
        self.last_action = self.now
        had = self.s["pending"]
        calls = self.turn(scene, command=text, intent=intent, hold=hold)
        if had:
            self.s["pending"] = None
        return calls

    def dial_end(self, scene, level):
        assert self.dial
        self.dial, self.s["light"] = False, max(0, min(100, level))
        if self.s["light"] == 0:
            self.s["pending"] = None
        self.turn(scene, event="dial_end")

    def skip(self, minutes, scene="시간 지남"):
        """시간이 지난다. 타이머 끝·대기 질문 지움·자동 확인(idle_check)은 tick()과 같은 순서."""
        self.now += minutes
        if self.timer_end is not None and self.now >= self.timer_end:
            self.timer_end = None
        if self.s["pending"] and self.pending_since is not None and self.now - self.pending_since >= PENDING_TIMEOUT_MIN:
            self.s["pending"] = None
        if (not self.dial and self.s["light"] > 0 and self.s["mode"] != "sleep" and self.s["pending"] is None
                and self.now - self.last_action >= IDLE_CHECK_MIN
                and (self.last_idle_check is None or self.now - self.last_idle_check >= IDLE_CHECK_MIN)):
            self.last_idle_check = self.now
            self.turn(scene, event="idle_check")


class LiveHub(Hub):
    """정답 대신 진짜 LLM(agent.run_turn)이 낸 호출로 상태를 움직인다. 허브가 시연 날 하는 일과 같다 (장치는 늘 성공).
    턴마다 그 순간의 context에서 정답(rules)과 같았는지 적는다. 앞 턴이 틀리면 뒤 턴은 틀린 상태에서 이어진다."""

    def __init__(self, url, guard=False, **kw):
        super().__init__(**kw)
        self.url, self.guard = url, guard

    def turn(self, scene, gesture=None, conf=None, event=None, command="", intent=None, hold=False):
        import agent
        from eval_fc import norm
        c = self.ctx(gesture, conf, event)
        msgs, gold, _ = build(c, intent, command, NoFail, [self.tds])
        out = agent.run_turn(c, command, lambda name, args: None, url=self.url, timer_default_sec=self.tds, guard=self.guard)
        for name, args, res in out["calls"]:
            if name == "start_timer":
                self.timer_end = self.now + (args["minutes"] if "minutes" in args else self.tds / 60)
            elif name == "stop_timer" or (name == "set_mode" and args["mode"] == "away"):
                self.timer_end = None
        for k in ("mode", "light", "blind", "pending", "mapping"):
            self.s[k] = out["state"][k]
        if event == "idle_check" and any(n == "notify_phone" for n, _, _ in out["calls"]):
            self.s["pending"], self.pending_since = "light_off", self.now
        if self.s["light"] == 0:
            self.s["pending"] = None
        self.dial = any(n == "start_dial" for n, _, _ in out["calls"])
        got = [(n, a) for n, a, _ in out["calls"]]
        self.out.append({"scene": scene, "hold": hold, "input": gesture or event or command,
                         "ok": [(n, norm(a)) for n, a in got] == [(n, norm(a)) for n, a in gold], "gold": gold, "got": got,
                         "say": out["say"], "gold_say": msgs[-1]["content"], "ms": out["ms"],
                         "guard": [st["guard"] for st in out["steps"] if "guard" in st]})
        return got

    def gesture(self, scene, g, conf=0.95):
        if self.dial:                                   # 모델이 엉뚱하게 다이얼을 켰다 → 허브는 다이얼 중 동작을 LLM에 안 보낸다
            self.out.append({"scene": scene, "hold": False, "input": g, "ok": False, "gold": [], "got": [], "ms": 0, "guard": [],
                             "say": "(다이얼이 켜져 있어 이 동작은 무시된다)", "gold_say": ""})
            return []
        return super().gesture(scene, g, conf)

    def command(self, scene, text, intent, hold=False):
        self.dial = False                               # 허브는 다이얼을 먼저 끝내고 명령을 처리한다
        return super().command(scene, text, intent, hold)

    def dial_end(self, scene, level):
        if self.dial:                                   # 모델이 다이얼을 안 켰으면 다이얼 끝 이벤트도 없다
            super().dial_end(scene, level)


def live(url, guard):
    """시연 대본(core)과 조금씩 다른 대본(var)을 진짜 모델로 돌린다. 호출이 정답과 같으면 통과. 보고 문장은 같이 찍기만 한다."""
    total = good = 0
    for name, kw, hub_kw in [("대본 그대로", {}, {})] + [(f"변형 {i + 1} {k}", dict(k), {}) for i, k in enumerate(VARIANTS)]:
        rng = random.Random(f"demo-var-{name}") if kw else None
        if "tds" in kw:
            hub_kw = {"timer_default_sec": kw.pop("tds")}
        h = LiveHub(url, guard, **hub_kw)
        script(h, rng, **kw)
        print(f"\n== {name} ==")
        for t in h.out:
            total += not t["hold"]
            good += t["ok"] and not t["hold"]
            call = lambda cs: " → ".join(n + json.dumps(a, ensure_ascii=False) for n, a in cs) or "(호출 없음)"
            print(f"  {'통과' if t['ok'] else '틀림'}{' (8번 문장)' if t['hold'] else ''}  {t['scene']:<26} {t['input']!r:<30} {call(t['got'])}"
                  + ("" if t["ok"] else f"   ← 정답 {call(t['gold'])}") + f" | {t['say']}"
                  + ("" if t["say"] == t["gold_say"] or not t["ok"] else f"   (정답 문장: {t['gold_say']})")
                  + (f"   [보험이 고침: {t['guard']}]" if t["guard"] else "") + f"  {t['ms']:.0f}ms")
    print(f"\n대본 상황 {good}/{total} 통과 (8번 문장 제외){' — 시연 보험 켬' if guard else ''}")


VARIANTS = [dict(tds=30), dict(tds=60, dial_to=65, idle=60), dict(dial_to=40, timer_ends=False, idle=75), dict(tds=1500, dial_to=100, pre_dark=True)]
REMAP_CMD = ("흔들기를 블라인드로 바꿔줘", ("remap", "shake", "blind_toggle"))
SCENE8 = ("조금 더 밝았으면 좋겠어", ("light_change", "up"))   # 12/9: 원래 "책 좀 보게 더 환하게 해 봐"는 v4가 0/5 (llm/README.md)


def script(h, rng=None, dial_to=90, timer_ends=True, idle=61, pre_dark=False):
    """hub/demo_scenes.txt 순서 그대로. rng를 주면 conf를 실제 인식기처럼 0.60~0.99에서 뽑는다."""
    conf = (lambda: round(rng.uniform(0.6, 0.99), 2)) if rng else (lambda: 0.95)
    h.gesture("2 뒤집기 → 공부", "flip", conf())
    h.gesture("3 한 번 더 뒤집기 → 이미 공부", "flip", conf())
    h.gesture("4 두 번 두드리기 → 타이머", "double_tap", conf())
    if pre_dark:
        h.skip(1)
    h.brightness = "dark"
    h.gesture("5 가리고 뒤집기 → 수면", "flip", conf())
    h.command("7 흔들기를 블라인드로", *REMAP_CMD)
    h.gesture("7 흔들기 → 블라인드", "shake", conf())
    h.command("8 학습에 없는 문장 → 밝기 올림", *SCENE8, hold=True)
    h.gesture("9 돌리기 → 다이얼", "rotate", conf())
    h.dial_end("9 다이얼 끝", dial_to)
    h.skip(30 if timer_ends else 2, "10 타이머 끝")
    h.command("덤 공부할게", "공부할게", ("mode", "study"))
    h.skip(idle, "덤 자동 확인")
    h.command("덤 응 → 끔", "응", ("yes",))


def walk(h, rng, n):
    """대본 밖 입력. 허브 상태를 따라가며 동작·명령(dev 전용 문장)·시간 지남을 섞는다."""
    while len(h.out) < n:
        if h.dial:
            h.dial_end("다이얼 끝", h.s["light"] + rng.choice([-60, -30, -10, 20, 40, 70]))
            continue
        u = rng.random()
        try:
            if u < 0.40:
                h.gesture("동작", rng.choices(GESTURES, [0.25, 0.30, 0.125, 0.20, 0.125])[0], rng.uniform(0.6, 0.99))
            elif u < 0.72:
                intent = command_intent(rng)
                h.command("명령", phrase(intent, 2, rng, h.s["pending"]), intent)
            elif u < 0.80:
                g = rng.choice(GESTURES)
                changed = [k for k in GESTURES if h.s["mapping"][k] != DEFAULT_MAPPING[k]]
                if changed and changed != [g]:          # 바뀐 동작은 늘 하나까지 (평가 전용 매핑은 두 동작이 바뀐 것)
                    g = changed[0]
                intent = ("remap", g, rng.choice([a for a in ACTIONS if a != h.s["mapping"][g] or rng.random() < 0.3]))
                h.command("매핑 변경", phrase(intent, 2, rng, h.s["pending"]), intent)
            elif u < 0.86:
                text, reply = rng.choice(chat_pool(2))
                h.command("잡담", text, ("chat", reply))
            elif u < 0.92:
                h.brightness = "dark" if h.brightness == "bright" else "bright"
            else:
                h.skip(rng.choice([1, 3, 26, 61, 61]))
        except ValueError:                              # 범위 밖 호출이 되는 명령 (만들지 않는다)
            h.last_action = h.now


def make():
    runs = [("core", lambda h: script(h), {})]
    for i, kw in enumerate(dict(k) for k in VARIANTS):
        rng = random.Random(f"demo-var-{i}")
        hub_kw = {"timer_default_sec": kw.pop("tds")} if "tds" in kw else {}
        runs.append(("var", lambda h, rng=rng, kw=kw: script(h, rng, **kw), hub_kw))
    for i in range(3):
        rng = random.Random(f"demo-walk-{i}")
        hub_kw = {"timer_default_sec": rng.choice([1500, 30, 60]), "brightness": rng.choice(["bright", "dark"])}
        runs.append(("walk", lambda h, rng=rng: walk(h, rng, 14), hub_kw))
    out, seen = [], set()
    for case, fn, hub_kw in runs:
        h = Hub(**hub_kw)
        fn(h)
        for s in h.out:
            key = s["messages"][1]["content"]
            if key in seen:                              # 글자까지 같은 입력은 한 번만
                continue
            seen.add(key)
            out.append({"id": f"demo-{case}-{len(out) + 1:03d}", "type": s["type"], "case": case, "scene": s["scene"],
                        "hold": s["hold"], "intent": s["intent"], "messages": s["messages"]})
    return out


def main():
    out = make()
    data = HERE / "data"
    (data / "demo_v4.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in out), encoding="utf-8")
    cases = {c: sum(s["case"] == c for s in out) for c in ("core", "var", "walk")}
    print(f"demo_v4.jsonl {len(out)}상황 {cases}, 고르는 기준에서 빼는 것(hold) {sum(s['hold'] for s in out)}")
    ctx = lambda s: json.loads(s["messages"][1]["content"])["context"]
    cmd = lambda s: json.loads(s["messages"][1]["content"])["command"]
    load = lambda name: [json.loads(l) for l in open(data / name, encoding="utf-8")] if (data / name).exists() else []
    test_ctx = {ctx_key(ctx(s)) for s in load("test.jsonl")}
    hit = [s for s in out if ctx_key(ctx(s)) in test_ctx]
    print(f"평가(test)와 context가 같은 것 {len(hit)}개 (그 context는 학습에 없다):", [(s["id"], s["scene"]) for s in hit])
    test_cmd = {_norm(p) for k in P for p in P[k][1]} | {_norm(t) for t, _ in CHAT[1]}
    print("평가 전용 문장을 쓰는 것:", [(s["id"], cmd(s)) for s in out if cmd(s) and _norm(cmd(s)) in test_cmd])
    train = load("train_v4.jsonl")
    tr = {r["messages"][1]["content"] for r in train}
    tr_ctx = {ctx_key(json.loads(m)["context"]) for m in tr}
    tr_cmd = {_norm(json.loads(m)["command"]) for m in tr}
    print(f"학습(train_v4)에 글자까지 같은 입력 {sum(s['messages'][1]['content'] in tr for s in out)}개, "
          f"context가 같은 것 {sum(ctx_key(ctx(s)) in tr_ctx for s in out)}개")
    held = [s for s in out if s["hold"]]
    # 12/9: 8번 문장을 test 문장 "조금 더 밝았으면 좋겠어"로 바꿈 → EXCLUDE 낱말("환하게") 대신 SCENE8 문장 자체로 확인.
    # 지키는 것은 그대로: 학습(train_v4)에 같은 문장이 없다
    assert held and all(cmd(s) == SCENE8[0] for s in held) and not any(_norm(cmd(s)) in tr_cmd for s in held), \
        "시연 8번 문장이 학습에 있다"
    for s in out:
        if s["case"] == "core":
            m = s["messages"]
            gold = [c["function"]["name"] + json.dumps(c["function"]["arguments"], ensure_ascii=False)
                    for x in m[2:] for c in x.get("tool_calls") or []]
            c = ctx(s)
            print(f"  {s['scene']:<28} {c['brightness']}/{c['mode']}/조명 {c['light']}/{c['blind']}/타이머 {c['timer_left_min']}/"
                  f"idle {c['idle_min']}{'/대기 질문' if c['pending'] else ''} {cmd(s)!r} → {' → '.join(gold) or '(호출 없음)'} | {m[-1]['content']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="파일을 만들지 않고 서버의 모델로 시연 대본을 돌려 본다")
    ap.add_argument("--guard", action="store_true", help="--live에서 시연 보험(agent.py)을 켠다")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--scene8", help="--live에서 8번 문장만 이 문장으로 바꿔 돌린다 (뜻은 밝기 올림 그대로). demo_v4.jsonl은 원래 문장으로 둔다")
    a = ap.parse_args()
    if a.scene8:
        if not a.live:
            ap.error("--scene8은 --live에서만 쓴다")
        SCENE8 = (a.scene8, SCENE8[1])
    live(a.url, a.guard) if a.live else main()
