"""학습·평가 데이터 생성 (방향성 문서 5장). 정답은 rules.py가 낸다. 여기서는 상황을 뽑고 문장을 붙이기만 한다.

만드는 파일 (data/)
    train.jsonl  학습용. 한 줄 = {"messages": [...]}. 호출이 있는 상황은 단계마다 한 줄씩 (5.1 두 줄 규칙)
    test.jsonl   평가용. 한 줄 = 상황 하나 {"id", "type", "intent", "messages": 끝까지 간 전체 대화}
실행: python make_data.py        (기본 800 상황 = train 640 + test 160, 비율은 5.2)
"""
import argparse
import json
import random
from pathlib import Path

from cube_tools import (ACTIONS, DEFAULT_MAPPING, GESTURES, MODE_PRESET, SYSTEM_PROMPT,
                        tool_result, user_content, validate)
from rules import decide, report, ro

RATIO = {"gesture": 0.35, "command": 0.25, "nocall": 0.20, "multi": 0.10, "remap": 0.10}   # 5.2
EXCLUDE = ["책 좀 보게 더 환하게 해 봐", "환하게"]      # 시연 8번 문구와 그 핵심 낱말은 어디에도 넣지 않는다
FAIL = {"set_light": "ble_write_failed", "change_light": "ble_write_failed", "set_blind": "ack_timeout",   # 무드등은 BLE (v1.0 2.7)
        "set_mode": "ack_timeout", "notify_phone": "mqtt_disconnected"}      # 실패를 넣는 함수 (장치·통신을 쓰는 것)
P_FAIL = 0.15
TIMER_DEFAULTS = [1500, 1500, 1500, 75, 60, 90, 120, 600, 900, 1200, 1800, 2700, 3000]   # start_timer() 설정값(초)
LIGHTS = [0, 0, 0, 0, 10, 10, 20, 30, 40, 50, 60, 60, 70, 80, 80, 90, 100]

# ---------------- 문장 재료: (학습용, 평가 전용). 평가 전용 표현은 학습에 쓰지 않는다 (5.2) ----------------
P = {
    "mode:study": (["공부할래", "공부 모드로 해줘", "이제 공부 시작할게", "공부 모드 켜줘", "나 공부한다",
                    "공부 모드로 바꿔 주세요", "공부할 준비 해줘", "공부 좀 해야겠다", "공부하게 방 좀 맞춰줘", "공부 모드"],
                   ["공부 모드로 전환해줘", "슬슬 공부해야지", "공부할 거니까 세팅해줘", "공부 모드 부탁해"]),
    "mode:sleep": (["나 이제 잘래", "잘게", "수면 모드로 해줘", "자러 갈게", "이제 자야겠다", "수면 모드 켜줘",
                    "나 잔다", "잘 시간이야", "수면 모드로 바꿔 주세요", "졸려서 잘래"],
                   ["이제 그만 자야지", "수면 모드로 전환해줘", "나 먼저 잘게", "취침 모드로 해줘"]),
    "mode:away": (["나 나갈게", "외출할게", "외출 모드로 해줘", "나갔다 올게", "잠깐 나갔다 올게", "외출 모드 켜줘",
                   "나 나간다", "밖에 나갈 거야", "외출 모드로 바꿔 주세요", "집 비울게"],
                  ["외출 모드로 전환해줘", "다녀올게", "나 지금 나가", "외출하니까 정리해줘"]),
    "light_on": (["불 켜줘", "조명 켜줘", "불 좀 켜", "불 켜 주세요", "조명 좀 켜줄래?", "불 켜", "라이트 켜줘",
                  "LED 켜줘", "조명 켜 주세요", "불 좀 켜줄래"],
                 ["전등 켜줘", "불 켜 봐", "조명 켜 줄 수 있어?", "불 좀 켜 주세요"]),
    "light_off": (["불 꺼줘", "조명 꺼줘", "불 좀 꺼", "불 꺼 주세요", "조명 좀 꺼줄래?", "불 꺼", "라이트 꺼줘",
                   "LED 꺼줘", "조명 꺼 주세요", "불 좀 꺼줄래"],
                  ["전등 꺼줘", "불 꺼 봐", "조명 꺼 줄 수 있어?", "불 좀 꺼 주세요"]),
    "light_set": (["밝기 {n}{ro} 해줘", "밝기 {n}", "조명 {n}{ro} 맞춰줘", "밝기를 {n}{ro} 바꿔줘", "불 밝기 {n}{ro}",
                   "조명 밝기 {n}{ro} 해 주세요", "밝기 {n} 정도로 해줘", "조명을 {n}{ro} 설정해줘", "LED 밝기 {n}",
                   "밝기 {n}{ro} 맞춰"],
                  ["밝기 {n}{ro} 조절해줘", "조명 {n}{ro} 해 줄래?", "밝기는 {n}{ro} 해줘", "불을 {n}{ro} 맞춰 주세요"]),
    "light_change:up": (["좀 밝게", "좀 밝게 해줘", "더 밝게 해줘", "조명 좀 밝게", "불 좀 더 밝게 해줘", "밝기 올려줘",
                         "조금만 더 밝게", "너무 어두워", "밝기 좀 높여줘", "더 밝게"],
                        ["어두운데 좀 밝게 해줄래?", "밝기 한 단계 올려줘", "조금 더 밝았으면 좋겠어", "불이 너무 어두워"]),
    "light_change:down": (["좀 어둡게 해줘", "좀 어둡게", "더 어둡게 해줘", "조명 좀 어둡게", "불 좀 줄여줘", "밝기 내려줘",
                           "조금만 더 어둡게", "너무 밝아", "밝기 좀 낮춰줘", "더 어둡게"],
                          ["눈부신데 좀 어둡게 해줄래?", "밝기 한 단계 내려줘", "조금 더 어두웠으면 좋겠어", "불이 너무 밝아"]),
    "blind:open": (["블라인드 열어줘", "블라인드 올려줘", "블라인드 좀 열어", "블라인드 열어 주세요", "블라인드 걷어줘",
                    "블라인드 열어", "블라인드 좀 올려줄래?", "블라인드 열어줄래", "블라인드 올려 주세요", "블라인드 열자"],
                   ["블라인드 좀 걷어줄래?", "블라인드 열어 봐", "블라인드 올려", "블라인드 열어 줄 수 있어?"]),
    "blind:close": (["블라인드 닫아줘", "블라인드 내려줘", "블라인드 좀 닫아", "블라인드 닫아 주세요", "블라인드 쳐줘",
                     "블라인드 닫아", "블라인드 좀 내려줄래?", "블라인드 닫아줄래", "블라인드 내려 주세요", "블라인드 닫자"],
                    ["블라인드 좀 쳐줄래?", "블라인드 닫아 봐", "블라인드 내려", "블라인드 닫아 줄 수 있어?"]),
    "timer_n": (["{n}분 집중할게", "{n}분 타이머 켜줘", "타이머 {n}분 맞춰줘", "{n}분만 집중할게", "{n}분 타이머",
                 "{n}분 뒤에 알려줘", "타이머 {n}분으로 해줘", "{n}분 타이머 시작", "{n}분 동안 집중할 거야",
                 "{n}분짜리 타이머 켜줘"],
                ["{n}분 재줘", "타이머 {n}분 걸어줘", "{n}분 집중 시작", "{n}분 있다가 알려줘"]),
    "timer_start": (["타이머 켜줘", "타이머 시작", "타이머 시작해줘", "집중 타이머 켜줘", "타이머 돌려줘", "타이머 켜",
                     "타이머 좀 켜줄래?", "타이머 시작해 주세요", "집중 타이머 시작", "타이머 켜 주세요"],
                    ["타이머 틀어줘", "타이머 가동해줘", "집중 타이머 돌려줘", "타이머 켜 봐"]),
    "timer_stop": (["타이머 멈춰", "타이머 꺼줘", "타이머 멈춰줘", "타이머 중지", "타이머 그만", "타이머 취소해줘",
                    "타이머 꺼", "타이머 좀 꺼줄래?", "타이머 멈춰 주세요", "타이머 끝내줘"],
                   ["타이머 중단해줘", "타이머 꺼 봐", "타이머 이제 그만해", "타이머 취소"]),
    "status": (["지금 상태 알려줘", "방 상태 어때?", "현재 상태", "지금 어떻게 돼 있어?", "상태 확인해줘", "방 상태 알려줘",
                "지금 상태 좀 봐줘", "현재 상태 알려 주세요", "지금 뭐 켜져 있어?", "상태 보고해줘"],
               ["방 지금 어떤 상태야?", "현재 상태 확인", "지금 설정 어떻게 돼 있지?", "상태 좀 알려줄래?"]),
    "remap": (["{g}를 {a} 바꿔줘", "{g}를 {a} 바꿔 주세요", "이제 {g}는 {a} 쓸게", "{g}를 {a} 설정해줘",
               "{g} 동작을 {a} 바꿔", "{g}를 {a} 해줘", "앞으로 {g}는 {a} 할래", "{g} 기능을 {a} 바꿔줘"],
              ["{g}를 {a} 변경해줘", "{g}는 이제부터 {a} 해줘", "{g}를 {a} 바꿔줄래?", "{g} 동작 {a} 바꿔줘"]),
    "yes": (["응", "어", "응 꺼줘", "네", "그래", "어 꺼줘", "ㅇㅇ", "응 부탁해", "네 꺼주세요", "그래 꺼", "꺼줘"],
            ["웅", "예", "응 꺼", "좋아 꺼줘"]),
    "no": (["아니", "아니 그냥 둬", "괜찮아", "아니야", "그냥 둬", "됐어", "ㄴㄴ", "아니요", "놔둬", "아니 켜 둬"],
           ["아냐 그대로 둬", "안 꺼도 돼", "아니 괜찮아", "그냥 놔둬"]),
}
G_WORDS = {"shake": ["흔들기"], "flip": ["뒤집기"], "tap": ["두드리기", "한 번 두드리기"],
           "double_tap": ["두 번 두드리기"], "rotate": ["돌리기"]}
A_WORDS = {"light_toggle": ["조명으로", "불 켜고 끄기로"], "mode": ["모드 전환으로", "모드 바꾸기로"],
           "status": ["상태 확인으로"], "timer": ["타이머로"], "dial": ["다이얼로", "밝기 조절로"],
           "blind_toggle": ["블라인드로"]}
WEATHER = "날씨는 모르지만 방 상태는 알려드릴 수 있어요."
HELLO = "저는 조명, 블라인드, 타이머, 방 모드를 도와드릴 수 있어요."
UNSUP = "그건 제가 할 수 없어요, 조명과 블라인드, 타이머, 방 모드만 다룰 수 있어요."
MISC = "그건 도와드리기 어려워요, 방 기기 제어를 도와드릴 수 있어요."
CHAT = ([("오늘 날씨 어때?", WEATHER), ("내일 비 와?", WEATHER), ("밖에 추워?", WEATHER),
         ("안녕", HELLO), ("고마워", HELLO), ("뭐 할 수 있어?", HELLO), ("넌 누구야?", HELLO),
         ("에어컨 켜줘", UNSUP), ("TV 켜줘", UNSUP), ("음악 틀어줘", UNSUP), ("온도 몇 도야?", UNSUP),
         ("창문 열어줘", UNSUP), ("선풍기 켜줘", UNSUP), ("습도 알려줘", UNSUP), ("히터 켜줘", UNSUP),
         ("문 잠가줘", UNSUP), ("가습기 켜줘", UNSUP),
         ("2 더하기 3은?", MISC), ("오늘 무슨 요일이야?", MISC), ("노래 불러줘", MISC), ("심심해", MISC), ("배고파", MISC)],
        [("주말에 눈 온대?", WEATHER), ("반가워", HELLO), ("로봇청소기 돌려줘", UNSUP), ("공기청정기 켜줘", UNSUP),
         ("보일러 켜줘", UNSUP), ("오늘 저녁 뭐 먹지?", MISC), ("지금 몇 시야?", MISC), ("농담 하나 해줘", MISC)])


def phrase(intent, split, rng, pending):
    """intent에 맞는 명령 문장. split: 0 학습용, 1 평가 전용."""
    kind = intent[0]
    pick = lambda key: rng.choice(P[key][split])
    if kind in ("mode", "light_change", "blind"):
        return pick(f"{kind}:{intent[1]}")
    if kind == "light_set":
        return pick("light_set").format(n=intent[1], ro=ro(intent[1]))
    if kind == "timer_start":
        return pick("timer_n").format(n=intent[1]) if intent[1] else pick("timer_start")
    if kind == "remap":
        return pick("remap").format(g=rng.choice(G_WORDS[intent[1]]), a=rng.choice(A_WORDS[intent[2]]))
    if kind in ("yes", "no") and not pending:      # 물어본 게 없을 때는 조명 낱말이 없는 짧은 대답만
        return rng.choice([p for p in P[kind][split] if not any(w in p for w in "꺼켜둬")])
    return pick(kind)


# ---------------- 상황 뽑기 ----------------
def make_mappings(rng):
    """기본이 아닌 매핑 24개: 앞 18개는 학습·평가 공용, 뒤 6개는 평가에만 쓴다 (5.2).
    평가 전용은 동작 2개를 바꾼 것만 쓴다 — FORCED가 학습에 꼭 넣는 한 동작짜리 매핑(BLIND_MAP 등)과 겹치지 않게."""
    out = []
    while len(out) < 24:
        m = dict(DEFAULT_MAPPING)
        for g in rng.sample(GESTURES, 2 if len(out) >= 18 else rng.choice([1, 1, 2])):
            m[g] = rng.choice([a for a in ACTIONS if a != DEFAULT_MAPPING[g]])
        if m not in out:
            out.append(m)
    return out[:18], out[18:]


def rand_ctx(rng, mappings, **fix):
    mode = rng.choice(["study", "sleep", "away", "none"])
    c = {"gesture": None, "conf": None, "event": None,
         "brightness": rng.choice(["bright", "dark"]), "time_of_day": rng.choice(["day", "night"]),
         "mode": mode, "light": rng.choice(LIGHTS) if rng.random() < 0.8 else rng.randint(1, 99),
         "blind": rng.choice(["open", "close"]),
         "timer_left_min": rng.choice([None, None, rng.randint(1, 120)]),
         "idle_min": rng.randint(0, 59) if rng.random() < 0.7 else rng.randint(60, 240),   # 60 이상이 알림에만 묶이지 않게
         "pending": None,
         "mapping": dict(rng.choice(mappings)) if rng.random() < 0.2 else dict(DEFAULT_MAPPING)}
    if mode != "none" and rng.random() < 0.5:        # 절반은 모드 기본 상태 그대로
        c.update(MODE_PRESET[mode])
    c.update({k: dict(v) if isinstance(v, dict) else v for k, v in fix.items()})
    if c["light"] > 0 and "pending" not in fix and rng.random() < 0.06:
        c["pending"] = "light_off"                   # 알림 뒤 대기 중 (동작·다른 명령은 그대로 처리, L19)
    if c["pending"] and "idle_min" not in fix:
        c["idle_min"] = rng.randint(60, 70)          # 알림은 60분에 가고 대기는 10분 (P5)
    return c


def gesture_ctx(rng, mappings, remapped):
    """동작 입력. remapped=False면 그 동작의 뜻이 기본 그대로, True면 바뀐 뜻."""
    for _ in range(1000):
        c = rand_ctx(rng, mappings)
        if remapped:
            c["mapping"] = dict(rng.choice(mappings))
        g = rng.choices(GESTURES, [0.25, 0.30, 0.125, 0.20, 0.125])[0]
        if (c["mapping"][g] != DEFAULT_MAPPING[g]) == remapped:
            c.update(gesture=g, conf=round(rng.uniform(0.6, 0.99), 2))
            return c
    raise RuntimeError("동작 상황을 못 뽑음")


def rand_minutes(rng):
    return rng.choice([5, 10, 15, 20, 25, 25, 30, 40, 45, 50, 60, 90, rng.randint(1, 120)])


def rand_level(rng):
    return rng.choice([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 15, 25, 35, 45, 75, rng.randint(1, 100)])


def command_intent(rng):
    kind = rng.choices(["mode", "light_on", "light_off", "light_set", "light_change", "blind",
                        "timer_n", "timer_start", "timer_stop", "status", "yes"],
                       [18, 8, 8, 12, 14, 10, 10, 5, 5, 5, 5])[0]
    if kind == "mode":
        return ("mode", rng.choice(["study", "sleep", "away"]))
    if kind == "light_set":
        return ("light_set", rand_level(rng))
    if kind == "light_change":
        return ("light_change", rng.choice(["up", "down"]))
    if kind == "blind":
        return ("blind", rng.choice(["open", "close"]))
    if kind == "timer_n":
        return ("timer_start", rand_minutes(rng))
    if kind == "timer_start":
        return ("timer_start", None)
    return (kind,)


def propose(bucket, rng, split, mappings):
    """(context, intent, 명령 문장) 후보 하나. 버킷에 안 맞을 수 있어서 부르는 쪽이 classify로 거른다."""
    intent, fix = None, {}
    if bucket == "gesture":
        if rng.random() < 0.10:                          # idle_check는 조명 켜짐 + 수면 아님 + 60분 이상 (P5)
            c = rand_ctx(rng, mappings, event="idle_check", pending=None, idle_min=rng.randint(60, 240),
                         light=rng.choice([x for x in LIGHTS if x]), mode=rng.choice(["study", "away", "none"]))
            return c, None, ""
        return gesture_ctx(rng, mappings, remapped=False), None, ""
    if bucket == "remap":
        if rng.random() < 0.5:
            return gesture_ctx(rng, mappings, remapped=True), None, ""
        intent = ("remap", rng.choice(GESTURES), rng.choice(ACTIONS))
    elif bucket == "multi":
        intent = ("mode", "sleep") if rng.random() < 0.5 else ("timer_start", rand_minutes(rng))
        fix = {"timer_left_min": rng.randint(1, 120)}
    elif bucket == "command":
        intent = command_intent(rng)
        if intent == ("yes",):
            fix = {"pending": "light_off", "light": rng.choice([x for x in LIGHTS if x])}
        elif intent[0] == "light_change" and rng.random() < 0.4:      # 범위 자르기 상황 (80→100, 10→0)
            fix = {"light": rng.choice([80, 90] if intent[1] == "up" else [10, 20])}
    else:                                                # nocall
        kind = rng.choices(["already", "chat", "no", "plain", "dial_end", "flip"], [45, 20, 8, 5, 10, 12])[0]
        if kind == "dial_end":
            return rand_ctx(rng, mappings, event="dial_end", light=rng.randint(5, 100), pending=None), None, ""
        if kind == "flip":                               # 고른 모드가 이미 지금 모드 (L4)
            c = gesture_ctx(rng, mappings, remapped=False)
            c["gesture"] = next(g for g in GESTURES if c["mapping"][g] == "mode") if "mode" in c["mapping"].values() else "flip"
            c["mode"] = "sleep" if c["time_of_day"] == "night" or c["brightness"] == "dark" else "study"
            return c, None, ""
        if kind == "chat":
            text, reply = rng.choice(CHAT[split])
            return rand_ctx(rng, mappings), ("chat", reply), text
        if kind == "no":
            intent, fix = ("no",), {"pending": "light_off", "light": rng.choice([x for x in LIGHTS if x])}
        elif kind == "plain":
            intent, fix = (rng.choice(["yes", "no"]),), {"pending": None}
        else:                                            # 이미 그 상태 (L10·L16·L18·L20)
            intent = ("remap", rng.choice(GESTURES), None) if rng.random() < 0.15 else command_intent(rng)
            k = intent[0]
            if k == "mode":
                fix = {"mode": intent[1], **({"timer_left_min": None} if intent[1] == "sleep" else {})}
            elif k == "light_on":
                fix = {"light": rng.choice([x for x in LIGHTS if x])}
            elif k == "light_off":
                fix = {"light": 0}
            elif k == "light_set":
                fix = {"light": intent[1]}
            elif k == "light_change":
                fix = {"light": 100 if intent[1] == "up" else 0}
            elif k == "blind":
                fix = {"blind": intent[1]}
            elif k == "timer_start":
                intent, fix = ("timer_start", None), {"timer_left_min": rng.randint(1, 120)}
            elif k == "timer_stop":
                fix = {"timer_left_min": None}
            elif k in ("status", "yes"):
                return propose(bucket, rng, split, mappings)      # 이 둘은 '이미 그 상태'가 없다
    c = rand_ctx(rng, mappings, **fix)
    if intent[0] == "remap" and intent[2] is None:       # 이미 그 매핑 (L16)
        intent = ("remap", intent[1], c["mapping"][intent[1]])
    return c, intent, phrase(intent, split, rng, c["pending"])


# ---------------- 규칙별 최소 건수 (검수 지적: 무작위로만 뽑으면 0~2건인 규칙이 생김) ----------------
NZ = lambda r: r.choice([x for x in LIGHTS if x])       # 켜져 있는 밝기
TL = lambda r: r.randint(1, 120)                         # 돌고 있는 타이머 남은 분
NOT = lambda *ms: (lambda r: r.choice([m for m in ("study", "sleep", "away", "none") if m not in ms]))
BLIND_MAP = {**DEFAULT_MAPPING, "shake": "blind_toggle"}


def cmd(intent, text=None, **fix):
    return lambda rng, maps, split: (fix, intent, text)


def gest(g, **fix):
    return lambda rng, maps, split: ({"gesture": g, **fix}, None, "")


def changed(rng):
    g = rng.choice(GESTURES)
    return g, {**DEFAULT_MAPPING, g: rng.choice([a for a in ACTIONS if a != DEFAULT_MAPPING[g]])}


def _revert(rng, maps, split):
    g, m = changed(rng)
    return {"mapping": m}, ("remap", g, DEFAULT_MAPPING[g]), None


def _same_changed(rng, maps, split):
    g, m = changed(rng)
    return {"mapping": m}, ("remap", g, m[g]), None


def _same_default(rng, maps, split):
    g = rng.choice(GESTURES)
    return {"mapping": dict(DEFAULT_MAPPING)}, ("remap", g, DEFAULT_MAPPING[g]), None


def _set_same(rng, maps, split):
    lv = rand_level(rng)
    return {"light": lv, "pending": None}, ("light_set", lv), None


def _chat(rng, maps, split):
    text, reply = rng.choice(CHAT[split])
    return {}, ("chat", reply), text


def _pending_other(rng, maps, split):
    intent = command_intent(rng)
    while intent[0] == "yes":
        intent = command_intent(rng)
    return {"pending": "light_off", "light": NZ}, intent, None


def _remap_to(a):
    """기본 매핑에서 동작 하나를 뜻 a로 바꾸는 명령 (뜻 6개를 고르게)."""
    return lambda rng, maps, split: ({"mapping": DEFAULT_MAPPING},
                                     ("remap", rng.choice([g for g in GESTURES if DEFAULT_MAPPING[g] != a]), a), None)


def _act_as(a):
    """동작 하나가 뜻 a로 바뀐 상태에서 그 동작 (L3, 뜻 6개를 고르게).
    평가(split 1)에서는 평가 전용 매핑(maps의 뒤 6개, main 참고) 안에 뜻 a가 있으면 그 매핑을 쓴다
    — "동작 샘플 일부는 학습에 쓰지 않은 매핑 조합으로" (5.2)."""
    def fn(rng, maps, split):
        held = [(g, m) for m in maps[-6:] for g in GESTURES if m[g] == a and DEFAULT_MAPPING[g] != a] if split else []
        if held:
            g, m = rng.choice(held)
            return {"gesture": g, "mapping": m}, None, ""
        g = rng.choice([g for g in GESTURES if DEFAULT_MAPPING[g] != a])
        return {"gesture": g, "mapping": {**DEFAULT_MAPPING, g: a}}, None, ""
    return fn


# (유형, 이름, train 건수, test 건수, 상황 함수). 남는 몫은 propose()가 무작위로 채운다.
# 이름이 doc_로 시작하는 것은 문서 4.3 예시 문장 그대로 (학습에만, 평가에는 학습에 없는 표현만 쓴다)
FORCED = [
    ("gesture", "flip_study", 10, 3, gest("flip", brightness="bright", time_of_day="day", mode=NOT("study"))),
    *[("gesture", f"shake_on_{m}", 3, 1, gest("shake", light=0, mode=m, pending=None)) for m in ("study", "sleep", "away", "none")],
    *[("command", f"on_{m}", 4, 1, cmd(("light_on",), light=0, mode=m, pending=None)) for m in ("study", "sleep", "away", "none")],
    ("command", "timer_stop", 5, 2, cmd(("timer_stop",), timer_left_min=TL)),
    ("command", "yes", 6, 2, cmd(("yes",), pending="light_off", light=NZ)),
    ("command", "sleep_timer_only", 5, 2, cmd(("mode", "sleep"), mode="sleep", timer_left_min=TL)),
    ("command", "up_from_0", 4, 1, cmd(("light_change", "up"), light=0, pending=None)),
    ("command", "away_with_timer", 3, 1, cmd(("mode", "away"), mode=NOT("away"), timer_left_min=TL)),
    ("command", "mode_study_cmd", 3, 1, cmd(("mode", "study"), mode=NOT("study"))),
    ("command", "mode_sleep_cmd", 3, 1, cmd(("mode", "sleep"), mode=NOT("sleep"), timer_left_min=None)),
    ("command", "blind_close_cmd", 3, 1, cmd(("blind", "close"), blind="open")),
    ("command", "timer_default_cmd", 3, 1, cmd(("timer_start", None), timer_left_min=None)),
    ("command", "pending_other", 3, 1, _pending_other),
    ("command", "doc_불켜줘", 1, 0, cmd(("light_on",), "불 켜줘", light=0, pending=None)),
    ("command", "doc_나나갈게", 1, 0, cmd(("mode", "away"), "나 나갈게", mode="none")),
    ("command", "doc_응", 1, 0, cmd(("yes",), "응", pending="light_off", light=80)),
    ("command", "doc_타이머켜줘", 1, 0, cmd(("timer_start", None), "타이머 켜줘", timer_left_min=None)),
    ("command", "doc_타이머멈춰", 1, 0, cmd(("timer_stop",), "타이머 멈춰", timer_left_min=TL)),
    ("command", "doc_좀어둡게", 1, 0, cmd(("light_change", "down"), "좀 어둡게 해줘", light=80)),
    ("command", "doc_좀밝게", 1, 0, cmd(("light_change", "up"), "좀 밝게", light=10)),
    ("command", "doc_25분", 1, 0, cmd(("timer_start", 25), "25분 집중할게", timer_left_min=None)),
    ("command", "doc_공부할래", 1, 0, cmd(("mode", "study"), "공부할래", mode="sleep", brightness="dark", time_of_day="night")),
    ("command", "doc_불꺼줘", 1, 0, cmd(("light_off",), "불 꺼줘", light=NZ)),
    ("nocall", "mode_already_study", 4, 1, cmd(("mode", "study"), mode="study")),
    ("nocall", "mode_already_sleep", 4, 1, cmd(("mode", "sleep"), mode="sleep", timer_left_min=None)),
    ("nocall", "mode_already_away", 4, 1, cmd(("mode", "away"), mode="away")),
    ("nocall", "off_already", 4, 1, cmd(("light_off",), light=0, pending=None)),
    ("nocall", "on_already", 4, 1, cmd(("light_on",), light=NZ)),
    ("nocall", "set_same", 4, 1, _set_same),
    ("nocall", "down_at_0", 4, 1, cmd(("light_change", "down"), light=0, pending=None)),
    ("nocall", "up_at_100", 4, 1, cmd(("light_change", "up"), light=100)),
    ("nocall", "blind_open_already", 4, 1, cmd(("blind", "open"), blind="open")),
    ("nocall", "blind_close_already", 4, 1, cmd(("blind", "close"), blind="close")),
    ("nocall", "timer_on_running", 3, 1, cmd(("timer_start", None), timer_left_min=TL)),
    ("nocall", "timer_stop_none", 3, 1, cmd(("timer_stop",), timer_left_min=None)),
    ("nocall", "remap_already_default", 3, 1, _same_default),
    ("nocall", "remap_already_changed", 3, 1, _same_changed),
    ("nocall", "flip_already_study", 4, 1, gest("flip", brightness="bright", time_of_day="day", mode="study")),
    ("nocall", "flip_already_sleep", 3, 1, gest("flip", brightness="dark", mode="sleep")),
    ("nocall", "no", 5, 1, cmd(("no",), pending="light_off", light=NZ)),
    ("nocall", "yesno_without_pending", 4, 1, lambda r, m, s: ({"pending": None}, (r.choice(["yes", "no"]),), None)),
    ("nocall", "dial_end", 6, 2, lambda r, m, s: ({"event": "dial_end", "light": r.randint(5, 100), "pending": None}, None, "")),
    ("nocall", "chat", 12, 3, _chat),
    ("multi", "doc_잘래", 1, 0, cmd(("mode", "sleep"), "나 이제 잘래", mode="study", timer_left_min=TL)),
    ("multi", "doc_25분_진행중", 1, 0, cmd(("timer_start", 25), "25분 집중할게", timer_left_min=TL)),
    ("remap", "revert", 6, 2, _revert),
    *[("remap", f"to_{a}", 2, 1, _remap_to(a)) for a in ACTIONS],
    *[("remap", f"act_{a}", 2, 1, _act_as(a)) for a in ACTIONS],
    ("remap", "shake_to_blind", 4, 1, cmd(("remap", "shake", "blind_toggle"), mapping=DEFAULT_MAPPING)),
    ("remap", "doc_흔들기블라인드", 1, 0, cmd(("remap", "shake", "blind_toggle"), "흔들기를 블라인드로 바꿔줘",
                                       mapping=DEFAULT_MAPPING)),
    ("remap", "blind_gesture_close", 4, 1, gest("shake", mapping=BLIND_MAP, blind="open")),
    ("remap", "blind_gesture_open", 4, 0, gest("shake", mapping=BLIND_MAP, blind="close")),
]


def forced_case(fn, rng, split, mappings):
    fix, intent, text = fn(rng, mappings, split)
    fix = {k: v(rng) if callable(v) else v for k, v in fix.items()}
    if fix.get("gesture"):
        fix.setdefault("mapping", DEFAULT_MAPPING)
        fix["conf"] = round(rng.uniform(0.6, 0.99), 2)
    c = rand_ctx(rng, mappings, **fix)
    return c, intent, text if text is not None else (phrase(intent, split, rng, c["pending"]) if intent else "")


def classify(c, intent, calls):
    """5.2의 유형. 매핑 변경·변경 후 동작은 호출이 있는 것만 remap으로 센다."""
    if not calls:
        return "nocall"
    if (intent and intent[0] == "remap") or (c["gesture"] and c["mapping"][c["gesture"]] != DEFAULT_MAPPING[c["gesture"]]):
        return "remap"
    if len(calls) >= 2:
        return "multi"
    return "command" if intent else "gesture"


# ---------------- 대화 만들기 ----------------
def call(name, args):          # 14주차 call()과 같은 모양
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def build(c, intent, command, rng):
    """상황 하나의 전체 대화 (system → user → [호출 → 도구 결과]... → 마지막 말)."""
    calls, say = decide(c, intent)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content(c, command)}]
    state, results = c, []
    for name, args in calls:
        error = FAIL.get(name) if rng.random() < P_FAIL else None
        res, state = tool_result(name, args, state, error=error, timer_default_sec=rng.choice(TIMER_DEFAULTS))
        results.append(res)
        msgs += [call(name, args), {"role": "tool", "name": name, "content": json.dumps(res, ensure_ascii=False)}]
        if not res["ok"]:                                # 실패하면 다음 호출은 하지 않고 실패를 보고 (rules.report)
            break
    msgs.append({"role": "assistant", "content": report(c, intent, calls, results) if calls else say})
    return msgs, calls, results


def ctx_key(c):
    """같은 context 판정: conf·idle_min처럼 정답과 무관한 칸은 빼고 본다."""
    return json.dumps({k: v for k, v in c.items() if k not in ("conf", "idle_min")}, sort_keys=True)


def alloc(n):
    """n을 5.2 비율로 나눈다. 나머지는 소수점이 큰 유형부터 하나씩 (합이 항상 n)."""
    q = {b: int(n * r) for b, r in RATIO.items()}
    for b in sorted(RATIO, key=lambda b: n * RATIO[b] - q[b], reverse=True)[:n - sum(q.values())]:
        q[b] += 1
    return q


def maps_in(c, results):
    """상황에 나오는 매핑 전부 (context와 remap 결과)."""
    return [c["mapping"]] + [r["applied"]["mapping"] for r in results if "mapping" in r.get("applied", {})]


def generate(n, split, rng, mappings, seen, block=frozenset(), held_out=()):
    """seen: 같은 (context, 명령 뜻) 중복 제거. block: 다른 쪽(test)에 이미 있는 context — train에 넣지 않는다 (5.2).
    held_out: 평가 전용 매핑 — train에는 context로도 remap 결과로도 나오지 않게 한다."""
    out = []
    for bucket, want in alloc(n).items():
        jobs = [(name, fn) for b, name, ntr, nte, fn in FORCED if b == bucket for _ in range(nte if split else ntr)]
        jobs = jobs[:want] + [(None, None)] * (want - len(jobs))
        for got, (name, fn) in enumerate(jobs, 1):
            for _ in range(5000):
                c, intent, command = forced_case(fn, rng, split, mappings) if fn else propose(bucket, rng, split, mappings)
                msgs, calls, results = build(c, intent, command, rng)
                key = ctx_key(c) + "|" + json.dumps(intent, ensure_ascii=False)
                if (classify(c, intent, calls) == bucket and key not in seen and ctx_key(c) not in block
                        and not any(m in held_out for m in maps_in(c, results))):
                    break
            else:
                raise RuntimeError(f"{bucket}/{name} 상황을 못 뽑음")
            seen.add(key)
            out.append({"id": f"{'test' if split else 'train'}-{bucket}-{got:03d}", "type": bucket, "case": name,
                        "intent": intent, "messages": msgs, "_calls": calls, "_results": results})
    return out


def rows_of(sit):
    """학습 줄: assistant 메시지마다 거기서 끝나는 줄 하나 (encode()가 마지막 메시지만 학습하므로)."""
    m = sit["messages"]
    return [{"messages": m[:i + 1]} for i in range(len(m)) if m[i]["role"] == "assistant"]


def check(train, test, n_train, n_test):
    def commands(sits):
        return {json.loads(s["messages"][1]["content"])["command"] for s in sits} - {""}
    both = commands(train) & commands(test)
    assert not both, f"학습과 평가에 같은 명령 문장: {both}"
    both = {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in train} & \
           {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in test}
    assert not both, f"학습과 평가에 같은 context {len(both)}건"
    for s in train + test:
        text = json.dumps(s["messages"], ensure_ascii=False)
        assert not any(x in text for x in EXCLUDE), s["id"]
        assert all(validate(n, a) is None for n, a in s["_calls"]), s["id"]
        assert s["messages"][-1]["role"] == "assistant" and s["messages"][-1]["content"], s["id"]
        assert len(rows_of(s)) == len(s["_results"]) + 1, s["id"]
    for sits, n in ((train, n_train), (test, n_test)):
        assert {b: sum(s["type"] == b for s in sits) for b in RATIO} == alloc(n), "유형 비율"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    if args.n < 100:
        ap.error("--n은 100 이상 (test가 20 상황 이상이어야 유형마다 1건 이상 들어감)")
    rng = random.Random(args.seed)
    shared, held_out = make_mappings(rng)
    seen = set()
    n_test = args.n // 5
    test = generate(n_test, 1, rng, shared + held_out, seen)      # 평가 먼저: 평가 전용 표현 + 평가 전용 매핑
    block = {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in test}
    train = generate(args.n - n_test, 0, rng, shared, seen, block, held_out)
    check(train, test, args.n - n_test, n_test)
    assert not any(m in held_out for s in train for m in maps_in(json.loads(s["messages"][1]["content"])["context"],
                                                                  s["_results"])), "train에 평가 전용 매핑"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for s in train for r in rows_of(s)]
    rng.shuffle(rows)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(out / "test.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, ensure_ascii=False) + "\n"
                     for s in test)

    for name, sits in (("train", train), ("test", test)):
        withcall = [s for s in sits if s["_calls"]]
        failed = sum(any(not r["ok"] for r in s["_results"]) for s in withcall)
        clamped = sum(s["_calls"][0][0] == "change_light" and s["_results"][0].get("applied", {}).get("light") in (0, 100)
                      for s in withcall)
        print(f"{name}: 상황 {len(sits)}개", {b: sum(s['type'] == b for s in sits) for b in RATIO},
              f"| 호출 상황 {len(withcall)}개 중 실패 {failed} + 범위 자르기 {clamped}"
              f" = {(failed + clamped) / len(withcall) * 100:.1f}%")
    print(f"train.jsonl {len(rows)}줄, test.jsonl {len(test)}줄 → {out.resolve()}")


if __name__ == "__main__":
    main()
