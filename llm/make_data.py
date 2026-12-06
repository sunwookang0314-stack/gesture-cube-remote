"""학습·평가 데이터 생성 (방향성 문서 5장). 정답은 rules.py가 낸다. 여기서는 상황을 뽑고 문장을 붙이기만 한다.

만드는 파일 (data/)
    train.jsonl  학습용. 한 줄 = {"messages": [...]}. 호출이 있는 상황은 단계마다 한 줄씩 (5.1 두 줄 규칙)
    test.jsonl   평가용. 한 줄 = 상황 하나 {"id", "type", "intent", "messages": 끝까지 간 전체 대화}
실행: python make_data.py        (기본 800 상황 = train 640 + test 160, 비율은 5.2)

v2 (python make_data.py --v2): test.jsonl은 v1과 바이트까지 같고, 학습 데이터만 새로 만든다.
    train_v2.jsonl  학습용. v1 학습 문장 + 새 학습 문장(AUG), 상황 N_TRAIN_V2개, 약했던 상황은 더 많이 (BOOST_V2)
    dev.jsonl       학습 중 체크포인트 고르기용 (test.jsonl과 같은 형식). 학습에도 평가에도 없는 문장(DEV)만 쓴다
    v1 튜닝 결과(Qwen 67.5%, GGUF 재채점)를 보면 평가 전용 문장에서 무너졌다 — 의도마다 학습 문장 10개를 통째로 외웠다.
    새 문장에는 평가 전용 낱말(BAN)을 쓰지 않는다 (코드로 검사). 평가 문장을 베끼면 test가 더는 '처음 보는 문장' 시험이 아니다.

v3 (python make_data.py --v3): v2와 문장 후보·test·dev는 같고 상황 비중만 바꾼 train_v3.jsonl.
    (뽑힌 학습 문장은 상황 수가 바뀌어 난수 흐름이 갈라지므로 v2와 일부 다르다.)
    v2 튜닝(76.2%)에서 v1보다 나빠진 17상황 중 11개가 "이미 공부 모드예요"처럼 지금 상태가 이미 그렇다고 답하고 호출을 안 했다.
    v1(호출이 많은 학습)은 '이미' 상황에서 반대 모드로 바꿨고, v2('이미'가 많은 학습)는 바꿔야 할 때 '이미'라고 했다.
    둘 다 밝기·시간·매핑을 비교하기보다 학습 데이터에 많은 쪽 답을 따라간 것으로 보인다.
    → '이미'와 '바꿈'이 지금 상태 하나 차이로 갈리는 상황을 더한다. 뒤집기는 밝은 낮(→ 공부)과 하나만 다른
      경계 칸(밝은 밤·어두운 낮)을 늘렸다(seed 0 밝은 낮 대 밝은 밤: 수면 모드 19 대 12, 공부 모드 17 대 12). 모드별 1:1과 이웃 칸 1:1은 동시에 못 맞춰서
      공부 모드 뒤집기는 '바꿈'이 '이미'보다 많다(seed 0: 27 대 17). '이미' 상황은 줄이지 않는다 (BOOST_V3, TRAIN_RATIO_V3).
"""
import argparse
import json
import random
from pathlib import Path

from cube_tools import (ACTIONS, CONTEXT_KEYS, DEFAULT_MAPPING, DEFAULT_ON, GESTURES, LIGHT_STEP, MODE_PRESET, SYSTEM_PROMPT,
                        tool_result, user_content, validate)
from rules import decide, report, ro

RATIO = {"gesture": 0.35, "command": 0.25, "nocall": 0.20, "multi": 0.10, "remap": 0.10}   # 5.2
# v2 학습 비율: v1 튜닝에서 gesture 91%·multi 100%였고 command 47.5%·nocall 31.2%가 약했다 → 약한 쪽을 늘린다
TRAIN_RATIO_V2 = {"gesture": 0.25, "command": 0.32, "nocall": 0.25, "multi": 0.08, "remap": 0.10}
# v3 학습 비율: 엇갈리는 상황을 넣을 자리(multi)를 늘린다
TRAIN_RATIO_V3 = {"gesture": 0.25, "command": 0.30, "nocall": 0.25, "multi": 0.10, "remap": 0.10}
N_TRAIN_V2, N_DEV = 1280, 100
V2 = False                     # main()이 --v2일 때 켠다. 꺼져 있으면 v1 파일이 바이트까지 같게 나온다
V3 = False                     # main()이 --v3일 때 켠다 (V2도 같이 켠다: 문장·dev는 v2와 같다)
EXCLUDE = ["책 좀 보게 더 환하게 해 봐", "환하게"]      # 시연 8번 문구와 그 핵심 낱말은 어디에도 넣지 않는다
FAIL = {"set_light": "ble_write_failed", "change_light": "ble_write_failed", "set_blind": "ack_timeout",   # 무드등은 BLE (v1.0 2.7)
        "set_mode": "ack_timeout", "notify_phone": "mqtt_disconnected"}      # 실패를 넣는 함수 (장치·통신을 쓰는 것)
P_FAIL = 0.15
OTHER_FAIL = "failed"          # FAIL에 없는 함수가 실패했을 때의 이유 (agent.run_turn: FAIL.get(name, "failed")). v4 학습에만 조금 넣는다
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


# ---------------- v2 문장 재료: AUG = 학습에 더 쓰는 문장, DEV = 체크포인트 고르기 전용 (학습·평가 어디에도 없음) ----------------
AUG = {
    "mode:study": ["공부 시작할래", "공부 모드로 가자", "이제 공부할 거야", "공부 모드 해줘", "공부 모드로 맞춰줘", "공부하려고",
                   "공부할 거야 준비해줘", "공부 모드 좀", "책상 앉았어 공부할게", "숙제할 거야", "과제 해야 돼", "시험 공부할래",
                   "공부 모드 켜", "공부 모드 시작", "이제 공부하자", "공부 좀 할게", "공부 모드로 해 주세요", "공부할게요",
                   "열공 모드", "공부 모드로 바꿔", "집중해서 공부할래", "공부 모드 켜 주세요", "지금부터 공부", "공부 분위기로 바꿔줘"],
    "mode:sleep": ["수면 모드", "자야겠어", "잘래", "수면 모드 해줘", "이제 잘게", "잠 좀 잘게", "자고 싶어", "나 잘 거야",
                   "수면 모드로 가자", "잘 준비 해줘", "피곤해서 잘래", "수면 모드 켜", "잠잘 시간", "자러 간다", "굿나잇",
                   "이제 누울게", "수면 모드로 바꿔", "수면 모드 시작", "자야 될 것 같아", "슬립 모드",
                   "수면 모드 켜 주세요", "꿀잠 잘래", "오늘은 여기까지 하고 잘래"],
    "mode:away": ["외출", "외출 모드", "나갔다 올게요", "학교 갈게", "출근할게", "나 이제 나간다", "나 이제 출발한다",
                  "외출 모드 해줘", "외출 모드로 가자", "잠깐 나갈게", "편의점 갔다 올게", "밖에 좀 나갔다 올게",
                  "외출 모드 켜", "외출할 거야", "외출 모드로 바꿔", "약속 있어서 나가", "산책 갔다 올게", "외출 모드 시작",
                  "나 나갈 거야", "집 비운다", "외출 모드 켜 주세요", "도서관 갔다 올게"],
    "light_on": ["불 켜줄래", "조명 켜", "조명 좀 켜줘", "불 켜 줘요", "무드등 켜줘", "무드등 좀 켜", "스탠드 켜줘",
                 "조명 켜줄래?", "라이트 좀 켜", "조명 좀 켜주세요", "LED 좀 켜줘", "불 켜자", "불 들어오게 해줘",
                 "어두우니까 불 켜줘", "깜깜해 불 좀 켜", "무드등 켜 주세요", "조명 좀 켜 줘요", "불 좀 켜라", "라이트 켜",
                 "무드등 on", "불 켜 놔줘", "조명 켜 놔"],
    "light_off": ["불 꺼줄래", "조명 꺼", "조명 좀 꺼줘", "불 꺼 줘요", "무드등 꺼줘", "무드등 좀 꺼", "스탠드 꺼줘",
                  "조명 꺼줄래?", "라이트 좀 꺼", "조명 좀 꺼주세요", "LED 좀 꺼줘", "불 끄자", "조명 오프", "불 좀 끄자",
                  "무드등 꺼 주세요", "조명 좀 꺼 줘요", "불 좀 꺼라", "라이트 꺼", "무드등 off", "불 꺼 놔줘", "조명 꺼 놔",
                  "불 끌래", "불 다 꺼", "조명 끄기"],
    "light_set": ["밝기 {n}{ro} 해", "{n}{ro} 밝기 맞춰줘", "조명 밝기 {n}", "밝기 {n}{ro} 바꿔", "무드등 {n}{ro} 해줘",
                  "무드등 밝기 {n}", "밝기를 {n}{ro} 해 주세요", "밝기 {n}{ro} 맞춰 줘요", "조명 {n}{ro} 설정",
                  "밝기 {n} 해줘", "밝기 {n}퍼센트", "{n}퍼센트로 밝기 맞춰", "조명 {n}퍼센트", "밝기 {n}에 맞춰줘",
                  "불 밝기 {n}{ro} 해줘", "밝기 수치 {n}{ro}", "LED {n}{ro} 맞춰줘", "라이트 밝기 {n}", "밝기 {n}{ro} 바꿔 줄래?",
                  "조명을 {n}{ro} 해", "밝기 {n}{ro} 만들어줘"],
    "light_change:up": ["밝게 해줘", "좀 더 밝게", "밝기 좀 올려", "더 밝게 해 주세요", "밝기 올려", "조명 밝게", "어두워", "좀 어둡네",
                        "너무 어둡다", "밝기 좀 높여", "조명 좀 올려줘", "무드등 더 밝게", "약간 밝게", "살짝 밝게 해줘", "밝기 업",
                        "어두워서 잘 안 보여", "밝기 높여줘", "좀 밝게 해 주세요", "밝기 조금 올려줘",
                        "방이 어둡다", "좀 어두운 것 같아"],
    "light_change:down": ["어둡게 해줘", "좀 더 어둡게", "밝기 좀 내려", "더 어둡게 해 주세요", "밝기 내려", "조명 어둡게", "밝아",
                          "좀 밝네", "너무 밝다", "밝기 좀 줄여", "조명 좀 내려줘", "무드등 더 어둡게", "약간 어둡게", "살짝 어둡게 해줘",
                          "밝기 다운", "불 좀 낮춰줘", "밝기 낮춰줘", "좀 어둡게 해 주세요", "밝기 조금 내려줘",
                          "조명이 너무 세", "좀 밝은 것 같아", "무드등이 너무 밝아"],
    "blind:open": ["블라인드 올려줄래", "블라인드 열어 줘요", "블라인드 좀 올려줘", "블라인드 열어 주실래요?", "블라인드 오픈",
                   "블라인드 좀 열어줘", "햇빛 들어오게 블라인드 열어줘", "블라인드 쭉 올려줘", "블라인드 위로", "블라인드 올리자",
                   "창 블라인드 열어줘", "밖 보고 싶어 블라인드 열어", "블라인드 열어라", "블라인드 올려 줘요",
                   "블라인드 좀 열자", "블라인드 걷자"],
    "blind:close": ["블라인드 내려줄래", "블라인드 닫아 줘요", "블라인드 좀 내려줘", "블라인드 닫아 주실래요?", "블라인드 클로즈",
                    "블라인드 좀 닫아줘", "햇빛 들어오니까 블라인드 닫아줘", "블라인드 쭉 내려줘", "블라인드 아래로", "블라인드 내리자",
                    "블라인드 쳐", "창 블라인드 닫아줘", "밖에서 안 보이게 블라인드 닫아", "블라인드 닫아라",
                    "블라인드 내려 줘요", "블라인드 좀 닫자", "블라인드 치자"],
    "timer_n": ["{n}분 타이머 맞춰", "타이머 {n}분", "{n}분 집중 타이머", "{n}분 동안 집중", "타이머 {n}분 해줘", "{n}분 뒤에 불러줘",
                "{n}분 후에 알려줘", "{n}분 타이머 해줘", "{n}분 타이머 켜", "타이머 {n}분으로 맞춰줘", "{n}분짜리 타이머",
                "{n}분만 타이머 켜줘", "{n}분 카운트다운", "{n}분 지나면 알려줘", "{n}분 타이머 돌려", "{n}분 타이머 켜 주세요",
                "타이머 {n}분 시작", "{n}분 타이머 시작해줘", "타이머 {n}분짜리로", "{n}분 동안 타이머", "{n}분 뒤에 알람"],
    "timer_start": ["타이머 켜줄래", "타이머 시작할게", "타이머 시작해", "타이머 돌려", "집중 타이머", "타이머 좀 켜줘", "타이머 on",
                    "타이머 시작하자", "타이머 켜 줘요", "집중 타이머 켜", "타이머 하나 켜줘", "기본 타이머 켜줘",
                    "타이머 스타트", "타이머 좀 돌려줘", "집중할게 타이머 켜줘", "타이머 켜자", "타이머 바로 시작해", "집중 타이머 시작해줘",
                    "타이머 실행", "타이머 실행해줘"],
    "timer_stop": ["타이머 멈춰줄래", "타이머 꺼 줘요", "타이머 정지", "타이머 끄자", "타이머 그만 돌려", "타이머 멈추자", "타이머 꺼주세요",
                   "타이머 스톱", "타이머 끝", "집중 타이머 꺼줘", "타이머 종료", "타이머 종료해줘", "타이머 끄기", "타이머 이제 꺼",
                   "타이머 필요 없어", "타이머 off", "타이머 좀 멈춰", "타이머 멈춰 줘요", "타이머 정지해줘", "타이머 해제",
                   "타이머 해제해줘", "집중 끝 타이머 꺼"],
    "status": ["상태 알려줘", "지금 상태 어때?", "방 상태", "현재 상황 알려줘", "지금 방 어때?", "상태 체크", "지금 어떻게 되어 있어?",
               "지금 조명이랑 블라인드 어때?", "타이머 얼마나 남았어?", "지금 모드 뭐야?", "현재 설정 알려줘",
               "방 상태 체크해줘", "상태 보고", "지금 뭐가 켜져 있지?", "현재 상태 보여줘", "상태 점검", "상황 보고해줘",
               "전체 상태 알려줘", "방 지금 어때"],
    "remap": ["{g}를 {a} 바꿔", "{g}는 {a} 쓸래", "{g}를 {a} 쓰고 싶어", "{g}를 {a} 써줘", "{g}를 {a} 해 주세요", "{g}를 {a} 지정해줘", "{g}를 {a} 매핑해줘", "{g}를 {a} 바꾸자", "{g}는 {a} 쓰게 해줘",
              "{g}는 {a} 동작하게 해줘", "{g} 설정을 {a} 바꿔줘", "{g}를 {a} 써 줘요", "{g}를 {a} 바꿔 놔"],
    "yes": ["응응", "어어", "네네", "그래 꺼줘", "응 그거 꺼줘", "넹", "ㅇㅇ 꺼줘", "그래요", "오케이", "그럼 꺼줘", "응 끄자", "그래 끄자",
            "응 그래", "알았어 꺼", "꺼 주세요"],
    "no": ["아니 놔둬", "아니야 그냥 둬", "괜찮아요", "아니 됐어", "끄지 마", "끄지 마세요",
           "켜 둬", "그냥 켜 둬", "아니 켜 놔", "됐어요", "필요 없어", "놔둬요", "싫어", "노"],
}
DEV = {
    "mode:study": ["공부 모드 들어가자", "공부 좀 해 볼까", "학습 모드로 해줘", "공부 타임이야", "공부 들어간다"],
    "mode:sleep": ["잠자리에 들게", "수면 모드 들어가자", "이제 꿈나라 갈게", "잠옷 입었어 잘게", "한숨 잘게"],
    "mode:away": ["외출 모드 들어가자", "나 집 나선다", "친구 만나러 간다", "장 보러 간다", "외출 준비 끝났어"],
    "light_on": ["무드등 켜 보자", "스탠드 불 켜", "불 켜 놓자", "불 좀 넣어줘", "점등해줘"],
    "light_off": ["무드등 꺼 보자", "스탠드 불 꺼", "불 꺼 놓자", "소등해줘", "라이트 오프 해줘"],
    "light_set": ["밝기를 {n}에 놓아줘", "무드등 밝기 {n}{ro} 바꿔 보자", "밝기값 {n}", "조명 세기 {n}{ro} 해줘", "{n}{ro} 밝기 바꿔 놔"],
    "light_change:up": ["밝기 좀 키워줘", "조명 좀 세게 해줘", "빛 좀 더 줘", "방이 어둑하네", "불빛 좀 키워"],
    "light_change:down": ["불빛 좀 죽여줘", "조명 좀 약하게 해줘", "조명 은은하게 해줘", "밝기 낮게 해줘", "무드등이 좀 쨍하네"],
    "blind:open": ["블라인드 걷어 올려", "블라인드 활짝 열어", "블라인드 열어 둬", "블라인드 끝까지 올려", "블라인드 젖혀줘"],
    "blind:close": ["블라인드 꽉 닫아", "블라인드 닫아 둬", "블라인드 끝까지 내려", "블라인드로 창 가려줘", "블라인드 내려서 가려줘"],
    "timer_n": ["{n}분 맞춰 놔", "{n}분 세어줘", "타이머 {n}분 잡아줘", "{n}분 알람 맞춰줘", "{n}분 뒤에 끝나게 타이머"],
    "timer_start": ["타이머 눌러줘", "타이머 작동시켜", "타이머 하나 돌리자", "기본 시간으로 타이머 켜", "타이머 써야겠다"],
    "timer_stop": ["타이머 꺼버려", "타이머 멈추게 해", "타이머 그만 세", "타이머 없애줘", "타이머 끊어줘"],
    "status": ["방 현황 알려줘", "지금 상태 브리핑", "다 어떻게 돼 있는지 말해줘", "상태 요약해줘", "지금 상황 어때"],
    "remap": ["{g} 역할을 {a} 바꿔줘", "{g}는 {a} 하는 걸로", "{g} 용도를 {a} 바꿔줘", "{g} 쓰임새를 {a} 바꿔", "{g}를 {a} 돌려 써줘"],
    "yes": ["어 그거 꺼", "응 꺼버려", "그래 그렇게 해", "네 그래요", "그럼"],
    "no": ["아니 둬", "괜찮아 놔둬", "아니 그냥 켜 둬요", "아뇨", "아니 끄지 말아줘"],
}
CHAT_AUG = [("밖에 더워?", WEATHER), ("날씨 알려줘", WEATHER), ("미세먼지 어때?", WEATHER),
            ("내일 날씨 어때?", WEATHER), ("우산 챙겨야 돼?", WEATHER),
            ("안녕하세요", HELLO), ("하이", HELLO), ("고마워요", HELLO), ("땡큐", HELLO), ("너 뭐 할 줄 알아?", HELLO),
            ("도움말", HELLO), ("기능 알려줘", HELLO), ("넌 뭐야?", HELLO), ("수고했어", HELLO),
            ("냉장고 온도 낮춰줘", UNSUP), ("세탁기 돌려줘", UNSUP), ("제습기 켜줘", UNSUP), ("커피 내려줘", UNSUP),
            ("컴퓨터 켜줘", UNSUP), ("스피커 켜줘", UNSUP), ("전기장판 켜줘", UNSUP), ("도어락 열어줘", UNSUP),
            ("라디오 켜줘", UNSUP), ("청소해줘", UNSUP), ("창문 닫아줘", UNSUP), ("온풍기 켜줘", UNSUP), ("물 끓여줘", UNSUP),
            ("3 곱하기 4는?", MISC), ("오늘 며칠이야?", MISC), ("숙제 도와줘", MISC),
            ("영어 단어 알려줘", MISC), ("게임하자", MISC), ("놀아줘", MISC), ("사랑해", MISC)]
CHAT_DEV = [("오늘 덥대?", WEATHER), ("안녕 큐브", HELLO), ("냉장고 열어줘", UNSUP), ("빨래 돌려줘", UNSUP),
            ("오늘 기분 어때?", MISC), ("퀴즈 내줘", MISC)]
# 평가 전용 문장에만 있는 낱말·꼴. 새 문장(AUG·DEV)에 들어 있으면 make_data가 멈춘다 (5.2: 평가는 학습에 없는 표현만)
BAN = ["전등", "취침", "다녀", "눈부", "가동", "틀어", "중단", "재줘", "걸어", "슬슬", "세팅", "전환", "변경", "이제부터", "정리해",
       "외출하니까", "어두운데", "밝았으면", "어두웠으면", "있다가", "공기청정기", "로봇청소기", "보일러", "농담", "주말", "저녁",
       "반가", "웅", "아냐", "자야지", "먼저", "공부해야지", "거니까", "부탁", "조절", "밝기는", "몇 시", "환", "그대로 둬", " 봐 ",
       "줄 수 있어", "조금 더", "단계", "불이 너무", "불을", "어떤 상태", "설정 어떻게", "알려줄래", "바꿔줄래", "집중 시작",
       "집중 타이머 돌려", "그만해", "그만 자", "지금 나가", "좋아", "안 꺼도", "아니 괜찮아", "그냥 놔둬", "쳐줄래", "걷어줄래",
       "타이머 취소", "응 꺼 ", "눈 ", "었으면 좋겠", "온대", "한 칸", "농담", "얘기 해"]


A_WORDS_V2_TRAIN = {**A_WORDS, "mode": ["모드 바꾸기로", "모드 고르기로"], "dial": ["다이얼로", "밝기 돌리기로"]}


def a_words(action, split):
    return A_WORDS_V2_TRAIN[action] if V2 and split == 0 else A_WORDS[action]


def _norm(s):
    return "".join(ch for ch in s if ch not in " ?!.,~")


def pool(key, split):
    """명령 문장 후보. split: 0 학습, 1 평가 전용, 2 dev 전용. v1(V2=False)에서 학습 후보는 P[key][0] 그대로."""
    if split == 1:
        return P[key][1]
    if split == 2:
        return DEV[key]
    return P[key][0] + AUG[key] if V2 else P[key][0]


def chat_pool(split):
    if split == 1:
        return CHAT[1]
    if split == 2:
        return CHAT_DEV
    return CHAT[0] + CHAT_AUG if V2 else CHAT[0]


def check_phrases():
    """새 문장(AUG·DEV)이 평가 문장을 베끼지 않았는지, 학습·dev·평가 문장이 서로 겹치지 않는지."""
    new = [(k, p) for k in AUG for p in AUG[k]] + [(k, p) for k in DEV for p in DEV[k]] + \
          [("chat", t) for t, _ in CHAT_AUG + CHAT_DEV]
    bad = [(k, p, b) for k, p in new for b in BAN if b in f" {p} "]
    assert not bad, f"평가 전용 낱말이 든 새 문장: {bad}"
    assert not any(x in p for _, p in new for x in EXCLUDE), "시연 문구가 든 새 문장"
    test = {_norm(p) for k in P for p in P[k][1]} | {_norm(t) for t, _ in CHAT[1]}
    train = {_norm(p) for k in P for p in P[k][0] + AUG[k]} | {_norm(t) for t, _ in CHAT[0] + CHAT_AUG}
    dev = {_norm(p) for k in DEV for p in DEV[k]} | {_norm(t) for t, _ in CHAT_DEV}
    assert not train & test, f"학습·평가 문장 겹침: {train & test}"
    assert not dev & test, f"dev·평가 문장 겹침: {dev & test}"
    assert not dev & train, f"dev·학습 문장 겹침: {dev & train}"
    for k in AUG:
        a = [_norm(p) for p in AUG[k]]
        assert len(a) == len(set(a)) and not set(a) & {_norm(p) for p in P[k][0]}, f"{k} 학습 문장 중복"
    for kind in ("yes", "no"):              # 물어본 게 없을 때 쓰는 짧은 대답이 split마다 하나 이상
        assert all(any(not any(w in p for w in "꺼켜둬끄") for p in pool(kind, s)) for s in (0, 1, 2)), kind


def phrase(intent, split, rng, pending):
    """intent에 맞는 명령 문장. split: 0 학습용, 1 평가 전용, 2 dev 전용."""
    kind = intent[0]
    pick = lambda key: rng.choice(pool(key, split))
    if kind in ("mode", "light_change", "blind"):
        return pick(f"{kind}:{intent[1]}")
    if kind == "light_set":
        return pick("light_set").format(n=intent[1], ro=ro(intent[1]))
    if kind == "timer_start":
        return pick("timer_n").format(n=intent[1]) if intent[1] else pick("timer_start")
    if kind == "remap":
        return pick("remap").format(g=rng.choice(G_WORDS[intent[1]]), a=rng.choice(a_words(intent[2], split)))
    if kind in ("yes", "no") and not pending:      # 물어본 게 없을 때는 조명 낱말이 없는 짧은 대답만
        return rng.choice([p for p in pool(kind, split) if not any(w in p for w in "꺼켜둬끄")])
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
            text, reply = rng.choice(chat_pool(split))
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
    text, reply = rng.choice(chat_pool(split))
    return {}, ("chat", reply), text


def _pending_other(rng, maps, split):
    intent = command_intent(rng)
    while intent[0] == "yes":
        intent = command_intent(rng)
    return {"pending": "light_off", "light": NZ}, intent, None


def _flip_night(mode):
    """밤이거나 어두울 때(고를 모드 = 수면) 지금 모드가 mode인 뒤집기 (v3). 밝은 낮(→ 공부)과 하나만 다른 경계 칸만 뽑는다:
    3분의 2는 '밝은데 밤', 3분의 1은 '어두운 낮'. 밝은 낮과 짝이 맞아야 'bright → 공부' 같은 지름길 대신 시간까지 본다.
    어두운 밤은 무작위 뒤집기가 칸마다 3~6건씩 이미 채운다."""
    def fn(rng, maps, split):
        b, t = rng.choice([("dark", "day"), ("bright", "night"), ("bright", "night")])
        return {"gesture": "flip", "brightness": b, "time_of_day": t, "mode": mode}, None, ""
    return fn


def _remap_to(a):
    """기본 매핑에서 동작 하나를 뜻 a로 바꾸는 명령 (뜻 6개를 고르게)."""
    return lambda rng, maps, split: ({"mapping": DEFAULT_MAPPING},
                                     ("remap", rng.choice([g for g in GESTURES if DEFAULT_MAPPING[g] != a]), a), None)


def _act_as(a):
    """동작 하나가 뜻 a로 바뀐 상태에서 그 동작 (L3, 뜻 6개를 고르게).
    평가(split 1)에서는 평가 전용 매핑(maps의 뒤 6개, main 참고) 안에 뜻 a가 있으면 그 매핑을 쓴다
    — "동작 샘플 일부는 학습에 쓰지 않은 매핑 조합으로" (5.2)."""
    def fn(rng, maps, split):
        held = [(g, m) for m in maps[-6:] for g in GESTURES if m[g] == a and DEFAULT_MAPPING[g] != a] if split == 1 else []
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
    # v3에서만 쓰는 엇갈리는 상황 (v1·v2 건수 0 → v1·v2 파일은 그대로). 평가·dev 건수도 0
    ("gesture", "flip_sleep_to_study", 0, 0, gest("flip", brightness="bright", time_of_day="day", mode="sleep")),
    ("gesture", "flip_study_to_sleep", 0, 0, _flip_night("study")),
    ("nocall", "flip_already_sleep_mixed", 0, 0, _flip_night("sleep")),
    ("command", "mode_sleep_to_study", 0, 0, cmd(("mode", "study"), mode="sleep")),
    ("command", "mode_study_to_sleep", 0, 0, cmd(("mode", "sleep"), mode="study", timer_left_min=None)),
    ("multi", "sleep_with_timer", 0, 0, cmd(("mode", "sleep"), mode=NOT("sleep"), timer_left_min=TL)),
]
# v2 학습 건수: v1 튜닝 후 평가에서 틀린 상황(켤 때 모드별 밝기, 이미 그 모드, 수면+타이머 등)은 더 많이,
# 나머지는 두 배, 문서 예시 문장(doc_)은 그대로 한 번
BOOST_V2 = {"flip_study": 16, "sleep_timer_only": 14, "away_with_timer": 10, "up_from_0": 10, "blind_close_cmd": 8,
            "timer_stop": 10, "yes": 12, "dial_end": 12, "chat": 30, "revert": 12, "no": 10,
            **{f"shake_on_{m}": 12 for m in ("study", "sleep", "away", "none")},
            **{f"on_{m}": 12 for m in ("study", "sleep", "away", "none")},
            **{f"mode_already_{m}": 10 for m in ("study", "sleep", "away")}}
# v3 학습 건수: v2에서 바꾸는 것만. 뒤집기는 (수면·공부) × ('이미'·바꿈) 네 칸을 거의 같게,
# 모드 명령·매핑 변경·잘래+타이머는 '이미'를 v2대로 두고 바꾸는 쪽만 더한다.
# flip_already_sleep(dark 고정)은 쓰지 않고 밝기·시간을 섞은 flip_already_sleep_mixed로 바꾼다.
# 뒤집기는 밝은 낮 칸이 옆 경계 칸(밝은 밤·어두운 낮)의 2배가 되지 않게 밝은 낮 쪽(sleep_to_study)을 줄였다.
# remap_already_default·chat: 위 항목이 늘며 줄어든 무작위 nocall(잡담 50 → 43)과 기본 매핑 '이미' 비율을 되돌린다.
BOOST_V3 = {**BOOST_V2, "chat": 36, "remap_already_default": 10,
            "flip_sleep_to_study": 10, "flip_study_to_sleep": 16,
            "flip_already_study": 16, "flip_already_sleep": 0, "flip_already_sleep_mixed": 12,
            "mode_sleep_to_study": 10, "mode_study_to_sleep": 10, "sleep_with_timer": 20,
            **{f"to_{a}": 8 for a in ACTIONS}}


def n_forced(name, ntr, nte, split):
    """FORCED 한 줄을 몇 건 만들지. 평가·dev는 test 건수, v2 학습은 BOOST_V2, v3 학습은 BOOST_V3."""
    if split:
        return nte
    if not V2 or name.startswith("doc_"):
        return ntr
    return (BOOST_V3 if V3 else BOOST_V2).get(name, ntr * 2)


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


def build(c, intent, command, rng, timer_defaults=TIMER_DEFAULTS, p_other_fail=0.0):
    """상황 하나의 전체 대화 (system → user → [호출 → 도구 결과]... → 마지막 말).
    timer_defaults·p_other_fail은 v4만 바꾼다. 기본값이면 난수 쓰는 순서까지 v1~v3와 같다."""
    calls, say = decide(c, intent)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content(c, command)}]
    state, results = c, []
    for name, args in calls:
        error = FAIL.get(name) if rng.random() < P_FAIL else None
        if p_other_fail and name not in FAIL and rng.random() < p_other_fail:
            error = OTHER_FAIL                           # 장치를 안 쓰는 함수가 예외로 실패했을 때 agent.py가 넣는 이유
        res, state = tool_result(name, args, state, error=error, timer_default_sec=rng.choice(timer_defaults))
        results.append(res)
        msgs += [call(name, args), {"role": "tool", "name": name, "content": json.dumps(res, ensure_ascii=False)}]
        if not res["ok"]:                                # 실패하면 다음 호출은 하지 않고 실패를 보고 (rules.report)
            break
    msgs.append({"role": "assistant", "content": report(c, intent, calls, results) if calls else say})
    return msgs, calls, results


def ctx_key(c):
    """같은 context 판정: conf·idle_min처럼 정답과 무관한 칸은 빼고 본다."""
    return json.dumps({k: v for k, v in c.items() if k not in ("conf", "idle_min")}, sort_keys=True)


def alloc(n, ratio=RATIO):
    """n을 비율(기본 5.2)대로 나눈다. 나머지는 소수점이 큰 유형부터 하나씩 (합이 항상 n)."""
    q = {b: int(n * r) for b, r in ratio.items()}
    for b in sorted(ratio, key=lambda b: n * ratio[b] - q[b], reverse=True)[:n - sum(q.values())]:
        q[b] += 1
    return q


def maps_in(c, results):
    """상황에 나오는 매핑 전부 (context와 remap 결과)."""
    return [c["mapping"]] + [r["applied"]["mapping"] for r in results if "mapping" in r.get("applied", {})]


def generate(n, split, rng, mappings, seen, block=frozenset(), held_out=(), ratio=RATIO):
    """seen: 같은 (context, 명령 뜻) 중복 제거. block: 다른 쪽(test)에 이미 있는 context — train에 넣지 않는다 (5.2).
    held_out: 평가 전용 매핑 — train에는 context로도 remap 결과로도 나오지 않게 한다."""
    out = []
    for bucket, want in alloc(n, ratio).items():
        jobs = [(name, fn) for b, name, ntr, nte, fn in FORCED if b == bucket
                for _ in range(n_forced(name, ntr, nte, split))]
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
            out.append({"id": f"{('train', 'test', 'dev')[split]}-{bucket}-{got:03d}", "type": bucket, "case": name,
                        "intent": intent, "messages": msgs, "_calls": calls, "_results": results})
    return out


def rows_of(sit):
    """학습 줄: assistant 메시지마다 거기서 끝나는 줄 하나 (encode()가 마지막 메시지만 학습하므로)."""
    m = sit["messages"]
    return [{"messages": m[:i + 1]} for i in range(len(m)) if m[i]["role"] == "assistant"]


def check(train, test, n_train, n_test, dev=(), train_ratio=RATIO):
    def commands(sits):
        return {json.loads(s["messages"][1]["content"])["command"] for s in sits} - {""}

    def ctxs(sits):
        return {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in sits}
    for a, b, what in ((train, test, "학습과 평가"), (dev, test, "dev와 평가"), (dev, train, "dev와 학습")):
        both = commands(a) & commands(b)
        assert not both, f"{what}에 같은 명령 문장: {both}"
        both = ctxs(a) & ctxs(b)
        assert not both, f"{what}에 같은 context {len(both)}건"
    for s in train + test + list(dev):
        text = json.dumps(s["messages"], ensure_ascii=False)
        assert not any(x in text for x in EXCLUDE), s["id"]
        assert all(validate(n, a) is None for n, a in s["_calls"]), s["id"]
        assert s["messages"][-1]["role"] == "assistant" and s["messages"][-1]["content"], s["id"]
        assert len(rows_of(s)) == len(s["_results"]) + 1, s["id"]
    for sits, n, ratio in ((train, n_train, train_ratio), (test, n_test, RATIO), (dev, len(dev), RATIO)):
        assert {b: sum(s["type"] == b for s in sits) for b in RATIO} == alloc(n, ratio), "유형 비율"


# ---------------- v4: 판단이 갈리는 칸을 전부 깔고, 상태 한 칸만 다른 쌍둥이 상황을 넣는다 ----------------
# 왜: v3(79.4%)를 자기 학습 줄에 다시 물어보니 조건이 갈리는 칸에서 절반(46줄 중 23줄)만 맞혔다. 학습에 있던
#     "더 어둡게 해줘"(조명 10)에 "이미 가장 밝아요"라고 답한다. dev도 56 → 60 → 71 → 71로 오르던 중에 2 epoch가 끝났다.
#     즉 덜 배웠다. 칸마다 줄 수도 적었다(모드 동작 16칸 중 어두운 낮·외출은 1줄, 타이머가 돌 때 첫 호출이 stop_timer인 줄이 12%).
# 무엇을: (1) v3 학습 상황 1,280개는 그대로 다 넣는다 (v3가 배운 것을 잃지 않게)
#         (2) 그 위에 V4_GROUPS를 더한다. 한 묶음 = 바탕 값(정답과 무관한 칸)을 한 번 뽑고, 정답을 가르는 칸만 바꾼 상황 여러 개.
#             같은 명령 뜻이면 문장도 같다 → 문장이나 다른 칸으로는 답을 못 맞히고 그 칸을 읽어야 맞는다.
#         (3) 바탕 값의 절반은 v1~v3와 같은 무작위(평가 데이터가 이 분포), 절반은 허브(hub/main.py)가 실제로 만드는 상태:
#             모드 기본값에서 조명·블라인드가 한 번쯤 바뀐 상태, 동작·명령이 오면 idle_min은 0(허브가 입력 직전에 마지막 사용 시각을 고친다).
#             v1~v3 학습에서 idle_min 0은 약 1%였다.
#         (4) 학습 문장에 군말·문장부호를 가끔 붙인다(DECOR). 문장 후보는 v2·v3와 같다(평가 전용 낱말 금지도 그대로).
# test.jsonl·dev.jsonl·train*.jsonl(v1~v3)은 건드리지 않는다. main_v4가 다시 만들어 디스크 파일과 같은지 확인만 한다.
MODES4 = ["study", "sleep", "away", "none"]
BT4 = [("bright", "day"), ("dark", "day"), ("bright", "night"), ("dark", "night")]
TIMER_DEFAULTS_V4 = TIMER_DEFAULTS + [10, 15, 20, 30, 45]      # 시연에서 타이머를 짧게 잡을 때 (보고: "30초 타이머를 시작했어요")
P_OTHER_FAIL_V4 = 0.03
SCALE_V4, DEV_SCALE_V4 = 1.6, 0.06
FILLERS = ["저기 ", "음 ", "아 ", "큐브야 ", "있잖아 ", "자 "]
TAILS = ["!", "~", "."]
PLAIN = lambda p: not any(w in p for w in "꺼켜둬끄")       # 조명 낱말이 없는 짧은 대답 (phrase()와 같은 기준)


def lv_on(rng):
    """켜져 있는 밝기: 자주 쓰는 값이거나 다이얼로 맞춘 아무 값."""
    return rng.choice([x for x in LIGHTS if x]) if rng.random() < 0.6 else rng.randint(1, 100)


def tl4(rng):
    """돌고 있는 타이머의 남은 분: 시연에서 나오는 작은 값·25분 근처를 자주, 나머지는 아무 값."""
    return rng.choice([1, 1, 2, 3, 5, 10, 15, 24, 25, 25, 30, 45, 50, 60, 90]) if rng.random() < 0.5 else rng.randint(1, 120)


def base4(rng, mappings):
    """정답과 무관한 바탕 값. 한 묶음의 상황들이 같이 쓴다. 난수는 여기서만 쓰고 make4는 쓰지 않는다 (쌍둥이끼리 같은 값)."""
    return {"hub": rng.random() < 0.5,
            "brightness": rng.choice(["bright", "dark"]), "time_of_day": rng.choice(["day", "night"]),
            "mode": rng.choice(MODES4),
            "light": rng.choice(LIGHTS) if rng.random() < 0.8 else rng.randint(1, 99), "blind": rng.choice(["open", "close"]),
            "preset": rng.random() < 0.5,
            "u_light": rng.random(), "dial": rng.randint(0, 100), "steps": rng.choice([-2, -1, 1, 2]), "u_blind": rng.random(),
            "timer": rng.choice([None, None, rng.randint(1, 120)]), "timer_hub": None if rng.random() < 0.6 else tl4(rng),
            "idle": rng.randint(0, 59) if rng.random() < 0.7 else rng.randint(60, 240), "idle_pend": rng.randint(60, 70),
            "u_pend": rng.random(),
            "mapping": dict(rng.choice(mappings)) if rng.random() < 0.2 else dict(DEFAULT_MAPPING),
            "conf": round(rng.uniform(0.6, 0.99), 2)}


def make4(b, fix):
    """바탕 값 + 정해 둔 칸(fix) → context."""
    mode = fix.get("mode", b["mode"])
    if b["hub"]:       # 허브가 실제로 만드는 상태
        p = MODE_PRESET.get(mode, {"light": 0, "blind": "open"})          # none = 초기화 직후(조명 꺼짐·블라인드 열림)
        light = p["light"]
        if b["u_light"] < 0.20:
            light = b["dial"]                                             # 다이얼·숫자 명령으로 맞춘 값
        elif b["u_light"] < 0.40:
            light = max(0, min(100, light + LIGHT_STEP * b["steps"]))     # 밝게·어둡게를 한두 번
        elif b["u_light"] < 0.50:
            light = 0 if light else DEFAULT_ON[mode]                      # 흔들어서 끄거나 켠 상태
        blind = p["blind"] if b["u_blind"] >= 0.25 else ("close" if p["blind"] == "open" else "open")
        timer, idle = b["timer_hub"], 0
    else:              # v1~v3와 같은 무작위 (rand_ctx)
        light, blind = b["light"], b["blind"]
        if mode != "none" and b["preset"]:
            light, blind = MODE_PRESET[mode]["light"], MODE_PRESET[mode]["blind"]
        timer, idle = b["timer"], b["idle"]
    c = {"gesture": None, "conf": None, "event": None, "brightness": b["brightness"], "time_of_day": b["time_of_day"],
         "mode": mode, "light": light, "blind": blind, "timer_left_min": timer, "idle_min": idle, "pending": None,
         "mapping": dict(b["mapping"])}
    c.update({k: dict(v) if isinstance(v, dict) else v for k, v in fix.items()})
    if c["gesture"]:
        c["conf"] = b["conf"]
    if "pending" not in fix and c["light"] > 0 and c["event"] is None and b["u_pend"] < 0.06:
        c["pending"] = "light_off"                                        # 알림 뒤 대기 중 (동작·다른 명령은 그대로 처리, L19)
    if c["pending"] and "idle_min" not in fix:
        c["idle_min"] = 0 if b["hub"] else b["idle_pend"]
    return c


def gesture_for(action, rng, maps):
    """뜻이 action인 동작 하나와 그때의 매핑. 기본 매핑에 그 뜻이 있으면 70%는 그 동작(매핑은 기본이거나 다른 동작만 바뀐 것),
    나머지는 뜻이 바뀐 동작(공용 매핑이거나 동작 하나만 바꾼 매핑)."""
    default_g = [g for g in GESTURES if DEFAULT_MAPPING[g] == action]
    if default_g and rng.random() < 0.7:
        g = default_g[0]
        others = [m for m in maps if m[g] == action]
        return (g, dict(rng.choice(others))) if others and rng.random() < 0.2 else (g, dict(DEFAULT_MAPPING))
    cands = [(g, m) for m in maps for g in GESTURES if m[g] == action and DEFAULT_MAPPING[g] != action]
    if cands and rng.random() < 0.5:
        g, m = rng.choice(cands)
        return g, dict(m)
    g = rng.choice([g for g in GESTURES if DEFAULT_MAPPING[g] != action])
    return g, {**DEFAULT_MAPPING, g: action}


def _g(action, **fix):
    """동작 입력 묶음에 공통으로 들어가는 칸."""
    return lambda rng, maps: dict(zip(("gesture", "mapping"), gesture_for(action, rng, maps)), **fix)


# 묶음 함수: fn(rng, maps, split) → [(fix, intent, 문장 또는 None)]. 문장이 None이면 명령 뜻마다 한 번 뽑아 같이 쓴다.
def flip_bt(mode):
    """모드 동작: 같은 방, 밝기·시간만 네 가지 (밝은 낮만 공부, 나머지는 수면)."""
    def fn(rng, maps, split):
        g = _g("mode", mode=mode)(rng, maps)
        return [({**g, "brightness": b, "time_of_day": t}, None, "") for b, t in BT4]
    return fn


def flip_mode(b, t):
    """모드 동작: 같은 밝기·시간, 지금 모드만 네 가지 ('이미'와 '바꿈'이 모드 하나로 갈린다)."""
    def fn(rng, maps, split):
        g = _g("mode", brightness=b, time_of_day=t)(rng, maps)
        return [({**g, "mode": m}, None, "") for m in MODES4]
    return fn


def shake_onoff(mode):
    """조명 동작: 같은 방, 조명만 꺼짐/켜짐."""
    def fn(rng, maps, split):
        g = _g("light_toggle", mode=mode)(rng, maps)
        return [({**g, "light": 0}, None, ""), ({**g, "light": lv_on(rng)}, None, "")]
    return fn


def shake_modes(light_of):
    """조명 동작: 같은 방, 모드만 네 가지. 꺼져 있으면 켤 때 밝기가 80·10·60·60으로 갈리고, 켜져 있으면 넷 다 끈다."""
    def fn(rng, maps, split):
        g = _g("light_toggle", light=light_of(rng))(rng, maps)
        return [({**g, "mode": m}, None, "") for m in MODES4]
    return fn


def blind_g(rng, maps, split):
    g = _g("blind_toggle")(rng, maps)
    return [({**g, "blind": s}, None, "") for s in ("open", "close")]


def timer_g(rng, maps, split):
    g = _g("timer")(rng, maps)
    return [({**g, "timer_left_min": None}, None, ""), ({**g, "timer_left_min": tl4(rng)}, None, "")]


def one_g(action):
    return lambda rng, maps, split: [(_g(action)(rng, maps), None, "")]


def idle_check4(rng, maps, split):
    return [({"event": "idle_check", "pending": None, "light": lv_on(rng), "mode": rng.choice(["study", "away", "none"]),
              "idle_min": rng.choice([60, 60, 60, 61, 61, 62, 90, 120, rng.randint(60, 240)])}, None, "")]


def dial_end4(rng, maps, split):
    return [({"event": "dial_end", "pending": None, "light": rng.randint(0, 100),
              "idle_min": rng.choice([0, 0, 0, 1, rng.randint(0, 59)])}, None, "")]


def cmd_mode(target):
    """모드 명령: 같은 방, 지금 모드만 네 가지."""
    return lambda rng, maps, split: [({"mode": m}, ("mode", target), None) for m in MODES4]


def cmd_mode_timer(target):
    """모드 명령: 같은 방·같은 모드, 타이머만 없음/있음 (공부·외출 명령은 타이머가 돌아도 stop_timer를 부르지 않는다)."""
    def fn(rng, maps, split):
        m, t = rng.choice(MODES4), tl4(rng)
        return [({"mode": m, "timer_left_min": x}, ("mode", target), None) for x in (None, t)]
    return fn


def cmd_mode_same(target):
    """모드 명령: 이미 그 모드 / 다른 모드 하나."""
    def fn(rng, maps, split):
        other = rng.choice([m for m in MODES4 if m != target])
        fix = {"timer_left_min": None} if target == "sleep" else {}
        return [({"mode": m, **fix}, ("mode", target), None) for m in (target, other)]
    return fn


def cmd_sleep_grid(rng, maps, split):
    """자러 간다는 명령: (수면/다른 모드) × (타이머 없음/있음) 네 칸 = 이미 / 타이머만 끔 / 모드만 / 타이머 끄고 모드."""
    other, t = rng.choice(["study", "away", "none"]), tl4(rng)
    return [({"mode": m, "timer_left_min": x}, ("mode", "sleep"), None) for m in ("sleep", other) for x in (None, t)]


def on_modes(rng, maps, split):
    return [({"light": 0, "mode": m}, ("light_on",), None) for m in MODES4]


def on_twin(rng, maps, split):
    return [({"light": x}, ("light_on",), None) for x in (0, lv_on(rng))]


def off_twin(rng, maps, split):
    return [({"light": x}, ("light_off",), None) for x in (lv_on(rng), 0)]


def off_levels(rng, maps, split):
    return [({"light": x}, ("light_off",), None) for x in (100, rng.choice([80, 90, 60]), rng.choice([10, 20, rng.randint(1, 9)]))]


def set_twin(rng, maps, split):
    """숫자 밝기 명령: 지금 값이 같음(이미) / 가까운 다른 값 / 꺼짐."""
    n = rand_level(rng)
    near = rng.choice([x for x in (n - 10, n + 10, n - 1, n + 1, n - 30, n + 30) if 1 <= x <= 100])
    return [({"light": x}, ("light_set", n), None) for x in (n, near, 0)]


def up_twin(rng, maps, split):
    """밝게: 꺼짐(0 → 30) / 보통 / 100에서 잘림 / 이미 100."""
    return [({"light": x}, ("light_change", "up"), None) for x in (0, rng.randint(1, 70), rng.randint(71, 99), 100)]


def down_twin(rng, maps, split):
    """어둡게: 보통 / 0에서 잘림(불이 꺼짐) / 이미 꺼짐."""
    return [({"light": x}, ("light_change", "down"), None) for x in (rng.randint(31, 100), rng.randint(1, 30), 0)]


def blind_twin(target):
    return lambda rng, maps, split: [({"blind": s}, ("blind", target), None) for s in ("open", "close")]


def timer_n_twin(rng, maps, split):
    n, t = rand_minutes(rng), tl4(rng)
    return [({"timer_left_min": x}, ("timer_start", n), None) for x in (None, t)]


def timer_twin(kind):
    def fn(rng, maps, split):
        intent = ("timer_start", None) if kind == "start" else ("timer_stop",)
        return [({"timer_left_min": x}, intent, None) for x in (None, tl4(rng))]
    return fn


def status4(rng, maps, split):
    return [({}, ("status",), None)]


def yesno_twin(kind):
    """짧은 대답: 같은 방·같은 문장, 물어본 게 있음/없음."""
    def fn(rng, maps, split):
        text, light = rng.choice([p for p in pool(kind, split) if PLAIN(p)]), lv_on(rng)
        return [({"light": light, "pending": p}, (kind,), text) for p in ("light_off", None)]
    return fn


def yesno_pending(kind):
    return lambda rng, maps, split: [({"light": lv_on(rng), "pending": "light_off"}, (kind,), None)]


def pending_other4(rng, maps, split):
    """물어본 게 있는데 다른 명령이 옴: 대기 질문이 있든 없든 그 명령을 그대로 처리한다."""
    intent = command_intent(rng)
    while intent[0] == "yes":
        intent = command_intent(rng)
    light = lv_on(rng)
    return [({"light": light, "pending": p}, intent, None) for p in ("light_off", None)]


def remap_actions(g):
    """매핑이 기본일 때 동작 g를 뜻 여섯 개로: 지금 뜻 하나만 '이미', 나머지 다섯은 바꾼다."""
    return lambda rng, maps, split: [({"mapping": DEFAULT_MAPPING}, ("remap", g, a), None) for a in ACTIONS]


def remap_states(rng, maps, split):
    """같은 명령(같은 문장), 매핑만 세 가지: 기본(바꿈) / 이미 그 뜻(이미) / 또 다른 뜻(바꿈)."""
    g = rng.choice(GESTURES)
    a = rng.choice([x for x in ACTIONS if x != DEFAULT_MAPPING[g]])
    b = rng.choice([x for x in ACTIONS if x not in (a, DEFAULT_MAPPING[g])])
    return [({"mapping": m}, ("remap", g, a), None) for m in (DEFAULT_MAPPING, {**DEFAULT_MAPPING, g: a}, {**DEFAULT_MAPPING, g: b})]


def remap_revert(rng, maps, split):
    """기본 뜻으로 되돌리기: 바뀐 상태(바꿈) / 이미 기본(이미)."""
    g, m = changed(rng)
    return [({"mapping": x}, ("remap", g, DEFAULT_MAPPING[g]), None) for x in (m, DEFAULT_MAPPING)]


def remap_other(rng, maps, split):
    """다른 동작이 이미 그 뜻을 쓰고 있을 때(바꿈, 보고에 '같은 일을 해요') / 그 동작이 이미 그 뜻(이미)."""
    g, g2 = rng.sample(GESTURES, 2)
    a = rng.choice([x for x in ACTIONS if x not in (DEFAULT_MAPPING[g], DEFAULT_MAPPING[g2])])
    return [({"mapping": m}, ("remap", g, a), None) for m in ({**DEFAULT_MAPPING, g2: a}, {**DEFAULT_MAPPING, g: a})]


def chat4(rng, maps, split):
    text, reply = rng.choice(chat_pool(split))
    return [({}, ("chat", reply), text)]


# (이름, 묶음 수, 묶음 함수). 학습은 묶음 수 × SCALE_V4, dev_v4는 × DEV_SCALE_V4(최소 1).
V4_GROUPS = [
    *[(f"flip_bt_{m}", n, flip_bt(m)) for m, n in (("study", 20), ("sleep", 12), ("away", 6), ("none", 8))],
    *[(f"flip_mode_{b}_{t}", n, flip_mode(b, t)) for (b, t), n in zip(BT4, (24, 10, 10, 6))],
    *[(f"shake_onoff_{m}", 16, shake_onoff(m)) for m in MODES4],
    ("shake_modes_off", 30, shake_modes(lambda r: 0)), ("shake_modes_on", 10, shake_modes(lv_on)),
    ("blind_g", 30, blind_g), ("timer_g", 40, timer_g), ("status_g", 36, one_g("status")), ("dial_g", 36, one_g("dial")),
    ("idle_check", 45, idle_check4), ("dial_end", 60, dial_end4),
    ("cmd_mode_study", 14, cmd_mode("study")), ("cmd_mode_away", 14, cmd_mode("away")), ("cmd_mode_sleep", 10, cmd_mode("sleep")),
    ("cmd_mode_timer_study", 8, cmd_mode_timer("study")), ("cmd_mode_timer_away", 10, cmd_mode_timer("away")),
    *[(f"cmd_mode_same_{m}", 10, cmd_mode_same(m)) for m in ("study", "sleep", "away")],
    ("cmd_sleep_grid", 20, cmd_sleep_grid),
    ("on_modes", 24, on_modes), ("on_twin", 24, on_twin), ("off_twin", 40, off_twin), ("off_levels", 8, off_levels),
    ("set_twin", 30, set_twin), ("up_twin", 20, up_twin), ("down_twin", 24, down_twin),
    ("blind_open", 30, blind_twin("open")), ("blind_close", 30, blind_twin("close")),
    ("timer_n", 36, timer_n_twin), ("timer_start", 36, timer_twin("start")), ("timer_stop", 36, timer_twin("stop")),
    ("status_cmd", 36, status4),
    ("yes_twin", 24, yesno_twin("yes")), ("no_twin", 20, yesno_twin("no")),
    ("yes_pending", 20, yesno_pending("yes")), ("no_pending", 16, yesno_pending("no")), ("pending_other", 24, pending_other4),
    *[(f"remap_actions_{g}", 6, remap_actions(g)) for g in GESTURES],
    ("remap_states", 40, remap_states), ("remap_revert", 24, remap_revert), ("remap_other", 20, remap_other),
    ("chat", 110, chat4),
]


def decorate(text, rng, taken):
    """학습 문장에 군말이나 문장부호를 가끔 붙인다. 평가 전용 낱말이 생기거나 평가·dev 문장과 같아지면 원래 문장 그대로."""
    r, out = rng.random(), text
    if r < 0.12:
        out = rng.choice(FILLERS) + text
    elif r < 0.24 and text[-1] not in "?.!~":
        out = text + rng.choice(TAILS)
    if out != text and (any(b in f" {out} " for b in BAN) or any(x in out for x in EXCLUDE) or _norm(out) in taken):
        return text
    return out


def generate_v4(split, rng, mappings, seen, block, held_out, taken=frozenset()):
    """V4_GROUPS대로 상황을 만든다. split 0 학습, 2 dev_v4. 한 묶음 안의 상황은 바탕 값과 (뜻이 같으면) 문장을 같이 쓴다.
    묶음 안 하나라도 중복·평가 context·평가 전용 매핑·실행 중에 안 생기는 입력이면 묶음을 통째로 다시 뽑는다."""
    tag = ("train", "test", "dev4")[split]
    out, count = [], {}
    for name, n, fn in V4_GROUPS:
        for _ in range(max(1, round(n * (DEV_SCALE_V4 if split else SCALE_V4)))):
            for _try in range(5000):
                variants, base = fn(rng, mappings, split), base4(rng, mappings)
                texts, sits, keys = {}, [], set()
                for fix, intent, text in variants:
                    c = make4(base, fix)
                    if intent and text is None:
                        ik = json.dumps(intent, ensure_ascii=False)
                        if ik not in texts:
                            texts[ik] = phrase(intent, split, rng, c["pending"])
                            if split == 0 and intent[0] not in ("yes", "no"):
                                texts[ik] = decorate(texts[ik], rng, taken)
                        text = texts[ik]
                    elif intent and split == 0 and intent[0] == "chat":
                        text = decorate(text, rng, taken)
                    try:
                        msgs, calls, results = build(c, intent, text, rng, TIMER_DEFAULTS_V4, P_OTHER_FAIL_V4 if split == 0 else 0.0)
                    except ValueError:
                        break
                    key = ctx_key(c) + "|" + json.dumps(intent, ensure_ascii=False)
                    if (key in seen or key in keys or ctx_key(c) in block or (text and _norm(text) in taken)
                            or any(m in held_out for m in maps_in(c, results))):
                        break
                    keys.add(key)
                    sits.append((c, intent, msgs, calls, results))
                else:
                    break
            else:
                raise RuntimeError(f"v4 {name} 묶음을 못 뽑음")
            seen |= keys
            pair = f"{name}-{len(out)}"
            for c, intent, msgs, calls, results in sits:
                bucket = classify(c, intent, calls)
                count[bucket] = count.get(bucket, 0) + 1
                out.append({"id": f"{tag}-{bucket}-{count[bucket]:04d}", "type": bucket, "case": name, "pair": pair,
                            "intent": intent, "messages": msgs, "_calls": calls, "_results": results})
    return out


def _ctxs(sits):
    return {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in sits}


def _cmds(sits):
    return {json.loads(s["messages"][1]["content"])["command"] for s in sits} - {""}


def _dump(sits):
    return [json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, ensure_ascii=False) for s in sits]


def make_v4(seed=0, n=800, out="data"):
    """v4 상황 전부: {"test", "dev", "base"(= v3 학습 상황), "base_rows", "dev4", "extra"}. 파일은 쓰지 않는다 (검사 스크립트도 이걸 부른다)."""
    global V2, V3
    V2 = V3 = True                                   # 문장 후보는 v2·v3와 같다
    check_phrases()
    rng = random.Random(seed)
    shared, held_out = make_mappings(rng)
    seen = set()
    n_test = n // 5
    # 1) test·dev·v3 학습을 --v3와 똑같은 순서로 다시 만든다 (같은 난수 흐름)
    test = generate(n_test, 1, rng, shared + held_out, seen)
    block = _ctxs(test)
    dev = generate(N_DEV, 2, rng, shared, seen, block, held_out)
    block |= _ctxs(dev)
    base = generate(N_TRAIN_V2, 0, rng, shared, seen, block, held_out, TRAIN_RATIO_V3)
    check(base, test, N_TRAIN_V2, n_test, dev, TRAIN_RATIO_V3)
    base_rows = [r for s in base for r in rows_of(s)]
    rng.shuffle(base_rows)
    for name, lines in (("test.jsonl", _dump(test)), ("dev.jsonl", _dump(dev)),
                        ("train_v3.jsonl", [json.dumps(r, ensure_ascii=False) for r in base_rows])):
        disk = (Path(out) / name).read_text(encoding="utf-8").splitlines()
        assert disk == lines, f"{name}: 다시 만든 것과 디스크 파일이 다르다 — v4가 예전 판을 바꿨다"
    # 2) dev_v4 → v4 학습 추가분 (새 난수. 앞의 흐름과 섞지 않는다)
    rng4 = random.Random(f"v4-{seed}")
    taken = {_norm(c) for c in _cmds(test) | _cmds(dev)}
    dev4 = generate_v4(2, rng4, shared, seen, block | _ctxs(base), held_out)
    extra = generate_v4(0, rng4, shared, seen, block | _ctxs(dev4), held_out, taken | {_norm(c) for c in _cmds(dev4)})
    check_v4(base + extra, extra, test, dev, dev4, held_out)
    return {"test": test, "dev": dev, "base": base, "dev4": dev4, "extra": extra, "rng4": rng4, "held_out": held_out, "shared": shared}


def main_v4(args):
    d = make_v4(args.seed, args.n, args.out)
    train, out = d["base"] + d["extra"], Path(args.out)
    rows = [r for s in train for r in rows_of(s)]
    d["rng4"].shuffle(rows)
    with open(out / "train_v4.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(out / "dev_v4.jsonl", "w", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in _dump(d["dev4"]))
    for name, sits in (("v3 그대로", d["base"]), ("v4 추가", d["extra"]), ("train_v4 합", train), ("dev_v4", d["dev4"])):
        n_rows = sum(len(rows_of(s)) for s in sits)
        print(f"{name}: 상황 {len(sits)}개·{n_rows}줄", {b: sum(s['type'] == b for s in sits) for b in RATIO})
    print(f"train_v4.jsonl {len(rows)}줄, dev_v4.jsonl {len(d['dev4'])}줄 → {out.resolve()}")


def check_v4(train, extra, test, dev, dev4, held_out):
    """v4 검사: 문장·context가 학습/dev/dev_v4/평가 사이에 안 겹치는지, 시연 문구·평가 전용 낱말·평가 전용 매핑이 없는지,
    정답이 rules.decide와 같은지(대화에서 다시 읽어 확인), 묶음 안에서 바탕 값이 같은지."""
    sets = {"학습": train, "dev": dev, "dev_v4": dev4, "평가": test}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) != ("dev", "dev_v4"):          # dev와 dev_v4는 같은 문장 후보(DEV)를 쓴다. context만 안 겹치면 된다
                both = {_norm(x) for x in _cmds(sets[a])} & {_norm(x) for x in _cmds(sets[b])}
                assert not both, f"{a}와 {b}에 (띄어쓰기·부호만 달라도) 같은 명령 문장: {sorted(both)[:5]}"
            both = _ctxs(sets[a]) & _ctxs(sets[b])
            assert not both, f"{a}와 {b}에 같은 context {len(both)}건"
    for s in extra + dev4:
        u = json.loads(s["messages"][1]["content"])
        c, text = u["context"], json.dumps(s["messages"], ensure_ascii=False)
        assert not any(x in text for x in EXCLUDE), s["id"]
        assert all(validate(n, a) is None for n, a in s["_calls"]), s["id"]
        assert len(rows_of(s)) == len(s["_results"]) + 1 and s["messages"][-1]["content"], s["id"]
        assert not any(m in held_out for m in maps_in(c, s["_results"])), f"{s['id']}: 평가 전용 매핑"
        calls, say = decide(c, tuple(s["intent"]) if s["intent"] else None)      # 저장된 대화에서 다시 계산
        gold = [(t["function"]["name"], t["function"]["arguments"]) for m in s["messages"] for t in m.get("tool_calls") or []]
        assert gold == calls[:len(gold)] and (gold or s["messages"][-1]["content"] == say), f"{s['id']}: 정답이 규칙과 다름"
        assert set(c) == set(CONTEXT_KEYS) and (c["light"] > 0 or c["pending"] is None), s["id"]
    for s in extra:      # 평가 전용 낱말이 든 문장은 v1 학습 문장 그대로여야 한다 (예: "타이머 취소해줘"). 군말·부호를 붙인 문장에는 없어야 한다
        cmd = json.loads(s["messages"][1]["content"])["command"]
        if any(b in f" {cmd} " for b in BAN):
            assert not cmd.startswith(tuple(FILLERS)) and not cmd.endswith(tuple(TAILS)), f"{s['id']}: {cmd!r}"
    assert len({s["id"] for s in train}) == len(train) and len({s["id"] for s in dev4}) == len(dev4), "id 중복"


def main():
    global V2, V3
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--v2", action="store_true", help="train_v2.jsonl + dev.jsonl (test.jsonl은 v1과 같음)")
    ap.add_argument("--v3", action="store_true", help="train_v3.jsonl + dev.jsonl (test·dev는 v2와 같음)")
    ap.add_argument("--v4", action="store_true", help="train_v4.jsonl + dev_v4.jsonl (test·dev·train_v3은 확인만 하고 안 건드림)")
    args = ap.parse_args()
    if args.n < 100:
        ap.error("--n은 100 이상 (test가 20 상황 이상이어야 유형마다 1건 이상 들어감)")
    if args.v4:
        return main_v4(args)
    V3 = args.v3
    V2 = args.v2 or V3
    check_phrases()
    rng = random.Random(args.seed)
    shared, held_out = make_mappings(rng)
    seen = set()
    n_test = args.n // 5
    test = generate(n_test, 1, rng, shared + held_out, seen)      # 평가 먼저: 평가 전용 표현 + 평가 전용 매핑
    block = {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in test}
    dev = []
    if V2:      # dev: 평가 전용 매핑·평가 context를 쓰지 않고, 학습에도 없는 문장으로
        dev = generate(N_DEV, 2, rng, shared, seen, block, held_out)
        block |= {ctx_key(json.loads(s["messages"][1]["content"])["context"]) for s in dev}
    n_train, ratio = (N_TRAIN_V2, TRAIN_RATIO_V3 if V3 else TRAIN_RATIO_V2) if V2 else (args.n - n_test, RATIO)
    train = generate(n_train, 0, rng, shared, seen, block, held_out, ratio)
    check(train, test, n_train, n_test, dev, ratio)
    assert not any(m in held_out for s in train for m in maps_in(json.loads(s["messages"][1]["content"])["context"],
                                                                  s["_results"])), "train에 평가 전용 매핑"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for s in train for r in rows_of(s)]
    rng.shuffle(rows)
    train_name = "train_v3.jsonl" if V3 else "train_v2.jsonl" if V2 else "train.jsonl"
    with open(out / train_name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    for name, sits in (("test.jsonl", test), ("dev.jsonl", dev)):
        if sits:
            with open(out / name, "w", encoding="utf-8") as f:
                f.writelines(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, ensure_ascii=False) + "\n"
                             for s in sits)

    for name, sits in (("train", train), ("test", test), ("dev", dev)):
        if not sits:
            continue
        withcall = [s for s in sits if s["_calls"]]
        failed = sum(any(not r["ok"] for r in s["_results"]) for s in withcall)
        clamped = sum(s["_calls"][0][0] == "change_light" and s["_results"][0].get("applied", {}).get("light") in (0, 100)
                      for s in withcall)
        print(f"{name}: 상황 {len(sits)}개", {b: sum(s['type'] == b for s in sits) for b in RATIO},
              f"| 호출 상황 {len(withcall)}개 중 실패 {failed} + 범위 자르기 {clamped}"
              f" = {(failed + clamped) / len(withcall) * 100:.1f}%")
    print(f"{train_name} {len(rows)}줄, test.jsonl {len(test)}줄{f', dev.jsonl {len(dev)}줄' if dev else ''} → {out.resolve()}")


if __name__ == "__main__":
    main()
