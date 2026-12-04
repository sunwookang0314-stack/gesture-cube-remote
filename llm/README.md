# LLM 파트 (A) — 규칙 · 데이터 · 튜닝 전 측정

기준 문서: 방향성 문서 최종 v1.0(레포의 `docs/AIoT_기말프로젝트_방향성_최종.md`) 4장(LLM)·5장(데이터·평가). 조명은 BLE 무드등이지만 LLM 함수·데이터 형식은 v0.3과 같다(v1.0 변경점 2).

## 파일

| 파일 | 하는 일 |
|---|---|
| `cube_tools.py` | 함수 10개(TOOLS), system 문구 2종(짧은 것 / 규칙을 넣은 것), 입력 문자열(`user_content`), 실행 전 검증(`validate`), 도구 결과(`tool_result`). **데이터·학습·평가·실행 코드가 전부 이 파일을 import한다.** 여기를 바꾸면 데이터를 다시 만들고 측정도 다시 한다 |
| `rules.py` | 4.4-B 정답 규칙(L1~L21)을 코드로 옮긴 것. `decide()`가 정답 호출, `report()`가 도구 결과로 보고 문장을 만든다 |
| `test_rules.py` | 4.3 표 25행 + 시연 장면 + 실패 처리 자체 검사. `python test_rules.py` → "통과" |
| `make_data.py` | 상황 800개 → `data/train.jsonl`(학습 1,216줄) + `data/test.jsonl`(평가 160 상황). 정답은 rules.py가 낸다 |
| `eval_fc.py` | test 160 상황을 llama-server에 단계별로 물어 채점(5.3 지표). 결과는 `results/` |
| `colab/` | Colab 튜닝 노트북 2개(모델마다 하나)와 그 생성기 `make_notebooks.py`. 아래 "Colab 튜닝" |

## 실행

```bash
python test_rules.py                 # 규칙 검사
python make_data.py                  # 데이터 생성 (seed 0이면 매번 같은 파일)
python eval_fc.py --selftest         # 채점기 검사 (서버 없이)

# 측정: 서버를 띄우고 모델마다 프롬프트 조건 2개 (튜닝 전 ① short, ② rules)
llama-server -m <GGUF 경로> --jinja -c 4096 [--reasoning-budget 0] --host 127.0.0.1 --port 8080
python eval_fc.py --tag qwen3-0.6b --prompt short
python eval_fc.py --tag qwen3-0.6b --prompt rules
python eval_fc.py --tag ft-qwen3-0.6b --prompt short       # 튜닝 후는 short 하나 (4.1)
```

- 필요 패키지: `requests`, `jinja2`
- 끊기면 `--resume`을 붙여 다시 돌린다.
  - 끝난 상황은 `results/<이름>.items.jsonl`에 이미 저장돼 있어서 건너뛴다.
  - 요청이 실패했던 상황은 다시 돈다.
  - 요청 실패가 5상황 연속이면 스스로 멈춘다(서버가 죽은 경우).
- `--url` 기본값은 `http://127.0.0.1:8080`이다. Windows에서 `localhost`를 쓰면 요청마다 약 2초가 더 걸린다.
- **자동 채점은 말 단계에서 '함수를 안 불렀는지'만 본다.** 문장 내용은 채점하지 않는다. 그래서 튜닝 전 모델이 엉뚱한 말을 해도 호출만 안 하면 맞은 것으로 친다.
  - 문장 내용은 사람이 `results/<이름>_report_sheet.csv`의 마지막 칸에 O/X로 채점한다.
  - 채점표에는 보고 문장 40건(5.3)과 호출 불필요 상황의 답 16건이 들어 있다.
  - 보고서에는 이 기준을 같이 적는다.
- 서버 프롬프트 캐시는 끈다(`cache_prompt: false`). 켜면 서버가 앞서 본 프롬프트에 따라 같은 모델·온도 0이어도 출력이 달라진다. 그래서 노트북 CPU에서는 한 번 측정에 Qwen이 짧은 문구 약 42분, 규칙 문구 약 80분 걸린다(FG는 8분·17분).

## 꼭 알아야 할 것

1. **학습 데이터는 호출 상황마다 단계별로 줄이 나뉘어 있다.** 14주차 `encode()`는 줄의 마지막 메시지에만 학습을 건다. 그래서 "호출에서 끝나는 줄"이 있어야 함수 호출을 배운다(문서 5.1).
2. **평가 프롬프트는 서버 chat 기능이 아니라 `eval_fc.py`가 직접 만든다.**
   - llama-server의 chat 기능은 FunctionGemma에서 앞 호출 인자를 학습 때와 다른 모양으로 그린다. 예를 들어 `call:stop_timer{` 뒤에 공백 20칸과 `{}}`가 붙는데, 학습 때는 `call:stop_timer{}`였다.
   - 그래서 `eval_fc.renderer()`가 GGUF에 든 템플릿을 학습 노트북(HF `apply_chat_template`)과 같은 방식으로 그린 뒤 `/completion`에 보낸다.
   - 학습 렌더러와 대조한 결과 608단계 전부 같았다.
   - **실행 코드(C 파트)에서 FunctionGemma를 쓴다면 같은 이유로 `renderer()`를 가져다 써야 한다.** Qwen3는 서버 chat 기능도 학습과 같게 그린다.
3. 도구 결과(성공·실패·범위 자르기)는 `cube_tools.tool_result()` 하나로만 만든다. 실행 코드도 장치 ACK를 확인한 뒤 이 함수로 결과를 만든다. ACK가 없으면 `error`를 넣는다.
4. LLM에는 호출마다 `[system, user(context)]`와 그 턴의 앞 호출·결과만 보낸다. 이전 대화는 넣지 않는다(P3).

## Colab 튜닝

`colab/finetune_qwen3-0.6b.ipynb`, `colab/finetune_functiongemma.ipynb`를 Colab에 올려 `모두 실행`한다. 왼쪽 파일 패널에 `cube_tools.py`, `eval_fc.py`, `data/train.jsonl`, `data/test.jsonl` 4개를 폴더 없이 올린다. 순서와 끝난 뒤 할 일(노트북 PC 재채점, 젯슨)은 노트북 첫 칸과 마지막 칸에 있다.

- **노트북을 직접 고치지 않는다.** `colab/make_notebooks.py`를 고친 뒤 `python colab/make_notebooks.py`로 둘 다 다시 만든다. 두 노트북은 모델 설정만 다르다.
- 노트북 첫 칸이 올린 파일의 해시를 확인한다. `cube_tools.py`, `train.jsonl`, `test.jsonl`이 다르면 멈추고(튜닝 전 측정과 같은 시험지인지), `eval_fc.py`는 경고만 찍는다. 해시는 줄바꿈을 CRLF로 통일한 뒤 재서 Windows·GitHub 어느 쪽 파일이든 같은 값이다(`eval_fc.py`의 `test_sha256`도 같은 방식).
- 데이터를 다시 만들면 노트북도 다시 만들고 튜닝 전 측정도 다시 한다.

14주차 `Finetune_Colab.ipynb`에서 바뀐 것:

1. 데이터: git clone과 `make_train_data.py` 대신 위 4개 파일을 쓴다.
2. `from cube_tools import TOOLS, SYSTEM_PROMPT`. `TEMPLATE_KW`(`tools`, `enable_thinking=False`)와 `encode()`는 그대로다.
3. `OUT_DIR`은 `qwen3-0.6b-cube`, `functiongemma-cube`다. 젯슨 `~/models`의 14주차 파일과 겹치지 않는다.
4. 순서: 학습 → 저장 → GGUF 변환 → **GGUF 다운로드 → 학습 후 채점**. 채점(160상황)을 맨 뒤에 둔다. 채점 중에 세션이 끊기면 Colab 디스크도 사라지니 GGUF를 먼저 받는다.
5. 채점은 `eval_fc.run_item()`의 단계별 채점이다. 서버 대신 노트북의 `hf_predict()`가 예측한다.
   - 서버 출력과 같게 만든다: FunctionGemma는 `<end_function_call>`에서 멈추고, 마지막 토큰이 끝 토큰(EOS)이면 글자에서 뺀다. 튜닝 전 측정 1,216단계의 서버 출력에도 끝 토큰 글자는 0건이었다.
   - 학습 전은 40상황(4개마다 1개)만 잰다. 채점 경로가 도는지 보는 확인용이다.
   - 학습 후는 160상황 전부 잰다. 요약은 `<OUT_DIR>_hf_eval.json`으로 저장해 내려받는다.
   - 노트북 수치는 참고용이다. 공식 전후 비교는 GGUF + `eval_fc.py`로 한다.
6. BATCH 2×ACCUM 8을 1×16으로 바꿨다(한 번에 보는 줄 수 16은 같다). 줄 길이가 중간 Qwen 1,172토큰, FG 889토큰이라 14주차(Qwen 최대 639토큰)보다 훨씬 길다. 그래서 학습도 14주차보다 오래 걸린다. 학습 칸이 남은 시간을 찍는다.
7. 라이브러리는 `transformers==5.12.1`, `peft==0.22.0`으로 고정했다(아래 CPU 확인 때와 같은 판). llama.cpp(GGUF 변환)는 14주차처럼 최신을 받는다.

노트북 PC CPU에서 두 노트북을 줄여 돌려 확인했다(2026-12-04, transformers 5.12.1, fp32, 학습 2스텝·채점 3~4상황). Colab T4는 bf16 autocast로 돌아서 출력 글자가 조금 다를 수 있다.

- 해시 확인, 1,216줄 encode, 학습(가중치가 움직임), LoRA 병합, 저장이 모두 통과했다.
- `eval_fc` 렌더러로 그린 프롬프트가 HF `apply_chat_template`과 304/304단계 같았다(두 모델). 튜닝한 GGUF를 `eval_fc.py`로 잴 때도 학습 때와 같은 프롬프트가 들어간다.
- 같은 3상황에서 노트북 채점 판정이 GGUF 기준 측정 판정과 전 단계 같았다(두 모델).
- GGUF 변환 칸은 돌리지 않았다. 14주차와 같은 코드라 Colab에서 확인한다.

## 젯슨에서 다시 잴 것

- 이 폴더의 튜닝 전 수치는 **노트북 CPU**(llama.cpp b12855, Windows)에서 잰 것이다. 정확도는 같은 GGUF·같은 프롬프트면 거의 같다. 다만 계산 장치가 다르면 몇 문항이 갈릴 수 있으니, 보고서에 쓰는 숫자는 젯슨에서 다시 잰다(9장).
- **속도·메모리·전력 수치는 젯슨 값만 쓴다.**
- 튜닝한 GGUF 이름은 `qwen3-0.6b-cube-Q8_0.gguf`, `functiongemma-cube-Q8_0.gguf`다. 14주차 `start_server.sh`의 `FT_FILE`은 `*-arduino-Q8_0.gguf`를 찾으니 이름을 바꿔서 띄운다.
- 젯슨 llama.cpp 빌드에서도 `/props`의 템플릿으로 `renderer()`가 돌아가는지, 첫 몇 상황으로 먼저 확인한다.
- 서버 로그의 `n_ctx_slot`이 2,400 이상인지 본다. 규칙 문구 프롬프트가 최대 약 2,200토큰이고 생성 128토큰이 더 붙기 때문이다. 모자라면 `-np 1`을 붙인다. 프롬프트가 잘리면 `eval_fc.py`가 그 단계를 `error`로 남긴다.
- 메모리(LLM + 동작 모델 동시)와 전력은 `eval_fc.py`가 재지 않는다. tegrastats나 jtop으로 따로 잰다.
- 결과 요약의 `test_sha256`이 같아야 같은 시험지로 잰 것이다. 튜닝 전 2조건과 튜닝 후 1조건, 모델 2개, 모두 6회가 같아야 한다. 줄바꿈을 CRLF로 통일해 재므로 젯슨에서 git으로 받은 파일(LF)도 노트북 PC 기록(`52ae51fb2e499db6`)과 같은 값이 나온다.

## 튜닝 전 측정 결과 (노트북 CPU 참고값, 2026-11-30)

같은 test 160 상황(`test_sha256` 4회 동일), llama.cpp b12855 CPU, 프롬프트 캐시 끔, 온도 0. 보고서 숫자는 젯슨에서 다시 잰다.

| 모델 | system 문구 | 상황 정확도 | 함수 이름 | 이름+인자 | 불필요 호출(호출 불필요 상황) | 매핑 변경 명령 / 변경 후 동작 |
|---|---|---|---|---|---|---|
| FunctionGemma 270M | ① 짧은 문구 | 1.9% | 5.6% | 2.1% | 100.0% | 0.0 (0/9) / 0.0 (0/7) |
| FunctionGemma 270M | ② 규칙 포함 | 3.1% | 6.9% | 3.5% | 100.0% | 0.0 (0/9) / 0.0 (0/7) |
| Qwen3 0.6B | ① 짧은 문구 | 18.1% | 11.8% | 6.2% | 37.5% | 0.0 (0/9) / 0.0 (0/7) |
| Qwen3 0.6B | ② 규칙 포함 | 18.8% | 25.7% | 13.9% | 68.8% | 0.0 (0/9) / 0.0 (0/7) |

- **상황 정확도는 '함수 호출이 맞았는지'만 본다.**
  - 말 단계(호출 불필요 상황의 답, 보고 문장)는 호출을 안 했으면 맞은 것으로 친다.
  - 그래서 Qwen3 ①의 18.1%는 대부분 함수를 아예 안 불러서 얻은 점수다. 호출 불필요 유형 정확도가 62.5%다.
  - 문장 내용은 `results/*_report_sheet.csv`에서 사람이 채점한다.
- **함수 합치기(4.2): 합치지 않는다.**
  - Qwen3 ②에서 함수를 부르고 틀린 94단계 중 70단계(74%)는 지금 상태를 그대로 다시 넣는 헛호출이다. 이미 수면 모드인데 `set_mode(sleep)`을 부르는 식이다.
  - 비슷한 함수끼리 바꿔 부른 경우는 거의 없다(change_light → set_light 등 한 방향 몇 건).
- 튜닝 후는 `--prompt short`로 같은 160건을 잰다. 비교 기준은 ②(규칙을 알려 준 튜닝 전)다(4.1).
- 노트북에서 잰 시간 값(왕복 초·토큰/초)은 쓰지 않는다. 속도는 젯슨 값만 쓴다.
