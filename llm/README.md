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
- 서버 프롬프트 캐시는 끈다(`cache_prompt: false`). 켜면 서버가 앞서 본 프롬프트에 따라 같은 모델·온도 0이어도 출력이 달라진다. 그래서 노트북 CPU에서는 한 번 측정에 Qwen이 약 30~60분 걸린다.

## 꼭 알아야 할 것

1. **학습 데이터는 호출 상황마다 단계별로 줄이 나뉘어 있다.** 14주차 `encode()`는 줄의 마지막 메시지에만 학습을 건다. 그래서 "호출에서 끝나는 줄"이 있어야 함수 호출을 배운다(문서 5.1).
2. **평가 프롬프트는 서버 chat 기능이 아니라 `eval_fc.py`가 직접 만든다.**
   - llama-server의 chat 기능은 FunctionGemma에서 앞 호출 인자를 학습 때와 다른 모양으로 그린다. 예를 들어 `call:stop_timer{` 뒤에 공백 20칸과 `{}}`가 붙는데, 학습 때는 `call:stop_timer{}`였다.
   - 그래서 `eval_fc.renderer()`가 GGUF에 든 템플릿을 학습 노트북(HF `apply_chat_template`)과 같은 방식으로 그린 뒤 `/completion`에 보낸다.
   - 학습 렌더러와 대조한 결과 608단계 전부 같았다.
   - **실행 코드(C 파트)에서 FunctionGemma를 쓴다면 같은 이유로 `renderer()`를 가져다 써야 한다.** Qwen3는 서버 chat 기능도 학습과 같게 그린다.
3. 도구 결과(성공·실패·범위 자르기)는 `cube_tools.tool_result()` 하나로만 만든다. 실행 코드도 장치 ACK를 확인한 뒤 이 함수로 결과를 만든다. ACK가 없으면 `error`를 넣는다.
4. LLM에는 호출마다 `[system, user(context)]`와 그 턴의 앞 호출·결과만 보낸다. 이전 대화는 넣지 않는다(P3).

## Colab 튜닝 노트북(14주차 `Finetune_Colab.ipynb`)에서 고칠 곳

1. **셀 2:** `fc_c_arduino_agent.py` 확인과 git clone을 뺀다. 대신 `cube_tools.py`, `data/train.jsonl`, `data/test.jsonl`, `eval_fc.py`를 올린다.
2. **셀 3:**
   - `from fc_c_arduino_agent import TOOLS, SYSTEM_PROMPT`를 `from cube_tools import TOOLS, SYSTEM_PROMPT`로 바꾼다.
   - `TEMPLATE_KW`(`tools`와 `enable_thinking=False`)는 그대로 둔다.
   - `OUT_DIR` 이름을 바꾼다(예: `qwen3-0.6b-cube`). 그대로 두면 젯슨 `~/models`에 있는 14주차 파일과 겹친다. `start_server.sh`의 `FT_FILE`도 같이 바꾼다.
3. **셀 5:** `!python make_train_data.py ...`를 지우고 `train_rows`는 `data/train.jsonl`, `eval_rows`는 `data/test.jsonl`에서 읽는다. 그대로 두면 `eval_set.jsonl`이 없어서 멈춘다.
4. **셀 9:** **`encode(r["messages"])`는 그대로 쓴다.** 1,216줄 전부 프롬프트와 정답이 제대로 나뉘는 것을 확인했다.
5. **셀 7·11 (`evaluate`):** `row["text"]`와 첫 호출만 채점하던 방식을 아래처럼 `eval_fc`의 단계별 채점으로 바꾼다.
   ```python
   import eval_fc
   def hf_predict(messages, gold):          # messages = 정답 앞부분 (인자는 dict 그대로)
       ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True, **TEMPLATE_KW).to(device)
       out = model.generate(**ids, max_new_tokens=128, do_sample=False)
       text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
       return text.split("<end_function_call>")[0], {}     # eval_fc의 stop과 같게 첫 호출 끝에서 자름
   res = [eval_fc.run_item(s, SYSTEM_PROMPT, lambda m: m, hf_predict) for s in eval_rows]
   print(eval_fc.summarize(res))
   ```
   - 노트북 수치는 참고용이다. 공식 전후 비교는 GGUF + `eval_fc.py`로 한다.
6. **셀 0·14 설명:** `fc_eval.py`를 `eval_fc.py --tag ft-... --prompt short`로 바꾼다.

## 젯슨에서 다시 잴 것

- 이 폴더의 튜닝 전 수치는 **노트북 CPU**(llama.cpp b12855, Windows)에서 잰 것이다. 정확도는 같은 GGUF·같은 프롬프트면 거의 같다. 다만 계산 장치가 다르면 몇 문항이 갈릴 수 있으니, 보고서에 쓰는 숫자는 젯슨에서 다시 잰다(9장).
- **속도·메모리·전력 수치는 젯슨 값만 쓴다.**
- 젯슨 llama.cpp 빌드에서도 `/props`의 템플릿으로 `renderer()`가 돌아가는지, 첫 몇 상황으로 먼저 확인한다.
- 서버 로그의 `n_ctx_slot`이 2,400 이상인지 본다. 규칙 문구 프롬프트가 최대 약 2,200토큰이고 생성 128토큰이 더 붙기 때문이다. 모자라면 `-np 1`을 붙인다. 프롬프트가 잘리면 `eval_fc.py`가 그 단계를 `error`로 남긴다.
- 메모리(LLM + 동작 모델 동시)와 전력은 `eval_fc.py`가 재지 않는다. tegrastats나 jtop으로 따로 잰다.
- 결과 요약의 `test_sha256`이 같아야 같은 시험지로 잰 것이다. 튜닝 전 2조건과 튜닝 후 1조건, 모델 2개, 모두 6회가 같아야 한다.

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
