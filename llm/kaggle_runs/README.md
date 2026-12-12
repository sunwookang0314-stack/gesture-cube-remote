# Kaggle 학습 실행 기록 (Qwen3 0.6B v1~v4)

`llm/colab/finetune_qwen3-0.6b*_kaggle.ipynb`를 Kaggle 무료 T4에서 실행한 기록입니다. Kaggle API로는 실행된 노트북 파일을 못 받아서 `kaggle kernels output`으로 받은 실행 로그(셀 출력 전부)를 글로 바꿔서 넣었습니다. 진행 막대는 마지막 상태만 남겼습니다.

| 판 | 노트북 | Kaggle 커널 | 실행 시간 | 노트북 안 HF 채점 (test 160상황) |
|---|---|---|---|---|
| v1 | `finetune_qwen3-0.6b_kaggle.ipynb` | `cube-qwen3-finetune` | 1.68시간 | 66.9% |
| v2 | `finetune_qwen3-0.6b-v2_kaggle.ipynb` | `cube-qwen3-v2-finetune` | 2.68시간 | 75.6% |
| v3 | `finetune_qwen3-0.6b-v3_kaggle.ipynb` | `cube-qwen3-v3-finetune` | 2.96시간 | 77.5% |
| v4 | `finetune_qwen3-0.6b-v4_kaggle.ipynb` | `cube-qwen3-v4-finetune` | 6.45시간 | 98.1% |

- `qwen3-v*_kaggle_log.txt`: 셀 출력 (입력 파일 해시 확인, 학습 전 채점, 스텝별 loss, 체크포인트 채점, GGUF 변환, 학습 후 채점)
- `qwen3-v*_hf_eval.json`: 노트북 마지막 셀에서 HF 모델로 채점한 결과
- `qwen3-v4_history.json`: v4 스텝별 loss와 체크포인트 채점 기록

노트북 안 채점은 참고용이고 공식 전후 비교는 GGUF Q8_0을 `eval_fc.py`로 채점한 값입니다(`llm/README.md`, `llm/results/`). 그래서 v1~v3는 위 표 값이 공식 값(67.5%, 76.2%, 79.4%)과 조금 다르고, v4는 HF 채점도 98.1%였고 틀린 3상황도 GGUF와 같았습니다.
