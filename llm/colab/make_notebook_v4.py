"""v4 튜닝 노트북 생성기. 칸 내용은 finetune_v4_cells.py에 있고 여기서는 노트북 파일로 옮기기만 한다.

    python colab/make_notebook_v4.py          # llm 폴더에서 실행 → colab/finetune_qwen3-0.6b-v4_kaggle.ipynb

v1~v3 노트북(make_notebooks.py)과 따로 둔 이유: v4는 칸 구성이 달라서(변환 먼저 돌려 보기, 앞부분 한 번만 계산, 체크포인트 여러 개)
같은 생성기에 조건을 더 얹으면 v1~v3 노트북이 바뀔 위험이 있다. Kaggle판만 만든다 (Colab에서는 돌려 보지 않았다).
올릴 파일의 해시는 만들 때의 llm 폴더 파일로 박는다. 데이터를 다시 만들면 노트북도 다시 만든다.
"""
import json
from pathlib import Path

from make_notebooks import LLM, code, md, sha

HERE = Path(__file__).resolve().parent
FILES_V4 = {"cube_tools.py": LLM / "cube_tools.py", "eval_fc.py": LLM / "eval_fc.py",
            "train_v4.jsonl": LLM / "data" / "train_v4.jsonl", "dev.jsonl": LLM / "data" / "dev.jsonl",
            "dev_v4.jsonl": LLM / "data" / "dev_v4.jsonl", "demo_v4.jsonl": LLM / "data" / "demo_v4.jsonl",
            "test.jsonl": LLM / "data" / "test.jsonl"}
OUT = HERE / "finetune_qwen3-0.6b-v4_kaggle.ipynb"


def cells():
    need = json.dumps({name: sha(p) for name, p in FILES_V4.items()}, indent=4)
    src = (HERE / "finetune_v4_cells.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert src.count("__NEED__") == 2, "__NEED__ 자리는 설명 한 번 + 코드 한 번"
    out = []
    for part in src.split("\n# %%")[1:]:                 # 첫 조각은 이 파일 설명 주석
        head, _, body = part.partition("\n")
        if head.strip() == "[markdown]":
            lines = [l[2:] if l.startswith("# ") else l[1:] if l.startswith("#") else l for l in body.splitlines()]
            out.append(md("\n".join(lines)))
        else:
            assert not head.strip(), f"모르는 칸 머리: {head!r}"
            out.append(code(body.replace("NEED = __NEED__", f"NEED = {need}")))
    return out


def main():
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": cells()}
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kinds = [c["cell_type"] for c in nb["cells"]]
    print("wrote", OUT.name, f"({kinds.count('code')} code + {kinds.count('markdown')} markdown 칸)")


if __name__ == "__main__":
    main()
