#!/usr/bin/env python3
"""Compare the runtime's next-byte distribution with the training model.

Development check, needs the dormouse_train package on PYTHONPATH.  Runs the
fp32 training model and `./dorm` on the same prompts and reports:
  * top-1 byte agreement (what generation actually uses)
  * mean and max absolute logit difference

    PYTHONPATH=/path/to/train/src python tools/validate.py \
        --config tools/train26m.toml --checkpoint ckpt.pt --model model/demo26m.bin
"""

from __future__ import annotations

import argparse
import array
import subprocess
import tempfile
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time",
    "The quick brown fox",
    "In 1969, humans",
    "A ternary weight is",
    "Москва — столица",
    "int main() {",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--binary", default="./dorm")
    args = ap.parse_args()

    model = DormouseModel(load_config(args.config).model)
    model.load_state_dict(load(args.checkpoint).model)
    model.eval()

    agree = 0
    diffs: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "logits.bin"
        for prompt in PROMPTS:
            ids = torch.tensor([[b for b in prompt.encode()]], dtype=torch.long)
            with torch.no_grad():
                ref = model(ids)[0, -1].float()
            subprocess.run(
                [args.binary, "-m", str(args.model), "-p", prompt, "-n", "1", "--quiet",
                 "--dump-logits", str(dump)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            got = array.array("f")
            got.frombytes(dump.read_bytes())
            if len(got) != len(ref):
                raise SystemExit(f"logit length {len(got)} != {len(ref)}")
            agree += int(max(range(len(ref)), key=lambda i: ref[i]) ==
                         max(range(len(got)), key=lambda i: got[i]))
            ref_top = max(range(len(ref)), key=lambda i: ref[i])
            got_top = max(range(len(got)), key=lambda i: got[i])
            if ref_top != got_top:
                print(f"mismatch: {prompt!r} ref={ref_top} got={got_top} "
                      f"ref_logit={float(ref[ref_top]):.3f} got_logit={float(got[got_top]):.3f}")
            diffs.extend(abs(float(ref[i]) - got[i]) for i in range(len(ref)))
    print(f"top1_agreement={agree}/{len(PROMPTS)}")
    print(f"logit_diff mean={sum(diffs) / len(diffs):.4f} max={max(diffs):.4f}")
    return 0 if agree == len(PROMPTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
