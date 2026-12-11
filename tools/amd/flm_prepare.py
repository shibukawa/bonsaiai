#!/usr/bin/env python3
"""Begin a dense Qwen3.5's export for AMD FastFlowLM's overlays (bonsaiai's internal/llm/flmdec).

MODEL is qwen35 (the export's model: the arguments' form is iron_export_lm.py's, MODEL CHECKPOINT
OUT OPTIONS, which bonsaiai's recipes give a chat model). Copies the release's config.json, tokenizer and chat template into OUT and writes flm.json (what
the export is: a prompt pass's tokens, the context), whose version 0 says the device images are
still to be written: the recipe's finish step flm qwen35 writes them in Go (flmdec.WriteF35Export:
FastFlowLM's Qwen3.5-4B overlays' layouts) from the same release, and the version. No IRON is run.

    python tools/amd/flm_prepare.py qwen35 CHECKPOINT OUT --rows 2048 --context 32768
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["qwen35"])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, default=2048, help="a prompt pass's tokens at most (a multiple of 512)")
    ap.add_argument("--context", type=int, default=32768, help="the sequence's positions at most")
    a = ap.parse_args()
    cfg = json.loads((a.checkpoint / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    if a.rows % 512:
        raise SystemExit("--rows: a multiple of 512")
    if "layer_types" not in text or text.get("num_experts"):
        raise SystemExit(f"{a.checkpoint}: not a dense Qwen3.5")
    a.out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = a.checkpoint / f
        if src.exists():
            shutil.copyfile(src, a.out / f)
        elif f in ("config.json", "tokenizer.json"):
            raise SystemExit(f"{a.checkpoint}: no {f}")
    desc = {"model": "qwen35", "rows": a.rows, "context": a.context, "version": 0}
    (a.out / "flm.json").write_text(json.dumps(desc, indent=2) + "\n")
    print(f"{a.out}: {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
