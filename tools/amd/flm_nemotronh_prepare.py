#!/usr/bin/env python3
"""Begin a Nemotron-H's export for AMD FastFlowLM's Qwen4 decode and prefill overlays (bonsaiai's internal/llm/flmdec NH).

The arguments' form is iron_export_lm.py's (MODEL CHECKPOINT OUT OPTIONS, which bonsaiai's recipes
give a chat model); MODEL is nemotronh. Copies the release's config.json, tokenizer and chat
template into OUT and writes flm.json (what the export is: a prompt pass's tokens, the context,
and the GGUF of Q8_0 matrices and its importance matrix it is written from, files or URLs),
whose version 0 says the device images are still to be written: the recipe's finish step flm
nemotronh writes them in Go (flmdec.WriteNHExport), reading the GGUF by ranges. No IRON is run,
and the release's weights are not read.

    python tools/amd/flm_nemotronh_prepare.py nemotronh CHECKPOINT OUT --gguf URL --imatrix URL --rows 1024 --context 32768
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["nemotronh"])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gguf", required=True, help="the GGUF of Q8_0 matrices (a file or a URL)")
    ap.add_argument("--imatrix", default="", help="its importance matrix (llama.cpp's imatrix GGUF; a file or a URL)")
    ap.add_argument("--rows", type=int, default=1024, help="a prompt pass's tokens at most")
    ap.add_argument("--context", type=int, default=32768, help="the sequence's positions at most")
    a = ap.parse_args()
    cfg = json.loads((a.checkpoint / "config.json").read_text())
    if cfg.get("model_type") != "nemotron_h":
        raise SystemExit(f"{a.checkpoint}: model_type {cfg.get('model_type')!r}, not nemotron_h")
    a.out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = a.checkpoint / f
        if src.exists():
            shutil.copyfile(src, a.out / f)
        elif f in ("config.json", "tokenizer.json"):
            raise SystemExit(f"{a.checkpoint}: no {f}")
    desc = {"model": "nemotronh", "rows": a.rows, "context": a.context, "version": 0, "gguf": a.gguf}
    if a.imatrix:
        desc["imatrix"] = a.imatrix
    (a.out / "flm.json").write_text(json.dumps(desc, indent=2) + "\n")
    print(f"{a.out}: {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
