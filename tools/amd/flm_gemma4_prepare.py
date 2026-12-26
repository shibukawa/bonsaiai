#!/usr/bin/env python3
"""Begin a Gemma 4 E4B's export for AMD FastFlowLM's Gemma 4 overlays (bonsaiai's internal/llm/flmdec G4).

The arguments' form is iron_export_lm.py's (MODEL CHECKPOINT OUT OPTIONS, which bonsaiai's recipes
give a chat model); MODEL is gemma4. Copies the release's config.json, tokenizer and chat template
into OUT and writes flm.json (what the export is: a prompt pass's tokens, the context), whose
version 0 says the device images are still to be written: the recipe's finish step flm gemma4
writes them in Go (flmdec.WriteG4Export: FastFlowLM's Gemma 4 overlays' layouts) from the same
release, and the version. No IRON is run.

    python tools/amd/flm_gemma4_prepare.py gemma4 CHECKPOINT OUT --rows 2048 --context 32768
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["gemma4"])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, default=2048, help="a prompt pass's tokens at most (a multiple of 512)")
    ap.add_argument("--context", type=int, default=32768, help="the sequence's positions at most")
    a = ap.parse_args()
    cfg = json.loads((a.checkpoint / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    if a.rows % 512:
        raise SystemExit("--rows: a multiple of 512")
    if text.get("hidden_size") != 2560 or not text.get("hidden_size_per_layer_input"):
        raise SystemExit(f"{a.checkpoint}: not a Gemma 4 E4B (FastFlowLM's Gemma 4 overlays bonsaiai embeds are E4B's)")
    a.out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = a.checkpoint / f
        if src.exists():
            shutil.copyfile(src, a.out / f)
        elif f in ("config.json", "tokenizer.json"):
            raise SystemExit(f"{a.checkpoint}: no {f}")
    desc = {"model": "gemma4", "rows": a.rows, "context": a.context, "version": 0}
    (a.out / "flm.json").write_text(json.dumps(desc, indent=2) + "\n")
    print(f"{a.out}: {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
