#!/usr/bin/env python3
"""Make a checkpoint folder of Ming-Image's language model (Ling, ``bailing_moe_v2``) that
``iron_export_lm.py iron_bailing:Bailing`` reads: Ming's ``mllm/config.json`` holds the model's shape as
``llm_config`` beside its vision tower's, and IRON's checkpoint reader wants it as config.json.

    python tools/amd/ming_ling_checkpoint.py ~/models/Ming-Image-0.2-Design ~/models/Ming-Ling

OUT gets config.json (``llm_config``) and links to the weights' shards, their index and the
tokenizer's files (the vision tower's tensors are in the shards too: iron_bailing reads only the
language model's, ``model.model.*``).
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ming", type=Path, help="Ming-Image's folder (mllm/ beside the image model's parts), or its mllm/")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    src = a.ming / "mllm" if (a.ming / "mllm").is_dir() else a.ming
    cfg = json.loads((src / "config.json").read_text())
    llm = cfg.get("llm_config")
    if not llm or llm.get("model_type") != "bailing_moe_v2":
        raise SystemExit(f"{src}/config.json: no llm_config of bailing_moe_v2")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps(llm, indent=2) + "\n")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values())) + ["model.safetensors.index.json"]
    names += [n for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if (src / n).is_file()]
    for n in names:
        link = a.out / n
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink((src / n).resolve(), link)
    print(f"{a.out}: config.json and {len(names)} links to {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
