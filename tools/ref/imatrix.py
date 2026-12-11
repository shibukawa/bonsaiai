"""The importance of each input column of a Hugging Face text model's linears (llama.cpp's imatrix):
over chunks of texts, the mean of the square of each column of every nn.Linear's input, written as
float32 vectors named by the linear's weight (layers.N.mlp.down_proj.weight, the text model's
prefix dropped; lm_head.weight the head's). bonsaiai's q4_k rounding for AMD FastFlowLM's Qwen3.5
overlay (internal/llm/flmdec F35, --imatrix) weights each column's error by it.

    ~/.cache/bonsaiai/dev/ref-venv/bin/python tools/ref/imatrix.py CHECKPOINT OUT.safetensors FILE... \\
        [--chunk 512] [--chunks 32] [--bos 248044]

Calibrate on general text (wikitext-2's train part, wiki40b-ja's calibration part), never on the
texts the KL is measured on (testdata/texts' GPL-3 and README, the eval parts).
"""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=32, help="chunks in all, taken from the files in turn")
    ap.add_argument("--bos", type=int, default=248044)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForImageTextToText.from_pretrained(a.ckpt, dtype=torch.float32)
    model.eval()
    text_prefix = "model.language_model."
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
            if name not in sums:
                sums[name] = torch.zeros(x.shape[1], dtype=torch.float64)
                counts[name] = 0
            sums[name] += (x * x).sum(0)
            counts[name] += x.shape[0]
        return f

    for n, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and (n.startswith(text_prefix) or n == "lm_head"):
            key = n[len(text_prefix):] if n.startswith(text_prefix) else n
            mod.register_forward_hook(hook(key + ".weight"))
    # chunks from the files in turn
    streams = [tok(f.read_text())["input_ids"] for f in a.files]
    per = (a.chunks + len(streams) - 1) // len(streams)
    chunks = []
    for ids in streams:
        for i in range(per):
            c = ids[i * (a.chunk - 1):(i + 1) * (a.chunk - 1)]
            if len(c) == a.chunk - 1:
                chunks.append([a.bos] + c)
    chunks = chunks[:a.chunks]
    with torch.no_grad():
        for i, c in enumerate(chunks):
            model(input_ids=torch.tensor([c]))
            print(f"chunk {i + 1} of {len(chunks)}", file=sys.stderr, flush=True)
    out = {k: (sums[k] / counts[k]).float().contiguous() for k in sums}
    save_file(out, str(a.out), metadata={"chunks": str(len(chunks)), "chunk": str(a.chunk)})
    print(f"{a.out}: {len(out)} linears, {len(chunks)} chunks of {a.chunk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
