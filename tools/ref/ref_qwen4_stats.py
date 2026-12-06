"""The importance of each expert's columns of Qwen4-MoE (llama.cpp's imatrix, as internal/llm/experts'
Stats on the Mac): float32 numpy's forward (ref_qwen4_mtp's, the experts' rows together) over texts,
by layer and expert the sum of the squares of each column of the gate and up products' inputs
(In, hidden) and of the down products' (Act, inter), and the rows summed (N). tools/amd/iron_lowbit
rounds the 2- and 3-bit experts with In / N or Act / N as their columns' weights.

    PY=~/IRON/ironenv/bin/python
    $PY tools/ref/ref_qwen4_stats.py CHECKPOINT NGRAM OUT FILE... [--chunk 512] [--tokens 4096]

OUT .safetensors is internal/llm/experts' Stats file (by layer l: l.in, l.act, l.n in F64; the Mac's
experts-stats/OWNER/NAME/stats.safetensors, which bonsaiai puts into an AMD export's checkpoint as
experts-stats.safetensors), else an npz (In, Act, N).
"""

import json
import struct

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ref_qwen4 import silu  # noqa: E402
from ref_qwen4_mtp import Qwen4MTP  # noqa: E402


class Collect(Qwen4MTP):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        c = self.c
        L, E, H, I = c["num_hidden_layers"], c["num_experts"], c["hidden_size"], c["moe_intermediate_size"]
        self.In = np.zeros((L, E, H), np.float64)
        self.Act = np.zeros((L, E, I), np.float64)
        self.rows = np.zeros((L, E), np.float64)

    def moe(self, f, p):
        c = self.c
        l = int(p.split(".layers.")[1].split(".")[0])
        logits = f @ self.g(p + "gate.weight").T
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind="stable")[:, : c["num_experts_per_tok"]]
        w = np.take_along_axis(pr, top, axis=-1)
        w /= w.sum(-1, keepdims=True)
        I = c["moe_intermediate_size"]
        out = np.zeros_like(f)
        for e in np.unique(top):
            rows, k = np.nonzero(top == e)
            x = f[rows]
            m = x @ self.expert(p + "experts.gate_up_proj", e).T
            a = silu(m[:, :I]) * m[:, I:]
            self.In[l, e] += (x.astype(np.float64) ** 2).sum(0)
            self.Act[l, e] += (a.astype(np.float64) ** 2).sum(0)
            self.rows[l, e] += len(rows)
            out[rows] += w[rows, k][:, None] * (a @ self.expert(p + "experts.down_proj", e).T)
        sh = silu(f @ self.g(p + "shared_expert.gate_proj.weight").T) * (f @ self.g(p + "shared_expert.up_proj.weight").T)
        sh = sh @ self.g(p + "shared_expert.down_proj.weight").T
        return out + sh * (1 / (1 + np.exp(-(f @ self.g(p + "shared_expert_gate.weight").T))))


def save_stats(path, In, Act, N, tokens: int) -> None:
    """internal/llm/experts.Stats.Save's file: by layer l, l.in (E, H), l.act (E, I), l.n (E), F64."""
    if not str(path).endswith(".safetensors"):
        np.savez(path, In=In.astype(np.float32), Act=Act.astype(np.float32), N=N.astype(np.float32),
                 tokens=np.int64(tokens))
        return
    header, blobs, at = {"__metadata__": {"format": "bonsaiai-experts-stats", "tokens": str(tokens)}}, [], 0
    for l in range(In.shape[0]):
        for name, v in (("in", In[l]), ("act", Act[l]), ("n", N[l])):
            b = np.ascontiguousarray(v, "<f8").tobytes()
            header[f"{l}.{name}"] = dict(dtype="F64", shape=list(v.shape), data_offsets=[at, at + len(b)])
            blobs.append(b)
            at += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("ngram")
    ap.add_argument("out")
    ap.add_argument("files", nargs="+", help="the texts, read in turn")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--chunk", type=int, default=512, help="tokens a forward (each a sequence of its own)")
    ap.add_argument("--tokens", type=int, default=4096, help="tokens in all")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    ckpt = Path(a.checkpoint)
    tok = Tokenizer.from_file(a.tokenizer or str(ckpt / "tokenizer-compat" / "tokenizer.json"))
    ids = []
    for f in a.files:
        ids += tok.encode(Path(f).read_text(errors="replace"), add_special_tokens=False).ids
        if len(ids) >= a.tokens:
            break
    ids = ids[: a.tokens]
    m = Collect(ckpt, Path(a.ngram))
    for s in range(0, len(ids), a.chunk):
        part = ids[s : s + a.chunk]
        if len(part) < 16:
            break
        m.streams(part)
        print(f"{s + len(part)} of {len(ids)} tokens", file=sys.stderr, flush=True)
        save_stats(a.out, m.In, m.Act, m.rows, s + len(part))
    print(f"{a.out}: {len(ids)} tokens, experts seen {int((m.rows > 0).sum())} of {m.rows.size}")


if __name__ == "__main__":
    main()
