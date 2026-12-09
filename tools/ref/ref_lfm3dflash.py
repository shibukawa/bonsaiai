"""float32 reference of Lottolabs' DFlash-style block drafter for LFM3-1.7B
(Lottolabs/LFM3-1.7B-DFlash-Drafter, code/drafter.py: Drafter.forward with the direct path, and
Drafter.logits) in numpy, run on the blocks bonsaiai's drafter dumped (BONSAIAI_DEV=dflash.dump=DIR,
internal/chat/dflash.go), to compare with what the Neural Engine computed.

A dump has, for every few blocks, the target's taps of the context (block-N.f16, fp16 rows of
len(taps) x hidden, the residual stream after LFM3's layers 2, 12 and 23), a JSON a block (the
context's rows, pos, and the anchor after them; the Neural Engine's top candidates of each draft row
and its drafts) and the Neural Engine's logits of the draft rows over the draft vocabulary
(block-N.y.f16, (block-1) x len(draft-vocab.json)).

    python3 -I tools/ref/ref_lfm3dflash.py DRAFTER_DIR DUMP_DIR --target CHECKPOINT [--ranges]

DRAFTER_DIR: config.json, model.safetensors and draft-vocab.json (the program's rows, written by
the conversion); CHECKPOINT: LFM3-1.7B's model.safetensors (its tied embedding is the block's
input and the head). --ranges prints the largest magnitudes of the values on the way (fp16's range
on the Neural Engine). numpy only.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


class Safetensors:
    """A safetensors file's tensors, mapped, read as float32."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        self.path = path
        self.t = {name: (8 + n + t["data_offsets"][0], t["dtype"], tuple(t["shape"])) for name, t in header.items()}

    def get(self, name, rows=None):
        off, dt, shape = self.t[name]
        np_dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dt]
        a = np.memmap(self.path, dtype=np_dt, mode="r", offset=off, shape=shape)
        if rows is not None:
            a = a[rows]
        if dt == "BF16":
            return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, dtype=np.float32)


EPS, TAP_EPS = 1e-5, 1e-6  # drafter.py's RMSNorm, and the taps' norm without a weight


def rms(x, w, eps):
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x if w is None else x * w


def rope(x, pos, theta):
    """rotate_half rotary over the last axis of x (rows, heads, hd), positions pos (rows)."""
    hd = x.shape[-1]
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    a = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    a = np.concatenate([a, a], -1)[:, None, :]
    cos, sin = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
    half = hd // 2
    return x * cos + np.concatenate([-x[..., half:], x[..., :half]], -1) * sin


class Drafter:
    def __init__(self, d, cfg):
        self.w, self.c, self.cache = Safetensors(d / "model.safetensors"), cfg, {}
        self.ranges = {}

    def g(self, name):
        if name not in self.cache:
            self.cache[name] = self.w.get(name)
        return self.cache[name]

    def note(self, name, v):
        self.ranges[name] = max(self.ranges.get(name, 0.0), float(np.max(np.abs(v))))

    def forward(self, taps, e_anchor, a):
        """The block's final hidden states (block, hidden): taps (P, features) the context rows at
        positions a-P … a-1 (the window's at most), e_anchor the anchor's embedding."""
        c = self.c
        nh, nkv, hd, b, T = c["heads"], c["kv_heads"], c["head_dim"], c["block"], c["target_hidden"]
        P = len(taps)
        x = taps.reshape(P, -1, T)
        for k in range(x.shape[1]):
            self.note(f"tap {c['taps'][k]}", x[:, k])
        x = rms(x, None, TAP_EPS).reshape(P, -1)
        f = x @ self.g("fc.weight").T
        self.note("fc", f)
        ctx = rms(f, self.g("hidden_norm.weight"), EPS)
        cpos = np.arange(a - P, a)
        bpos = np.arange(a, a + b)
        h = (e_anchor + self.g("ctx_gain") * ctx[-1])[None, :] + self.g("mask")
        self.note("block in", h)
        for l in range(c["layers"]):
            lp = f"layers.{l}."
            kn, qn = self.g(lp + "k_norm.weight"), self.g(lp + "q_norm.weight")
            kc = rope(rms((ctx @ self.g(lp + "k.weight").T).reshape(P, nkv, hd), kn, EPS), cpos, c["theta"])
            vc = (ctx @ self.g(lp + "v.weight").T).reshape(P, nkv, hd)
            hn = rms(h, self.g(lp + "n1.weight"), EPS)
            qp = (hn @ self.g(lp + "q.weight").T).reshape(b, nh, hd)
            kp = (hn @ self.g(lp + "k.weight").T).reshape(b, nkv, hd)
            self.note("q, k before their norms", np.concatenate([qp.ravel(), kp.ravel()]))
            q = rope(rms(qp, qn, EPS), bpos, c["theta"])
            kb = rope(rms(kp, kn, EPS), bpos, c["theta"])
            vb = (hn @ self.g(lp + "v.weight").T).reshape(b, nkv, hd)
            K, V = np.concatenate([kc, kb], 0), np.concatenate([vc, vb], 0)
            rep = nh // nkv
            Kh, Vh = np.repeat(K, rep, 1), np.repeat(V, rep, 1)
            s = np.einsum("bhd,khd->hbk", q, Kh) / np.sqrt(hd)  # every row sees every key
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            h = h + np.einsum("hbk,khd->bhd", s, Vh).reshape(b, nh * hd) @ self.g(lp + "o.weight").T
            self.note(f"stream after layer {l}'s attention", h)
            hn = rms(h, self.g(lp + "n2.weight"), EPS)
            gt, up = hn @ self.g(lp + "gate.weight").T, hn @ self.g(lp + "up.weight").T
            self.note("gate, up", np.concatenate([gt.ravel(), up.ravel()]))
            h = h + (gt / (1 + np.exp(-gt)) * up) @ self.g(lp + "down.weight").T
            self.note(f"stream after layer {l}", h)
        return rms(h, self.g("norm.weight"), EPS)


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drafter")
    ap.add_argument("dump")
    ap.add_argument("--target", required=True)
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--ranges", action="store_true")
    a = ap.parse_args()
    d, dump = Path(a.drafter), Path(a.dump)
    cfg = json.loads((d / "config.json").read_text())
    dr = Drafter(d, cfg)
    ids = np.array(json.loads((d / "draft-vocab.json").read_text()), np.int64)
    target = Safetensors(a.target)
    emb = "model.embed_tokens.weight"
    head = target.get(emb, ids)  # the rows the program has
    fw = len(cfg["taps"]) * cfg["target_hidden"]
    b, win = cfg["block"], cfg["window"]
    blocks = sorted(dump.glob("block-*.json"))[: a.blocks]
    tot = dict(n=0, rows=0, rows_same=0, prefix=[], cos=[], cos_min=1.0)
    for f in blocks:
        r = json.loads(f.read_text())
        pos = r["pos"]
        if pos == 0:
            continue
        taps = np.fromfile(f.with_suffix(".f16"), dtype=np.float16, count=pos * fw).reshape(pos, fw).astype(np.float32)
        taps = taps[-win:]
        e = target.get(emb, [r["anchor"]])[0]
        logits = dr.forward(taps, e, pos)[1:] @ head.T
        dr.note("logits", logits)
        ane = np.fromfile(f.with_name(f.stem + ".y.f16"), dtype=np.float16).astype(np.float32).reshape(b - 1, len(ids))
        drafts = [int(ids[i]) for i in logits.argmax(-1)]
        got = r["drafts"]
        k = 0
        while k < len(got) and got[k] == drafts[k]:
            k += 1
        cs = [cos(logits[i], ane[i]) for i in range(b - 1)]
        tot["n"] += 1
        tot["prefix"].append(k)
        tot["rows"] += len(got)
        tot["rows_same"] += sum(int(x == y) for x, y in zip(got, drafts))
        tot["cos"].append(np.mean(cs))
        tot["cos_min"] = min(tot["cos_min"], min(cs))
        print(f"{f.name}: context {pos}, cos {np.mean(cs):.5f} (min {min(cs):.5f}), drafts {got} / reference {drafts}: the same first {k}", flush=True)
    n = max(tot["n"], 1)
    print(f"blocks {tot['n']}: logits cos mean {np.mean(tot['cos']):.5f} (worst row {tot['cos_min']:.5f}); draft tokens the same "
          f"{tot['rows_same']} of {tot['rows']} ({tot['rows_same'] / max(tot['rows'], 1):.1%}), all {b - 1} the same in "
          f"{sum(int(p == b - 1) for p in tot['prefix'])} of {tot['n']}, mean same prefix {np.mean(tot['prefix']):.2f}")
    if a.ranges:
        for k, v in dr.ranges.items():
            print(f"max |{k}| {v:.4g}")


if __name__ == "__main__":
    sys.exit(main())
