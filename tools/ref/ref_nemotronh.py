"""float32 reference of Nemotron-H (nemotron_h: Nemotron-Labs-Cascade-3-30B-A3B) in numpy, from the
release's modeling_nemotron_h.py as internal/llm/nemotronh's float64 test reference writes it
(nemotronh_test.go), a layer's weights read from the checkpoint as it runs (the safetensors
mapped, bf16 widened), so that it runs on a 16 GB Mac: the release's own modeling code needs CUDA
(mamba_ssm) and the 63 GB of bf16 whole.

    PY=~/models/ref-venv/bin/python   # numpy and tokenizers
    $PY tools/ref/ref_nemotronh.py CHECKPOINT OUT_PREFIX [--seq 32] [--text T] [--groups contiguous|tile] [--bos]

writes the arrays of tools/ref/ref_logits.py (OUT_PREFIX.ids.bin, .hidden.bin: the embeddings then
each layer's output, .logits.bin, .json) and prints the mean loss of the next tokens.

--groups is how the Mamba heads read the n_groups groups of B and C: contiguous (head h reads group
h / (heads / n_groups), the CUDA kernels' and torch_forward's single token path) or tile (head h
reads group h % n_groups, torch_forward's path over a sequence, B.repeat). The release was trained
with the CUDA kernels; the lower loss tells which one the weights expect.
"""

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

TEXT = ("The Neural Engine runs small language models at low power. bonsaiai is a Go library for CPU "
        "integrated NPUs: Apple, Intel and AMD. It converts the models from Hugging Face and runs them "
        "with their weights in tables of a few bits.")


class Checkpoint:
    """The tensors of a sharded safetensors checkpoint, mapped and read as float32."""

    def __init__(self, d):
        self.dir = Path(d)
        idx = self.dir / "model.safetensors.index.json"
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() else ["model.safetensors"]
        self.where = {}
        for f in files:
            path = self.dir / f
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            for name, t in head.items():
                if name != "__metadata__":
                    self.where[name] = (mm, 8 + n, t)

    def get(self, name):
        mm, base, t = self.where[name]
        a, b = t["data_offsets"]
        raw = mm[base + a: base + b]
        if t["dtype"] == "BF16":
            v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] == "F32":
            v = raw.view(np.float32).copy()
        elif t["dtype"] == "F16":
            v = raw.view(np.float16).astype(np.float32)
        else:
            raise SystemExit(f"{name}: dtype {t['dtype']}")
        return v.reshape(t["shape"])


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1 + np.exp(-x))


def softplus(x):
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))


def mamba(ck, cfg, p, n, groups):
    H, P, N, G, K = cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["ssm_state_size"], cfg["n_groups"], cfg["conv_kernel"]
    I = H * P
    cd = I + 2 * G * N
    proj = n @ ck.get(p + "in_proj.weight").T
    z, xbc, dt = proj[:, :I], proj[:, I:I + cd], proj[:, I + cd:]
    cw, cb = ck.get(p + "conv1d.weight")[:, 0, :], ck.get(p + "conv1d.bias")
    s = len(n)
    pad = np.concatenate([np.zeros((K - 1, cd), np.float32), xbc])
    conv = cb + sum(cw[:, j] * pad[j:j + s] for j in range(K))
    xbc = silu(conv)
    x, B, C = xbc[:, :I].reshape(s, H, P), xbc[:, I:I + G * N].reshape(s, G, N), xbc[:, I + G * N:].reshape(s, G, N)
    gi = np.arange(H) // (H // G) if groups == "contiguous" else np.arange(H) % G
    B, C = B[:, gi], C[:, gi]  # (s, H, N)
    dt = softplus(dt + ck.get(p + "dt_bias"))  # (s, H)
    A = -np.exp(ck.get(p + "A_log"))
    D = ck.get(p + "D")
    S = np.zeros((H, P, N), np.float32)
    y = np.empty((s, H, P), np.float32)
    for t in range(s):
        S = S * np.exp(dt[t] * A)[:, None, None] + (dt[t][:, None] * x[t])[:, :, None] * B[t][:, None, :]
        y[t] = np.einsum("hpn,hn->hp", S, C[t]) + D[:, None] * x[t]
    y = y.reshape(s, I) * silu(z)
    yg = y.reshape(s, G, I // G)
    w = ck.get(p + "norm.weight").reshape(G, I // G)
    y = rms(yg, w, cfg["layer_norm_epsilon"]).reshape(s, I)
    return y @ ck.get(p + "out_proj.weight").T


def attention(ck, cfg, p, n):
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    s = len(n)
    q = (n @ ck.get(p + "q_proj.weight").T).reshape(s, nh, hd).transpose(1, 0, 2)
    k = (n @ ck.get(p + "k_proj.weight").T).reshape(s, nkv, hd).transpose(1, 0, 2)
    v = (n @ ck.get(p + "v_proj.weight").T).reshape(s, nkv, hd).transpose(1, 0, 2)
    rep = nh // nkv
    k, v = np.repeat(k, rep, 0), np.repeat(v, rep, 0)
    sc = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
    sc = np.where(np.tril(np.ones((s, s), bool)), sc, -np.inf)
    sc = np.exp(sc - sc.max(-1, keepdims=True))
    sc /= sc.sum(-1, keepdims=True)
    o = (sc @ v).transpose(1, 0, 2).reshape(s, nh * hd)
    return o @ ck.get(p + "o_proj.weight").T


def relu2_mlp(ck, p, f):
    u = np.maximum(f @ ck.get(p + "up_proj.weight").T, 0)
    return (u * u) @ ck.get(p + "down_proj.weight").T


def moe(ck, cfg, p, n, usage):
    E, k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    scores = 1 / (1 + np.exp(-(n @ ck.get(p + "gate.weight").T)))
    choice = scores + ck.get(p + "gate.e_score_correction_bias")
    out = relu2_mlp(ck, p + "shared_experts.", n)
    for r in range(len(n)):
        idx = np.argsort(-choice[r], kind="stable")[:k]
        wt = scores[r, idx]
        wt = wt / (wt.sum() + 1e-20) * cfg["routed_scaling_factor"]
        for e, we in zip(idx, wt):
            usage[e] = usage.get(e, 0) + 1
            out[r] += we * relu2_mlp(ck, f"{p}experts.{e}.", n[r:r + 1])[0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--groups", choices=["contiguous", "tile"], default="contiguous")
    ap.add_argument("--bos", action="store_true", help="begin with the BOS token <s> (id 1); the chat template does not")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    d = Path(a.checkpoint)
    cfg = json.load(open(d / "config.json"))
    assert cfg["model_type"] == "nemotron_h", cfg["model_type"]
    cfg.setdefault("n_groups", cfg.get("mamba_n_groups", 8))
    ids = Tokenizer.from_file(str(d / "tokenizer.json")).encode(a.text, add_special_tokens=False).ids
    if a.bos:
        ids = [cfg.get("bos_token_id", 1)] + ids
    ids = ids[: a.seq]
    ck = Checkpoint(d)
    eps = cfg["layer_norm_epsilon"]
    h = ck.get("backbone.embeddings.weight")[ids].astype(np.float32)
    hidden = [h.copy()]
    t0 = time.time()
    for i, kind in enumerate(cfg["hybrid_override_pattern"]):
        p = f"backbone.layers.{i}."
        n = rms(h, ck.get(p + "norm.weight"), eps)
        m = p + "mixer."
        if kind == "M":
            o = mamba(ck, cfg, m, n, a.groups)
        elif kind == "*":
            o = attention(ck, cfg, m, n)
        elif kind == "E":
            o = moe(ck, cfg, m, n, {})
        elif kind == "-":
            o = relu2_mlp(ck, m, n)
        else:
            raise SystemExit(f"layer kind {kind}")
        h = h + o
        hidden.append(h.copy())
        print(f"layer {i} {kind}: max |h| {np.abs(h).max():.1f} ({time.time() - t0:.0f} s)", flush=True)
    f = rms(h, ck.get("backbone.norm_f.weight"), eps)
    head = ck.get("lm_head.weight")
    logits = np.concatenate([f @ head[j:j + 16384].T for j in range(0, len(head), 16384)], 1)
    lp = logits - logits.max(-1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(-1, keepdims=True))
    loss = -np.mean([lp[t, ids[t + 1]] for t in range(len(ids) - 1)])
    print(f"groups {a.groups}: mean loss of the next tokens {loss:.3f} over {len(ids) - 1}")
    prefix = a.out.removesuffix(".npz")
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, np.int32).tofile(prefix + ".ids.bin")
    np.stack(hidden).astype(np.float32).tofile(prefix + ".hidden.bin")
    logits.astype(np.float32).tofile(prefix + ".logits.bin")
    json.dump({"model_type": "nemotron_h", "seq": len(ids), "layers": len(hidden) - 1, "hidden": h.shape[1],
               "vocab": logits.shape[1], "text": a.text, "dtype": "float32", "output": "logits",
               "groups": a.groups, "loss": float(loss)}, open(prefix + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
