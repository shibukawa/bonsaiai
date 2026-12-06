"""float32 reference of Ming-Image-0.2-Design's language model (Ling, bailing_moe_v2) as its text
encoder, after Ming's modeling_bailing_moe_v2.py (inclusionAI/Ming-Image), in numpy alone: the
hidden states 5, 12 and 20 of a prompt's text rows (Ming's selected_hidden_states_layers; hidden
state i is layer i's input, the last the final norm's output). A layer's weights are read from
the checkpoint (bf16, memory-mapped) as it runs, every prompt through a layer before the next, so
a 16 GB Mac runs it (the routed experts are read as chosen).

    PY=~/models/np-venv/bin/python   # numpy, ml_dtypes, tokenizers
    $PY tools/ref/ref_ming_ling.py ids MING_DIR "a red fox in the snow" ... > IDS.json
    $PY tools/ref/ref_ming_ling.py ref MING_DIR IDS.json OUT [--mxfp4 DERIVED]
    $PY tools/ref/ref_ming_ling.py compare MING_DIR REF_OUT TEST_OUT

ids writes the prompts' token ids in Ming's chat template (processing_bailingmm2.py: the system
prompt, the prompt as the HUMAN's turn, the ASSISTANT's role), the text rows the image model
reads. ref writes p<k>-hidden<i>.f32 as tools/coreai/archive/minghidden and tools/amd/dev/minghidden do;
with --mxfp4 the routed experts are those of the checkpoint minghidden derive wrote, dequantized
exactly (the error of the rest alone). compare prints, by prompt, each hidden state's relative
error and Ming's directvlm condition's (proj_directvlm of hidden states 5, 12 and 20 side by side,
mlp/model.safetensors) relative error of the rows centered on the reference's mean, as PR #397
reports for AMD.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
HIDDEN = (5, 12, 20)


class Checkpoint:
    """safetensors shards by an index, tensors as float32 numpy arrays (bf16 widened)."""

    def __init__(self, folder, files=None):
        self.dir = Path(folder)
        idx = self.dir / "model.safetensors.index.json"
        if files is None:
            files = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]
        self.where = {}
        self.maps = {}
        for f in files:
            with open(self.dir / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            mm = np.memmap(self.dir / f, dtype=np.uint8, mode="r")
            self.maps[f] = (mm, 8 + n)
            for k, v in head.items():
                if k != "__metadata__":
                    self.where[k] = (f, v)

    def has(self, name):
        return name in self.where

    def rows(self, name, ids):
        """rows ids of a bf16 matrix, float32."""
        f, v = self.where[name]
        mm, base = self.maps[f]
        assert v["dtype"] == "BF16"
        cols = v["shape"][1]
        a = v["data_offsets"][0]
        m = mm[base + a : base + a + 2 * cols * v["shape"][0]].view(np.uint16).reshape(-1, cols)
        return (m[np.array(ids)].astype(np.uint32) << 16).view(np.float32)

    def get(self, name):
        f, v = self.where[name]
        mm, base = self.maps[f]
        a, b = v["data_offsets"]
        raw = mm[base + a : base + b]
        dt = v["dtype"]
        if dt == "BF16":
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            x = raw.view(np.float32)
        elif dt == "F16":
            x = raw.view(np.float16).astype(np.float32)
        elif dt == "U8":
            x = np.asarray(raw)
        else:
            raise ValueError(f"{name}: {dt}")
        return np.array(x.reshape(v["shape"]))


FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def dequant(blocks, scales):
    """MXFP4 (rows, nb, 16) bytes and (rows, nb) e8m0 scales to float32 (rows, nb*32)."""
    b = blocks.astype(np.int64)
    v = np.stack([FP4[b & 15], FP4[b >> 4]], axis=-1).reshape(*b.shape[:-1], 32)  # the even value in the low nibble
    s = np.exp2(scales.astype(np.float32) - 127)[..., None]
    return (v * s).reshape(*b.shape[:-2], -1)


def lutw(ck, name):
    """an expert's projection from minghidden lut4's file: 4 bit indices, a 16 entry table a block
    of 16 rows."""
    t = ck.get(name + ".lut").astype(np.float32)  # (rows/16, 16)
    b = ck.get(name)
    idx = np.stack([b & 15, b >> 4], -1).reshape(-1)
    rows = t.shape[0] * 16
    idx = idx.reshape(rows, -1)
    return np.take_along_axis(np.repeat(t, 16, 0), idx.astype(np.int64), 1)


def rms(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1 + np.exp(-x))


def main_ids(a):
    from tokenizers import Tokenizer

    src = Path(a.ming) / "mllm" if (Path(a.ming) / "mllm").is_dir() else Path(a.ming)
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    eos = json.loads((src / "special_tokens_map.json").read_text())["eos_token"]
    eos = eos["content"] if isinstance(eos, dict) else eos
    out = []
    for p in a.prompts:
        text = SYSTEM + eos + "<role>HUMAN</role>" + p + eos + "<role>ASSISTANT</role>"
        out.append(tok.encode(text, add_special_tokens=False).ids)
    json.dump(out, sys.stdout)
    print()


def main_ref(a):
    src = Path(a.ming) / "mllm" if (Path(a.ming) / "mllm").is_dir() else Path(a.ming)
    cfg = json.loads((src / "config.json").read_text())
    cfg = cfg.get("llm_config", cfg)
    ck = Checkpoint(src)
    pre = "model.model." if ck.has("model.model.word_embeddings.weight") else "model."
    der = Checkpoint(a.mxfp4) if a.mxfp4 else None
    lut = Path(a.lut4) if a.lut4 else None
    prompts = json.loads(Path(a.ids).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    nh, nkv, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    rd = int(D * cfg.get("partial_rotary_factor", 1.0))
    eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
    E, K, G, GT = cfg["num_experts"], cfg["num_experts_per_tok"], cfg["n_group"], cfg["topk_group"]
    dense, scale = cfg["first_k_dense_replace"], cfg["routed_scaling_factor"]
    inv = 1.0 / theta ** (np.arange(0, rd, 2, dtype=np.float32) / rd)
    xs = [ck.rows(pre + "word_embeddings.weight", ids) for ids in prompts]
    hidden = [dict() for _ in prompts]
    stats = []
    for i in range(L):
        p = f"{pre}layers.{i}."
        g = lambda n: ck.get(p + n)  # noqa: E731
        w_in, w_post = g("input_layernorm.weight"), g("post_attention_layernorm.weight")
        wqkv, wo = g("attention.query_key_value.weight"), g("attention.dense.weight")
        qn, kn = g("attention.q_norm.weight"), g("attention.k_norm.weight")
        if i < dense:
            mg, mu, md = g("mlp.gate_proj.weight"), g("mlp.up_proj.weight"), g("mlp.down_proj.weight")
        else:
            router, bias = g("mlp.gate.weight"), g("mlp.gate.expert_bias")
            sg, su, sd = g("mlp.shared_experts.gate_proj.weight"), g("mlp.shared_experts.up_proj.weight"), g("mlp.shared_experts.down_proj.weight")
            if lut is not None:
                lcur = Checkpoint.__new__(Checkpoint)
                lcur.__init__(lut, files=[f"lut4-layer-{i:02d}.safetensors"])
            if der is not None:
                dp = f"model.layers.{i}.mlp.experts."
                gu_all = dequant(der.get(dp + "gate_up_proj_blocks"), der.get(dp + "gate_up_proj_scales"))  # (E, 2I, H)
                dn_all = dequant(der.get(dp + "down_proj_blocks"), der.get(dp + "down_proj_scales"))  # (E, H, I)
        for k, x in enumerate(xs):
            if i in HIDDEN:
                hidden[k][i] = x.copy()
            n = x.shape[0]
            h = rms(x, w_in, eps)
            qkv = h @ wqkv.T
            q = qkv[:, : nh * D].reshape(n, nh, D)
            kk = qkv[:, nh * D : (nh + nkv) * D].reshape(n, nkv, D)
            vv = qkv[:, (nh + nkv) * D :].reshape(n, nkv, D)
            q, kk = rms(q, qn, eps), rms(kk, kn, eps)
            ang = np.arange(n, dtype=np.float32)[:, None] * inv[None, :]
            cos, sin = np.cos(np.concatenate([ang, ang], -1))[:, None], np.sin(np.concatenate([ang, ang], -1))[:, None]

            def rope(t):
                r, rest = t[..., :rd], t[..., rd:]
                half = rd // 2
                rot = np.concatenate([-r[..., half:], r[..., :half]], -1)
                return np.concatenate([r * cos + rot * sin, rest], -1)

            q, kk = rope(q), rope(kk)
            rep = nh // nkv
            kk, vv = np.repeat(kk, rep, axis=1), np.repeat(vv, rep, axis=1)
            s = np.einsum("qhd,khd->hqk", q / np.sqrt(D), kk)
            s = s + np.triu(np.full((n, n), -np.inf, np.float32), 1)[None]
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o = np.einsum("hqk,khd->qhd", s, vv).reshape(n, nh * D)
            x = x + o @ wo.T
            h = rms(x, w_post, eps)
            if i < dense:
                x = x + (silu(h @ mg.T) * (h @ mu.T)) @ md.T
            else:
                sc = 1 / (1 + np.exp(-(h @ router.T)))  # float32, as BailingMoeV2Gate
                key = sc + bias
                gs = np.sort(key.reshape(n, G, -1), axis=-1)[..., -2:].sum(-1)
                top_g = np.argsort(-gs, axis=-1, kind="stable")[:, :GT]
                mask = np.zeros((n, G), bool)
                np.put_along_axis(mask, top_g, True, axis=1)
                key = np.where(np.repeat(mask, E // G, axis=1), key, -np.inf)
                idx = np.argsort(-key, axis=-1, kind="stable")[:, :K]
                wts = np.take_along_axis(sc, idx, axis=1)
                wts = wts / (wts.sum(-1, keepdims=True) + 1e-20) * scale
                y = (silu(h @ sg.T) * (h @ su.T)) @ sd.T
                for e in np.unique(idx):
                    rr, kk_ = np.nonzero(idx == e)
                    if lut is not None:
                        gate_w, up_w, down_w = (lutw(lcur, f"{e}.{n}") for n in ("gate", "up", "down"))
                    elif der is not None:
                        gu = gu_all[e]
                        gate_w, up_w, down_w = gu[0::2], gu[1::2], dn_all[e]
                    else:
                        ep = f"mlp.experts.{e}."
                        gate_w, up_w, down_w = g(ep + "gate_proj.weight"), g(ep + "up_proj.weight"), g(ep + "down_proj.weight")
                    he = h[rr]
                    ye = (silu(he @ gate_w.T) * (he @ up_w.T)) @ down_w.T
                    y[rr] += wts[rr, kk_][:, None] * ye
                x = x + y
            xs[k] = x
        stats.append(max(float(np.abs(x).max()) for x in xs))
        print(f"layer {i}: |x| max {stats[-1]:.1f}", file=sys.stderr)
    fn = ck.get(pre + "norm.weight")
    for k, x in enumerate(xs):
        hidden[k][L] = rms(x, fn, eps)
        for i, v in hidden[k].items():
            v.astype("<f4").tofile(out / f"p{k}-hidden{i}.f32")


def main_compare(a):
    src = Path(a.ming)
    mlp = Checkpoint(src / "mlp")
    nw, W, b = mlp.get("proj_directvlm.0.weight"), mlp.get("proj_directvlm.1.weight"), mlp.get("proj_directvlm.1.bias")
    ref, test = Path(a.ref), Path(a.test)
    k = 0
    while (ref / f"p{k}-hidden{HIDDEN[0]}.f32").exists():
        hs = {}
        line = []
        for i in HIDDEN:
            r = np.fromfile(ref / f"p{k}-hidden{i}.f32", "<f4").reshape(-1, 2048)
            t = np.fromfile(test / f"p{k}-hidden{i}.f32", "<f4").reshape(-1, 2048)
            hs[i] = (r, t)
            line.append(f"h{i} {np.linalg.norm(t - r) / np.linalg.norm(r):.4f}")
        cr = rms(np.concatenate([hs[i][0] for i in HIDDEN], -1), nw, 1e-5) @ W.T + b
        ct = rms(np.concatenate([hs[i][1] for i in HIDDEN], -1), nw, 1e-5) @ W.T + b
        err = np.linalg.norm(ct - cr) / np.linalg.norm(cr - cr.mean(0, keepdims=True))
        cos = np.sum(ct * cr, -1) / np.linalg.norm(ct, axis=-1) / np.linalg.norm(cr, axis=-1)
        print(f"prompt {k} ({cr.shape[0]} rows): {', '.join(line)}; condition {err:.4f} (row cosine min {cos.min():.5f})")
        k += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ids")
    s.add_argument("ming")
    s.add_argument("prompts", nargs="+")
    s = sub.add_parser("ref")
    s.add_argument("ming")
    s.add_argument("ids")
    s.add_argument("out")
    s.add_argument("--mxfp4")
    s.add_argument("--lut4", help="the routed experts from minghidden lut4's files")
    s = sub.add_parser("compare")
    s.add_argument("ming")
    s.add_argument("ref")
    s.add_argument("test")
    a = ap.parse_args()
    {"ids": main_ids, "ref": main_ref, "compare": main_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
