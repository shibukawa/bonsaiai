"""Inkling 2 (inkling2_loop: thinkingmachines/Inkling-2-Mini) in numpy, a token at a time.

The decode step of the AMD export (iron_inkling2.py) as plain numpy in float32, written from
transformers' modeling_inkling2_loop.py (5.26), on the checkpoint bonsaiai-dev mxfp4 writes
(internal/llm/inkling2's DeriveHostExperts: the experts NVFP4 as released, or Q8). It keeps each
layer run's keys and values and the windows of its four short convolutions, so that a prompt is
run as steps, as the device runs it. Its functions are the IRON operators' references too
(iron_inkling2_ops.py).

    python tools/amd/inkling2_ref.py DIR --ids IDS.json [--out LOGITS.bin]

Runs with numpy alone (no IRON, no torch).
"""

import argparse
import json
import math
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

try:
    from ml_dtypes import bfloat16
except ImportError:  # pragma: no cover
    bfloat16 = None

PREFIX = "model.llm."
SLIDING, FULL = "hybrid_sliding", "hybrid"

# e2m1's values by nibble (the sign the high bit)
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def fp8_e4m3(b) -> np.ndarray:
    """float8_e4m3fn bytes as float32 (no infinities; NaN is no scale of NVFP4)."""
    b = np.asarray(b, np.uint8).astype(np.int32)
    s = np.where(b & 0x80, -1.0, 1.0).astype(np.float32)
    e = (b >> 3) & 0xF
    m = (b & 7).astype(np.float32)
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * np.exp2(e.astype(np.float32) - 7))
    return (s * v).astype(np.float32)


class Config:
    """The text config's shape, and the loop's layer runs (as internal/llm/inkling2's Config)."""

    def __init__(self, raw: dict):
        self.raw = raw
        tc = raw.get("text_config", raw)
        g = tc.get
        self.hidden = g("hidden_size")
        self.layers = g("num_hidden_layers")
        self.vocab = g("vocab_size")
        self.unpadded = g("unpadded_vocab_size", self.vocab)
        self.heads = g("num_attention_heads")
        self.kv_heads = g("num_key_value_heads")
        self.head_dim = g("head_dim")
        self.d_rel = g("d_rel")
        self.rel_extent = g("rel_extent")
        self.window = g("sliding_window_size")
        self.floor = g("log_scaling_n_floor")
        self.alpha = g("log_scaling_alpha")
        self.eps = g("rms_norm_eps")
        self.qk_clip = g("qk_l2_clip_threshold")
        self.rel_clip = g("rel_l2_clip_threshold")
        self.taps = g("sconv_kernel_size")
        self.block_layers = g("n_layers_per_attn_res_block")
        self.experts = g("n_routed_experts")
        self.top = g("num_experts_per_tok")
        self.inter = g("intermediate_size")
        self.gate_cap = g("mlp_gate_softcap")
        self.up_cap = g("mlp_up_softcap")
        self.route_scale = g("route_scale")
        self.logit_cap = g("final_logit_softcapping")
        lc = g("loop_config") or {}
        self.loop_start = lc.get("core_start", 6)
        self.loop_end = lc.get("core_end", 18)
        self.passes = lc.get("num_passes", 3)
        self.rank = lc.get("gate_rank", 64)
        types = g("layer_types")
        if types is None:
            local = g("local_layer_ids")
            if local is not None:
                types = [SLIDING if i in local else FULL for i in range(self.layers)]
            else:
                types = [FULL if (i + 1) % 6 == 0 else SLIDING for i in range(self.layers)]
        self.types = list(types)
        self.q8_layers = set((raw.get("bonsaiai_host_experts") or {}).get("q8_layers") or [])

    # the layer runs (internal/llm/inkling2's Layers, WeightLayer, ...)
    def loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    def runs(self) -> int:
        return self.layers + (self.passes - 1) * self.loop_layers()

    def weight_layer(self, v: int) -> int:
        if v < self.loop_start:
            return v
        if v < self.loop_start + self.passes * self.loop_layers():
            return self.loop_start + (v - self.loop_start) % self.loop_layers()
        return v - (self.passes - 1) * self.loop_layers()

    def pass_of(self, v: int) -> int:
        if v < self.loop_start or v >= self.loop_start + self.passes * self.loop_layers():
            return -1
        return (v - self.loop_start) // self.loop_layers()

    def pass_start(self, p: int) -> int:
        return self.loop_start + p * self.loop_layers()

    def starts_block(self, v: int) -> bool:
        return self.weight_layer(v) % self.block_layers == 0

    def sliding(self, l: int) -> bool:
        """Whether weight layer l is a sliding window layer."""
        return self.types[l] == SLIDING

    def pass_input(self, v: int) -> int:
        p = self.pass_of(v)
        return self.loop_start if p > 0 and v == self.pass_start(p) else v

    def blocks_of(self, v: int) -> list:
        """The runs whose inputs are the block states entering run v."""
        out = []
        for u in range(v + 1):
            p = self.pass_of(u)
            if p > 0 and u == self.pass_start(p):
                out = [b for b in out if b < self.loop_start]
            if u == v:
                break
            if self.starts_block(u):
                out.append(self.pass_input(u))
        return out

    def message_bank(self, p: int):
        """Pass p's messages' bank: the pass before's block states after its first, and that pass."""
        blocks = [u for u in range(self.pass_start(p - 1) + 1, self.pass_start(p)) if self.starts_block(u)]
        return blocks, p - 1

    def log_scale(self, pos: int) -> float:
        return 1 + self.alpha * math.log(max((pos + 1) / self.floor, 1.0))

    def rel_extent_of(self, l: int) -> int:
        return self.window if self.sliding(l) else self.rel_extent


class Checkpoint:
    """A safetensors checkpoint (sharded or not) read with numpy: BF16 as float32, the rest as is."""

    DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8, "I8": np.int8,
          "I32": np.int32, "I64": np.int64, "F8_E4M3": np.uint8}

    def __init__(self, d):
        d = Path(d)
        self.dir = d
        self.index = {}
        self.maps = {}
        for f in sorted(d.glob("*.safetensors")):
            fh = open(f, "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
            m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self.maps[f.name] = (m, 8 + n)
            for k, v in head.items():
                if k != "__metadata__":
                    self.index[k] = (f.name, v)

    def __contains__(self, name):
        return name in self.index

    def dtype(self, name) -> str:
        return self.index[name][1]["dtype"]

    def raw(self, name) -> np.ndarray:
        f, v = self.index[name]
        m, base = self.maps[f]
        a, b = v["data_offsets"]
        return np.frombuffer(m, self.DT[v["dtype"]], (b - a) // np.dtype(self.DT[v["dtype"]]).itemsize,
                             base + a).reshape(v["shape"])

    def get(self, name) -> np.ndarray:
        """The tensor as float32 (BF16, F16, F32), or as stored (the integer types)."""
        t = self.raw(name)
        if self.dtype(name) == "BF16":
            return (t.astype(np.uint32) << 16).view(np.float32)
        if self.dtype(name) in ("F16", "F32"):
            return t.astype(np.float32)
        return t


def layer_prefix(l: int) -> str:
    return f"{PREFIX}layers.{l}."


def expert_tables(ck: Checkpoint, l: int, inter: int, hidden: int):
    """Weight layer l's experts as float32: gate (E, I, H), up (E, I, H), down (E, H, I)."""
    p = layer_prefix(l) + "mlp.experts."
    out = []
    for src, rows, cols in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
        v = ck.raw(p + src + "_values")
        if ck.dtype(p + src + "_values") == "I8":
            t = q8_dequant(v, ck.raw(p + src + "_scales"), rows, cols)
        else:
            t = nvfp4_dequant(v, ck.raw(p + src + "_scales"), ck.get(p + src + "_factor"), rows, cols)
        out.append(t)
    gu, dn = out
    return gu[:, 0::2], gu[:, 1::2], dn


def expert_one(ck: Checkpoint, l: int, e: int, inter: int, hidden: int):
    """Weight layer l's expert e as float32: gate (I, H), up (I, H), down (H, I)."""
    p = layer_prefix(l) + "mlp.experts."
    out = []
    for src, rows, cols in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
        v = ck.raw(p + src + "_values")[e : e + 1]
        sc = ck.raw(p + src + "_scales")[e : e + 1]
        if ck.dtype(p + src + "_values") == "I8":
            t = q8_dequant(v, sc, rows, cols)
        else:
            t = nvfp4_dequant(v, sc, ck.get(p + src + "_factor")[e : e + 1], rows, cols)
        out.append(t[0])
    gu, dn = out
    return gu[0::2], gu[1::2], dn


def nvfp4_dequant(values, scales, factor, rows, cols) -> np.ndarray:
    """NVFP4 (E, rows, cols / 2) codes, (E, rows, cols / 16) FP8 scales, (E,) factors: float32."""
    E = values.shape[0]
    v = np.asarray(values, np.uint8).reshape(E, rows, cols // 2)
    x = np.stack([E2M1[v & 15], E2M1[v >> 4]], -1).reshape(E, rows, cols // 16, 16)
    s = fp8_e4m3(np.asarray(scales).reshape(E, rows, cols // 16))
    return (x * s[..., None] * np.asarray(factor, np.float32).reshape(E, 1, 1, 1)).reshape(E, rows, cols)


def q8_dequant(values, scales, rows, cols) -> np.ndarray:
    """The derived checkpoint's Q8: int8 by 32 (a block's even values, then its odd ones), an fp16
    scale a block."""
    E = values.shape[0]
    v = np.asarray(values).view(np.int8).reshape(E, rows, cols // 32, 2, 16).astype(np.float32)
    v = v.transpose(0, 1, 2, 4, 3).reshape(E, rows, cols // 32, 32)
    s = np.asarray(scales, np.uint8).reshape(E, rows, cols // 32, 2).copy().view(np.float16)[..., 0].astype(np.float32)
    return (v * s[..., None]).reshape(E, rows, cols)


# --- the operations (each the reference of an operator of iron_inkling2_ops.py) ---------------


def unit_norm(x, eps: float = 1e-6):
    """RMS norm without a weight over the last axis."""
    x = np.asarray(x, np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rms_norm(x, w, eps: float):
    return unit_norm(x, eps) * np.asarray(w, np.float32)


def attn_res(states, queries):
    """Inkling2LoopBlockAttentionResidual: states (k, d), queries (n, d) -> (n, d)."""
    s = unit_norm(np.asarray(states, np.float32), 1e-6)
    q = np.asarray(queries, np.float32).reshape(-1, s.shape[-1])
    sc = q @ s.T / math.sqrt(s.shape[-1])
    sc = np.exp(sc - sc.max(-1, keepdims=True))
    p = sc / sc.sum(-1, keepdims=True)
    return p @ s


def message_gate(h, m, down, forget, gain, eps: float):
    """Inkling2LoopMessageGate: (1 - tanh(F r)) h + tanh(G r) m, r = down [norm h, norm m]."""
    both = np.concatenate([unit_norm(h, eps), unit_norm(m, eps)], -1)
    r = both @ np.asarray(down, np.float32).T
    f = np.tanh(r @ np.asarray(forget, np.float32).T)
    g = np.tanh(r @ np.asarray(gain, np.float32).T)
    return (1 - f) * h + g * m


def l2_clip(x, threshold: float, scale=None):
    """Inkling2LoopScaledL2Clip over the last axis (x heads x n), scale (heads, n) or None."""
    x = np.asarray(x, np.float32)
    if scale is not None:
        x = x * np.asarray(scale, np.float32)
    n = np.sqrt((x * x).sum(-1, keepdims=True))
    return x * np.minimum(threshold / (n + 1e-6), 1.0)


def short_conv(x, window, taps):
    """Inkling2LoopShortConvolution for one token: x (C,), window the taps-1 rows before (oldest
    first), taps (C, K) the last on the token: (conv + x) / sqrt(K + 1), and the next window."""
    K = taps.shape[1]
    ext = np.concatenate([window, x[None]], 0)  # (K, C)
    conv = (ext.T * taps).sum(-1)
    return (conv + x) / math.sqrt(K + 1), ext[1:]


def dynamic_conv(x, window, static, dyn, heads: int):
    """Inkling2LoopDynamicShortConvolution for one token: static (K, C) (lag 0 the token), dyn
    (heads x K) per-token weights shared by a head's channels."""
    K, C = static.shape
    ext = np.concatenate([window, x[None]], 0)  # ext[K-1-lag] is lag steps back
    w = static + np.repeat(np.asarray(dyn, np.float32).reshape(heads, K), C // heads, 0).T  # (K, C)
    acc = sum(ext[K - 1 - lag] * w[lag] for lag in range(K))
    return (acc + x) / math.sqrt(2 * K + 1), ext[1:]


def attention(q, keys, values, rel, sinks, scale: float):
    """One query's attention with sinks: q (H, D), keys and values (n, G, D), rel (H, n) the
    bias of each key, sinks (H,) one more logit a head whose probability is dropped."""
    H, D = q.shape
    G = keys.shape[1]
    kk = np.repeat(keys, H // G, 1)  # (n, H, D)
    vv = np.repeat(values, H // G, 1)
    s = np.einsum("hd,nhd->hn", q, kk) * scale + rel
    m = np.maximum(s.max(-1), sinks)
    e = np.exp(s - m[:, None])
    z = e.sum(-1) + np.exp(sinks - m)
    return np.einsum("hn,nhd->hd", e / z[:, None], vv)


def softcap_swiglu(g, u, gate_cap: float, up_cap: float):
    return gate_cap * np.tanh(g / gate_cap) / (1 + np.exp(-g)) * up_cap * np.tanh(u / up_cap)


def route(logits, bias, top: int, scale: float):
    """Inkling2LoopTopKRouter: the top of sigmoid + bias, weights the chosen sigmoids over their sum."""
    s = 1 / (1 + np.exp(-np.asarray(logits, np.float64)))
    ids = np.argsort(-(s + bias), kind="stable")[:top]
    w = s[ids] / (s[ids].sum() + 1e-20) * scale
    return ids, w.astype(np.float32)


class Model:
    """Inkling 2 a token at a time, on a derived checkpoint."""

    def __init__(self, d):
        self.ck = Checkpoint(d)
        self.c = Config(json.loads((Path(d) / "config.json").read_text()))
        self._experts = {}
        self.reset()

    def w(self, name):
        return self.ck.get(name if name.startswith(PREFIX) else PREFIX + name).astype(np.float32)

    def expert(self, l, e):
        """Weight layer l's expert e: gate (I, H), up (I, H), down (H, I), dequantized when first
        used (a real model's 128 a layer are 4 GB as float32)."""
        key = (l, int(e))
        if key not in self._experts:
            if len(self._experts) > 4096:
                self._experts.clear()
            self._experts[key] = expert_one(self.ck, l, int(e), self.c.inter, self.c.hidden)
        return self._experts[key]

    def reset(self):
        c = self.c
        self.pos = 0
        self.kv = [([], []) for _ in range(c.runs())]
        z = lambda n: np.zeros((c.taps - 1, n), np.float32)  # noqa: E731
        kvd = c.kv_heads * c.head_dim
        self.win = [dict(k=z(kvd), v=z(kvd), a=z(c.hidden), m=z(c.hidden)) for _ in range(c.runs())]

    def step(self, token: int, trace=None) -> np.ndarray:
        """The logits after token at the next position (soft capped)."""
        c = self.c
        x = self.w("embed.weight")[token]
        h = rms_norm(x, self.w("embed_norm.weight"), c.eps)
        named = {}  # by run: the hidden state entering it where it starts a block
        loops = {}  # by pass: its output
        for v in range(c.runs()):
            p = c.pass_of(v)
            if p > 0 and v == c.pass_start(p):
                loops[p - 1] = h
                h = named[c.loop_start]
            elif c.starts_block(v):
                named[v] = h
            msgs = None
            if p > 0:
                bank, bp = c.message_bank(p)
                states = np.stack([named[b] for b in bank] + [loops[bp]])
                i = c.weight_layer(v) - c.loop_start
                qm = self.w("middle_cycle_cross_pass_queries")
                kv = self.w("middle_cycle_cross_pass_kv_queries")
                msgs = attn_res(states, np.stack([qm[2 * i], kv[2 * i], kv[2 * i + 1], qm[2 * i + 1]]))
            blocks = [named[b] for b in c.blocks_of(v)]
            h = self.layer(v, h, blocks, msgs)
            if trace is not None:
                trace.append(h.copy())
        blocks = [named[b] for b in c.blocks_of(c.runs())]
        h = attn_res(np.stack(blocks + [h]), self.w("attn_res.output_query"))[0]
        h = rms_norm(h, self.w("norm.weight"), c.eps)
        logits = self.w("unembed.weight")[: c.unpadded] @ h
        self.pos += 1
        return c.logit_cap * np.tanh(logits / c.logit_cap)

    def layer(self, v, h, blocks, msgs):
        c = self.c
        l = c.weight_layer(v)
        p = layer_prefix(l)
        W = self.w

        def gate(x, k, g):
            cp = p + "controllers." + g + "."
            return message_gate(x, msgs[k], W(cp + "down_weight"), W(cp + "forget_weight"), W(cp + "gain_weight"), c.eps)

        if c.sliding(l):
            a = h if l == 0 else attn_res(np.stack(blocks + [h]), W(f"attn_res.attn_queries.{l - 1}"))[0]
            nw = W(p + "attn_norm.weight")
            if msgs is None:
                hq = hk = hv = rms_norm(a, nw, c.eps)
            else:
                hq, hk, hv = (rms_norm(gate(a, i, g), nw, c.eps) for i, g in enumerate(("attn", "k", "v")))
        else:
            qa = ka = va = h
            if l > 0:
                qa, ka, va = attn_res(np.stack(blocks + [h]), W(f"attn_res.attn_queries.{l - 1}"))
            if msgs is not None:
                qa, ka, va = gate(qa, 0, "attn"), gate(ka, 1, "k"), gate(va, 2, "v")
            hq = rms_norm(qa, W(p + "q_input_norm.weight"), c.eps)
            hk = rms_norm(ka, W(p + "k_input_norm.weight"), c.eps)
            hv = rms_norm(va, W(p + "v_input_norm.weight"), c.eps)
        att = self.attention(v, hq, hk, hv)
        a, self.win[v]["a"] = short_conv(att, self.win[v]["a"], W(p + "attn_sconv.weight")[:, 0])
        if c.starts_block(v):
            residual, mblocks = a, blocks + [h]
        else:
            residual, mblocks = h + a, blocks
        f = attn_res(np.stack(mblocks + [residual]), W(f"attn_res.mlp_queries.{l}"))[0]
        if msgs is not None:
            f = gate(f, 3, "mlp")
        f = rms_norm(f, W(p + "mlp_norm.weight"), c.eps)
        o = self.moe(l, f)
        m, self.win[v]["m"] = short_conv(o, self.win[v]["m"], W(p + "mlp_sconv.weight")[:, 0])
        return residual + m

    def attention(self, v, hq, hk, hv):
        c = self.c
        l = c.weight_layer(v)
        a = layer_prefix(l) + "attn."
        W = self.w
        H, G, D = c.heads, c.kv_heads, c.head_dim
        sliding = c.sliding(l)
        ls = 1.0 if sliding else c.log_scale(self.pos)
        q = l2_clip((W(a + "wq_du.weight") @ hq).reshape(H, D), c.qk_clip, W(a + "q_l2_clip.scale")) * ls
        k = W(a + "wk_dv.weight") @ hk
        vv = W(a + "wv_dv.weight") @ hv
        if sliding:
            k, self.win[v]["k"] = short_conv(k, self.win[v]["k"], W(a + "k_sconv.weight")[:, 0])
            vv, self.win[v]["v"] = short_conv(vv, self.win[v]["v"], W(a + "v_sconv.weight")[:, 0])
        else:
            dk = W(a + "k_sconv.weight_proj") @ hk
            dv = W(a + "v_sconv.weight_proj") @ hv
            k, self.win[v]["k"] = dynamic_conv(k, self.win[v]["k"], W(a + "k_sconv.static_w"), dk, G)
            vv, self.win[v]["v"] = dynamic_conv(vv, self.win[v]["v"], W(a + "v_sconv.static_w"), dv, G)
        k = l2_clip(k.reshape(G, D), c.qk_clip)
        vv = unit_norm(vv.reshape(G, D), c.eps)
        r = l2_clip((W(a + "wr_du.weight") @ hq).reshape(H, c.d_rel), c.rel_clip, W(a + "rel_l2_clip.scale")) * ls
        sinks = W(a + "attn_sink_proj.weight") @ hq
        keys, vals = self.kv[v]
        keys.append(k)
        vals.append(vv)
        n = len(keys)
        lo = max(0, n - c.window) if sliding else 0
        K, V = np.stack(keys[lo:]), np.stack(vals[lo:])
        dist = self.pos - np.arange(lo, n)
        ext = c.rel_extent_of(l)
        rl = r @ W(a + "rel_logits_proj.proj")  # (H, extent)
        rel = np.where(dist[None] < ext, rl[:, np.clip(dist, 0, ext - 1)], 0.0)
        o = attention(q, K, V, rel, sinks, 1 / math.sqrt(D)).reshape(H * D)
        o = o / (1 + np.exp(-(W(a + "gate_attn.weight") @ hq)))
        return W(a + "wo_ud.weight") @ o

    def moe(self, l, f):
        c = self.c
        p = layer_prefix(l) + "mlp.gate."
        ids, wt = route(self.w(p + "weight") @ f, self.ck.get(p + "bias").astype(np.float64), c.top, c.route_scale)
        out = np.zeros(c.hidden, np.float32)
        for e, w in zip(ids, wt):
            g, u, d = self.expert(l, e)
            out += w * (d @ softcap_swiglu(g @ f, u @ f, c.gate_cap, c.up_cap))
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--ids", required=True, help="token ids (a JSON list)")
    ap.add_argument("--out", help="write every position's logits (float32) here")
    ap.add_argument("--hidden", help="write every position's layer outputs (float32) here")
    a = ap.parse_args(argv)
    m = Model(a.dir)
    ids = json.loads(Path(a.ids).read_text())
    rows, hidden = [], []
    for t in ids:
        trace = []
        rows.append(m.step(int(t), trace))
        hidden.append(np.stack(trace))
    if a.out:
        np.stack(rows).astype(np.float32).tofile(a.out)
    if a.hidden:
        np.stack(hidden, 1).astype(np.float32).tofile(a.hidden)  # (runs, seq, hidden)
    top = np.argsort(-rows[-1])[:5]
    print("next:", [(int(i), round(float(rows[-1][i]), 2)) for i in top])
    return 0


if __name__ == "__main__":
    sys.exit(main())
