"""float32 reference of Qwen4-MoE's text model (qwen4_moe: Qwen4-35B-A3B) in numpy, from
transformers' modeling_qwen4_moe.py as internal/llm/qwen4's float64 test reference writes it
(build_test.go), a layer's weights read from the checkpoint as it runs (the safetensors mapped),
and a small checkpoint of the real shapes with random weights to export and check against.

The n-gram embedding's rows are read from the table bonsaiai maps (ngram.safetensors, 4 bit MXFP4
rows: bonsaiai-dev ngram writes it), dequantized: the values the device is given.

    PY=~/IRON/ironenv/bin/python   # numpy and ml_dtypes
    # a checkpoint of LAYERS layers of the real shapes, random weights, a small n-gram table
    $PY tools/ref/ref_qwen4.py synth OUT --layers 4
    go run ./cmd/bonsaiai-dev ngram -o OUT/ngram.safetensors OUT
    # the logits after a prompt and after greedy steps, as iron_export_lm.py's check/ (ironlm DIR)
    $PY tools/ref/ref_qwen4.py check CHECKPOINT EXPORT [--ngram FILE] [--tokens N | --text T --tokenizer J] [--steps K]
"""

import argparse
import json
import os
import math
import struct
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
DTYPES = {"BF16": bfloat16, "F16": np.float16, "F32": np.float32, "I64": np.int64, "U8": np.uint8}


class Safetensors:
    """The tensors of a checkpoint (one file or an index's shards), mapped, as float32 on read."""

    def __init__(self, path: Path):
        path = Path(path)
        index = path / "model.safetensors.index.json" if path.is_dir() else None
        if index is not None and index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            files = [path / f for f in files if (path / f).exists()]
        elif path.is_dir():
            files = [path / "model.safetensors"]
        else:
            files = [path]
        self.tensors = {}
        for f in files:
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            base = 8 + n
            for name, t in header.items():
                self.tensors[name] = (f, base + t["data_offsets"][0], DTYPES[t["dtype"]], tuple(t["shape"]))

    def __contains__(self, name):
        return name in self.tensors

    def raw(self, name):
        f, off, dt, shape = self.tensors[name]
        return np.memmap(f, dtype=dt, mode="r", offset=off, shape=shape)

    def get(self, name) -> np.ndarray:
        return np.asarray(self.raw(name), np.float32)


def qdq(w: np.ndarray, fmt: str) -> np.ndarray:
    """w (n, k) through tools/amd/iron_q4's fmt and back (its rows padded to whole blocks of 64):
    the weights an export with --q4 runs on."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "amd"))
    import iron_q4  # noqa: PLC0415

    n, k = w.shape
    pad = np.zeros((-(-n // 64) * 64, k), np.float32)
    pad[:n] = w
    q = iron_q4.quantize_fmt(pad, fmt)
    return iron_q4.dequantize_fmt(q, pad.shape[0], k, fmt)[:n]


# What an export with --q4 (model-recipes.yaml's) holds in which format, by the end of a tensor's
# name; the router, the norms, the embeddings and the rest stay as they are (bf16).
QUANT = {
    "experts.gate_up_proj": "q4", "experts.down_proj": "q4", "lm_head.weight": "q4",
    "shared_expert.gate_proj.weight": "q4", "shared_expert.up_proj.weight": "q4",
    "shared_expert.down_proj.weight": "q4",
    "in_proj_qkv.weight": "q8", "in_proj_z.weight": "q8", "in_proj_a.weight": "q8", "in_proj_b.weight": "q8",
    "q_proj.weight": "q8", "k_proj.weight": "q8", "v_proj.weight": "q8", "o_proj.weight": "q8",
    "input_mix_weight_down.weight": "q8", "input_mix_weight_up.weight": "q8",
    "block_inject_weight.weight": "q8", "key_proj.weight": "q8", "value_proj.weight": "q8",
    "index_qk_proj.weight": "q8",
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


class NGram:
    """internal/llm/qwen4's NGram: a token's rows of the table from it and the tokens before it."""

    def __init__(self, c: dict, table: Path):
        M64 = (1 << 64) - 1
        gamma, m1, m2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB

        def splitmix(v):
            v = (v + gamma) & M64
            v = ((v ^ (v >> 30)) * m1) & M64
            v = ((v ^ (v >> 27)) * m2) & M64
            return v ^ (v >> 31)

        self.size = c.get("ngram_size", 3)
        self.per_n = c.get("heads_per_ngram", 8)
        eos = c.get("eos_token_id")
        self.eos = eos[0] if isinstance(eos, list) else eos
        mult_max = ((1 << 63) - 1) // max(c["vocab_size"], 1)
        half = max(1, mult_max // 2)
        seed = c.get("seed", 1234)
        self.mult = []
        for i in range(self.size):
            v = (seed + (gamma * (i + 1))) & M64
            self.mult.append(2 * (splitmix(v) % half) + 1)
        heads = (self.size - 1) * self.per_n
        p, self.sizes, self.offsets, total = c.get("ngram_vocab_size_base", 20_000_000) - 1, [], [], 0
        for _ in range(heads):
            p += 1
            while not _prime(p):
                p += 1
            self.sizes.append(p)
            self.offsets.append(total)
            total += p
        div = c.get("make_ngram_vocab_size_divisible_by", 128)
        self.table_rows = -(-total // div) * div
        st = Safetensors(table)
        for name, want in (("ngram.multipliers", self.mult), ("ngram.sizes", self.sizes), ("ngram.offsets", self.offsets)):
            got = [int(v) for v in np.asarray(st.raw(name))]
            if got != want:
                raise SystemExit(f"{table}: {name} is {got}, the config's {want}")
        self.rows = st.raw("ngram.rows")
        self.dim = c.get("ple_embed_dim") or c["hidden_size"]
        self.head_dim = self.dim // heads

    def row_ids(self, history: list[int]) -> list[int]:
        """The table's rows of the last token of history (NGram.Rows)."""
        def i64(x):
            return ((x + (1 << 63)) % (1 << 64)) - (1 << 63)

        n = len(history)
        shifted = [history[-1]]
        ended = False
        for s in range(1, self.size):
            j = n - 1 - s
            t = history[j] if j >= 0 else self.eos
            if ended:
                t = self.eos
            ended = ended or t == self.eos
            shifted.append(t)
        out, h = [], 0
        for k in range(2, self.size + 1):
            mixed = i64(shifted[0] * self.mult[0])
            for j in range(1, k):
                mixed ^= i64(shifted[j] * self.mult[j])
            for _ in range(self.per_n):
                out.append(mixed % self.sizes[h] + self.offsets[h])
                h += 1
        return out

    def embed(self, history: list[int]) -> np.ndarray:
        """The token's embedding (dim), its rows dequantized from MXFP4."""
        out = []
        nb = self.head_dim // 32
        for r in self.row_ids(history):
            row = np.asarray(self.rows[r])
            vals, scales = row[: nb * 16].reshape(nb, 16), row[nb * 16 :]
            v = np.stack([FP4[vals & 15], FP4[vals >> 4]], -1).reshape(nb, 32)
            out.append((v * np.exp2(scales.astype(np.float32) - 127)[:, None]).reshape(-1))
        return np.concatenate(out)


def _prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


class Qwen4:
    """The text model's forward over a whole sequence (no cache: the reference reads each prefix)."""

    def __init__(self, ckpt: Path, ngram: Path, quant: bool = False, experts_fmt: dict | None = None):
        self.quant, self.cache = quant, {}
        self.experts_fmt = experts_fmt or {}  # by layer: the experts' format (q4, q2k, q3k), q4 past it
        self.w = Safetensors(ckpt)
        cfg = json.loads((Path(ckpt) / "config.json").read_text())
        self.c = cfg.get("text_config", cfg)
        self.p = "model.language_model." if "text_config" in cfg else "model."
        c = self.c
        self.N, self.D = c["hc_count"], c["hidden_size"]
        self.eps = c.get("rms_norm_eps", 1e-6)
        self.ngram = NGram(c, ngram) if c.get("ple_layer_ids") else None
        self.ple_layer = c["ple_layer_ids"][0] - 1 if c.get("ple_layer_ids") else -1
        self.gate_act = sigmoid if c.get("output_gate_type", "silu") == "sigmoid" else silu

    def g(self, name):
        w = self.w.get(name)
        if not self.quant:
            return w
        for end, fmt in QUANT.items():
            if name.endswith(end) and w.ndim == 2:
                if name.endswith("block_inject_weight.weight"):  # its rows / N, padded, ride after down's
                    return qdq(w / self.N, fmt) * self.N
                if name.endswith("input_mix_weight_down.weight"):
                    return qdq(w / self.N, fmt) * self.N
                return qdq(w, fmt)
        return w

    def expert(self, name, e):
        if name not in self.w and name + "_blocks" in self.w:  # the release's MXFP4 (blocks of 32, E8M0 scales)
            blk = np.asarray(self.w.raw(name + "_blocks")[e])
            sc = np.asarray(self.w.raw(name + "_scales")[e]).astype(np.float32)
            v = np.stack([FP4[blk & 15], FP4[blk >> 4]], -1).reshape(*blk.shape[:-1], 32)
            w = (v * np.exp2(sc - 127)[..., None]).reshape(blk.shape[0], -1)
            if name.endswith("gate_up_proj"):  # bonsaiai's derived checkpoint: the gate the even rows, the up the odd
                w = np.concatenate([w[0::2], w[1::2]])
        else:
            w = np.asarray(self.w.raw(name)[e], np.float32)
        if not self.quant:
            return w
        key = (name, e)
        if key not in self.cache:
            layer = int(name.split(".layers.")[1].split(".")[0]) if ".layers." in name else -1
            self.cache[key] = qdq(w, self.experts_fmt.get(layer, "q4"))
        return self.cache[key]

    def group_rms(self, x, name):
        w = 1 + self.g(name)
        T = x.shape[0]
        v = x.reshape(T, self.N, self.D)
        y = v / np.sqrt((v * v).mean(-1, keepdims=True) + self.eps)
        return y.reshape(T, -1) * w

    def hyper(self, h, p, combine):
        hn = self.group_rms(h, p + "hc_norm.weight")
        a = silu(hn @ self.g(p + "input_mix_weight_down.weight").T / self.N)
        u = sigmoid(a @ self.g(p + "input_mix_weight_up.weight").T)
        mixed = (u * hn).reshape(h.shape[0], self.N, self.D).mean(1)
        inj = None
        if combine:
            inj = 2 * sigmoid(hn @ self.g(p + "block_inject_weight.weight").T / self.N)
        return mixed, inj

    def inject(self, h, inj, o):
        T = h.shape[0]
        return h + (inj[:, :, None] * o[:, None, :]).reshape(T, -1)

    def ple(self, h, ids, p):
        T, N, D = h.shape[0], self.N, self.D
        e = np.stack([self.ngram.embed(ids[: t + 1]) for t in range(T)])
        key = self.group_rms(e @ self.g(p + "key_proj.weight").T, p + "norm_key.weight")
        val = e @ self.g(p + "value_proj.weight").T
        q = self.group_rms(h, p + "norm_query.weight")
        s = (key * q).reshape(T, N, D).sum(-1) / math.sqrt(D)
        s = np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))
        gv = (sigmoid(s)[:, :, None] * val[:, None, :]).reshape(T, -1)
        normed = self.group_rms(gv, p + "norm_conv.weight")
        cw = self.g(p + "conv1d.weight")[:, 0, :]  # (channels, K)
        K, dil = cw.shape[1], self.c.get("ngram_size", 3)
        conv = np.zeros_like(normed)
        for j in range(K):
            back = (K - 1 - j) * dil
            if back < T:
                conv[back:] += cw[:, j] * normed[: T - back]
        return h + gv + silu(conv)

    def gdn(self, x, p):
        c = self.c
        T = x.shape[0]
        HK, HV, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        qkv = x @ self.g(p + "in_proj_qkv.weight").T
        cw = self.g(p + "conv1d.weight")[:, 0, :]
        K = cw.shape[1]
        conv = np.zeros_like(qkv)
        for j in range(K):
            back = K - 1 - j
            if back < T:
                conv[back:] += cw[:, j] * qkv[: T - back]
        qkv = silu(conv)
        q = qkv[:, : HK * dk].reshape(T, HK, dk)
        k = qkv[:, HK * dk : 2 * HK * dk].reshape(T, HK, dk)
        v = qkv[:, 2 * HK * dk :].reshape(T, HV, dv)
        z = x @ self.g(p + "in_proj_z.weight").T
        b = x @ self.g(p + "in_proj_b.weight").T
        a = x @ self.g(p + "in_proj_a.weight").T
        beta = sigmoid(b)
        gl = -np.exp(self.g(p + "A_log")) * softplus(a + self.g(p + "dt_bias"))
        r = HV // HK
        q = np.repeat(q, r, axis=1)
        k = np.repeat(k, r, axis=1)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / math.sqrt(dk)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        S = np.zeros((HV, dk, dv), np.float32)
        o = np.zeros((T, HV, dv), np.float32)
        for t in range(T):
            S = S * np.exp(gl[t])[:, None, None]
            mem = np.einsum("hk,hkv->hv", k[t], S)
            delta = (v[t] - mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            o[t] = np.einsum("hk,hkv->hv", q[t], S)
        o = o / np.sqrt((o * o).mean(-1, keepdims=True) + self.eps)
        o = o * self.gate_act(z.reshape(T, HV, dv))
        w = self.w.get(p + "out_proj.weight") * np.tile(self.w.get(p + "norm.weight"), HV)
        if self.quant:  # the export's out_proj holds the norm's weight (iron_qwen35's fold)
            w = qdq(w, "q8")
        return o.reshape(T, -1) @ w.T

    def attention(self, x, p):
        c = self.c
        T = x.shape[0]
        H, G, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rp = c.get("rope_parameters", {})
        rot = int(hd * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        theta = rp.get("rope_theta", c.get("rope_theta"))
        qg = (x @ self.g(p + "q_proj.weight").T).reshape(T, H, 2 * hd)
        q, gate = qg[:, :, :hd], qg[:, :, hd:]
        k = (x @ self.g(p + "k_proj.weight").T).reshape(T, G, hd)
        v = (x @ self.g(p + "v_proj.weight").T).reshape(T, G, hd)

        def rms(t, name):
            return t / np.sqrt((t * t).mean(-1, keepdims=True) + self.eps) * (1 + self.g(name))

        q, k = rms(q, p + "q_norm.weight"), rms(k, p + "k_norm.weight")
        inv = 1.0 / theta ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
        ang = np.arange(T)[:, None] * inv[None, :]
        cos = np.concatenate([np.cos(ang), np.cos(ang)], -1).astype(np.float32)[:, None, :]
        sin = np.concatenate([np.sin(ang), np.sin(ang)], -1).astype(np.float32)[:, None, :]

        def rope(t, cos=cos, sin=sin):
            r, rest = t[..., :rot], t[..., rot:]
            half = rot // 2
            rh = np.concatenate([-r[..., half:], r[..., :half]], -1)
            return np.concatenate([r * cos + rh * sin, rest], -1)

        q, k = rope(q), rope(k)
        k = np.repeat(k, H // G, axis=1)
        v = np.repeat(v, H // G, axis=1)
        s = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
        s = s + self.qsa_mask(x, p, rms, rope, cos, sin)[None]
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, v) * sigmoid(gate)
        return o.reshape(T, -1) @ self.g(p + "o_proj.weight").T

    def qsa_mask(self, x, p, rms, rope, cos, sin):
        """The sparse attention's additive mask (T, T) (Qwen4MoeTextQSAIndexer, select_compression_
        indices): each row's best indexer_budget / indexer_compress_ratio complete groups (a stable
        sort's, ties to the lower group) and the unfinished group up to it; the causal mask where
        every complete group is chosen, or where the checkpoint has no indexer."""
        c = self.c
        T = x.shape[0]
        causal = np.triu(np.full((T, T), -np.inf, np.float32), 1)
        ind = p + "indexer."
        if ind + "index_qk_proj.weight" not in self.w:
            return causal
        IH, ID = c["indexer_n_heads"], c["indexer_head_dim"]
        C, B = c.get("indexer_compress_ratio", 4), c.get("indexer_budget", 2048)
        qk = x @ self.g(ind + "index_qk_proj.weight").T
        iq = rope(rms(qk[:, : IH * ID].reshape(T, IH, ID), ind + "q_layernorm.weight"))
        ik = qk[:, IH * ID :]
        n = T // C
        kg = rms(ik[: n * C].reshape(n, C, ID).mean(1), ind + "k_layernorm.weight")
        kg = rope(kg, cos[::C][:n, 0], sin[::C][:n, 0])
        scores = np.maximum(np.einsum("thd,gd->thg", iq, kg), 0).sum(1) / math.sqrt(ID)
        mask = np.full((T, T), -np.inf, np.float32)
        for t in range(T):
            cg = (t + 1) // C
            if cg <= B // C:
                mask[t, : t + 1] = 0
                continue
            best = np.argsort(-scores[t, :cg], kind="stable")[: B // C]
            for g in best:
                mask[t, g * C : g * C + C] = 0
            mask[t, cg * C : t + 1] = 0
        return mask

    def moe(self, f, p):
        c = self.c
        logits = f @ self.g(p + "gate.weight").T
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind="stable")[:, : c["num_experts_per_tok"]]
        I = c["moe_intermediate_size"]
        out = np.zeros_like(f)
        for t in range(f.shape[0]):
            w = pr[t, top[t]]
            w = w / w.sum()
            for e, we in zip(top[t], w):
                m = self.expert(p + "experts.gate_up_proj", e) @ f[t]
                y = self.expert(p + "experts.down_proj", e) @ (silu(m[:I]) * m[I:])
                out[t] += we * y
        sh = silu(f @ self.g(p + "shared_expert.gate_proj.weight").T) * (f @ self.g(p + "shared_expert.up_proj.weight").T)
        sh = sh @ self.g(p + "shared_expert.down_proj.weight").T
        return out + sh * sigmoid(f @ self.g(p + "shared_expert_gate.weight").T)

    def logits(self, ids: list[int], log=False) -> np.ndarray:
        """The logits after every token of ids, (T, vocab)."""
        c, P = self.c, self.p
        x = self.w.get(P + "embed_tokens.weight") if False else np.asarray(self.w.raw(P + "embed_tokens.weight")[ids], np.float32)
        h = np.tile(x, (1, self.N))
        for l in range(c["num_hidden_layers"]):
            lp = f"{P}layers.{l}."
            if l == self.ple_layer:
                h = self.ple(h, ids, lp + "ple.")
            mixed, inj = self.hyper(h, lp + "attn_hyper_connection.", True)
            if c["layer_types"][l] == "linear_attention":
                o = self.gdn(mixed, lp + "linear_attn.")
            else:
                o = self.attention(mixed, lp + "self_attn.")
            h = self.inject(h, inj, o)
            f, inj2 = self.hyper(h, lp + "mlp_hyper_connection.", True)
            mo = self.moe(f, lp + "mlp.")
            h = self.inject(h, inj2, mo)
            if os.environ.get("REF_DUMP"):  # the last row's intermediates (bonsaiai's flmdec trace)
                with open(os.environ["REF_DUMP"], "ab") as fh:
                    for v in (mixed, inj, o, f, inj2, mo, h):
                        np.asarray(v[-1], np.float32).tofile(fh)
            if log:
                print(f"layer {l}: |h| max {np.abs(h[-1]).max():.4g}", file=sys.stderr)
        mixed, _ = self.hyper(h, P + "hyper_connection_mixer.", False)
        head = "lm_head.weight" if "lm_head.weight" in self.w else P + "embed_tokens.weight"
        return mixed @ self.g(head).T


def check(a) -> None:
    plan = {}
    if a.experts_format:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "amd"))
        cfg = json.loads((Path(a.checkpoint) / "config.json").read_text())
        from iron_qwen35 import parse_experts_format  # noqa: PLC0415

        plan = parse_experts_format(a.experts_format, cfg.get("text_config", cfg)["num_hidden_layers"])
    m = Qwen4(Path(a.checkpoint), Path(a.ngram or Path(a.checkpoint) / "ngram.safetensors"), a.quant, plan)
    if a.text:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "amd"))
        from tokenizers import Tokenizer  # noqa: PLC0415

        tokens = Tokenizer.from_file(a.tokenizer).encode(a.text).ids[: a.tokens]
    else:
        rng = np.random.default_rng(a.seed)
        tokens = [int(t) for t in rng.integers(0, m.c["vocab_size"], a.tokens)]
    d = Path(a.export) / a.out
    d.mkdir(parents=True, exist_ok=True)
    history, calls = list(tokens), []
    for k in range(a.steps + 1):
        logits = m.logits(history, log=a.verbose and k == 0)[-1].astype(np.float32)
        fn = f"logits_{k}.bin"
        logits.tofile(d / fn)
        top = int(np.argmax(logits))
        calls.append(dict(tokens=len(history), logits=fn, top=top))
        srt = np.sort(logits)
        print(f"call {k}: {len(history)} tokens, top {top} ({srt[-1]:.3f}, next {srt[-2]:.3f})", file=sys.stderr)
        history.append(top)
    (d / "check.json").write_text(json.dumps(dict(prompt=tokens, calls=calls)) + "\n")


def synth(a) -> None:
    """A checkpoint of the real config's shapes, a.layers layers (three Gated DeltaNet, then
    attention), random weights of unit-variance outputs, a small n-gram table in a.shards shards."""
    real = json.loads(Path(a.config).read_text())
    t = dict(real["text_config"])
    L = a.layers
    t["num_hidden_layers"] = L
    t["layer_types"] = [("full_attention" if (i + 1) % 4 == 0 else "linear_attention") for i in range(L)]
    t["ngram_vocab_size_base"] = a.ngram_base
    t["make_ngram_vocab_size_divisible_by"] = 512
    t["split_ngram_parts"] = a.shards
    if a.indexer_budget:  # a budget of a few groups: a short prompt runs the sparse attention
        t["indexer_budget"] = a.indexer_budget
    cfg = {k: v for k, v in real.items() if k != "vision_config"}
    cfg["text_config"] = t
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    rng = np.random.default_rng(a.seed)
    D, N, R = t["hidden_size"], t["hc_count"], t["hc_lowrank"]
    V, H, G, hd = t["vocab_size"], t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    HK, HV, dk, dv = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
    E, I, S, P = t["num_experts"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"], t["ple_embed_dim"]
    pre = "model.language_model."
    tensors = {}

    def lin(out_f, in_f, gain=1.0):
        return (rng.standard_normal((out_f, in_f), np.float32) * (gain / math.sqrt(in_f))).astype(bfloat16)

    def vec(n, s=0.1):
        return (rng.standard_normal(n, np.float32) * s).astype(bfloat16)

    def hyper(p, combine):
        tensors[p + "hc_norm.weight"] = vec(N * D)
        tensors[p + "input_mix_weight_down.weight"] = lin(R, N * D, 2.0)
        tensors[p + "input_mix_weight_up.weight"] = lin(N * D, R, 2.0)
        if combine:
            tensors[p + "block_inject_weight.weight"] = lin(N, N * D, 2.0)

    tensors[pre + "embed_tokens.weight"] = (rng.standard_normal((V, D), np.float32)).astype(bfloat16)
    tensors["lm_head.weight"] = lin(V, D, 4.0)
    hyper(pre + "hyper_connection_mixer.", False)
    ngram_layer = t["ple_layer_ids"][0] - 1
    for l in range(L):
        p = f"{pre}layers.{l}."
        hyper(p + "attn_hyper_connection.", True)
        hyper(p + "mlp_hyper_connection.", True)
        if t["layer_types"][l] == "linear_attention":
            a_ = p + "linear_attn."
            cd = 2 * HK * dk + HV * dv
            tensors[a_ + "in_proj_qkv.weight"] = lin(cd, D, 2.0)
            tensors[a_ + "in_proj_z.weight"] = lin(HV * dv, D)
            tensors[a_ + "in_proj_b.weight"] = lin(HV, D)
            tensors[a_ + "in_proj_a.weight"] = lin(HV, D)
            tensors[a_ + "conv1d.weight"] = (rng.standard_normal((cd, 1, 4), np.float32) * 0.5).astype(bfloat16)
            tensors[a_ + "dt_bias"] = vec(HV, 0.5)
            tensors[a_ + "A_log"] = np.log(rng.uniform(1, 16, HV)).astype(np.float32).astype(bfloat16)
            tensors[a_ + "norm.weight"] = (1 + rng.standard_normal(dv, np.float32) * 0.1).astype(bfloat16)
            tensors[a_ + "out_proj.weight"] = lin(D, HV * dv)
        else:
            a_ = p + "self_attn."
            tensors[a_ + "q_proj.weight"] = lin(2 * H * hd, D)
            tensors[a_ + "k_proj.weight"] = lin(G * hd, D)
            tensors[a_ + "v_proj.weight"] = lin(G * hd, D)
            tensors[a_ + "o_proj.weight"] = lin(D, H * hd)
            tensors[a_ + "q_norm.weight"] = vec(hd)
            tensors[a_ + "k_norm.weight"] = vec(hd)
            IH, ID = t["indexer_n_heads"], t["indexer_head_dim"]
            tensors[a_ + "indexer.index_qk_proj.weight"] = lin((IH + 1) * ID, D, 2.0)
            tensors[a_ + "indexer.q_layernorm.weight"] = vec(ID)
            tensors[a_ + "indexer.k_layernorm.weight"] = vec(ID)
        m = p + "mlp."
        tensors[m + "gate.weight"] = lin(E, D, 4.0)
        tensors[m + "experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, D), np.float32) / math.sqrt(D)).astype(bfloat16)
        tensors[m + "experts.down_proj"] = (rng.standard_normal((E, D, I), np.float32) / math.sqrt(I)).astype(bfloat16)
        tensors[m + "shared_expert.gate_proj.weight"] = lin(S, D)
        tensors[m + "shared_expert.up_proj.weight"] = lin(S, D)
        tensors[m + "shared_expert.down_proj.weight"] = lin(D, S)
        tensors[m + "shared_expert_gate.weight"] = lin(1, D)
        if l == ngram_layer:
            e = p + "ple."
            tensors[e + "key_proj.weight"] = lin(N * D, P)
            tensors[e + "value_proj.weight"] = lin(D, P)
            tensors[e + "norm_key.weight"] = vec(N * D)
            tensors[e + "norm_query.weight"] = vec(N * D)
            tensors[e + "norm_conv.weight"] = vec(N * D)
            tensors[e + "conv1d.weight"] = (rng.standard_normal((N * D, 1, t.get("ple_conv_kernel_size", 4)), np.float32) * 0.5).astype(bfloat16)
            # the table: rows of the config's heads, padded (NGram.table_rows), in a.shards shards
            heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
            total, pp = 0, a.ngram_base - 1
            for _ in range(heads):
                pp += 1
                while not _prime(pp):
                    pp += 1
                total += pp
            rows = -(-total // 512) * 512
            hd_ = P // heads
            per = rows // a.shards
            for s in range(a.shards):
                n = per if s < a.shards - 1 else rows - per * (a.shards - 1)
                tensors[f"{e}ple_embedding.ngram_embedding.shard_{s}.weight"] = (rng.standard_normal((n, hd_), np.float32)).astype(bfloat16)
    if a.mtp:  # the multi-token prediction layer (mtp.): a full attention layer with its MoE
        p = "mtp."
        tensors[p + "pre_fc_norm_embedding.weight"] = vec(D)
        tensors[p + "pre_fc_norm_hidden.weight"] = vec(N * D)
        tensors[p + "fc_embedding.weight"] = lin(D, D)
        tensors[p + "fc_hidden.weight"] = lin(D, D)
        hyper(p + "hyper_connection_mixer.", False)
        q = p + "layers.0."
        hyper(q + "attn_hyper_connection.", True)
        hyper(q + "mlp_hyper_connection.", True)
        a_ = q + "self_attn."
        tensors[a_ + "q_proj.weight"] = lin(2 * H * hd, D)
        tensors[a_ + "k_proj.weight"] = lin(G * hd, D)
        tensors[a_ + "v_proj.weight"] = lin(G * hd, D)
        tensors[a_ + "o_proj.weight"] = lin(D, H * hd)
        tensors[a_ + "q_norm.weight"] = vec(hd)
        tensors[a_ + "k_norm.weight"] = vec(hd)
        m = q + "mlp."
        tensors[m + "gate.weight"] = lin(E, D, 4.0)
        tensors[m + "experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, D), np.float32) / math.sqrt(D)).astype(bfloat16)
        tensors[m + "experts.down_proj"] = (rng.standard_normal((E, D, I), np.float32) / math.sqrt(I)).astype(bfloat16)
        tensors[m + "shared_expert.gate_proj.weight"] = lin(S, D)
        tensors[m + "shared_expert.up_proj.weight"] = lin(S, D)
        tensors[m + "shared_expert.down_proj.weight"] = lin(D, S)
        tensors[m + "shared_expert_gate.weight"] = lin(1, D)
    # one file a layer's names, as a sharded release
    files, weight_map = {}, {}
    for name, arr in tensors.items():
        key = "model-00000.safetensors"
        if ".layers." in name:
            key = f"model-{int(name.split('.layers.')[1].split('.')[0]) + 1:05d}.safetensors"
        files.setdefault(key, {})[name] = arr
        weight_map[name] = key
    for fn, ts in files.items():
        _write(out / fn, ts)
    (out / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=weight_map), indent=1) + "\n")
    print(f"{out}: {L} layers, {len(tensors)} tensors", file=sys.stderr)


def _write(path: Path, tensors: dict) -> None:
    names = {bfloat16: "BF16", np.float32: "F32", np.int64: "I64"}
    header, off = {}, 0
    for name, arr in tensors.items():
        dt = names[arr.dtype.type] if arr.dtype.type in names else "BF16"
        n = arr.nbytes
        header[name] = dict(dtype=dt, shape=list(arr.shape), data_offsets=[off, off + n])
        off += n
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for arr in tensors.values():
            f.write(np.ascontiguousarray(arr).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("out")
    s.add_argument("--config", default=str(Path.home() / ".cache/qwen4src/config.json"), help="the release's config.json")
    s.add_argument("--layers", type=int, default=4)
    s.add_argument("--ngram-base", type=int, default=1000)
    s.add_argument("--shards", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--mtp", action="store_true", help="with the multi-token prediction layer (mtp.)")
    s.add_argument("--indexer-budget", type=int, default=0,
                   help="the sparse attention's budget in tokens (indexer_budget; 0: the config's)")
    c = sub.add_parser("check")
    c.add_argument("checkpoint")
    c.add_argument("export")
    c.add_argument("--ngram", default=None)
    c.add_argument("--tokens", type=int, default=24)
    c.add_argument("--text", default="")
    c.add_argument("--tokenizer", default="")
    c.add_argument("--steps", type=int, default=3)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--verbose", action="store_true")
    c.add_argument("--experts-format", default="", help="with --quant: the experts' formats by layer (iron_qwen35's)")
    c.add_argument("--quant", action="store_true", help="the weights through the q4 and q8 formats an export with --q4 holds")
    c.add_argument("--out", default="check", help="the directory in EXPORT the check is written to")
    a = ap.parse_args()
    {"synth": synth, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
