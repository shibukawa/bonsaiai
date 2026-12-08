#!/usr/bin/env python3
"""MOSS-SoundEffect v2.0 (OpenMOSS-Team/MOSS-SoundEffect-v2.0, Apache-2.0) on IRON: the graphs
bonsaiai-audio generate -m sfx runs on AMD's NPU.

  python tools/amd/iron_moss_sfx.py ~/models/MOSS-SoundEffect-v2.0 ~/models/moss-soundeffect-v2.0.amd-npu2

writes into OUT a graph (iron_graph.py) for each of internal/sfx's programs, of the same inputs
and outputs (each graph's meta "program" gives the program's shapes, which iron.GraphProgram
pads):

  text/          Qwen3-1.7B's 28 layers over the prompt's 256 rows (causal, the host's embedding
                 rows in, the last hidden state before the final norm out): --text bf16 (sfx's
                 fp16) or q8 (sfx's lut8, sfx.TextFP16's layers 0..2, 26 and 27 in bf16)
  dit-context/   the text embedder over the 512 rows of the text encoder's output
  dit-blocks-N/  the DiT's blocks N..N+4 (sfx.DitGroup) over the 1500 latent frames padded to
                 1536: x (the latents for the first group, else the residual stream divided by
                 sfx.DitScale), ctx (the context), mod (the step's modulation rows, flat); the
                 last group's head gives the velocity
  dit-textkv/, dit-pair-N/ (--cfg-pair) the text's keys and values of every block, and the
                 groups on both branches of the guidance at once over 1500 frames;
                 dit-pair-fF-N/ the same over F frames (--frames 1500 F: sfx.Lengths, a longer
                 sound's window), on dit-pair-N's weights (iron_dit.share_banks)
  dac-N/         the DAC decoder's stages (iron_moss_dac.py)
  model.json

The DiT follows internal/sfx's programs (WanAudioModel): the residual stream divided by 4 (the
patch embedding's and the cross-attention's outputs scaled, the gates already in mod), the
queries' and keys' RMS norm over all 1536 features, RoPE on Wan's interleaved pairs (IRON's
RoPE without two_halves), the cross-attention over all 512 text rows. bf16 needs none of the fp16
programs' rescaling (maxScaled). Its GEMMs run at MEDIUM (bfp16, as Anima's DiT). The blocks' GELU
is the checkpoint's tanh form by iron_gelu.GELUEven (its argument in float32; IRON's tanh kernel's
bf16 terms were further from it than the exact GELU, docs/amd-npu-models.md 18.2): a block 43 ->
37 ms, a CFG step 2.7 -> 2.4 s, the first velocities 2.09 / 2.13 % off the PyTorch reference
against the exact GELU's 2.09 / 2.14 % (2026-12-06). The text embedder keeps the exact GELU. The DAC decoder's stages are iron_moss_dac.py's (its Snake by a float32 kernel: IRON has
no sin).

See docs/amd-npu-models.md.
"""

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Precision, Scratchpad
from iron.operators.mha import MHA
from iron.operators.rope import RoPE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iron_shared  # noqa: E402
import iron_dit  # noqa: E402
import iron_silu  # noqa: E402
from iron_shared import bf, command_boundary  # noqa: E402
from iron_graph import bind_device, export_graph, write_check  # noqa: E402

DIT_PREC = Precision.MEDIUM
# --profile: a command after each stage of a DiT block (for timing them with irongraph)
PROFILE = {"on": False}


def cut() -> None:
    if PROFILE["on"]:
        command_boundary()
TEXT_PREC = Precision.HIGHEST

# internal/sfx's shapes
DIM, LAYERS, HEADS, HEAD_DIM, FFN = 1536, 30, 12, 128, 8960
TEXT_DIM, TEXT_ROWS, FRAMES, LATENT = 2048, 512, 1500, 128
ROWS = 1536  # the frames padded to the GEMM's and the attention's
PROMPT_ROWS = 256
GROUP = 5
DIT_SCALE = 4.0
EPS = 1e-6
TEXT_FP16 = (0, 1, 2, 26, 27)  # sfx.TextFP16


def rows_of(frames: int) -> int:
    """The rows of frames padded to the GEMMs' and the attention's (ROWS for FRAMES)."""
    return -(-frames // 512) * 512


def pair_name(first: int, frames: int) -> str:
    """The pair group's graph from block first over frames (sfx's groupDir)."""
    return f"dit-pair-{first}" if frames == FRAMES else f"dit-pair-f{frames}-{first}"


def f32(x) -> np.ndarray:
    return np.array(x, np.float32)


def p(x):
    return iron.param(bf(x))


def rope_table(rows: int, head: int, theta: float) -> np.ndarray:
    """IRON's RoPE angles (rows, head), cos and sin interleaved, a row per position."""
    inv = theta ** (-np.arange(head // 2) * 2.0 / head)
    ang = np.arange(rows)[:, None] * inv[None, :]
    out = np.empty((rows, head), np.float32)
    out[:, 0::2], out[:, 1::2] = np.cos(ang), np.sin(ang)
    return out


def mod_rows(first: int, count: int) -> int:
    """sfx.ModRows."""
    return 6 * count + (2 if first + count == LAYERS else 0)


# --- the text encoder ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TextConfig:
    hidden: int = 2048
    layers: int = 28
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    mlp: int = 6144
    eps: float = 1e-6
    theta: float = 1e6
    split: int = 4  # layers a command runs

    @classmethod
    def of(cls, d: dict) -> "TextConfig":
        if d.get("model_type") != "qwen3":
            raise SystemExit(f"text_encoder: model_type {d.get('model_type')}: Qwen3's")
        return cls(hidden=d["hidden_size"], layers=d["num_hidden_layers"], heads=d["num_attention_heads"],
                   kv_heads=d["num_key_value_heads"], head_dim=d["head_dim"], mlp=d["intermediate_size"],
                   eps=d["rms_norm_eps"], theta=d["rope_theta"])


class TextLayer(iron.Graph):
    """A Qwen3 layer over the prompt's rows, its projections in iron_dit.TEXT_FMT."""

    def __init__(self, c: TextConfig, w, i: int, fmt: str):
        self.c = c
        iron_dit.TEXT_FMT["fmt"] = fmt
        q = f"model.layers.{i}."
        lin = lambda n: iron_dit.text_param(f32(w[q + n]))  # noqa: E731
        self.in_norm, self.post_norm = p(w[q + "input_layernorm.weight"]), p(w[q + "post_attention_layernorm.weight"])
        self.q, self.k, self.v, self.o = (lin(f"self_attn.{n}_proj.weight") for n in "qkvo")
        self.qn, self.kn = p(w[q + "self_attn.q_norm.weight"]), p(w[q + "self_attn.k_norm.weight"])
        self.gate, self.up, self.down = (lin(f"mlp.{n}_proj.weight") for n in ("gate", "up", "down"))

    def body(self, x, angles, pads):
        c = self.c
        L, H, G, D = PROMPT_ROWS, c.heads, c.kv_heads, c.head_dim
        tl = lambda y, wt: iron_dit.text_linear(y, wt, pads)  # noqa: E731
        h = F.rms_norm(x, (c.hidden,), self.in_norm, c.eps)
        q = F.rope(F.rms_norm(tl(h, self.q).reshape(L * H, D), (D,), self.qn, c.eps), angles)
        k = F.rope(F.rms_norm(tl(h, self.k).reshape(L * G, D), (D,), self.kn, c.eps), angles)
        v = tl(h, self.v)
        o = MHA.step(q.reshape(L, H, D), k.reshape(L, G, D), v.reshape(L, G, D), heads_interleaved=True,
                     kv_interleaved=True, causal=True, d=D, num_pipelines=4).reshape(L, H * D)
        x = x + tl(o, self.o)
        h = F.rms_norm(x, (c.hidden,), self.post_norm, c.eps)
        return x + tl(iron_silu.silu(tl(h, self.gate)) * tl(h, self.up), self.down)


class Text(iron.Graph):
    """The text encoder: ``x`` (256, hidden) the prompt's embedding rows (<|endoftext|>'s after
    it); output the last layer's hidden state (the host applies the final norm)."""

    def __init__(self, c: TextConfig, w, fmt: str):
        self.c = c
        self.layers = [TextLayer(c, w, i, "bf16" if fmt == "bf16" or i in TEXT_FP16 else fmt) for i in range(c.layers)]
        self.angles = p(rope_table(PROMPT_ROWS, c.head_dim, c.theta)[:, :].reshape(PROMPT_ROWS, c.head_dim))
        # the zero-padded inputs of q8's projections whose in-features are no multiple of 512
        self.pads = {k: iron.state((PROMPT_ROWS, k)) for k in {-(-n // 512) * 512 for n in (c.hidden, c.heads * c.head_dim, c.mlp)}
                     if k not in (c.hidden, c.heads * c.head_dim, c.mlp)}

    def body(self, x):
        for i, layer in enumerate(self.layers):
            if i and i % self.c.split == 0:
                command_boundary()
            x = layer(x, self.angles, self.pads)
        return x


def hf_rope_angles(rows: int, head: int, theta: float) -> np.ndarray:
    """IRON's RoPE angles for Hugging Face's rotate_half (two_halves): the pair i is (i, i + head
    / 2) at frequency theta^(-2i / head), cos and sin interleaved."""
    return rope_table(rows, head, theta)


# --- the DiT ------------------------------------------------------------------------------


class Context(iron.Graph):
    """The text embedder: ``ctx`` (512, 2048) to (512, 1536)."""

    def __init__(self, w):
        t = "condition_embedder.text_embedder."
        self.w1, self.b1 = p(w[t + "linear_1.weight"]), p(w[t + "linear_1.bias"])
        self.w2, self.b2 = p(w[t + "linear_2.weight"]), p(w[t + "linear_2.bias"])

    def body(self, ctx):
        h = F.gelu(F.linear(ctx, self.w1, self.b1, precision=DIT_PREC))
        return F.linear(h, self.w2, self.b2, precision=DIT_PREC)


class Block(iron.Graph):
    """A WanAudioModel block on the residual stream divided by DIT_SCALE."""

    def __init__(self, w, i: int):
        q = f"blocks.{i}."
        g = lambda n: f32(w[q + n])  # noqa: E731
        for a in ("attn1", "attn2"):
            for n in "qkv":
                setattr(self, f"{a}_{n}", p(g(f"{a}.to_{n}.weight")))
                setattr(self, f"{a}_{n}b", p(g(f"{a}.to_{n}.bias")))
            setattr(self, f"{a}_nq", p(g(f"{a}.norm_q.weight")))
            setattr(self, f"{a}_nk", p(g(f"{a}.norm_k.weight")))
        self.attn1_o, self.attn1_ob = p(g("attn1.to_out.0.weight")), p(g("attn1.to_out.0.bias"))
        # the cross-attention's output divided by DIT_SCALE, as the residual stream
        self.attn2_o, self.attn2_ob = p(g("attn2.to_out.0.weight") / DIT_SCALE), p(g("attn2.to_out.0.bias") / DIT_SCALE)
        self.n2, self.n2b = p(g("norm2.weight")), p(g("norm2.bias"))
        self.f1, self.f1b = p(g("ffn.net.0.proj.weight")), p(g("ffn.net.0.proj.bias"))
        self.f2, self.f2b = p(g("ffn.net.2.weight")), p(g("ffn.net.2.bias"))

    def body(self, x, ctx, m, angles, nk, nt, kv):
        R, H, D = ROWS, HEADS, HEAD_DIM
        lin = lambda y, wt, b: F.linear(y, wt, b, precision=DIT_PREC)  # noqa: E731
        # self-attention
        h = F.layer_norm(x, (DIM,), weight=m(1), eps=EPS) + m(0)
        q = F.rms_norm(lin(h, self.attn1_q, self.attn1_qb), (DIM,), self.attn1_nq, EPS)
        k = F.rms_norm(lin(h, self.attn1_k, self.attn1_kb), (DIM,), self.attn1_nk, EPS)
        q = RoPE.step(q.reshape(R * H, D), angles, two_halves=False).reshape(R, H, D)
        k = RoPE.step(k.reshape(R * H, D), angles, two_halves=False).reshape(R, H, D)
        v = lin(h, self.attn1_v, self.attn1_vb).reshape(R, H, D)
        cut()
        o = iron_shared.dit_attention(q, k[:nk], v[:nk]).reshape(R, DIM)
        cut()
        x = x + lin(o, self.attn1_o, self.attn1_ob) * m(2)
        cut()
        # cross-attention over the text
        h = F.layer_norm(x, (DIM,), self.n2, self.n2b, eps=EPS)
        q = F.rms_norm(lin(h, self.attn2_q, self.attn2_qb), (DIM,), self.attn2_nq, EPS).reshape(R, H, D)
        # the text's keys and values in the first rows of states of the queries' rows (MHA's
        # keys are at least its queries), bounded by nt
        ks, vs = kv
        ks[0:TEXT_ROWS] = F.rms_norm(lin(ctx, self.attn2_k, self.attn2_kb), (DIM,), self.attn2_nk, EPS).reshape(TEXT_ROWS, H, D)
        vs[0:TEXT_ROWS] = lin(ctx, self.attn2_v, self.attn2_vb).reshape(TEXT_ROWS, H, D)
        cut()
        o = iron_shared.dit_attention(q, ks[:nt], vs[:nt]).reshape(R, DIM)
        cut()
        x = x + lin(o, self.attn2_o, self.attn2_ob)
        cut()
        # feed-forward
        h = F.layer_norm(x, (DIM,), weight=m(4), eps=EPS) + m(3)
        f = lin(h, self.f1, self.f1b)
        cut()
        f = dit_gelu(f)
        cut()
        f = lin(f, self.f2, self.f2b)
        cut()
        return x + f * m(5)


class PairBlock(Block):
    """Block on both branches of the guidance at once (``--cfg-pair``): x (2 ROWS, DIM), the
    conditional branch's rows first, the unconditional's from ROWS. The products of a row (the
    projections, the norms, the MLP) run on both branches' rows in one operator each; the
    attentions run on each branch's rows. The text's keys and values are states the host writes
    once a generation (TextKV's, sfx.DiT.SetTextKV), not products of every call."""

    def pair_body(self, x, m, angles, nk, nt, tkv, o2, R: int):
        """R: a branch's rows; angles: RoPE's of at least R positions (each branch's rows from 0)."""
        H, D = HEADS, HEAD_DIM
        R2 = 2 * R
        lin = lambda y, wt, b: F.linear(y, wt, b, precision=DIT_PREC)  # noqa: E731
        rope = lambda y: RoPE.step(y.reshape(R * H, D), angles[0:R], two_halves=False).reshape(R, H, D)  # noqa: E731
        h = F.layer_norm(x, (DIM,), weight=m(1), eps=EPS) + m(0)
        q = F.rms_norm(lin(h, self.attn1_q, self.attn1_qb), (DIM,), self.attn1_nq, EPS)
        k = F.rms_norm(lin(h, self.attn1_k, self.attn1_kb), (DIM,), self.attn1_nk, EPS)
        v = lin(h, self.attn1_v, self.attn1_vb).reshape(R2, H, D)
        cut()
        for b in range(2):
            qb, kb = rope(q[b * R : (b + 1) * R]), rope(k[b * R : (b + 1) * R])
            vb = v[b * R : (b + 1) * R]
            o2[b * R : (b + 1) * R] = iron_shared.dit_attention(qb, kb[:nk], vb[:nk])
        cut()
        x = x + lin(o2[0:R2].reshape(R2, DIM), self.attn1_o, self.attn1_ob) * m(2)
        cut()
        h = F.layer_norm(x, (DIM,), self.n2, self.n2b, eps=EPS)
        q = F.rms_norm(lin(h, self.attn2_q, self.attn2_qb), (DIM,), self.attn2_nq, EPS).reshape(R2, H, D)
        cut()
        for b in range(2):
            ks, vs = tkv[2 * b], tkv[2 * b + 1]
            o2[b * R : (b + 1) * R] = iron_shared.dit_attention(q[b * R : (b + 1) * R], ks[:nt], vs[:nt])
        cut()
        x = x + lin(o2[0:R2].reshape(R2, DIM), self.attn2_o, self.attn2_ob)
        cut()
        h = F.layer_norm(x, (DIM,), weight=m(4), eps=EPS) + m(3)
        f = lin(h, self.f1, self.f1b)
        cut()
        f = dit_gelu(f)
        cut()
        f = lin(f, self.f2, self.f2b)
        cut()
        return x + f * m(5)


class PairBlocks(iron.Graph):
    """Blocks first..first + count - 1 on both branches (PairBlock) over rows a branch: ``x``
    (2 rows, 128 or 1536), ``mod`` (ModRows x 1536,); per call ``nk`` and ``nt``. The text's keys
    and values of block j of the group are the states tk{j}c, tv{j}c (the conditional branch's)
    and tk{j}u, tv{j}u, their first TEXT_ROWS rows written by the host. Output the residual
    stream, or for the last group the velocities (2 rows, 128). RoPE's angles are a parameter of
    angle_rows positions (the export's longest window's rows): the groups of every length have
    the same parameters, so the longer windows' share the first's (iron_dit.share_banks)."""

    def __init__(self, w, first: int, count: int, rows: int = ROWS, angle_rows: int = ROWS):
        self.first, self.count, self.rows = first, count, rows
        self.blocks = [PairBlock(w, first + j) for j in range(count)]
        if first == 0:
            pe = f32(w["patch_embedding.weight"]).reshape(DIM, LATENT)
            self.pe, self.peb = p(pe / DIT_SCALE), p(f32(w["patch_embedding.bias"]) / DIT_SCALE)
        if first + count == LAYERS:
            self.po, self.pob = p(w["proj_out.weight"]), p(w["proj_out.bias"])
        self.angles = p(rope_table(angle_rows, HEAD_DIM, 10000.0))
        self.tkv = [tuple(iron.state((rows, HEADS, HEAD_DIM), name=f"t{kv}{j}{b}") for b in "cu" for kv in "kv")
                    for j in range(count)]
        self.o2 = iron.state((2 * rows, HEADS, HEAD_DIM))

    def body(self, x, mod, *, nk: Scratchpad[np.int32], nt: Scratchpad[np.int32]):
        E = DIM
        if self.first == 0:
            x = F.linear(x, self.pe, self.peb, precision=DIT_PREC)
        for j, b in enumerate(self.blocks):
            if j:
                command_boundary()
            x = b.pair_body(x, lambda k, j=j: mod[(6 * j + k) * E : (6 * j + k + 1) * E], self.angles, nk, nt,
                            self.tkv[j], self.o2, self.rows)
        if self.first + self.count == LAYERS:
            r = 6 * self.count
            h = F.layer_norm(x, (E,), weight=mod[(r + 1) * E : (r + 2) * E], eps=EPS) + mod[r * E : (r + 1) * E]
            x = F.linear(h, self.po, self.pob, precision=DIT_PREC)
        return x


class TextKV(iron.Graph):
    """The text's keys (RMS-normed) and values of every block for PairBlocks: ``ctx`` (512, 1536),
    a branch's context (Context's output); output (2 LAYERS x 512, 1536): block i's keys in rows
    1024 i.., its values in 1024 i + 512.. ."""

    def __init__(self, w):
        self.kv = []
        for i in range(LAYERS):
            q = f"blocks.{i}.attn2."
            g = lambda n: f32(w[q + n])  # noqa: E731
            self.kv.append((p(g("to_k.weight")), p(g("to_k.bias")), p(g("norm_k.weight")), p(g("to_v.weight")), p(g("to_v.bias"))))
        self.out = iron.state((2 * LAYERS * TEXT_ROWS, DIM))

    def body(self, ctx):
        T = TEXT_ROWS
        lin = lambda y, wt, b: F.linear(y, wt, b, precision=DIT_PREC)  # noqa: E731
        for i, (k, kb, nk, v, vb) in enumerate(self.kv):
            if i and i % 10 == 0:
                command_boundary()
            self.out[2 * i * T : (2 * i + 1) * T] = F.rms_norm(lin(ctx, k, kb), (DIM,), nk, EPS)
            self.out[(2 * i + 1) * T : (2 * i + 2) * T] = lin(ctx, v, vb)
        from iron.operators.copy import Copy

        return Copy.step(self.out[0 : 2 * LAYERS * T])


def dit_gelu(x):
    """The DiT MLP's GELU by GELU_FORM: "erf" (IRON's exact GELU) or "even" (iron_gelu.GELUEven,
    the tanh form with its argument in float32: the checkpoint's own GELU is the tanh form)."""
    if GELU_FORM[0] == "even":
        import iron_gelu

        return iron_gelu.gelu(x)
    return F.gelu(x)


GELU_FORM = ["even"]


class Blocks(iron.Graph):
    """Blocks first..first + count - 1 (sfx.Blocks): ``x`` (ROWS, 128 or 1536), ``ctx`` (512,
    1536), ``mod`` (ModRows x 1536,); per call ``nk``, the frames. Output the residual stream,
    or for the last group the velocity (ROWS, 128)."""

    def __init__(self, w, first: int, count: int):
        self.first, self.count = first, count
        self.blocks = [Block(w, first + j) for j in range(count)]
        if first == 0:
            pe = f32(w["patch_embedding.weight"]).reshape(DIM, LATENT)
            self.pe, self.peb = p(pe / DIT_SCALE), p(f32(w["patch_embedding.bias"]) / DIT_SCALE)
        if first + count == LAYERS:
            self.po, self.pob = p(w["proj_out.weight"]), p(w["proj_out.bias"])
        self.angles = p(rope_table(ROWS, HEAD_DIM, 10000.0))
        self.kv = (iron.state((ROWS, HEADS, HEAD_DIM)), iron.state((ROWS, HEADS, HEAD_DIM)))

    def body(self, x, ctx, mod, *, nk: Scratchpad[np.int32], nt: Scratchpad[np.int32]):
        E = DIM
        if self.first == 0:
            x = F.linear(x, self.pe, self.peb, precision=DIT_PREC)
        for j, b in enumerate(self.blocks):
            if j:
                command_boundary()
            x = b(x, ctx, lambda k, j=j: mod[(6 * j + k) * E : (6 * j + k + 1) * E], self.angles, nk, nt, self.kv)
        if self.first + self.count == LAYERS:
            r = 6 * self.count
            h = F.layer_norm(x, (E,), weight=mod[(r + 1) * E : (r + 2) * E], eps=EPS) + mod[r * E : (r + 1) * E]
            x = F.linear(h, self.po, self.pob, precision=DIT_PREC)
        return x


# --- the export -----------------------------------------------------------------------------


def write_safetensors(path: Path, tensors: dict) -> None:
    """tensors by name, each (array, "BF16" or "F32"), into a .safetensors file."""
    header, blobs, at = {}, [], 0
    for n, (x, dt) in tensors.items():
        b = (bf(x) if dt == "BF16" else np.ascontiguousarray(np.asarray(x, np.float32))).tobytes()
        header[n] = dict(dtype=dt, shape=list(np.shape(x)), data_offsets=[at, at + len(b)])
        blobs.append(b)
        at += len(b)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)
        for b in blobs:
            f.write(b)


def write_host(root: Path, out: Path, random: bool) -> None:
    """What internal/sfx's host reads besides the graphs: host/text.safetensors (the token
    embeddings and the final norm), host/timing.safetensors (sfx.HostTensors), the tokenizer and
    the text encoder's config."""
    import shutil

    d = out / "host"
    d.mkdir(exist_ok=True)
    tw = iron_dit.Checkpoint(root / "text_encoder", random=random)
    write_safetensors(d / "text.safetensors", {n: (tw[n], "BF16") for n in ("model.embed_tokens.weight", "model.norm.weight")})
    w = iron_dit.Checkpoint(root / "transformer", random=random)
    names = [n for n in w.index if n.startswith("condition_embedder.time_") or n.endswith("scale_shift_table")]
    write_safetensors(d / "timing.safetensors", {n: (w[n], "F32") for n in sorted(names)})
    # the tokenizer (made binary by the recipe's finish; internal/sfx reads no tokenizer_config.json)
    for f in ("tokenizer/tokenizer.json", "text_encoder/config.json"):
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / f, out / f)


def export_pair(w, a, rng) -> None:
    """dit-textkv, and dit-pair-N over each of a.frames (--cfg-pair): the first length's own
    weights, the others' on them (iron_dit.share_banks)."""
    t0 = time.time()
    g = TextKV(w)
    cg = g.compile(ctx=(TEXT_ROWS, DIM))
    meta = dict(program=dict(inputs=dict(ctx=dict(shape=[1, TEXT_ROWS, DIM])), output=[1, 2 * LAYERS * TEXT_ROWS, DIM]))
    m = export_graph(cg, a.out / "dit-textkv", "dit-textkv", meta)
    print(f"dit-textkv: compiled in {time.time() - t0:.0f} s", flush=True)
    if a.check:
        write_check(g, m, a.out / "dit-textkv", dict(ctx=bf(rng.standard_normal((TEXT_ROWS, DIM)) * 0.5)))
    angle_rows = max(rows_of(n) for n in a.frames)
    for frames in a.frames:
        R = rows_of(frames)
        for gi in range(a.groups):
            first = gi * GROUP
            t0 = time.time()
            g = PairBlocks(w, first, GROUP, R, angle_rows)
            width = LATENT if first == 0 else DIM
            out_w = LATENT if first + GROUP == LAYERS else DIM
            nm = mod_rows(first, GROUP)
            cg = g.compile(x=(2 * R, width), mod=(nm * DIM,))
            meta = dict(first=first, count=GROUP, pair=True, frames=frames, rows=R, values=dict(nk=frames, nt=TEXT_ROWS),
                        program=dict(inputs=dict(x=dict(shape=[1, 2 * R, width]), mod=dict(shape=[1, nm, DIM])),
                                     output=[1, 2 * R, out_w]))
            name = pair_name(first, frames)
            d = a.out / name
            m = export_graph(cg, d, name, meta)
            print(f"{name}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan'].splitlines()[0]}", flush=True)
            if frames != FRAMES:
                if not iron_dit.share_banks(m, d, a.out / pair_name(first, FRAMES)):
                    raise SystemExit(f"{name}: the weights are not {pair_name(first, FRAMES)}'s byte for byte")
                (d / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
                print(f"{name}: on {pair_name(first, FRAMES)}'s weights", flush=True)
            if a.check and gi == 0:
                x = np.zeros((2 * R, width), np.float32)
                x[:frames] = rng.standard_normal((frames, width))
                x[R : R + frames] = x[:frames]
                mod = rng.standard_normal((nm, DIM)).astype(np.float32) * 0.1
                for j in range(GROUP):
                    mod[6 * j + 1] += 1
                    mod[6 * j + 4] += 1
                write_check(g, m, d, dict(x=bf(x), mod=bf(mod.reshape(-1))), dict(nk=frames, nt=TEXT_ROWS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="the MOSS-SoundEffect repository (text_encoder/, transformer/, tokenizer/, vae/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--text", choices=["bf16", "q8"], default="bf16",
                    help="the text encoder's projections: bf16 (sfx's fp16) or q8 (sfx's lut8, its first three and last two layers bf16)")
    ap.add_argument("--only", nargs="*", default=["text", "dit", "dac", "host"])
    ap.add_argument("--groups", type=int, default=LAYERS // GROUP, help="the DiT's groups to export (fewer: a check)")
    ap.add_argument("--gelu", choices=["erf", "even"], default=GELU_FORM[0], help="the DiT MLP's GELU (dit_gelu)")
    ap.add_argument("--cfg-pair", action="store_true",
                    help="the DiT's groups on both branches of the guidance at once (dit-pair-N) and the text's keys and values once a generation (dit-textkv)")
    ap.add_argument("--frames", type=int, nargs="+", default=[FRAMES],
                    help="the windows of the pair groups (--cfg-pair): 1500 (30 s) first, then longer ones (3000: 60 s; sfx.Lengths)")
    ap.add_argument("--profile", action="store_true", help="a command after each stage of a DiT block (timing only)")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="npu2")
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args(argv)
    GELU_FORM[0] = a.gelu
    if a.frames[0] != FRAMES or len(set(a.frames)) != len(a.frames) or (len(a.frames) > 1 and not a.cfg_pair):
        ap.error(f"--frames: {FRAMES} first, each once; longer windows only with --cfg-pair")
    PROFILE["on"] = a.profile
    bind_device(a.device, a.cols)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    if "text" in a.only:
        t0 = time.time()
        tc = TextConfig.of(json.loads((a.root / "text_encoder" / "config.json").read_text()))
        tw = iron_dit.Checkpoint(a.root / "text_encoder", random=a.random)
        g = Text(tc, tw, a.text)
        cg = g.compile(x=(PROMPT_ROWS, tc.hidden))
        meta = dict(config=dataclasses.asdict(tc), format=a.text,
                    program=dict(inputs=dict(x=dict(shape=[1, PROMPT_ROWS, tc.hidden])), output=[1, PROMPT_ROWS, tc.hidden]))
        m = export_graph(cg, a.out / "text", "text", meta)
        print(f"text: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if a.check:
            x = rng.standard_normal((PROMPT_ROWS, tc.hidden)).astype(np.float32) * 0.02
            write_check(g, m, a.out / "text", dict(x=bf(x)))
    if "dit" in a.only:
        w = iron_dit.Checkpoint(a.root / "transformer", random=a.random)
        t0 = time.time()
        g = Context(w)
        cg = g.compile(ctx=(TEXT_ROWS, TEXT_DIM))
        meta = dict(program=dict(inputs=dict(ctx=dict(shape=[1, TEXT_ROWS, TEXT_DIM])), output=[1, TEXT_ROWS, DIM]))
        m = export_graph(cg, a.out / "dit-context", "dit-context", meta)
        print(f"dit-context: compiled in {time.time() - t0:.0f} s", flush=True)
        if a.check:
            write_check(g, m, a.out / "dit-context", dict(ctx=bf(rng.standard_normal((TEXT_ROWS, TEXT_DIM)) * 0.5)))
        if a.cfg_pair:
            export_pair(w, a, rng)
        for gi in range(0 if a.cfg_pair else a.groups):
            first = gi * GROUP
            t0 = time.time()
            g = Blocks(w, first, GROUP)
            width = LATENT if first == 0 else DIM
            out_w = LATENT if first + GROUP == LAYERS else DIM
            nm = mod_rows(first, GROUP)
            cg = g.compile(x=(ROWS, width), ctx=(TEXT_ROWS, DIM), mod=(nm * DIM,))
            meta = dict(first=first, count=GROUP, values=dict(nk=FRAMES, nt=TEXT_ROWS),
                        program=dict(inputs=dict(x=dict(shape=[1, FRAMES, width]), ctx=dict(shape=[1, TEXT_ROWS, DIM]),
                                                 mod=dict(shape=[1, nm, DIM])), output=[1, FRAMES, out_w]))
            name = f"dit-blocks-{first}"
            m = export_graph(cg, a.out / name, name, meta)
            print(f"{name}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan'].splitlines()[0]}", flush=True)
            if a.check and gi == 0:
                x = np.zeros((ROWS, width), np.float32)
                x[:FRAMES] = rng.standard_normal((FRAMES, width))
                ctx = rng.standard_normal((TEXT_ROWS, DIM)).astype(np.float32) * 0.5
                mod = rng.standard_normal((nm, DIM)).astype(np.float32) * 0.1
                for j in range(GROUP):
                    mod[6 * j + 1] += 1
                    mod[6 * j + 4] += 1
                write_check(g, m, a.out / name, dict(x=bf(x), ctx=bf(ctx), mod=bf(mod.reshape(-1))), dict(nk=FRAMES, nt=TEXT_ROWS))
    if "dac" in a.only:
        import iron_moss_dac

        iron_moss_dac.export(a.root / "vae" / "vae_128d_48k.pth", a.out, list(range(len(iron_moss_dac.RATES))), a.check)
    if "host" in a.only:
        t0 = time.time()
        write_host(a.root, a.out, a.random)
        print(f"host: {time.time() - t0:.0f} s", flush=True)
    (a.out / "model.json").write_text(json.dumps(dict(name=a.root.name, kind="moss-sfx", text=a.text,
                                                      groups=LAYERS // GROUP, group=GROUP, pair=a.cfg_pair,
                                                      frames=a.frames), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
