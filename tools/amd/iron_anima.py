#!/usr/bin/env python3
"""Anima (circlestone-labs/Anima) on IRON: the graphs cmd/bonsaiai-image runs on AMD's NPU.

An application of amd/IRON kept in bonsaiai (IRON has none for an image model). Anima is NVIDIA's
Cosmos-Predict2 2B DiT with Qwen3-0.6B as its text encoder, an LLM adapter from Qwen3's
hidden states to the T5-sized embeddings the DiT cross-attends to, and the Qwen-Image VAE
(Wan 2.1's, one frame). The graphs, each exported by iron_graph.py into a directory of its own:

  qwen3      Qwen3-0.6B over up to ``text`` prompt tokens (their embedding rows, which the host
             looks up), causal, its last hidden state after the final norm
  adapter    the LLM adapter: T5 token embeddings (looked up by the host) attend to themselves
             and to Qwen3's hidden states, six blocks, out_proj and RMS norm
  dit_in     the patch embedding of the latents (2 x 2 patches) and the timestep embedding
  dit_blocks ``group`` DiT blocks: one ELF, a bank image per group of the 28 blocks
  dit_out    the final adaLN and projection to the 2 x 2 x 16 velocity of each patch
  vae_*      the VAE decoder (iron_anima_vae.py)

The image size is fixed per export (the latents' grid, the RoPE table and the attention's
shape follow it). The host (internal/image/anima) does what is not a tensor computation: the
tokenizers, the embedding rows, the timestep's sinusoid, patching and unpatching, the
flow-matching Euler step and the PNG.

  python tools/amd/iron_anima.py ~/models/Anima OUT --size 1024 --dit FILE --text-encoder FILE

(--dit and --text-encoder: the files models.yaml and model-recipes.yaml name; none here, so that a
release of the model changes no file of tools/amd.)

See docs/amd-npu-models.md.
"""

import argparse
import dataclasses
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Precision, Scratchpad
from iron.operators.mha import MHA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iron_graph import bind_device, export_graph, write_check  # noqa: E402
import iron_headnorm  # noqa: E402
from iron_shared import (  # noqa: E402
    bf,
    command_boundary,
    dit_attention,
    DIT_FMT,
    half_rope_table,
    PREC,
    RandomWeights,
    Safetensors,
    VAE_CONV,
    VAE_PAD,
    vae_stages,
    VaeStage,
    variant_bank,
)

PREFIX = "model.diffusion_model."


def dit_prefix(path: Path) -> str:
    """The diffusion model's tensor-name prefix: model.diffusion_model. (Turbo, Aesthetic) or
    net. (anima-base-v1.0 and the previews); the names past it are the same."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        names = json.loads(f.read(n))
    return "net." if any(k.startswith("net.") for k in names) else PREFIX


def dit_weights(root: Path):
    path = root / "diffusion_models" / ARGS.dit
    return weights(path, dit_prefix(path))


def empty_cond(dit) -> np.ndarray:
    """The empty prompt's conditioning row (anima.EmptyCond in Go): diffusers runs an empty prompt
    as one masked Qwen3 token, so the adapter's cross-attention (no biases, a zero source) adds
    nothing and its self-attention over the one T5 row (</s>) is that row's value."""
    def rms(x, w):
        return x / np.sqrt(np.mean(x * x) + 1e-6) * w

    def lin(w, x, b=None):
        y = np.asarray(w, np.float64) @ x
        return y if b is None else y + np.asarray(b, np.float64)

    f = lambda n: np.asarray(dit[n], np.float64)  # noqa: E731
    x = f("llm_adapter.embed.weight")[1]
    i = 0
    while f"llm_adapter.blocks.{i}.norm_self_attn.weight" in dit:
        p = f"llm_adapter.blocks.{i}."
        h = rms(x, f(p + "norm_self_attn.weight"))
        x = x + lin(dit[p + "self_attn.o_proj.weight"], lin(dit[p + "self_attn.v_proj.weight"], h))
        h = lin(dit[p + "mlp.0.weight"], rms(x, f(p + "norm_mlp.weight")), dit[p + "mlp.0.bias"])
        h = 0.5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
        x = x + lin(dit[p + "mlp.2.weight"], h, dit[p + "mlp.2.bias"])
        i += 1
    x = lin(dit["llm_adapter.out_proj.weight"], x, dit["llm_adapter.out_proj.bias"])
    return rms(x, f("llm_adapter.norm.weight")).astype(np.float32)


def dit_param(w, fmt: str):
    """An iron.param of the DiT weight w in fmt (DitFormats)."""
    if fmt == "bf16":
        return iron.param(bf(w))
    import iron_q4

    return iron_q4.q_param(np.asarray(w, np.float32), fmt)


def weights(path: Path, prefix: str = "") -> Safetensors:
    return RandomWeights(path, prefix) if ARGS.random else Safetensors(path, prefix)


# --- shapes ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DitConfig:
    """The Cosmos-Predict2 2B DiT's shape (transformer/config.json) at one image size."""

    width: int = 1024
    height: int = 1024
    hidden: int = 2048
    heads: int = 16
    head_dim: int = 128
    layers: int = 28
    mlp: int = 8192
    text_dim: int = 1024
    text_tokens: int = 512  # the adapter pads its output to 512 rows (min_sequence_length)
    adaln_lora: int = 256
    latent_channels: int = 16
    patch: int = 2
    vae_scale: int = 8
    rope_scale: tuple = (1.0, 4.0, 4.0)
    group: int = 4  # blocks a dit_blocks call runs: about 1 s at 1024 x 1024, under amdxdna's 2 s

    def __post_init__(self):
        side = self.vae_scale * self.patch
        if self.width % side or self.height % side:
            raise ValueError(f"{self.width}x{self.height} is no whole {side}-pixel patches")
        if self.rows % 64:
            raise ValueError(f"{self.rows} rows: MHA takes whole 64-row blocks")
        if self.layers % self.group:
            raise ValueError(f"{self.layers} blocks are no whole groups of {self.group}")

    @property
    def grid(self) -> tuple[int, int]:
        """The patches down and across."""
        s = self.vae_scale * self.patch
        return self.height // s, self.width // s

    @property
    def tokens(self) -> int:
        gh, gw = self.grid
        return gh * gw

    @property
    def rows(self) -> int:
        """The DiT's graphs' rows: the patches, padded to whole rounds of the attention's 512
        (832 x 1248's 4056 patches run 4096 rows: the 1024 x 1024 picture's graphs). The pads'
        rows are zeros in, no key of the self-attention (nk), and not read out."""
        return self.tokens if self.tokens % 512 == 0 else -(-self.tokens // 512) * 512

    @property
    def patch_dim(self) -> int:
        """A patch's features in: 16 channels by 2 x 2 (the padding mask's channel is zero for a
        whole image, so its four columns of the embedding are left out)."""
        return self.latent_channels * self.patch * self.patch


def rope_table(c: DitConfig) -> np.ndarray:
    """CosmosRotaryPosEmbed's angles, ``(tokens, head_dim)``, cos and sin interleaved (IRON's RoPE).

    Pair ``i`` of a head (``x[i]`` with ``x[i + 64]``) turns by the frame (``dim_t = 44``: 22
    pairs, all at frame 0), then the row (21 pairs), then the column (21 pairs), each axis at
    its NTK-scaled theta.
    """
    D = c.head_dim
    dim_h = D // 6 * 2
    dim_w = dim_h
    dim_t = D - dim_h - dim_w
    h_theta = 10000.0 * c.rope_scale[1] ** (dim_h / (dim_h - 2))
    w_theta = 10000.0 * c.rope_scale[2] ** (dim_w / (dim_w - 2))
    t_theta = 10000.0 * c.rope_scale[0] ** (dim_t / (dim_t - 2))
    fh = 1.0 / h_theta ** (np.arange(0, dim_h, 2)[: dim_h // 2] / dim_h)
    fw = 1.0 / w_theta ** (np.arange(0, dim_w, 2)[: dim_w // 2] / dim_w)
    ft = 1.0 / t_theta ** (np.arange(0, dim_t, 2)[: dim_t // 2] / dim_t)
    gh, gw = c.grid
    rows = np.repeat(np.arange(gh), gw).astype(np.float64)
    cols = np.tile(np.arange(gw), gh).astype(np.float64)
    a = np.concatenate([np.zeros((gh * gw, ft.size)), rows[:, None] * fh, cols[:, None] * fw], axis=1)
    assert a.shape[1] == D // 2
    out = np.empty((gh * gw, D), np.float32)
    out[:, ::2] = np.cos(a)
    out[:, 1::2] = np.sin(a)
    return out


def angles_input(c: DitConfig) -> np.ndarray:
    """dit_blocks' ``angles`` (rows, head_dim): rope_table's, then the pads' (position 0: no turn).
    An input, not a weight, so that the pictures of one row count share one graph and banks."""
    out = np.zeros((c.rows, c.head_dim), np.float32)
    out[:, ::2] = 1
    out[: c.tokens] = rope_table(c)
    return out


# --- the DiT -----------------------------------------------------------------------------


class AdaLN(iron.Graph):
    """An ``adaln_modulation`` (SiLU, linear to the LoRA rank, linear out), its output plus ``temb``."""

    def __init__(self, c: DitConfig, outs: int):
        self.l1 = iron.param(c.adaln_lora, c.hidden)
        self.l2 = iron.param(outs * c.hidden, c.adaln_lora)
        self.E = c.hidden

    def load(self, w: Safetensors, path: str) -> None:
        self.l1 = iron.param(bf(w[f"{path}.1.weight"]))
        self.l2 = iron.param(bf(w[f"{path}.2.weight"]))

    def rows(self, act, temb, n: int) -> list:
        """The modulation's rows (shift, scale, gate...) of ``act`` = SiLU(embedded timestep)."""
        m = F.linear(act, self.l1, precision=PREC.dit)
        m = F.linear(m, self.l2, precision=PREC.dit) + temb[: n * self.E]
        return [m[i * self.E : (i + 1) * self.E] for i in range(n)]


def dit_gelu(x):
    """The DiT MLP's GELU by ``--dit-gelu``."""
    if DIT_FMT.gelu in ("erf", "tanh"):
        return F.gelu(x, approximate="none" if DIT_FMT.gelu == "erf" else "tanh")
    import iron_gelu

    return iron_gelu.gelu(x)


class DitBlock(iron.Graph):
    """A Cosmos-Predict2 block: adaLN-zero self-attention (RoPE), cross-attention, GELU MLP."""

    def __init__(self, c: DitConfig, scratch):
        E, T = c.hidden, c.text_dim
        self.c = c
        for name in ("self_attn", "cross_attn"):
            kv_in = E if name == "self_attn" else T
            setattr(self, name, _Attn(c, kv_in))
        self.mlp_1 = iron.param(c.mlp, E)
        self.mlp_2 = iron.param(E, c.mlp)
        self.ada = [AdaLN(c, 3) for _ in range(3)]
        self.scratch = scratch

    def load(self, w: Safetensors, i: int) -> None:
        p = f"blocks.{i}"
        self.self_attn.load(w, f"{p}.self_attn")
        self.cross_attn.load(w, f"{p}.cross_attn")
        self.mlp_1 = dit_param(w[f"{p}.mlp.layer1.weight"], DIT_FMT.mlp)
        self.mlp_2 = dit_param(w[f"{p}.mlp.layer2.weight"], DIT_FMT.mlp)
        for a, name in zip(self.ada, ("self_attn", "cross_attn", "mlp")):
            a.load(w, f"{p}.adaln_modulation_{name}")

    def body(self, x, act, temb, ctx, angles, one, nt=None, nk=None):
        c = self.c
        E = c.hidden
        n = x.shape[0]
        # self-attention: the keys bounded to the patches' (nk: the pads' rows past them)
        shift, scale, gate = self.ada[0].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        q, k, v = self.self_attn.qkv(h, h, n, n)
        q, k = F.rope(q, angles), F.rope(k, angles)
        H, D = c.heads, c.head_dim
        k, v = k.reshape(n, H, D), v.reshape(n, H, D)
        if nk is not None:
            k, v = k[:nk], v[:nk]
        o = dit_attention(q.reshape(n, H, D), k, v)
        x = x + self.self_attn.out(o.reshape(n, E)) * gate
        # cross-attention over the text. The rows past the prompt's nt are zeros (the host
        # zeroes them), so are their keys and values: "trim" attends the nt rows in one call and
        # counts the others' e^0 in the softmax. "chunks": IRON's MHA takes no more queries than
        # keys, so 512 rows a call over all 512
        shift, scale, gate = self.ada[1].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        L = ctx.shape[0]
        q, k, v = self.cross_attn.qkv(h, ctx, n, L)
        q, k, v = q.reshape(n, H, D), k.reshape(L, H, D), v.reshape(L, H, D)
        if nt is not None:
            o = dit_attention(q, k[:nt], v[:nt], zero_keys=L).reshape(n, E)
        else:
            o = self.scratch
            for s in range(0, n, L):
                o[s : s + L] = dit_attention(q[s : s + L], k, v).reshape(L, E)
        x = x + self.cross_attn.out(o) * gate
        # MLP
        shift, scale, gate = self.ada[2].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        h = F.linear(dit_gelu(F.linear(h, self.mlp_1, precision=PREC.dit)), self.mlp_2, precision=PREC.dit)
        return x + h * gate


class _Attn(iron.Graph):
    """q, k, v and output projections (no bias), q and k RMS-normed per head."""

    def __init__(self, c: DitConfig, kv_in: int):
        E = c.hidden
        self.c = c
        self.q = iron.param(E, E)
        self.k = iron.param(E, kv_in)
        self.v = iron.param(E, kv_in)
        self.o = iron.param(E, E)
        self.qn = iron.param(E)  # the head's norm weight over the heads (iron_headnorm)
        self.kn = iron.param(E)

    def load(self, w: Safetensors, p: str) -> None:
        self.q = dit_param(w[f"{p}.q_proj.weight"], DIT_FMT.attn)
        self.k = dit_param(w[f"{p}.k_proj.weight"], DIT_FMT.attn)
        self.v = dit_param(w[f"{p}.v_proj.weight"], DIT_FMT.attn)
        self.o = dit_param(w[f"{p}.output_proj.weight"], DIT_FMT.attn)
        self.qn = iron_headnorm.head_weight(w[f"{p}.q_norm.weight"], self.c.heads)
        self.kn = iron_headnorm.head_weight(w[f"{p}.k_norm.weight"], self.c.heads)

    def qkv(self, h, src, n: int, m: int):
        """q and k RMS-normed per head (whole rows a call: iron_headnorm), as (rows x heads, 128)."""
        H, D = self.c.heads, self.c.head_dim
        q = iron_headnorm.rms_norm(F.linear(h, self.q, precision=PREC.dit), self.qn, 1e-6, D)
        k = iron_headnorm.rms_norm(F.linear(src, self.k, precision=PREC.dit), self.kn, 1e-6, D)
        v = F.linear(src, self.v, precision=PREC.dit)
        return q.reshape(n * H, D), k.reshape(m * H, D), v

    def out(self, o):
        return F.linear(o, self.o, precision=PREC.dit)


class DitBlocks(iron.Graph):
    """``group`` DiT blocks over the patches ``x``.

    Inputs: ``x`` (rows, hidden: the patches, then zeros to whole rounds of 512); ``temb``
    (3 * hidden), t_embedder's output; ``et`` (hidden), the timestep's sinusoid RMS-normed
    (``t_embedding_norm``); ``ctx`` (512, 1024), the adapter's text embeddings, zeros past the
    prompt's rows; ``angles`` (rows, head_dim), the patches' RoPE (angles_input). Per call:
    ``nt`` (``--dit-cross trim``), ctx's rows before those zeros (1 to 512); ``nk``, the patches
    (the self-attention's keys).
    """

    def __init__(self, c: DitConfig, first: int = 0, w: Safetensors | None = None):
        self.c = c
        self.scratch = iron.state((c.rows, c.hidden))
        self.blocks = [DitBlock(c, self.scratch) for _ in range(c.group)]
        if w is not None:
            for j, b in enumerate(self.blocks):
                b.load(w, first + j)
        self.one = iron.param(bf(np.ones(c.hidden)))

    def body(self, x, temb, et, ctx, angles, *, nt: Scratchpad[np.int32], nk: Scratchpad[np.int32]):
        # One command: a host step between the blocks (command_boundary) hangs the first
        # command on the NPU (ERT_CMD_STATE_TIMEOUT), seen 2026-11-05; four blocks are 20 MiB
        # of control code and about 1 s at 1024 x 1024.
        act = F.silu(et)
        rows = nt if DIT_FMT.cross == "trim" else None
        for b in self.blocks:
            x = b(x, act, temb, ctx, angles, self.one, rows, nk)
        return x


class DitIn(iron.Graph):
    """The patch embedding (``x_embedder``) and the timestep embedding (``t_embedder``, ``t_embedding_norm``).

    Inputs: ``patches`` (tokens, 64), each 2 x 2 patch of the 16 latent channels, channel
    major (``c * 4 + dy * 2 + dx``); ``tproj`` (hidden), the timestep's sinusoid (diffusers'
    Timesteps, cos first). Outputs ``x``, ``temb`` and ``et``.
    """

    def __init__(self, c: DitConfig, w: Safetensors | None = None):
        E = c.hidden
        self.c = c
        if w is None:
            self.embed = iron.param(E, c.patch_dim)
            self.t1 = iron.param(E, E)
            self.t2 = iron.param(3 * E, E)
            self.tn = iron.param(E)
            return
        pw = np.asarray(w["x_embedder.proj.1.weight"], np.float32)  # (E, 17 * 4), the mask's 4 last
        assert pw.shape == (E, (c.latent_channels + 1) * 4), pw.shape
        self.embed = iron.param(bf(pw[:, : c.patch_dim]))
        self.t1 = iron.param(bf(w["t_embedder.1.linear_1.weight"]))
        self.t2 = iron.param(bf(w["t_embedder.1.linear_2.weight"]))
        self.tn = iron.param(bf(w["t_embedding_norm.weight"]))

    def body(self, patches, tproj):
        x = F.linear(patches, self.embed, precision=PREC.dit)
        temb = F.linear(F.silu(F.linear(tproj, self.t1, precision=PREC.dit)), self.t2, precision=PREC.dit)
        E = self.c.hidden
        et = F.rms_norm(tproj.reshape(1, E), (E,), self.tn, 1e-6).reshape(E)
        return x, temb, et


class DitOut(iron.Graph):
    """The final layer: adaLN (shift, scale; ``temb``'s first two thirds), the linear to 2 x 2 x 16.

    Output ``v`` (tokens, 64), each patch's velocity ordered ``dy * 32 + dx * 16 + c``.
    """

    def __init__(self, c: DitConfig, w: Safetensors | None = None):
        E = c.hidden
        self.c = c
        self.ada = AdaLN(c, 2)
        self.lin = iron.param(c.patch_dim, E)
        if w is not None:
            self.ada.load(w, "final_layer.adaln_modulation")
            self.lin = iron.param(bf(w["final_layer.linear.weight"]))
        self.one = iron.param(bf(np.ones(E)))

    def body(self, x, temb, et):
        E = self.c.hidden
        shift, scale = self.ada.rows(F.silu(et), temb, 2)
        h = F.layer_norm(x, (E,), weight=scale + self.one, eps=1e-6) + shift
        return F.linear(h, self.lin, precision=PREC.dit)


# --- the text encoder and the LLM adapter -------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TextConfig:
    """Qwen3-0.6B (text_encoder/config.json) and the adapter (text_conditioner/config.json)."""

    rows: int = 512  # the pipeline's max_sequence_length: prompts are cut to it
    hidden: int = 1024
    layers: int = 28
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    mlp: int = 3072
    theta: float = 1e6
    eps: float = 1e-6
    adapter_layers: int = 6
    adapter_heads: int = 16
    adapter_mlp: int = 4096
    t5_vocab: int = 32128
    qwen_vocab: int = 151936


class Qwen3Layer(iron.Graph):
    """A Qwen3 decoder layer over a prompt's rows, causal: RMS norms, GQA with q/k norms and RoPE, SwiGLU."""

    def __init__(self, c: TextConfig, w: Safetensors | None, i: int):
        E, H, G, D, M = c.hidden, c.heads, c.kv_heads, c.head_dim, c.mlp
        self.c = c
        p = f"layers.{i}."
        get = (lambda n, *s: iron.param(bf(w[p + n]))) if w is not None else (lambda n, *s: iron.param(*s))
        self.in_norm = get("input_layernorm.weight", E)
        self.post_norm = get("post_attention_layernorm.weight", E)
        self.q = get("self_attn.q_proj.weight", H * D, E)
        self.k = get("self_attn.k_proj.weight", G * D, E)
        self.v = get("self_attn.v_proj.weight", G * D, E)
        self.o = get("self_attn.o_proj.weight", E, H * D)
        self.qn = get("self_attn.q_norm.weight", D)
        self.kn = get("self_attn.k_norm.weight", D)
        self.gate = get("mlp.gate_proj.weight", M, E)
        self.up = get("mlp.up_proj.weight", M, E)
        self.down = get("mlp.down_proj.weight", E, M)

    def body(self, x, angles):
        c = self.c
        L, H, G, D = x.shape[0], c.heads, c.kv_heads, c.head_dim
        h = F.rms_norm(x, (c.hidden,), self.in_norm, c.eps)
        q = F.rms_norm(F.linear(h, self.q, precision=PREC.text).reshape(L * H, D), (D,), self.qn, c.eps)
        k = F.rms_norm(F.linear(h, self.k, precision=PREC.text).reshape(L * G, D), (D,), self.kn, c.eps)
        v = F.linear(h, self.v, precision=PREC.text)
        q, k = F.rope(q, angles), F.rope(k, angles)
        o = MHA.step(q.reshape(L, H, D), k.reshape(L, G, D), v.reshape(L, G, D),
                     heads_interleaved=True, kv_interleaved=True, causal=True, num_pipelines=8)
        x = x + F.linear(o.reshape(L, H * D), self.o, precision=PREC.text)
        h = F.rms_norm(x, (c.hidden,), self.post_norm, c.eps)
        g = F.silu(F.linear(h, self.gate, precision=PREC.text)) * F.linear(h, self.up, precision=PREC.text)
        return x + F.linear(g, self.down, precision=PREC.text)


class AdapterBlock(iron.Graph):
    """An LLM adapter block: self-attention of the T5 rows, cross-attention to Qwen3's, GELU MLP."""

    def __init__(self, c: TextConfig, w: Safetensors | None, i: int):
        E = c.hidden
        D = E // c.adapter_heads
        self.c = c
        p = f"llm_adapter.blocks.{i}."
        get = (lambda n, *s: iron.param(bf(w[p + n]))) if w is not None else (lambda n, *s: iron.param(*s))
        for a in ("self_attn", "cross_attn"):
            for n in ("q", "k", "v", "o"):
                setattr(self, f"{a}_{n}", get(f"{a}.{n}_proj.weight", E, E))
            setattr(self, f"{a}_qn", get(f"{a}.q_norm.weight", D))
            setattr(self, f"{a}_kn", get(f"{a}.k_norm.weight", D))
        for n in ("norm_self_attn", "norm_cross_attn", "norm_mlp"):
            setattr(self, n, get(f"{n}.weight", E))
        self.mlp_0 = get("mlp.0.weight", c.adapter_mlp, E)
        self.mlp_0b = get("mlp.0.bias", c.adapter_mlp)
        self.mlp_2 = get("mlp.2.weight", E, c.adapter_mlp)
        self.mlp_2b = get("mlp.2.bias", E)

    def attend(self, a: str, h, src, angles, n):
        c = self.c
        L, S, H = h.shape[0], src.shape[0], c.adapter_heads
        D = c.hidden // H
        get = lambda x: getattr(self, f"{a}_{x}")  # noqa: E731
        q = F.rms_norm(F.linear(h, get("q"), precision=PREC.text).reshape(L * H, D), (D,), get("qn"), 1e-6)
        k = F.rms_norm(F.linear(src, get("k"), precision=PREC.text).reshape(S * H, D), (D,), get("kn"), 1e-6)
        v = F.linear(src, get("v"), precision=PREC.text)
        q, k = F.rope(q, angles), F.rope(k, angles)
        k, v = k.reshape(S, H, D), v.reshape(S, H, D)
        o = MHA.step(q.reshape(L, H, D), k[:n], v[:n], heads_interleaved=True, kv_interleaved=True,
                     causal=False, num_pipelines=8)
        return F.linear(o.reshape(L, c.hidden), get("o"), precision=PREC.text)

    def body(self, x, src, angles, nt, nq):
        E = self.c.hidden
        h = F.rms_norm(x, (E,), self.norm_self_attn, 1e-6)
        x = x + self.attend("self_attn", h, h, angles, nt)
        h = F.rms_norm(x, (E,), self.norm_cross_attn, 1e-6)
        x = x + self.attend("cross_attn", h, src, angles, nq)
        h = F.rms_norm(x, (E,), self.norm_mlp, 1e-6)
        h = F.gelu(F.linear(h, self.mlp_0, self.mlp_0b, precision=PREC.text))
        return x + F.linear(h, self.mlp_2, self.mlp_2b, precision=PREC.text)


class Text(iron.Graph):
    """Qwen3-0.6B, then the LLM adapter: a prompt's conditioning for the DiT.

    Inputs: ``qx`` (rows, hidden), the embedding rows of the prompt's Qwen3 tokens (zeros past
    them); ``tx`` (rows, hidden), the adapter's embedding rows of its T5 tokens (``</s>`` last).
    Per call: ``nq`` and ``nt``, the tokens of each. Output ``cond`` (rows, hidden), valid in
    its first ``nt`` rows: the host zeroes the rest, as the adapter's mask does.
    """

    def __init__(self, c: TextConfig, qwen: Safetensors | None = None, dit: Safetensors | None = None):
        self.c = c
        self.layers = [Qwen3Layer(c, qwen, i) for i in range(c.layers)]
        self.blocks = [AdapterBlock(c, dit, i) for i in range(c.adapter_layers)]
        E = c.hidden
        if qwen is not None:
            self.norm = iron.param(bf(qwen["norm.weight"]))
            self.out_proj = iron.param(bf(dit["llm_adapter.out_proj.weight"]))
            self.out_proj_b = iron.param(bf(dit["llm_adapter.out_proj.bias"]))
            self.out_norm = iron.param(bf(dit["llm_adapter.norm.weight"]))
        else:
            self.norm, self.out_norm = iron.param(E), iron.param(E)
            self.out_proj, self.out_proj_b = iron.param(E, E), iron.param(E)
        self.qwen_angles = iron.param(bf(half_rope_table(c.rows, c.head_dim, c.theta)))
        self.adapter_angles = iron.param(bf(half_rope_table(c.rows, E // c.adapter_heads, 10000.0)))

    def body(self, qx, tx, *, nq: Scratchpad[np.int32], nt: Scratchpad[np.int32]):
        c = self.c
        h = qx
        for i, layer in enumerate(self.layers):
            if i and i % 7 == 0:
                command_boundary()
            h = layer(h, self.qwen_angles)
        src = F.rms_norm(h, (c.hidden,), self.norm, c.eps)
        command_boundary()
        x = tx
        for b in self.blocks:
            x = b(x, src, self.adapter_angles, nt, nq)
        x = F.linear(x, self.out_proj, self.out_proj_b, precision=PREC.text)
        return F.rms_norm(x, (c.hidden,), self.out_norm, 1e-6)


def export_text(root: Path, out: Path, check: bool) -> None:
    c = TextConfig()
    qwen = weights(root / "text_encoders" / ARGS.text_encoder, "model.")
    dit = dit_weights(root)
    t0 = time.time()
    g = Text(c, qwen, dit)
    cg = g.compile(qx=(c.rows, c.hidden), tx=(c.rows, c.hidden))
    m = export_graph(cg, out / "text", "text", dict(config=dataclasses.asdict(c)))
    print(f"text: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
    # The tokenizers, and the embedding tables the host looks rows up in, bf16 raw.
    import shutil

    shutil.copyfile(root / "diffusers" / "tokenizer" / "tokenizer.json", out / "text" / "qwen_tokenizer.json")
    shutil.copyfile(root / "diffusers" / "t5_tokenizer" / "tokenizer.json", out / "text" / "t5_tokenizer.json")
    (out / "text" / "qwen_embed.bin").write_bytes(bf(qwen["embed_tokens.weight"]).tobytes())
    (out / "text" / "t5_embed.bin").write_bytes(bf(dit["llm_adapter.embed.weight"]).tobytes())
    # an empty negative prompt's conditioning, for classifier-free guidance (anima.EmptyCondFile)
    (out / "text" / "empty_cond.bin").write_bytes(empty_cond(dit).astype("<f4").tobytes())
    if check:
        rng = np.random.default_rng(0)
        nq, nt = 37, 41
        qe, te = qwen["embed_tokens.weight"], dit["llm_adapter.embed.weight"]
        qx = np.zeros((c.rows, c.hidden), np.float32)
        tx = np.zeros((c.rows, c.hidden), np.float32)
        qx[:nq] = np.asarray(qe[rng.integers(0, 150000, nq)], np.float32)
        tx[:nt] = np.asarray(te[rng.integers(0, 32000, nt)], np.float32)
        write_check(g, m, out / "text", dict(qx=bf(qx), tx=bf(tx)), dict(nq=nq, nt=nt))


def export_vae(root: Path, out: Path, width: int, height: int, check: bool, only: list | None = None,
               name: str = "vae") -> None:
    w = Safetensors(root / "diffusers" / "vae" / "diffusion_pytorch_model.safetensors") if not ARGS.random else \
        RandomWeights(root / "diffusers" / "vae" / "diffusion_pytorch_model.safetensors")
    cfg = json.loads((root / "diffusers" / "vae" / "config.json").read_text())
    stages = vae_stages(width, height)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, (ops, g) in enumerate(stages):
        if only and i not in only:
            continue
        t0 = time.time()
        st = VaeStage(ops, g, w, cfg)
        cg = st.compile(x=(g.rows, g.C))
        go = st.g_out if ops[-1][0] != "head" else None
        meta = dict(stage=i, ops=[list(o) for o in ops], grid_in=dataclasses.asdict(g),
                    grid_out=None if go is None else dataclasses.asdict(go), pad=VAE_PAD,
                    width=width, height=height, latents_mean=cfg["latents_mean"], latents_std=cfg["latents_std"])
        m = export_graph(cg, d / f"s{i}", f"vae_s{i}", meta)
        print(f"vae s{i}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if check:
            x = np.zeros((g.rows, g.C), np.float32)
            for y in range(g.H):
                x[g.pixel(y, 0) : g.pixel(y, 0) + g.W] = rng.standard_normal((g.W, g.C))
            if ops[0][0] == "in":
                x[:, 16:] = 0
            write_check(st, m, d / f"s{i}", dict(x=bf(x)))
    (d / "manifest.json").write_text(json.dumps(dict(stages=len(stages), width=width, height=height, pad=VAE_PAD,
                                                     latents_mean=cfg["latents_mean"], latents_std=cfg["latents_std"]), indent=1) + "\n")


def timestep_sinusoid(t: float, dim: int) -> np.ndarray:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0) of one timestep."""
    half = dim // 2
    f = np.exp(-math.log(10000) * np.arange(half, dtype=np.float64) / half)
    a = t * f
    return np.concatenate([np.cos(a), np.sin(a)]).astype(np.float32)


def suffix(c: DitConfig, base_rows: int) -> str:
    """The DiT's graphs' names for c's rows: "" for the export's first size's (base_rows), else
    _nROWS. They depend on the rows alone (the RoPE is an input, the patches a call's nk): every
    picture of about 1 M pixels (8 aspect ratios but 1:1s) runs the 1024 x 1024 picture's."""
    return "" if c.rows == base_rows else f"_n{c.rows}"


def export_dit(root: Path, out: Path, c: DitConfig, check: bool, sfx: str = "") -> None:
    """dit_in, dit_out and dit_blocks of c's rows (named NAME + sfx). dit_blocks of another row
    count than the first size's shares its banks (iron_dit.share_banks: the same weights
    in the same places)."""
    import iron_dit

    w = dit_weights(root)
    rng = np.random.default_rng(0)
    R = c.rows
    # checkpoint: the diffusion model, by which bonsaiai-image picks Anima-Turbo's 8 steps without
    # guidance or the others' 30 with it (anima.Pipeline.Distilled)
    meta = dict(config=dataclasses.asdict(c), weights=dataclasses.asdict(DIT_FMT), checkpoint=ARGS.dit)
    # dit_in
    t0 = time.time()
    g = DitIn(c, w)
    cg = g.compile(patches=(R, c.patch_dim), tproj=(c.hidden,))
    m = export_graph(cg, out / f"dit_in{sfx}", f"dit_in{sfx}", meta)
    print(f"dit_in{sfx}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
    if check:
        write_check(g, m, out / f"dit_in{sfx}", dict(patches=bf(rng.standard_normal((R, c.patch_dim))),
                                                    tproj=bf(timestep_sinusoid(0.7, c.hidden))))
    # dit_out
    t0 = time.time()
    g = DitOut(c, w)
    cg = g.compile(x=(R, c.hidden), temb=(3 * c.hidden,), et=(c.hidden,))
    m = export_graph(cg, out / f"dit_out{sfx}", f"dit_out{sfx}", meta)
    print(f"dit_out{sfx}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
    if check:
        write_check(g, m, out / f"dit_out{sfx}", dict(x=bf(rng.standard_normal((R, c.hidden))),
                                                     temb=bf(rng.standard_normal(3 * c.hidden) * 0.5),
                                                     et=bf(rng.standard_normal(c.hidden))))
    # dit_blocks: one ELF, a bank per group
    t0 = time.time()
    g = DitBlocks(c, 0, w)
    shapes = dict(x=(R, c.hidden), temb=(3 * c.hidden,), et=(c.hidden,), ctx=(c.text_tokens, c.text_dim),
                  angles=(R, c.head_dim))
    cg = g.compile(**shapes)
    name = f"dit_blocks{sfx}"
    d = out / name
    groups = c.layers // c.group
    m = export_graph(cg, d, name, dict(meta, groups=groups))
    print(f"{name}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
    variants = [{k: b["image"] for k, b in m["banks"].items()}]
    shared = sfx and iron_dit.share_banks(m, d, out / "dit_blocks")
    if shared:
        variants = shared
        print(f"{name}: the banks are dit_blocks' (the same weights in the same places): stored once", flush=True)
    for i in range(1, 1 if shared else groups):
        variants.append(variant_bank(cg, DitBlocks(c, i * c.group, w), d, f"bank_g{i}"))
        print(f"{name}: bank of blocks {i * c.group}..{(i + 1) * c.group - 1}", flush=True)
    m["variants"] = variants
    (d / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    if check:
        nt = 77
        ctx = rng.standard_normal((c.text_tokens, c.text_dim))
        ctx[nt:] = 0
        x = rng.standard_normal((R, c.hidden))
        x[c.tokens :] = 0
        write_check(g, m, d, dict(x=bf(x), temb=bf(rng.standard_normal(3 * c.hidden) * 0.5),
                                  et=bf(rng.standard_normal(c.hidden)), ctx=bf(ctx), angles=bf(angles_input(c))),
                    dict(nt=nt, nk=c.tokens))


ARGS = None


def main(argv=None) -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="the Anima directory (diffusion_models/, text_encoders/, vae/, diffusers/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dit", required=True, help="the diffusion model's file in diffusion_models/ (models.yaml's file)")
    ap.add_argument("--text-encoder", required=True,
                    help="Qwen3-0.6B's file in text_encoders/ (the recipe's, model-recipes.yaml)")
    ap.add_argument("--size", nargs="+", default=["1024"],
                    help="the pictures' sizes: N (N x N) or WxH. Several (1024 512 832x1248 ...) make one export of them "
                         "all: the first (a square of 512 or 1024) laid out as an export of its own, the DiT's graphs of "
                         "the row counts it has not (_nROWS, on its banks), a VAE each other size in sizes/WxH/vae. A "
                         "picture whose patches are no whole rounds of 512 runs the next round's graphs, padded")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=["text", "dit", "vae"], help="parts to export: text, dit, vae")
    ap.add_argument("--stages", type=int, nargs="*", help="the VAE's stages to export (default all)")
    ap.add_argument("--text-precision", default=PREC.text.value, choices=[p.value for p in Precision])
    ap.add_argument("--dit-precision", default=PREC.dit.value, choices=[p.value for p in Precision])
    ap.add_argument("--vae-precision", default=PREC.vae.value, choices=[p.value for p in Precision])
    ap.add_argument("--dit-attn", default=DIT_FMT.attn, choices=("bf16", "q8", "q6", "q4", "bfp16"),
                    help="the DiT blocks' attention projections (bfp16: packed for the GEMM on the host, 9 bits): q8 (8.5 bits a weight), q6 (6.5 bits), q4 (q4nx, 5 bits) or bf16")
    ap.add_argument("--dit-mlp", default=DIT_FMT.mlp, choices=("bf16", "q8", "q6", "q4", "bfp16"),
                    help="the DiT blocks' MLP: q8, q6, q4 or bf16")
    ap.add_argument("--vae-conv", default=VAE_CONV[0], choices=("grid", "im2col"),
                    help="the VAE's 3 x 3 convolutions: GridGEMM on the grid in place (grid) or an im2col copy")
    ap.add_argument("--dit-mha", default=DIT_FMT.mha, choices=("qk", "qkpv", "bf16"),
                    help="the DiT's attention products: QK^T through bfp16 (qk), P*V too (qkpv), or both bf16")
    ap.add_argument("--dit-exp", default="exact", choices=("exact", "mid", "instruction"),
                    help="the DiT attention's softmax exponentials (iron_mha.ImageMHA.exp). exact here: with mid "
                         "(the other image models' default) Anima-Turbo's 1024 x 1024 picture moved (latents 0.976 "
                         "against exact's, the same seed) for 3 %% of a step; not judged against float32 yet")
    ap.add_argument("--dit-cross", default=DIT_FMT.cross, choices=("trim", "chunks"),
                    help="the DiT's cross-attention: one call over the prompt's text rows, the zero rows "
                         "counted (trim), or 512 patches a call over all 512 rows (chunks)")
    ap.add_argument("--dit-gelu", default=DIT_FMT.gelu, choices=("even", "erf", "tanh"),
                    help="the DiT MLP's GELU: the tanh form with its argument in float32 (even), exact (erf), or IRON's tanh kernel")
    ap.add_argument("--q4-codes", type=Path, default=None,
                    help="codes tools/amd/anima_gptq.py chose (OUT/codes) for the DiT's q4 and q8 projections, "
                         "in place of rounding them")
    ap.add_argument("--random", action="store_true", help="weights drawn at random in the checkpoint's shapes")
    ap.add_argument("--check", action="store_true", help="write each graph's inputs and reference outputs")
    ap.add_argument("--device", default="npu2")
    ap.add_argument("--cols", type=int, default=8)
    ARGS = a = ap.parse_args(argv)
    PREC.text, PREC.dit, PREC.vae = Precision(a.text_precision), Precision(a.dit_precision), Precision(a.vae_precision)
    DIT_FMT.attn, DIT_FMT.mlp, DIT_FMT.mha, DIT_FMT.gelu = a.dit_attn, a.dit_mlp, a.dit_mha, a.dit_gelu
    if a.dit_exp:
        import iron_mha

        iron_mha.EXP[0] = a.dit_exp
    DIT_FMT.cross = a.dit_cross
    VAE_CONV[0] = a.vae_conv
    if (a.dit_attn, a.dit_mlp) != ("bf16", "bf16"):
        import iron_q4

        # q4nx's prompt path through bf16 (rounded to nearest even): the DiT's activations
        # have a mean, and DequantBFP's rounding toward negative infinity adds up over them
        iron_q4.PREFILL["q4"] = "bf16"
        iron_q4.install_linear()
        if a.q4_codes is not None:
            iron_q4.load_codes(a.q4_codes)
    elif a.q4_codes is not None:
        ap.error("--q4-codes needs --dit-attn or --dit-mlp q4 or q8")
    bind_device(a.device, a.cols)
    sizes = [parse_size(x) for x in a.size]
    if a.width or a.height:
        sizes = [(a.width or sizes[0][0], a.height or sizes[0][1])]
    sizes = list(dict.fromkeys(sizes))
    configs = [DitConfig(width=w, height=h, group=a.group) for w, h in sizes]
    base = configs[0]
    if base.rows != base.tokens and "dit" in a.only:
        raise SystemExit(f"--size {sizes[0][0]}x{sizes[0][1]}: the first size's patches are whole rounds of 512 (a square of 512 or 1024)")
    a.out.mkdir(parents=True, exist_ok=True)
    if "text" in a.only:
        export_text(a.root, a.out, a.check)
    if "dit" in a.only:
        seen = set()
        for c in configs:
            if c.rows in seen:
                print(f"{c.width}x{c.height}: {c.tokens} patches run the graphs of {c.rows} rows, compiled already", flush=True)
                continue
            seen.add(c.rows)
            export_dit(a.root, a.out, c, a.check and c is base, suffix(c, base.rows))
        if a.q4_codes is not None:
            import iron_q4

            print(f"--q4-codes: {iron_q4.CODES_USED['hit']} weights took the chosen codes, "
                  f"{iron_q4.CODES_USED['miss']} were rounded")
    if "vae" in a.only:
        for c in configs:
            export_vae(a.root, a.out, c.width, c.height, a.check, a.stages,
                       name="vae" if c is base else f"sizes/{c.width}x{c.height}/vae")
    return 0


def parse_size(spec: str) -> tuple:
    """A --size: N (N x N) or WxH, in pixels."""
    w, _, h = spec.lower().partition("x")
    return int(w), int(h or w)


if __name__ == "__main__":
    sys.exit(main())