#!/usr/bin/env python3
"""Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0 and -nano, Apache 2.0; transformers'
cohere_asr_v2) on IRON: the graphs bonsaiai-audio transcribe runs on AMD's NPU.

Two graphs, each exported by iron_graph.py, and the host's part:

  host     the log mel frames (internal/llm/cohereasr's Features) and the subsampler's three
           stride 2 convolutions (cohereasr.Subsample, in Go on the CPU: about 2.5 GMAC for a
           35 second chunk, mostly its two 256 x 256 pointwise convolutions, which run as
           sgemm's products; the first convolution reads one channel and the depthwise ones nine
           taps, operators that would each be a pass of their own over the NPU's memory), its
           output flattened channel major, (positions, channels x mels / 8): the encoder's input
           x, the rows past the chunk's positions zero (subsampler.safetensors holds its weights,
           as the checkpoint names them, in float32)
  encoder  x (rows, 4096) through pre_encode.out to the encoder's width, the macaron Conformer
           blocks (RMSNorm; half a SwiGLU feed forward; attention with per head q and k RMSNorm,
           RoPE and the keys bounded to the chunk's ``nk`` positions; the convolution module: the
           GLU, the rows past the chunk zeroed by the input ``mask`` (rows, width), the depthwise
           convolution of 9 taps with the batch norm folded into it, SiLU; the other half feed
           forward), the final RMSNorm, the projector to the decoder's width and every decoder
           layer's cross attention keys (k_norm per head) and values: outputs out0..out{2L-1},
           layer i's keys (2i) and values (2i + 1), (rows, decoder width)
  decoder  one token a call: x (1, 1024), its token embedding (the host looks it up:
           decoder/embed.bin, bf16), and angles (1, 128), the rotary angles of its position
           (cos and sin interleaved, as IRON's RoPE reads them; the host computes them); each
           layer's grouped query self attention over a KV cache in the graph's states (written
           at the call's ``pos``, attended up to ``n`` = pos + 1), its cross attention over the
           chunk's keys and values (the states xk{i} and xv{i}, which the host copies from the
           encoder's outputs once a chunk, attended up to ``nk``), the SwiGLU MLP, the final
           RMSNorm and the logits (the token embeddings, tied); each residual add and the norm
           after it made in the GEMV that reads the norm, the MLP one GLU GEMV (DEC_FUSED)

Heads. IRON's MHA takes heads of a multiple of 64 columns; the encoder's are 96 (nano) and 160
(2B). Each is held padded with zeros to ``--head-pad`` (the next multiple of 64 by default: 128
and 192) as [x0 .. x(d/2-1), zeros, x(d/2) .. x(d-1), zeros], so that IRON's RoPE, which pairs
column i with i + pad/2 (rotate_half over the padded head), pairs i with i + d/2 as the real
head does; the zeros' angles are 0 (cos 1, sin 0) and they stay zero. The per head RMSNorm over
the padded head sees the zeros in its mean: its weight is scaled by sqrt(d / pad) and its epsilon
by d / pad, which gives the real head's norm. The values are [v0 .. v(d-1), zeros] and the output
projection reads the first d columns of each head; MHA's scale is the real head's, d^-0.5.

The depthwise convolution (kernel 9, padding 4) is DWConv1d (iron_dwconv1d.py: the taps and the
bias, the batch norm folded into them, one operator; a channel block of 96 or 160 a column) over a
state holding the GLU's rows with 4 zero rows before and after them (rows 4 .. rows + 3 written
each block; the others never). As nine products and their sum it was 17 operators, 2.1 ms of a
nano block's ~29 (profiled); DWConv1d takes 0.25 ms.

The rows past the chunk: the host zeroes the subsampler's output there (as transformers masks
each stage), the attention's keys are bounded to ``nk`` (MHA's per-call valid keys), and the
convolution module's input is multiplied by ``mask``, ones for the chunk's positions and zeros
after them (rows, width): what transformers masks. Those rows' own outputs are not read.

The residual stream is bf16, as IRON's tensors are (the checkpoint's own dtype): it reaches 6948
in the 2B's encoder, whose bf16 step there is 32; RMSNorm computes in float32.

  python tools/amd/iron_cohere_asr.py ~/models/cohere-transcribe-2.0-nano ~/models/cohere-transcribe-2.0-nano.amd-npu2

See docs/amd-npu-models.md.
"""

import argparse
import dataclasses
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Precision, Scratchpad
from iron.operators.mha import MHA
from iron.operators.sigmoid import Sigmoid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iron_silu  # noqa: E402
from iron_dwconv1d import dwconv  # noqa: E402
from iron_shared import RandomWeights, Safetensors, bf, command_boundary  # noqa: E402
from iron_graph import bind_device, export_graph, write_check  # noqa: E402
import iron_q4  # noqa: E402
from iron_q4 import install_linear, linear_add, q_param  # noqa: E402

# The encoder's GEMMs' precision (--precision): MEDIUM (bfp16 activations), as Whisper's encoder
# (iron_whisper.py: half the time of HIGHEST for the same text). The decoder's one row runs on
# GEMV, in float32 whatever this is
ENC_PREC = Precision.MEDIUM
# The decoder's weights (--decoder): q8 (iron_q4's 8.5 bits a weight, its GEMV) or bf16
DEC_FMT = "q8"
# The decoder's residual adds and norms (--dec-fused): made in the GEMVs that read the norms
# (iron_q4.sandwich_linear without a post norm, as iron_qwen3.py's fused_body), the MLP one GLU
# GEMV (iron_q4.glu_param): 14 operators a layer instead of 19. Off: an add, a norm and a GEMV each
DEC_FUSED = {"on": True}
# The cross attention of one query: MHA packs a head a block and runs this many pipelines (4 on
# 8 columns, as Whisper's decoder)
MHA_PIPELINES = 4
FRAMES = 3500  # a chunk's mel frames at most: 35 s of 10 ms (the feature extractor's max_audio_clip_s)
SPLIT = 2  # encoder blocks a command runs (--split)


@dataclasses.dataclass
class EncoderFormats:
    """The encoder's operators (set from the command line).

    ``weights``: "bfp16" (packed once on the host as flm.ProjectionGEMM reads B, iron_q4.bfp16_pack,
    9 bits a weight: the rounding Precision.MEDIUM makes in every call, done once; the 2B's encoder
    is 1.9 G weights) or "medium" (bf16 weights, rounded in every call; the one --check can check
    against IRON's reference).
    ``mha``: "mha" (IRON's MHA, bf16 products) or "image" (iron_mha.ImageMHA: 64-key blocks,
    QK^T through bfp16, P*V on two cores of its own; checked at heads of 64 and 128 only, by
    Whisper and the image models).
    ``silu``: the SiLUs of the feed forwards and the convolution module: "iron" (IRON's, a bf16
    table's sigmoid) or "f32" (iron_silu's, its sigmoid in float32, which language models' large
    SwiGLU channels need). IRON's is about ten times as fast (0.27 against 2.89 ms over nano's
    (512, 2304): a third of a block's time; the encoder 567 -> 427 ms nano, 1456 -> 943 ms 2B) and
    gives the same text (the 28 bundled clips word for word as transformers': nano 25 against 26,
    2B 26 against 25, the differences a period, a comma, an article).
    """

    weights: str = "bfp16"
    mha: str = "mha"
    silu: str = "iron"


def enc_silu(x):
    """The encoder's SiLU (EncoderFormats.silu)."""
    return F.silu(x) if ENC.silu == "iron" else iron_silu.silu(x)


ENC = EncoderFormats()


def f32(x) -> np.ndarray:
    return np.array(x, np.float32)


def tokens(frames: int) -> int:
    """The encoder's positions of frames mel frames: each stride 2 stage keeps ceil(n / 2)."""
    for _ in range(3):
        frames = (frames + 1) // 2
    return frames


@dataclasses.dataclass(frozen=True)
class Config:
    hidden: int = 1280  # the encoder's width
    layers: int = 48
    heads: int = 8
    head_dim: int = 160
    ffn: int = 3840
    kernel: int = 9
    channels: int = 256  # the subsampler's
    mels: int = 128
    eps: float = 2.0**-32
    theta: float = 1e4
    mlp_bias: bool = True
    conv_bias: bool = True
    attn_bias: bool = False
    dec_hidden: int = 1024
    dec_layers: int = 8
    dec_heads: int = 8
    dec_kv_heads: int = 4
    dec_head_dim: int = 128
    dec_ffn: int = 3072
    dec_eps: float = 2.0**-32
    dec_theta: float = 1e4
    dec_attn_bias: bool = False
    dec_mlp_bias: bool = False
    vocab: int = 16384
    cache: int = 512  # the decoder's KV cache: generation_config.json's max_length
    frames: int = FRAMES
    head_pad: int = 0  # the encoder's heads padded (0: the next multiple of 64)
    split: int = SPLIT

    @property
    def pad(self) -> int:
        return self.head_pad or -(-self.head_dim // 64) * 64

    @property
    def positions(self) -> int:
        return tokens(self.frames)

    @property
    def rows(self) -> int:
        """The encoder's rows: its positions padded to the GEMM's 512 (MHA's 8 pipelines of 64)."""
        return -(-self.positions // 512) * 512

    @property
    def flat(self) -> int:
        """The subsampler's output per position: its channels times the mel bins over 8."""
        return self.channels * self.mels // 8

    @classmethod
    def of(cls, root: Path) -> "Config":
        cfg = json.loads((root / "config.json").read_text())
        if cfg.get("model_type") != "cohere_asr_v2":
            raise SystemExit(f"{root}: a Cohere Transcribe checkpoint (model_type cohere_asr_v2) is supported, not {cfg.get('model_type')}")
        e, d = cfg["encoder_config"], cfg["decoder_config"]
        gen = root / "generation_config.json"
        cache = json.loads(gen.read_text()).get("max_length", 512) if gen.exists() else 512
        er, dr = e.get("rope_parameters", {}), d.get("rope_parameters", {})
        c = cls(hidden=e["hidden_size"], layers=e["num_hidden_layers"], heads=e["num_attention_heads"],
                head_dim=e.get("head_dim") or e["hidden_size"] // e["num_attention_heads"], ffn=e["intermediate_size"],
                kernel=e.get("conv_kernel_size", 9), channels=e.get("subsampling_conv_channels", 256),
                mels=e.get("num_mel_bins", 128), eps=e.get("rms_norm_eps", 2.0**-32), theta=er.get("rope_theta", 1e4),
                mlp_bias=e.get("mlp_bias", True), conv_bias=e.get("convolution_bias", True), attn_bias=e.get("attention_bias", False),
                dec_hidden=d["hidden_size"], dec_layers=d["num_hidden_layers"], dec_heads=d["num_attention_heads"],
                dec_kv_heads=d.get("num_key_value_heads") or d["num_attention_heads"], dec_head_dim=d.get("head_dim", 128),
                dec_ffn=d["intermediate_size"], dec_eps=d.get("rms_norm_eps", 2.0**-32), dec_theta=dr.get("rope_theta", 1e4),
                dec_attn_bias=d.get("attention_bias", False), dec_mlp_bias=d.get("mlp_bias", False), vocab=d["vocab_size"],
                cache=cache)
        bad = []
        if e.get("hidden_act", "silu") != "silu" or e.get("subsampler_hidden_act", e.get("subsampling_act", "silu")) != "silu":
            bad.append("an activation other than silu")
        if e.get("subsampling_factor", 8) != 8 or e.get("subsampling_conv_kernel_size", 3) != 3 or e.get("subsampling_conv_stride", 2) != 2:
            bad.append("a subsampler other than three stride 2 3x3 convolutions")
        if c.kernel % 2 == 0 or c.head_dim % 2 or c.dec_head_dim % 64 or c.dec_heads * c.dec_head_dim != c.dec_hidden:
            bad.append(f"a convolution of {c.kernel} taps, encoder heads of {c.head_dim}, decoder heads {c.dec_heads} x {c.dec_head_dim}")
        if c.dec_heads % c.dec_kv_heads or c.dec_attn_bias or c.dec_mlp_bias or d.get("hidden_act", "silu") != "silu":
            bad.append("a decoder with biases or an activation other than silu")
        if d.get("sliding_window") is not None or d.get("layer_types"):
            bad.append("a sliding window")
        for r in (er, dr):
            if r.get("rope_type", "default") != "default" or r.get("partial_rotary_factor", 1) != 1:
                bad.append("a rope other than the default over the whole head")
        if e.get("feed_forward_residual_scale", 0.5) != 0.5 or not e.get("attention_output_bias", True) or not e.get("qk_norm", True):
            bad.append("a block other than transformers' (halved feed forwards, o_proj's bias, QK norms)")
        if cfg.get("tie_word_embeddings", True) is False:
            bad.append("an output layer other than the token embeddings")
        if c.cache > d.get("max_position_embeddings", 4096):
            bad.append(f"a KV cache of {c.cache} over the decoder's positions")
        if bad:
            raise SystemExit(f"{root}: not supported: " + "; ".join(bad))
        return c

    def checked(self) -> "Config":
        if self.pad < self.head_dim or self.pad % 64:
            raise SystemExit(f"--head-pad {self.pad}: a multiple of 64 of at least the encoder's heads of {self.head_dim}")
        return self


# --- the weights as the graphs hold them (numpy alone: tools/amd's checks import these) ---------

ENC_P = "encoder."
DEC_P = "transf_decoder._decoder."


def spread_rows(w: np.ndarray, heads: int, d: int, pad: int) -> np.ndarray:
    """A projection's rows (heads x d, ...) in heads of pad: [0 .. d/2, zeros, d/2 .. d, zeros],
    so that IRON's RoPE (column i with i + pad/2) pairs i with i + d/2 as the real head does."""
    w = np.asarray(w, np.float32)
    rest = w.shape[1:]
    w = w.reshape(heads, d, *rest)
    out = np.zeros((heads, pad, *rest), np.float32)
    h, p = d // 2, pad // 2
    out[:, :h], out[:, p : p + h] = w[:, :h], w[:, h:]
    return out.reshape(heads * pad, *rest)


def pad_rows(w: np.ndarray, heads: int, d: int, pad: int) -> np.ndarray:
    """A projection's rows (heads x d, ...) in heads of pad: [0 .. d, zeros] (the values)."""
    w = np.asarray(w, np.float32)
    rest = w.shape[1:]
    out = np.zeros((heads, pad, *rest), np.float32)
    out[:, :d] = w.reshape(heads, d, *rest)
    return out.reshape(heads * pad, *rest)


def pad_cols(w: np.ndarray, heads: int, d: int, pad: int) -> np.ndarray:
    """The output projection's columns (out, heads x d) reading heads of pad (pad_rows')."""
    w = np.asarray(w, np.float32)
    out = np.zeros((w.shape[0], heads, pad), np.float32)
    out[:, :, :d] = w.reshape(w.shape[0], heads, d)
    return out.reshape(w.shape[0], heads * pad)


def spread_norm(w: np.ndarray, d: int, pad: int) -> np.ndarray:
    """A head's RMSNorm weight laid out as spread_rows lays out the head, times sqrt(d / pad): the
    norm over pad columns, d of them the head's and the rest zeros, then is the head's own (with
    its epsilon times d / pad: norm_eps)."""
    out = spread_rows(np.asarray(w, np.float32).reshape(d, 1), 1, d, pad).reshape(pad)
    return out * math.sqrt(d / pad)


def norm_eps(eps: float, d: int, pad: int) -> float:
    return eps * d / pad


def rope_table(rows: int, pad: int, d: int, theta: float, start: int = 0) -> np.ndarray:
    """IRON's RoPE angles (rows, pad) of positions start..: cos and sin interleaved, pair j (columns
    j and j + pad/2) at the real head's frequency theta^(-2j/d) for j < d/2, and 0 after."""
    inv = np.zeros(pad // 2)
    inv[: d // 2] = theta ** (-np.arange(d // 2, dtype=np.float64) * 2.0 / d)
    ang = np.arange(start, start + rows, dtype=np.float64)[:, None] * inv[None, :]
    out = np.empty((rows, pad), np.float32)
    out[:, 0::2], out[:, 1::2] = np.cos(ang), np.sin(ang)
    return out


def _get(w, name: str, shape=None, bias: bool = True) -> np.ndarray | None:
    if not bias:
        return None
    x = f32(w[name])
    return x if shape is None else x.reshape(shape)


def encoder_block(c: Config, w, i: int) -> dict:
    """Block i's weights: the norms, the feed forwards (down's weight and bias halved: the
    residual's 0.5), the attention's (padded heads), the convolution module's (pointwise_conv1's
    value and gate halves; the depthwise taps (kernel, width) and bias with the batch norm
    folded in, in float64)."""
    p = f"{ENC_P}layers.{i}."
    E, H, D, P = c.hidden, c.heads, c.head_dim, c.pad
    out = {n: f32(w[p + n + ".weight"]) for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2")}
    for ff in ("feed_forward1", "feed_forward2"):
        q = p + ff + "."
        out[ff] = dict(gate=f32(w[q + "gate_proj.weight"]), gate_b=_get(w, q + "gate_proj.bias", bias=c.mlp_bias),
                       up=f32(w[q + "up_proj.weight"]), up_b=_get(w, q + "up_proj.bias", bias=c.mlp_bias),
                       down=0.5 * f32(w[q + "down_proj.weight"]),
                       down_b=None if not c.mlp_bias else 0.5 * f32(w[q + "down_proj.bias"]))
    a = p + "self_attn."
    bias = lambda n: None if not c.attn_bias else f32(w[a + n + ".bias"])  # noqa: E731
    qb, kb, vb = bias("linear_q"), bias("linear_k"), bias("linear_v")
    out["attn"] = dict(
        q=spread_rows(w[a + "linear_q.weight"], H, D, P), q_b=None if qb is None else spread_rows(qb, H, D, P),
        k=spread_rows(w[a + "linear_k.weight"], H, D, P), k_b=None if kb is None else spread_rows(kb, H, D, P),
        v=pad_rows(w[a + "linear_v.weight"], H, D, P), v_b=None if vb is None else pad_rows(vb, H, D, P),
        o=pad_cols(w[a + "linear_out.weight"], H, D, P), o_b=f32(w[a + "linear_out.bias"]),
        q_norm=spread_norm(w[a + "q_norm.weight"], D, P), k_norm=spread_norm(w[a + "k_norm.weight"], D, P))
    v = p + "conv."
    pw1 = f32(w[v + "pointwise_conv1.weight"]).reshape(2 * E, E)
    pw1b = _get(w, v + "pointwise_conv1.bias", bias=c.conv_bias)
    K = c.kernel
    dw = np.asarray(w[v + "depthwise_conv.weight"], np.float64).reshape(E, K)
    mean = np.asarray(w[v + "batch_norm.running_mean"], np.float64)
    var = np.asarray(w[v + "batch_norm.running_var"], np.float64)
    scale = np.asarray(w[v + "batch_norm.weight"], np.float64) / np.sqrt(var + 1e-5)  # nn.BatchNorm1d's eps
    b = -mean
    if c.conv_bias:
        b = b + np.asarray(w[v + "depthwise_conv.bias"], np.float64)
    out["conv"] = dict(
        value=pw1[:E], value_b=None if pw1b is None else pw1b[:E],
        gate=pw1[E:], gate_b=None if pw1b is None else pw1b[E:],
        taps=np.ascontiguousarray((dw * scale[:, None]).T).astype(np.float32),  # (K, E): a row per tap
        bias=(b * scale + np.asarray(w[v + "batch_norm.bias"], np.float64)).astype(np.float32),
        out=f32(w[v + "pointwise_conv2.weight"]).reshape(E, E), out_b=_get(w, v + "pointwise_conv2.bias", bias=c.conv_bias))
    return out


def encoder_ends(c: Config, w) -> dict:
    """pre_encode.out, the final norm, the projector and each decoder layer's cross attention
    key (with its k_norm) and value projections."""
    cross = []
    for i in range(c.dec_layers):
        q = f"{DEC_P}layers.{i}.cross_attention."
        cross.append((f32(w[q + "k_proj.weight"]), f32(w[q + "k_norm.weight"]), f32(w[q + "v_proj.weight"])))
    return dict(inp=f32(w[ENC_P + "pre_encode.out.weight"]), inp_b=f32(w[ENC_P + "pre_encode.out.bias"]),
                norm=f32(w[ENC_P + "final_norm.weight"]), proj=f32(w[DEC_P + "encoder_bridge.weight"]), cross=cross)


def decoder_layer(c: Config, w, i: int) -> dict:
    """Layer i's weights: q, k and v in one projection (out-features q's, then k's, then v's)."""
    p = f"{DEC_P}layers.{i}."
    s, x = p + "self_attention.", p + "cross_attention."
    return dict(
        n1=f32(w[p + "self_norm.weight"]), n2=f32(w[p + "cross_norm.weight"]), n3=f32(w[p + "ffn_norm.weight"]),
        qkv=np.concatenate([f32(w[s + "q_proj.weight"]), f32(w[s + "k_proj.weight"]), f32(w[s + "v_proj.weight"])]),
        q_norm=f32(w[s + "q_norm.weight"]), k_norm=f32(w[s + "k_norm.weight"]), o=f32(w[s + "o_proj.weight"]),
        cq=f32(w[x + "q_proj.weight"]), cq_norm=f32(w[x + "q_norm.weight"]), co=f32(w[x + "o_proj.weight"]),
        gu=np.concatenate([f32(w[p + "ffn.gate_proj.weight"]), f32(w[p + "ffn.up_proj.weight"])]),
        down=f32(w[p + "ffn.down_proj.weight"]))


# --- the graphs -------------------------------------------------------------------------------


def weight(w, fmt: str = "bf16"):
    """A linear's weight as an iron.param: bf16, or q8 / bfp16 (iron_q4's, run by its GEMV / GEMM)."""
    return iron.param(bf(w)) if fmt == "bf16" else q_param(f32(w), fmt)


def enc_weight(w):
    return weight(w, "bfp16" if ENC.weights == "bfp16" else "bf16")


def vec(v):
    return None if v is None else iron.param(bf(v))


def linear(x, w, b=None):
    return F.linear(x, w, b, precision=ENC_PREC)


def attention(q, k, v, d: int, scale: float):
    """The encoder's bidirectional attention of (rows, heads, d) q over k and v bounded to the
    chunk's positions."""
    if ENC.mha == "image":
        from iron_mha import ImageMHA

        return ImageMHA.step(q, k, v, heads_interleaved=True, kv_interleaved=True, causal=False, d=d, scale=scale,
                             num_pipelines=8, B_q=32, pv_cores=2, qk_bfp16=True, pv_bfp16=False)
    return MHA.step(q, k, v, heads_interleaved=True, kv_interleaved=True, causal=False, d=d, scale=scale, num_pipelines=8)


class FeedForward:
    def __init__(self, p: dict):
        self.gate, self.gate_b = enc_weight(p["gate"]), vec(p["gate_b"])
        self.up, self.up_b = enc_weight(p["up"]), vec(p["up_b"])
        self.down, self.down_b = enc_weight(p["down"]), vec(p["down_b"])

    def __call__(self, h):
        g = enc_silu(linear(h, self.gate, self.gate_b))
        return linear(g * linear(h, self.up, self.up_b), self.down, self.down_b)


class EncoderBlock(iron.Graph):
    """A macaron Conformer block. ``padded`` is the encoder's state of the convolution module's
    input with kernel // 2 zero rows before and after (shared by the blocks)."""

    def __init__(self, c: Config, p: dict, padded):
        self.c = c
        self.n_ff1, self.n_att = iron.param(bf(p["norm_feed_forward1"])), iron.param(bf(p["norm_self_att"]))
        self.n_conv, self.n_ff2 = iron.param(bf(p["norm_conv"])), iron.param(bf(p["norm_feed_forward2"]))
        self.ff1, self.ff2 = FeedForward(p["feed_forward1"]), FeedForward(p["feed_forward2"])
        a = p["attn"]
        self.q, self.q_b, self.k, self.k_b = enc_weight(a["q"]), vec(a["q_b"]), enc_weight(a["k"]), vec(a["k_b"])
        self.v, self.v_b, self.o, self.o_b = enc_weight(a["v"]), vec(a["v_b"]), enc_weight(a["o"]), vec(a["o_b"])
        self.qn, self.kn = iron.param(bf(a["q_norm"])), iron.param(bf(a["k_norm"]))
        v = p["conv"]
        self.value, self.value_b = enc_weight(v["value"]), vec(v["value_b"])
        self.gate, self.gate_b = enc_weight(v["gate"]), vec(v["gate_b"])
        # the taps and then the bias, as DWConv1d reads them (K + 1, width)
        self.dw = iron.param(bf(np.concatenate([v["taps"], v["bias"][None, :]])))
        self.pw2, self.pw2_b = enc_weight(v["out"]), vec(v["out_b"])
        self.padded = padded

    def body(self, x, angles, mask, nk):
        c = self.c
        R, H, P, E, K = c.rows, c.heads, c.pad, c.hidden, c.kernel
        eps, heps = c.eps, norm_eps(c.eps, c.head_dim, P)
        x = x + self.ff1(F.rms_norm(x, (E,), self.n_ff1, eps))
        h = F.rms_norm(x, (E,), self.n_att, eps)
        q = F.rope(F.rms_norm(linear(h, self.q, self.q_b).reshape(R * H, P), (P,), self.qn, heps), angles)
        k = F.rope(F.rms_norm(linear(h, self.k, self.k_b).reshape(R * H, P), (P,), self.kn, heps), angles)
        v = linear(h, self.v, self.v_b).reshape(R, H, P)
        o = attention(q.reshape(R, H, P), k.reshape(R, H, P)[:nk], v[:nk], P, c.head_dim**-0.5)
        x = x + linear(o.reshape(R, H * P), self.o, self.o_b)
        # the convolution module: the GLU, its rows past the chunk zeroed, written between the
        # state's zero rows; each tap a row of the folded taps over the rows it reads
        h = F.rms_norm(x, (E,), self.n_conv, eps)
        g = linear(h, self.value, self.value_b) * Sigmoid.step(linear(h, self.gate, self.gate_b))
        half = K // 2
        self.padded[half : half + R] = g * mask
        y = enc_silu(dwconv(self.padded, self.dw, R, K, 1))
        x = x + linear(y, self.pw2, self.pw2_b)
        return x + self.ff2(F.rms_norm(x, (E,), self.n_ff2, eps))


class Encoder(iron.Graph):
    """The encoder and the decoder's cross attention keys and values.

    Inputs ``x`` (rows, 4096), the host's subsampler output (zero past the chunk's positions),
    and ``mask`` (rows, width), ones for the chunk's positions and zeros after them; per call
    ``nk``, the chunk's positions. Outputs layer i's cross keys (2i) and values (2i + 1), (rows,
    decoder width).
    """

    def __init__(self, c: Config, w):
        self.c = c
        e = encoder_ends(c, w)
        self.inp, self.inp_b = enc_weight(e["inp"]), iron.param(bf(e["inp_b"]))
        self.angles = iron.param(bf(rope_table(c.rows, c.pad, c.head_dim, c.theta)))
        self.padded = iron.state((c.rows + c.kernel - 1, c.hidden))
        self.blocks = []
        for i in range(c.layers):
            self.blocks.append(EncoderBlock(c, encoder_block(c, w, i), self.padded))
        self.norm = iron.param(bf(e["norm"]))
        self.proj = enc_weight(e["proj"])
        self.cross = [(enc_weight(k), iron.param(bf(kn)), enc_weight(v)) for k, kn, v in e["cross"]]

    def body(self, x, mask, *, nk: Scratchpad[np.int32]):
        c = self.c
        R, H, D, E = c.rows, c.dec_heads, c.dec_head_dim, c.dec_hidden
        h = linear(x, self.inp, self.inp_b)
        for i, b in enumerate(self.blocks):
            if i % c.split == 0:
                command_boundary()
            h = b(h, self.angles, mask, nk)
        h = F.rms_norm(h, (c.hidden,), self.norm, c.eps)
        command_boundary()
        p = linear(h, self.proj)
        outs = []
        for k, kn, v in self.cross:
            outs.append(F.rms_norm(linear(p, k).reshape(R * H, D), (D,), kn, c.dec_eps).reshape(R, E))
            outs.append(linear(p, v))
        return tuple(outs)


class DecoderLayer(iron.Graph):
    def __init__(self, c: Config, p: dict, i: int):
        self.c = c
        f = DEC_FMT
        self.n1, self.n2, self.n3 = (iron.param(bf(p[n])) for n in ("n1", "n2", "n3"))
        self.qkv, self.o = weight(p["qkv"], f), weight(p["o"], f)
        self.qn, self.kn = iron.param(bf(p["q_norm"])), iron.param(bf(p["k_norm"]))
        self.cq, self.co = weight(p["cq"], f), weight(p["co"], f)
        self.cqn = iron.param(bf(p["cq_norm"]))
        self.fused = DEC_FUSED["on"] and f != "bf16"
        if self.fused:
            I = c.dec_ffn
            self.gu = iron_q4.glu_param(p["gu"][:I], p["gu"][I:], f)
        else:
            self.gu = weight(p["gu"], f)
        self.down = weight(p["down"], f)
        G, H, D = c.dec_kv_heads, c.dec_heads, c.dec_head_dim
        self.keys, self.values = iron.state((c.cache, G, D), name=f"k{i}"), iron.state((c.cache, G, D), name=f"v{i}")
        self.xk, self.xv = iron.state((c.rows, H, D), name=f"xk{i}"), iron.state((c.rows, H, D), name=f"xv{i}")

    def residual(self, x, w, r):
        """``r + x @ W.T`` of one row: in the GEMV with q8 weights (iron_q4.linear_add)."""
        E = self.c.dec_hidden
        if DEC_FMT != "bf16":
            return linear_add(x, w, r.reshape(E)).reshape(1, E)
        return r + F.linear(x, w, precision=ENC_PREC)

    def attend(self, qkv, angles, pos, n):
        """The self attention of the layer's qkv (H + 2 G, D): q and k normed per head and turned,
        k and v written at pos, q over the n positions; the heads' output (1, H D)."""
        c = self.c
        H, G, D, eps = c.dec_heads, c.dec_kv_heads, c.dec_head_dim, c.dec_eps
        q = F.rope(F.rms_norm(qkv[0:H], (D,), self.qn, eps), angles)
        self.keys[pos] = F.rope(F.rms_norm(qkv[H : H + G], (D,), self.kn, eps), angles)
        self.values[pos] = qkv[H + G : H + 2 * G]
        o = MHA.step(q.reshape(1, H, D), self.keys[:n], self.values[:n], heads_interleaved=True, kv_interleaved=True,
                     scale=D**-0.5)
        return o.reshape(1, H * D)

    def cross(self, q, nk):
        """The cross attention of the cross q projection's output q (1, H D) over the chunk."""
        c = self.c
        H, D = c.dec_heads, c.dec_head_dim
        q = F.rms_norm(q.reshape(H, D), (D,), self.cqn, c.dec_eps)
        o = MHA.step(q.reshape(1, H, D), self.xk[:nk], self.xv[:nk], heads_interleaved=True, kv_interleaved=True,
                     causal=False, d=D, scale=D**-0.5, num_pipelines=MHA_PIPELINES)
        return o.reshape(1, c.dec_hidden)

    def fused_body(self, x, pend, angles, pos, n, nk):
        """A step's layer on the residual x and ``pend``, the last layer's down_proj output not yet
        added (None for the first layer): each residual add and the norm after it made in the GEMV
        that reads the norm (sandwich_linear), the MLP's gate and up one GLU GEMV. Returns the
        residual and this layer's down_proj output (the next pend)."""
        c = self.c
        H, G, D, E, eps = c.dec_heads, c.dec_kv_heads, c.dec_head_dim, c.dec_hidden, c.dec_eps
        if pend is None:
            qkv = F.linear(F.rms_norm(x, (E,), self.n1, eps), self.qkv, precision=ENC_PREC)
        else:
            qkv, x, _ = iron_q4.sandwich_linear(pend, x, None, self.n1, eps, self.qkv)
        o = self.attend(qkv.reshape(H + 2 * G, D), angles, pos, n)
        h = F.linear(o, self.o, precision=ENC_PREC)
        q, x, _ = iron_q4.sandwich_linear(h, x, None, self.n2, eps, self.cq)
        h = F.linear(self.cross(q, nk), self.co, precision=ENC_PREC)
        g, x, _ = iron_q4.sandwich_linear(h, x, None, self.n3, eps, self.gu)
        return x.reshape(1, E), F.linear(g.reshape(1, c.dec_ffn), self.down, precision=ENC_PREC)

    def body(self, x, angles, pos, n, nk):
        c = self.c
        H, G, D, E, eps = c.dec_heads, c.dec_kv_heads, c.dec_head_dim, c.dec_hidden, c.dec_eps
        h = F.rms_norm(x, (E,), self.n1, eps)
        qkv = F.linear(h, self.qkv, precision=ENC_PREC).reshape(H + 2 * G, D)
        q = F.rope(F.rms_norm(qkv[0:H], (D,), self.qn, eps), angles)
        self.keys[pos] = F.rope(F.rms_norm(qkv[H : H + G], (D,), self.kn, eps), angles)
        self.values[pos] = qkv[H + G : H + 2 * G]
        o = MHA.step(q.reshape(1, H, D), self.keys[:n], self.values[:n], heads_interleaved=True, kv_interleaved=True,
                     scale=D**-0.5)
        x = self.residual(o.reshape(1, H * D), self.o, x)
        h = F.rms_norm(x, (E,), self.n2, eps)
        q = F.rms_norm(F.linear(h, self.cq, precision=ENC_PREC).reshape(H, D), (D,), self.cqn, eps)
        o = MHA.step(q.reshape(1, H, D), self.xk[:nk], self.xv[:nk], heads_interleaved=True, kv_interleaved=True,
                     causal=False, d=D, scale=D**-0.5, num_pipelines=MHA_PIPELINES)
        x = self.residual(o.reshape(1, E), self.co, x)
        h = F.rms_norm(x, (E,), self.n3, eps)
        gu = F.linear(h, self.gu, precision=ENC_PREC).reshape(2, c.dec_ffn)
        return self.residual(iron_silu.silu(gu[0:1]) * gu[1:2], self.down, x)


class Decoder(iron.Graph):
    """One token: ``x`` (1, hidden), its token embedding, and ``angles`` (1, head_dim), its
    position's rotary angles (rope_table's row); per call ``pos`` (its position), ``n`` (pos + 1)
    and ``nk`` (the chunk's encoder positions). Output the logits (1, vocab)."""

    def __init__(self, c: Config, w):
        self.c = c
        self.layers = [DecoderLayer(c, decoder_layer(c, w, i), i) for i in range(c.dec_layers)]
        self.norm = iron.param(bf(w[DEC_P + "final_norm.weight"]))
        self.head = weight(f32(w[DEC_P + "embedding.token_embedding.weight"]), DEC_FMT)

    def body(self, x, angles, *, pos: Scratchpad[np.int32], n: Scratchpad[np.int32], nk: Scratchpad[np.int32]):
        c = self.c
        if self.layers[0].fused:
            pend = None
            for layer in self.layers:
                x, pend = layer.fused_body(x, pend, angles, pos, n, nk)
            # the last layer's residual and the final norm made in the head's GEMV
            logits, _, _ = iron_q4.sandwich_linear(pend, x, None, self.norm, c.dec_eps, self.head)
            return logits.reshape(1, c.vocab)
        for layer in self.layers:
            x = layer(x, angles, pos, n, nk)
        return F.linear(F.rms_norm(x, (c.dec_hidden,), self.norm, c.dec_eps), self.head, precision=ENC_PREC)


# --- the host's tables and the export ---------------------------------------------------------

SUBSAMPLER = [f"{ENC_P}pre_encode.conv.{i}.{n}" for i in (0, 2, 3, 5, 6) for n in ("weight", "bias")]


def write_safetensors(path: Path, tensors: dict) -> None:
    """float32 tensors as a safetensors file (the host reads it with internal/safetensors)."""
    header, blobs, at = {}, [], 0
    for name, x in tensors.items():
        b = np.ascontiguousarray(np.asarray(x, "<f4")).tobytes()
        header[name] = dict(dtype="F32", shape=list(np.shape(x)), data_offsets=[at, at + len(b)])
        blobs.append(b)
        at += len(b)
    raw = json.dumps(header).encode()
    raw += b" " * (-(8 + len(raw)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)


VOCAB = "vocab.json"


def write_vocab(src: Path, dst: Path) -> None:
    """The part of tokenizer.json the host decodes with (cohereasr.LoadVocab): the model's type,
    vocab and byte_fallback, the added tokens and the decoder. Not the merges nor the normalizer
    (encoding, which the host does not do: its prompt is special tokens), nor the name
    tokenizer.json, which an export may not hold as text (internal/finish), and which
    internal/tokenizer could not make binary (its SentencePiece Precompiled normalizer)."""
    t = json.loads(src.read_text(encoding="utf-8"))
    m = t["model"]
    v = dict(model=dict(type=m["type"], vocab=m["vocab"], byte_fallback=m.get("byte_fallback", False)),
             added_tokens=[dict(id=a["id"], content=a["content"], special=a.get("special", False)) for a in t.get("added_tokens", [])],
             decoder=t["decoder"])
    dst.write_text(json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")


def write_tables(out: Path, w, root: Path) -> None:
    """decoder/embed.bin (the token embeddings, bf16 rows, which the host looks up),
    subsampler.safetensors (the host's convolutions), vocab.json (write_vocab) and the
    checkpoint's settings the host reads."""
    e = w[DEC_P + "embedding.token_embedding.weight"]
    with open(out / "decoder" / "embed.bin", "wb") as fh:
        for r in range(0, e.shape[0], 8192):
            fh.write(bf(e[r : r + 8192]).tobytes())
    write_safetensors(out / "subsampler.safetensors", {n: f32(w[n]) for n in SUBSAMPLER})
    for f in ("config.json", "generation_config.json"):
        shutil.copyfile(root / f, out / f)
    write_vocab(root / "tokenizer.json", out / VOCAB)


def encoder_inputs(c: Config, rng, nk: int) -> dict:
    """A check's encoder inputs: random rows for the chunk's nk positions, zeros after them."""
    x = np.zeros((c.rows, c.flat), np.float32)
    x[:nk] = rng.uniform(0, 1, (nk, c.flat))
    mask = np.zeros((c.rows, c.hidden), np.float32)
    mask[:nk] = 1
    return dict(x=bf(x), mask=bf(mask))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="a Cohere Transcribe repository (config.json, model.safetensors, tokenizer.json, generation_config.json)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", nargs="*", default=["encoder", "decoder"])
    ap.add_argument("--precision", choices=["MEDIUM", "HIGHEST"], default="MEDIUM",
                    help="the encoder's GEMMs: MEDIUM (bfp16 activations) or HIGHEST (bf16)")
    ap.add_argument("--decoder", choices=["q8", "bf16"], default="q8", help="the decoder's weights")
    ap.add_argument("--dec-fused", choices=["on", "off"], default="on", help="the decoder's adds and norms in its GEMVs (DEC_FUSED)")
    ap.add_argument("--enc-weights", choices=["bfp16", "medium"], default=ENC.weights, help="the encoder's linear weights (EncoderFormats)")
    ap.add_argument("--enc-mha", choices=["mha", "image"], default=ENC.mha, help="the encoder's attention (EncoderFormats)")
    ap.add_argument("--enc-silu", choices=["f32", "iron"], default=ENC.silu, help="the encoder's SiLUs (EncoderFormats)")
    ap.add_argument("--head-pad", type=int, default=0, help="the encoder's heads padded to (a multiple of 64; 0: the next one)")
    ap.add_argument("--split", type=int, default=SPLIT, help="encoder blocks a command runs")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--enc-layers", type=int, default=0, help="keep only the encoder's first N blocks (a check of where it drifts)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="npu2")
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args(argv)
    global ENC_PREC, DEC_FMT
    ENC_PREC = getattr(Precision, a.precision)
    DEC_FMT = a.decoder
    DEC_FUSED["on"] = a.dec_fused == "on"
    ENC.weights, ENC.mha, ENC.silu = a.enc_weights, a.enc_mha, a.enc_silu
    install_linear()
    bind_device(a.device, a.cols)
    c = dataclasses.replace(Config.of(a.root), head_pad=a.head_pad, split=max(1, a.split)).checked()
    if a.enc_layers:
        c = dataclasses.replace(c, layers=a.enc_layers)
    w = (RandomWeights if a.random else Safetensors)(a.root / "model.safetensors")
    rng = np.random.default_rng(0)
    meta = dict(config=dataclasses.asdict(c), decoder_weights=DEC_FMT, decoder_fused=DEC_FUSED["on"] and DEC_FMT != "bf16", encoder_weights=ENC.weights, encoder_silu=ENC.silu, rows=c.rows,
                frames=c.frames, positions=c.positions, flat=c.flat, pad=c.pad, cache=c.cache)
    a.out.mkdir(parents=True, exist_ok=True)
    if "encoder" in a.only:
        t0 = time.time()
        g = Encoder(c, w)
        cg = g.compile(x=(c.rows, c.flat), mask=(c.rows, c.hidden))
        m = export_graph(cg, a.out / "encoder", "encoder", meta)
        print(f"encoder: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if a.check and ENC.weights == "bfp16":
            print("encoder: no check (IRON's reference of flm.ProjectionGEMM takes no packed B; --enc-weights medium for one)", flush=True)
        elif a.check:
            write_check(g, m, a.out / "encoder", encoder_inputs(c, rng, c.positions), dict(nk=c.positions))
    if "decoder" in a.only:
        t0 = time.time()
        g = Decoder(c, w)
        cg = g.compile(x=(1, c.dec_hidden), angles=(1, c.dec_head_dim))
        m = export_graph(cg, a.out / "decoder", "decoder", meta)
        print(f"decoder: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if a.check:
            x = rng.standard_normal((1, c.dec_hidden)).astype(np.float32) * 0.05
            ang = rope_table(1, c.dec_head_dim, c.dec_head_dim, c.dec_theta)
            write_check(g, m, a.out / "decoder", dict(x=bf(x), angles=bf(ang)), dict(pos=0, n=1, nk=c.positions))
        t0 = time.time()
        write_tables(a.out, w, a.root)
        print(f"decoder tables: {time.time() - t0:.0f} s", flush=True)
    model = dict(name=a.root.name, kind="cohere_asr", **meta)
    (a.out / "model.json").write_text(json.dumps(model, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
