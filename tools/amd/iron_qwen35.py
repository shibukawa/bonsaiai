"""Qwen3.5 / Qwen3.6 text models (``qwen3_5``, ``qwen3_5_moe``) on IRON's shared decoder (``iron.lm``).

An application of amd/IRON kept in bonsaiai (IRON has none for Qwen3.5), exported by
``iron_export_lm.py iron_qwen35:Qwen35``. Its shape is read from the checkpoint's ``config.json`` (the
root, or its ``text_config``); the structure follows transformers' modeling_qwen3_5.py:

- ``layer_types``: ``linear_attention`` layers are Gated DeltaNet (``GatedDeltaNet``),
  ``full_attention`` ones gated attention (``GatedAttention``).
- Gated DeltaNet: ``in_proj_qkv``, ``in_proj_a`` and ``in_proj_b`` are one projection here,
  its rows in iron_gdn's column order (``gdn_layout``), through one depth-wise causal
  convolution of ``linear_conv_kernel_dim`` taps (a and b pass it unchanged: their taps are
  0, 0, 0, 1), then iron_gdn's GatedDeltaRule (silu on q, k and v, the l2 norms, the decay
  and the delta rule), its float32 state a slot per prompt-chunk boundary (``Checkpoints``).
  Its output is RMS-normed per value head (``norm``, a plain weight), times ``silu(z)``
  (``in_proj_z``), and ``out_proj``.
- Gated attention: ``q_proj`` holds each head's query then its gate (``2 head_dim`` rows a
  head); q and k are RMS-normed per head; RoPE turns the first ``partial_rotary_factor`` of
  each head (rotate_half over those columns; text positions, so mrope is plain RoPE); the
  output times ``sigmoid(gate)`` before ``o_proj``.
- Every RMSNorm but the gated one scales by ``1 + weight`` (``RMSNorm.plus_one``).
- The feed-forward is a SwiGLU MLP (``qwen3_5``), or for ``qwen3_5_moe`` (Qwen3.6-35B-A3B,
  ``Qwen35Moe``) 8 of 256 experts and a shared one gated by ``sigmoid(shared_expert_gate)``,
  routed on the device (iron_moe.py): a layer is two commands of the decode step, and the
  experts are q4nx tables read in place. A prompt chunk's experts are routed on the host
  (iron_moep.py). With ``install(places=P)`` a layer's tables hold P places, the experts in
  the export's experts.bin (bonsaiai's pool.go copies the chosen ones in).
"""

import dataclasses

import numpy as np
from ml_dtypes import bfloat16

import iron
import iron.functional as F
from iron import Precision, lm
from iron.lm import (
    Attention,
    CausalConv1d,
    CausalLM,
    Checkpoints,
    DecoderConfig,
    DecoderLayer,
    Linear,
    RMSNorm,
)
from iron.lm.checkpoint import renamed
from iron.operators.copy import Copy
from iron.operators.sigmoid import Sigmoid

import iron_gdn
from iron_hostembed import HostEmbed
import iron_moe
import iron_verify
import iron_moe_ops
import iron_moep

COLUMNS = 8  # the columns GatedDeltaRule spreads over (npu2)
# A decode step's Gated DeltaNet reads and writes the checkpoint slots itself (iron_gdn's slots);
# its in_proj_z is one projection with in_proj, the attention's q, k, v and gate one, and a MoE
# layer's experts one operator (iron_moe_ops' MoEExperts). A prompt chunk's Gated DeltaNet
# convolution and silu are one operator (iron_shortconv's GdnConvChunk) instead of IRON's
# convolution (about 9 operators) and GdnSiLU. (QWEN35_SLOTS, _INZ, _QKVG, _EXPERTS, _CHUNK_CONV
# and _STATE_CHANNELS, the switches for measuring these, were removed 2026-11-26.)
# Qwen3.6 with a prompt chunk (its experts routed on the host, iron_moep.py); without it the
# export is the decode step alone, the prompt run a token at a time.
PROMPT = True

# A dense model's prompt commands: IRON cuts a command when its scratchpad words would pass this
# (packaging.SCRATCHPAD_WORDS, 32), and nothing else bounds its control code. Qwen3.5-2B's q4
# chunk came out as 3 commands, the second over the 64 MiB device heap (CREATE_BO: EINVAL);
# PLaMo 3's and LFM3's 24 (iron_hostple's) cut it shorter. Qwen3.6's routed decode step keeps 32
# (iron_moe.SLOTS).
DENSE_SCRATCHPAD_WORDS = 24


def install_dense() -> None:
    """Cut a dense Qwen3.5's commands at DENSE_SCRATCHPAD_WORDS scratchpad words."""
    from iron.common.image import packaging

    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, DENSE_SCRATCHPAD_WORDS)


# A q6 or q8 dense MLP's gate and up as one table (iron_q4's glu_param): the decode step runs them
# as one operator (QGEMVGlu) in place of two GEMVs, a SiLU and a product.
FUSE_GLU = True

# install()'s formats (iron_q4's), by part: the mixers' projections (Gated DeltaNet's and the
# attention's), a dense MLP's, the head. Empty: all bf16.
QUANT: dict[str, str] = {}


# Qwen3.6 with fewer places than experts (install(places=P), iron_export_lm.py --expert-places):
# a layer's tables hold P places of an expert's tables and the shared expert after them (the
# operators read the shared one as the table's last), the places zeros in the image; every
# expert's tables go to the export's experts.bin (by layer, the gate-up tables of every expert
# then the down ones), from which bonsaiai copies an expert into a place when it is chosen
# (internal/llm/iron/pool.go, as gpt-oss's GPTOSS_EXPERT_PLACES).
POOL = dict(out=None, places=0, layers={})
# with places: every layer's router for the host's guesses of the next layer's experts
# (router-guess.bin, float32 (hidden, experts) a layer) and the decode step's buffer of each
# layer's normed input (the manifest's experts_guess)
GUESS = dict(layers={}, names={})

# A prompt chunk's MoEGroupGateUp takes x in objects of MOE_SB rows on the matrix unit
# (iron_moep.group_operators' sb, stream_x_tiles; the host step's "sb"): 256 tokens' gate-up and down
# 23.9 ms where the rows one or two at a time took 29.9 (iron_moep.py check --experts 256); with each
# expert's strips expanded to bf16 once and the down's rows on the matrix unit too, 17.3 ms.
MOE_SB = 8

# The experts' tables' format by layer (install's experts): q4 (q4nx), or q2k / q3k (iron_lowbit's K
# quants of 2 and 3 bits: Qwen4-35B-A3B on 16 and 24 GB machines); "plan" by layer index, "q4" past it.
# "stats": the columns' importance (tools/ref/ref_qwen4_stats.py's npz: In, Act and N by layer and
# expert), the weights q2k and q3k round each expert's rows with (llama.cpp's imatrix); None: alike.
EXPERTS_FMT = {"plan": {}, "stats": None}


def quantize_experts(weights: list, fmt: str, importance=None) -> np.ndarray:
    """iron_moe.quantize_experts, the 2- and 3-bit formats' rounding (iron_lowbit.quantize, row by
    row) in chunks of 128 rows over threads: numpy lets go of the GIL, and a chunk's temporaries
    stay in the cache (a whole expert at once is bound by memory bandwidth); the same bytes, 2.7
    times as fast (a layer's tables 4.0 -> 1.5 s a 16 experts)."""
    import iron_q4

    if fmt not in iron_q4.KQ_BITS:
        return iron_moe.quantize_experts(weights, fmt, importance)
    import os
    from concurrent.futures import ThreadPoolExecutor

    import iron_lowbit

    bits, C = iron_q4.KQ_BITS[fmt], 128
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as ex:
        out = []
        for i, w in enumerate(weights):
            w = np.asarray(w, np.float32)
            imp = None if importance is None else importance[i]
            parts = list(ex.map(lambda r: iron_lowbit.quantize(w[r : r + C], bits, imp, d_dtype=bfloat16),
                                range(0, w.shape[0], C)))
            q, d, k = (np.concatenate([p[j] for p in parts]) for j in range(3))
            out.append(iron_lowbit.pack(q, d, k, bits).reshape(-1, iron_q4.FORMATS[fmt]))
    return np.concatenate(out)


def q4kf_tables(gu, down, N: int, I: int):
    """A layer's gate | up and down tables in FastFlowLM's Q4_K units (iron_moep's q4kf: the decode
    overlay reads the same, internal/llm/flmdec) from the release's gate_up_proj (N, 2 I, K: the
    gate then the up) and down_proj (N, K, I), the experts over threads (numpy lets go of the GIL);
    the shared expert's place after them zeros (a prompt chunk and a decode step run it from its own
    projections)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as ex:
        parts = list(ex.map(lambda e: iron_moep.q4kf_expert(gu[e, :I], gu[e, I:], down[e]), range(N)))
    B = iron_moep.Q4KF_BYTES
    g = np.zeros(((N + 1) * iron_moep.Q4KF_GU_UNITS, B), np.uint8)
    d = np.zeros(((N + 1) * iron_moep.Q4KF_DN_UNITS, B), np.uint8)
    for e, (a, b) in enumerate(parts):
        g[e * iron_moep.Q4KF_GU_UNITS : (e + 1) * iron_moep.Q4KF_GU_UNITS] = a
        d[e * iron_moep.Q4KF_DN_UNITS : (e + 1) * iron_moep.Q4KF_DN_UNITS] = b
    return g, d


def expert_importance(layer: int, n: int):
    """By expert (n of them, then the shared one), the gate-up's and the down's column weights from
    EXPERTS_FMT's stats: each expert's mean square input, the layer's mean for those it never saw
    (and for the shared one, which every row runs); None without stats, or for a layer they do not
    hold (Qwen4's MTP layer)."""
    st = EXPERTS_FMT["stats"]
    if st is None or layer >= len(st["N"]):
        return None
    N = st["N"][layer].astype(np.float64)
    seen = N > 0
    out = []
    for key in ("In", "Act"):
        s = st[key][layer].astype(np.float64)
        mean = s[seen].sum(0) / max(N[seen].sum(), 1)
        rows = [s[e] / N[e] if seen[e] else mean for e in range(n)] + [mean]
        out.append([np.maximum(r, 1e-8 * r.max()).astype(np.float32) for r in rows])
    return out


def parse_experts_format(plan: str, layers: int) -> dict:
    """An --experts-format: a format for every layer (q2k), or ranges of them ("0-23:q2k,24-39:q3k")."""
    out = {}
    for part in plan.split(","):
        part = part.strip()
        if ":" not in part:
            out.update({l: part for l in range(layers)})
            continue
        span, fmt = part.split(":")
        lo, _, hi = span.partition("-")
        out.update({l: fmt for l in range(int(lo), int(hi or lo) + 1)})
    bad = sorted(set(out.values()) - {"q4", "q2k", "q3k", "q4kf"})
    if bad:
        raise SystemExit(f"--experts-format {plan}: no format {bad} (q4, q2k, q3k, q4kf)")
    return out


def expert_fmt(layer: int) -> str:
    return EXPERTS_FMT["plan"].get(layer, "q4")


def install(attn: str = "q8", mlp: str = "q4", head: str = "q4", places: int = 0, out=None) -> None:
    """Build Qwen3.5 with its projections in these formats ("q4", "q6", "q8" or "bf16"), F.linear
    running iron_q4's on them. The router and the experts' tables are as they are without it.
    ``places`` (Qwen3.6): the places of a layer's experts' tables, 0 for one an expert; ``out``
    the export's directory (experts.bin)."""
    import iron_q4

    for part, fmt in dict(attn=attn, mlp=mlp, head=head).items():
        if fmt not in ("q4", "q6", "q8", "bf16"):
            raise ValueError(f"{part} in {fmt}: q4, q6, q8 or bf16")
    if places and out is None:
        raise ValueError("places: out names the export's directory for experts.bin")
    iron_q4.install_linear()
    QUANT.update(attn=attn, mlp=mlp, head=head)
    POOL.update(out=out, places=int(places or 0), layers={})
    GUESS.update(layers={}, names={})


@dataclasses.dataclass(frozen=True)
class Qwen35Config(DecoderConfig):
    """``DecoderConfig`` with Qwen3.5's layer kinds, its Gated DeltaNet's shape and partial RoPE."""

    rope_theta: float = dataclasses.field(metadata={"json": "rope_parameters.rope_theta"})
    partial_rotary_factor: float = dataclasses.field(
        default=1.0, kw_only=True, metadata={"json": "rope_parameters.partial_rotary_factor"})
    layer_types: tuple[str, ...] = dataclasses.field(kw_only=True, metadata={"convert": tuple})
    linear_conv_kernel_dim: int = dataclasses.field(default=4, kw_only=True)
    linear_key_head_dim: int = dataclasses.field(default=128, kw_only=True)
    linear_value_head_dim: int = dataclasses.field(default=128, kw_only=True)
    linear_num_key_heads: int = dataclasses.field(default=16, kw_only=True)
    linear_num_value_heads: int = dataclasses.field(default=32, kw_only=True)
    num_experts: int = dataclasses.field(default=0, kw_only=True)
    num_experts_per_tok: int = dataclasses.field(default=8, kw_only=True)
    moe_intermediate_size: int = dataclasses.field(default=0, kw_only=True)
    shared_expert_intermediate_size: int = dataclasses.field(default=0, kw_only=True)
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "Qwen35Config":
        """``DecoderConfig.from_json`` on the text model's object (the root or ``text_config``).

        Raises:
            ValueError: ``data`` asks for what is not built: another model, RoPE other than
                the default, attention biases, or experts.
        """
        text = data.get("text_config", data)
        kind = text.get("model_type")
        if kind not in ("qwen3_5_text", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_moe"):
            raise ValueError(f"{source}: model_type {kind!r} is not Qwen3.5")
        rope = text.get("rope_parameters", {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"{source}: RoPE {rope['rope_type']!r} is not built here")
        if text.get("attention_bias"):
            raise ValueError(f"{source}: attention biases are not built here")
        if not text.get("attn_output_gate", True):
            raise ValueError(f"{source}: attention without its output gate is not built here")
        kinds = set(text.get("layer_types", ())) - {"linear_attention", "full_attention"}
        if kinds:
            raise ValueError(f"{source}: layer kinds {sorted(kinds)} are not built here")
        if text.get("num_experts", 0):
            if (text.get("num_experts_per_tok"), text.get("num_experts")) != (8, 256):
                raise ValueError(f"{source}: experts other than 8 of 256 are not built here")
            if text.get("moe_intermediate_size") != 512 or text.get("shared_expert_intermediate_size") != 512:
                raise ValueError(f"{source}: experts of other than 512 are not built here")
            # DecoderConfig's intermediate_size, which a dense layer would read
            text = {**text, "intermediate_size": text["moe_intermediate_size"]}
        return super().from_json(text, source)

    def __post_init__(self):
        super().__post_init__()
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"Qwen35Config: {len(self.layer_types)} layer_types for "
                             f"{self.num_hidden_layers} layers")
        if self.partial_rotary_factor != 1.0:
            object.__setattr__(self, "rotary_dim", int(self.head_dim * self.partial_rotary_factor))

    def linear(self, i: int) -> bool:
        """Whether layer ``i`` is Gated DeltaNet."""
        return self.layer_types[i] == "linear_attention"


class GatedNorm(iron.Graph):
    """transformers' Qwen3_5RMSNormGated: each value head's rows RMS-normed, times ``weight``
    (no ``1 +``), times ``silu(z)``."""

    def __init__(self, dim: int, eps: float):
        self.dim, self.eps = dim, eps
        self.weight = iron.param(dim)

    def body(self, y, z):
        n, width = y.shape
        h = F.rms_norm(y.reshape(n * width // self.dim, self.dim), (self.dim,), self.weight, self.eps)
        return h.reshape(n, width) * F.silu(z)


# The decode step's recurrence on the host (--host-gdn, as AMD's FastFlowLM runs it): GatedDeltaRule
# and the gate's activation leave the device, and bonsaiai's host step "gdn" (internal/llm/iron/gdn.go)
# runs the short convolution, the rule and the gated norm on the fused projection's row, reading and
# writing the layer's state slots in place (the operator's layout, iron_gdn's). A prompt chunk and a
# check of drafts keep the device's operators.
HOST_GDN = {"on": False, "states": []}


def host_written_dtypes() -> None:
    """IRON views a buffer no step names as bf16 (Image.buffer_dtype): the state slots only the
    gdn host step writes in a decode step (HOST_GDN) take their own dtype (float32) instead, so
    the decode version's manifest lists them as the other versions do (the checkpoints, the
    convolution's pairs). Installed once, for HOST_GDN's states alone."""
    from iron.common.image import sequence as seq

    if getattr(seq.Image.buffer_dtype, "host_gdn", False):
        return
    plain = seq.Image.buffer_dtype

    def buffer_dtype(self, ref):
        if ref.nbytes is None and not any(r.root == ref.root for st in self.steps for r in st.buffers):
            for state in HOST_GDN["states"]:
                if state.name == ref.root:
                    return np.dtype(state.dtype)
        return plain(self, ref)

    buffer_dtype.host_gdn = True
    seq.Image.buffer_dtype = buffer_dtype


class GdnHost:
    """The host step of a decode step's Gated DeltaNet (HOST_GDN): ``bonsaiai`` names it for bonsaiai,
    which runs it in Go; it reads the projection's row (before the convolution), z (before the gate's
    activation) and the convolution's taps, and writes the gated norm's output (without its weight,
    which out_proj holds) and the state slots."""

    def __init__(self, layer: int, shape, conv: int, eps: float, gate: str, dt_bias, A):
        H, KH, dk, dv = shape
        self.bonsaiai = dict(kind="gdn", layer=layer, gdn=dict(
            heads=H, key_heads=KH, key_dim=dk, value_dim=dv, columns=COLUMNS, conv=conv, eps=float(eps),
            gate=gate, dt_bias=[float(x) for x in dt_bias], a=[float(x) for x in A]))

    def __call__(self, *args):
        raise NotImplementedError("gdn runs in bonsaiai (internal/llm/iron/gdn.go), not in IRON's host steps")


class GatedDeltaNet(iron.Graph):
    """Qwen3.5's linear attention, as the checkpoint's ``linear_attn`` names it (module docstring)."""

    def __init__(self, c: Qwen35Config, fold: bool = False, prompt: bool = False):
        E = c.hidden_size
        H, KH = c.linear_num_value_heads, c.linear_num_key_heads
        # fold (a model with a decode step only): the short convolution and the gated norm in
        # GatedDeltaRule (iron_gdn's conv and norm), the convolution's rows before the call in
        # the state's first pair of each column, the norm's weight in out_proj. With prompt too
        # (a prompt chunk besides): the chunk runs IRON's convolution on a state of its own and
        # the plain operator past each column's pair (iron_gdn's pairs), and the host copies the
        # convolution's rows between the two around the chunk (bonsaiai's conv_pairs).
        self.fold, self.prompt = fold, prompt
        dk, dv, K = c.linear_key_head_dim, c.linear_value_head_dim, c.linear_conv_kernel_dim
        self.shape = (H, KH, dk, dv)
        self.qkv = 2 * KH * dk + H * dv
        self.seg = iron_gdn.column_widths(H, KH, dk, dv, COLUMNS)
        self.in_proj_qkv = Linear(E, self.qkv, False, precision=c.precision)
        self.in_proj_a = Linear(E, H, False, precision=c.precision)
        self.in_proj_b = Linear(E, H, False, precision=c.precision)
        self.in_proj_z = Linear(E, H * dv, False, precision=c.precision)
        self.conv1d = iron.Graph()
        self.conv1d.weight = iron.param(self.qkv, 1, K)
        self.dt_bias = iron.param(H)
        self.A_log = iron.param(H)
        self.norm = GatedNorm(dv, c.eps)
        self.out_proj = Linear(H * dv, E, False, precision=c.precision)
        self.config = c  # the fused projection and convolution are made once loaded
        extra = COLUMNS * 2 * dk * iron_gdn.SLICE if fold else 0
        self.state = Checkpoints.of((H * dk * dv + extra,), c.max_seq_len, c.prefill_chunk, np.float32)
        self.words = None
        self.layer_index = 0  # the host step's (HOST_GDN), set by the model's layer
        self.gate = "silu"  # the gated norm's activation of z (HOST_GDN; Qwen4's is sigmoid)
        self.host_y = iron.state((1, H * dv), bfloat16) if HOST_GDN["on"] and fold else None
        R = iron_verify.ROWS["rows"]
        self.verify_base = 0
        if R and fold and iron_verify.ROWS["slots"]:
            # the version checking drafts (iron_verify) with their states in R spare slots after the
            # checkpoints': a check writes the state after each of its rows there and the next one
            # reads the one after the last row kept in place (the call's verify_slot); the host puts
            # it into its checkpoint slot only before another kind of call (iron.Model's flush)
            n = (c.max_seq_len - 1) // c.prefill_chunk + 2
            self.state = Checkpoints(iron.state((n + R, H * dk * dv + extra), np.float32), c.prefill_chunk)
            self.verify_base = n
        elif R and fold:
            # the version checking drafts (iron_verify): the state after each of its rows, from
            # which the host puts back the one after the last draft kept (the last's also into
            # the slot)
            self.rows_state = iron.state((R, H * dk * dv + extra), np.float32)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        c = self.config
        H, KH, dk, dv = self.shape
        W = COLUMNS * iron_gdn.column_widths(H, KH, dk, dv, COLUMNS)  # with the columns' padding
        # The fused projection and convolution, made from the checkpoint's own (bound here, so
        # that nothing reads them from the checkpoint).
        self.in_proj = Linear(c.hidden_size, W, False, precision=c.precision)
        self.in_proj._bound = True
        if not self.fold or self.prompt:
            self.conv = CausalConv1d(c, W, c.linear_conv_kernel_dim)
            self.conv._bound = True
        order = iron_gdn.gdn_layout(H, KH, dk, dv, COLUMNS)
        rows = np.concatenate([np.asarray(p.weight) for p in (self.in_proj_qkv, self.in_proj_a, self.in_proj_b)])
        self.in_proj.weight = iron.param(np.ascontiguousarray(iron_gdn.padded(rows)[order]))
        # in_proj_z's rows after the fused projection's: a decode step's one QGEMV whose
        # output is cut, a prompt chunk's GEMM on each run of rows (Linear.split)
        HV = H * dv
        self.runs = (W, HV)
        fused = Linear(c.hidden_size, W + HV, False, precision=c.precision)
        fused._bound = True
        fused.weight = iron.param(np.ascontiguousarray(np.concatenate(
            [np.asarray(self.in_proj.weight), np.asarray(self.in_proj_z.weight)])))
        self.in_proj, self.in_proj_z = fused, None
        if self.fold:
            # the norm's weight on out_proj's input columns (each value head's dv)
            w = np.asarray(self.out_proj.weight, np.float32) * np.tile(np.asarray(self.norm.weight, np.float32), H)
            self.out_proj.weight = iron.param(w.astype(np.asarray(self.out_proj.weight).dtype))
            if self.prompt:  # the chunk's norm without its weight (out_proj holds it)
                self.norm.weight = iron.param(np.ones(dv, np.asarray(self.norm.weight).dtype))
            else:
                self.norm = None
        w = np.asarray(self.conv1d.weight)
        K = w.shape[-1]
        taps = np.zeros((self.qkv + 2 * H, 1, K), w.dtype)
        taps[: self.qkv] = w
        taps[self.qkv :, 0, K - 1] = 1  # a and b: the row itself
        taps = iron_gdn.padded(taps)[order]
        # A row per tap, as CausalConv1d.load_state_dict makes them.
        rows = iron.param(np.ascontiguousarray(taps.reshape(len(order), K).T))
        if self.fold:
            self.taps = rows
        if not self.fold or self.prompt:
            self.conv.weight = iron.param(np.ascontiguousarray(taps))
            self.conv.taps = rows
        A = -np.exp(np.asarray(self.A_log, np.float32))
        self.words = iron_gdn.head_words(np.asarray(self.dt_bias, np.float32), A)
        # HOST_GDN's, as numbers (an array here would be taken for a weight)
        self.host_heads = (tuple(float(x) for x in np.asarray(self.dt_bias, np.float32)), tuple(float(x) for x in A))
        # read once here: the fused copies are what the device holds
        self.in_proj_qkv = self.in_proj_a = self.in_proj_b = self.conv1d = None
        self.dt_bias = self.A_log = None

    def body(self, x, call):
        H, KH, dk, dv = self.shape
        shape = dict(heads=H, key_heads=KH, key_dim=dk, value_dim=dv, words=self.words)
        if self.in_proj_z is None:  # in_proj_z in in_proj (load_state_dict)
            p, z = self.in_proj.split(x, *self.runs)
            zf = lambda: z  # noqa: E731
        else:
            p = self.in_proj(x)
            zf = lambda: self.in_proj_z(x)  # noqa: E731
        read, write = self.state.at(call)
        if iron_verify.is_rows(x) and self.fold:
            return self.rows_body(x, p, zf(), write, shape, call)
        if call.prompt:  # silu once before the operator, which reads each row once a slice
            GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS), pairs=self.fold, presilu=True)
            raw = iron_gdn.silu_raw(H, KH, dk, dv, COLUMNS)
            if p.valid.get(0) is not None and self.conv.bias is None:
                # the convolution and the silu as one operator (iron_shortconv's GdnConvChunk)
                import iron_shortconv

                cr, cw = self.conv.state.at(call)
                u, fin = iron_shortconv.gdn_conv_chunk_operator(COLUMNS).step(
                    p, self.conv.taps, Copy.step(cr), rows=p.shape[0], width=p.shape[1],
                    taps_n=self.conv.taps.shape[0], raw=raw)
                Copy.step(fin, cw)
            else:
                u = iron_gdn.silu_operator(COLUMNS).step(self.conv(p, call), seg=self.seg, raw=raw)
            y, final = GDR.step(u, Copy.step(read, dtype=np.float32), **shape)
            Copy.step(final, write, dtype=np.float32)
            return self.out_proj(self.norm(y, zf()))
        if self.fold and self.host_y is not None:  # HOST_GDN: the rule on the host
            c = self.config
            if not any(st is self.state.slots for st in HOST_GDN["states"]):
                HOST_GDN["states"].append(self.state.slots)
            host_written_dtypes()
            iron.on_host(GdnHost(self.layer_index, self.shape, c.linear_conv_kernel_dim, c.eps, self.gate,
                                 *self.host_heads), p, zf(), self.taps,
                         writes=(self.host_y, self.state.slots))
            return self.out_proj(self.host_y)
        if self.fold:
            c = self.config
            GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS), c.linear_conv_kernel_dim, float(c.eps))
            # the operator reads and writes the checkpoint slots itself (iron_gdn's slots)
            slots = self.state.slots
            n, size = slots.shape[0], slots.shape[1]
            C = self.state.chunk
            GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS), c.linear_conv_kernel_dim,
                                        float(c.eps), slots=n)
            whole = slots.reshape(n * size)
            y, _ = GDR.step(p, zf(), self.taps, whole, whole,
                            read_at=((call.start - 1) // C + 1) * size,
                            write_at=(call.position // C + 1) * size, **shape)
            return self.out_proj(y)
        GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS))
        y, final = GDR.step(self.conv(p, call), Copy.step(read, dtype=np.float32), **shape)
        Copy.step(final, write, dtype=np.float32)
        return self.out_proj(self.norm(y, zf()))

    def rows_body(self, x, p, z, write, shape, call):
        """The version checking drafts: the decode step's operator over its few rows in one call
        (iron_gdn's steps), each row run as a decode step's, the state after each kept: each row's
        to rows_state, the last row's also to the slot."""
        c = self.config
        H, KH, dk, dv = self.shape
        R = x.shape[0]
        slots = self.state.slots
        if self.verify_base:  # the slot verify_slot read in place, the rows' states into the spare slots
            n, size = slots.shape[0], slots.shape[1]
            GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS), c.linear_conv_kernel_dim, float(c.eps),
                                        steps=R, slots=n)
            whole = slots.reshape(n * size)
            y, _ = GDR.step(p, z, self.taps, whole, whole, read_at=call.verify_slot * size,
                            rows_at=self.verify_base * size, **shape)
            return self.out_proj(y)
        # the slot read in place (read_at) and the rows' states straight into rows_state: one copy
        # of 2.2 MB (Qwen4's), the last row's into the slot, where three were 0.36 ms each
        n, size = slots.shape[0], slots.shape[1]
        GDR = iron_gdn.gdn_operator(COLUMNS, H // (2 * COLUMNS), c.linear_conv_kernel_dim, float(c.eps),
                                    steps=R, slots=n)
        y, finals = GDR.step(p, z, self.taps, slots.reshape(n * size), self.rows_state.reshape(R * size),
                             read_at=((call.start - 1) // self.state.chunk + 1) * size, **shape)
        Copy.step(finals[(R - 1) * size :], write, dtype=np.float32)
        return self.out_proj(y)


class GatedAttention(Attention):
    """``Attention`` whose ``q_proj`` also gives a gate per head column, ``sigmoid(gate)`` times
    the heads' output before ``o_proj``; q and k normed per head."""

    def __init__(self, c, i: int):
        super().__init__(c, i, norms="qk")

    def projections(self, c) -> None:
        super().projections(c)
        H, D = self.heads, self.head_dim
        self.q_proj = Linear(c.hidden_size, 2 * H * D, False, precision=c.precision)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        H, G, D = self.heads, self.groups, self.head_dim
        w = np.asarray(self.q_proj.weight).reshape(H, 2, D, -1)
        q, gate = w[:, 0].reshape(H * D, -1), w[:, 1].reshape(H * D, -1)
        # q, k, v and the gate as one projection (rows in that order): a decode step's one QGEMV
        # whose output is cut, a prompt chunk's GEMM on each run of its rows (Linear.split)
        self.runs = (H * D, G * D, G * D, H * D)
        E = w.shape[-1]
        self.qkvg = Linear(E, sum(self.runs), False, precision=self.q_proj.precision)
        self.qkvg._bound = True
        rows = [q, np.asarray(self.k_proj.weight), np.asarray(self.v_proj.weight), gate]
        self.qkvg.weight = iron.param(np.ascontiguousarray(np.concatenate(rows)))
        self.q_proj = self.k_proj = self.v_proj = None
        self.gate = None

    def body(self, x, cache, call, angles=None):
        """A decode step's attention on the fused projection: q and k are one contiguous run of
        its output (18 heads of Qwen3.6), RMS-normed per head by one operator (iron_headnorm, a
        weight row of q's heads then k's) and turned by one RoPE over their first rotary columns,
        where the step's q and k take the same angles."""
        n, H, G, D = x.shape[0], self.heads, self.groups, self.head_dim
        if (n != 1 or angles is None or angles[0] is not angles[1]
                or self.v_norm or iron_verify.is_rows(x)):
            return super().body(x, cache, call, angles)
        import iron_headnorm
        import iron_q4

        entry = iron_q4._Q4.get(id(self.qkvg.weight))
        if entry is None or entry[0] is not self.qkvg.weight:  # bf16: no QGEMV to cut
            return super().body(x, cache, call, angles)
        _, rows, K, fmt = entry
        QK = (H + G) * D
        if getattr(self, "_qk", None) is None:
            self._qn = iron.param(np.tile(np.asarray(self.q_norm.weight, np.float32), H).astype(bfloat16))
            self._kn = iron.param(np.tile(np.asarray(self.k_norm.weight, np.float32), G).astype(bfloat16))
            self._qk = iron.state((QK,), bfloat16)  # q's heads then k's, normed, for one RoPE
        whole = iron_q4.q_linear(x.reshape(K), self.qkvg.weight, rows, K, fmt)
        v = whole[QK : QK + G * D]
        self._gate = whole[QK + G * D :].reshape(1, H * D)
        Norm = iron_headnorm.HeadRMSNorm
        Norm.step(whole[: H * D].reshape(1, H * D), self._qk[: H * D].reshape(1, H * D), weight=self._qn,
                  epsilon=self.eps, head_dim=D)
        Norm.step(whole[H * D : QK].reshape(1, G * D), self._qk[H * D :].reshape(1, G * D), weight=self._kn,
                  epsilon=self.eps, head_dim=D)
        qk = self.rotate(self._qk.reshape(H + G, D), angles[0])
        q, k = qk[:H].reshape(n, H, D), qk[H:].reshape(n, G, D)
        o = cache.attend(call, q, k, v.reshape(n, G, D), scale=self.scaling)
        return self.output(o, x)

    def project(self, x, **gemv) -> list:
        q, k, v, self._gate = self.qkvg.split(x, *self.runs)
        return [q, k, v]

    def output(self, o, x):
        g, self._gate = Sigmoid.step(self._gate), None
        return self.o_proj(o * g)


class Qwen35Layer(DecoderLayer):
    """Layer ``i``: Gated DeltaNet or gated attention, then the feed-forward, pre-normed."""

    # GatedDeltaNet's fold (the decode step's convolution and gated norm in its operator), with a
    # prompt chunk too (GatedDeltaNet's prompt: the host copies the convolution's rows between
    # the two around a chunk, bonsaiai's conv_pairs)
    fold = True
    prompt = True

    def __init__(self, c: Qwen35Config, i: int):
        if c.linear(i):
            super().__init__(c, i, self_attn=iron.Graph(), cache=iron.Graph())
            del self.self_attn, self.cache
            self.linear_attn = GatedDeltaNet(c, self.fold, self.fold and self.prompt)
        else:
            super().__init__(c, i, GatedAttention(c, i))
            self.linear_attn = None

    def mix(self, h, call):
        if self.linear_attn is not None:
            return self.linear_attn(h, call)
        return super().mix(h, call)

    def body(self, x, call):
        # A decode step's two residuals added in the blocks' last projections' GEMVs (iron_q4's
        # into_linear: out_proj or o_proj, and down_proj), not by adds of their own
        if call.prompt or x.shape[0] != 1 or not QUANT or iron_verify.is_rows(x):
            return super().body(x, call)
        import iron_q4

        last = self.linear_attn.out_proj if self.linear_attn is not None else self.self_attn.o_proj
        with iron_q4.into_linear(last, x) as st:
            y = self.mix(self.input_layernorm(x), call)
        h = y if st["used"] else x + y
        with iron_q4.into_linear(self.mlp.down_proj, h) as st:
            y = self.mlp(self.post_attention_layernorm(h))
        return y if st["used"] else h + y


class Qwen35(HostEmbed, CausalLM):
    """Qwen3.5 on ``config``'s shape and a checkpoint's ``weights``."""

    config = Qwen35Config
    layer_class = Qwen35Layer
    # With install(), the token embeddings go to the host (iron_hostple's embed.bin, embed_rows
    # of a call's rows on the device, as PLaMo 3's and LFM3's): 0.47 GiB of 0.8B's bf16, 0.95 of
    # 2B's. Qwen35Moe's routed decode step keeps them.
    host_tables = True

    def __init__(self, config: Qwen35Config, weights):
        # A multimodal checkpoint's text model is model.language_model; its
        # vision tower (model.visual) and multi-token prediction head (mtp)
        # are left out (renamed's namespaces are new, so dropping them leaves
        # weights as it was).
        weights = renamed(weights, {"model.language_model": "model"})
        vars(weights).pop("mtp", None)
        if "model" in vars(weights):
            vars(weights.model).pop("visual", None)
        super().__init__(config, weights)
        for i, layer in enumerate(self.layers):
            if config.linear(i):
                layer.rope = None
        RMSNorm.plus_one(self)
        self.host_embed = False
        if QUANT:
            self.quantize(QUANT)
            if self.host_tables:
                self.embed_on_host()



    def bonsaiai_conv_pairs(self) -> list:
        """For bonsaiai: each folded Gated DeltaNet layer's two homes of the convolution's rows
        (the state's pair ahead of each column's run, the decode step's; the convolution's own
        state, the prompt chunk's), which the host copies between around a prompt chunk."""
        out = []
        for i, layer in enumerate(self.layers):
            g = layer.linear_attn
            if g is None or not (g.fold and g.prompt):
                continue
            H, KH, dk, dv = g.shape
            pair = 2 * dk * iron_gdn.SLICE
            out.append(dict(state=f"model.layers.{i}.linear_attn.state.slots",
                            conv=f"model.layers.{i}.linear_attn.conv.state.slots",
                            columns=COLUMNS, seg=iron_gdn.column_widths(H, KH, dk, dv, COLUMNS),
                            rows=self.config.linear_conv_kernel_dim - 1, pair=pair,
                            run=(H // (2 * COLUMNS) * (dv // iron_gdn.SLICE) + 1) * pair))
        return out

    def quantize(self, fmts: dict) -> None:
        """Put the loaded projections in ``fmts``' formats (``install``)."""
        import iron_q4

        def q(holder, name, fmt):
            if fmt != "bf16":
                setattr(holder, name, iron_q4.q_param(np.asarray(getattr(holder, name), np.float32), fmt))

        for layer in self.layers:
            if layer.linear_attn is not None:
                g = layer.linear_attn
                for lin in (g.in_proj, g.in_proj_z, g.out_proj):
                    if lin is not None:
                        q(lin, "weight", fmts["attn"])
            else:
                a = layer.self_attn
                for lin in (a.qkvg, a.o_proj):
                    q(lin, "weight", fmts["attn"])
            if not isinstance(layer.mlp, SparseMoe):
                mlp = layer.mlp
                if fmts["mlp"] in ("q6", "q8") and FUSE_GLU:
                    # gate and up as one table: the decode step's one operator (iron_q4's QGEMVGlu)
                    # in place of two GEMVs, a SiLU and a product; the others read it in parts
                    iron_q4.install_glu()
                    mlp.gu = iron_q4.glu_param(np.asarray(mlp.gate_proj.weight, np.float32),
                                               np.asarray(mlp.up_proj.weight, np.float32), fmts["mlp"])
                    mlp.gate_proj = mlp.up_proj = None
                    q(mlp.down_proj, "weight", fmts["mlp"])
                    continue
                for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                    q(lin, "weight", fmts["mlp"])
            else:  # the prompt chunk's shared expert
                for lin in layer.mlp.shared:
                    q(lin, "weight", fmts["mlp"])
        # the head its own quantized copy where it is tied: the embeddings stay bf16
        q(self.lm_head, "weight", fmts["head"])


class SparseMoe(iron.Graph):
    """Qwen3.6's ``mlp``: the router (``gate``), the 256 ``experts`` and the ``shared_expert``
    with its ``shared_expert_gate``; on the device MoERoute, MoEGateUp and MoEDown (iron_moe.py)."""

    def __init__(self, c: Qwen35Config, index: int):
        E, I, N = c.hidden_size, c.moe_intermediate_size, c.num_experts
        self.index, self.hidden, self.inter, self.n = index, E, I, N
        self.gate = Linear(E, N, False, precision=c.precision)
        self.experts = iron.Graph()
        self.experts.gate_up_proj = iron.param(N, 2 * I, E)
        self.experts.down_proj = iron.param(N, E, I)
        self.shared_expert = iron.Graph()
        S = c.shared_expert_intermediate_size
        for name, shape in (("gate_proj", (S, E)), ("up_proj", (S, E)), ("down_proj", (E, S))):
            setattr(self.shared_expert, name, Linear(shape[1], shape[0], False, precision=c.precision))
        self.shared_expert_gate = Linear(E, 1, False, precision=c.precision)
        self.precision = c.precision
        R = iron_verify.ROWS["rows"]
        if R:  # the version checking drafts (rows_body): each row's routing weights, its output
            self.rows_w = iron.state((R, iron_moe_ops.WV), bfloat16)
            self.rows_y = iron.state((R, E), bfloat16)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        E, I, N = self.hidden, self.inter, self.n
        gu = np.asarray(self.experts.gate_up_proj, np.float32)
        down = np.asarray(self.experts.down_proj, np.float32)
        sh = self.shared_expert
        tables = [iron_moe_ops.gu_table(gu[e, :I], gu[e, I:]) for e in range(N)]
        tables.append(iron_moe_ops.gu_table(np.asarray(sh.gate_proj.weight, np.float32),
                                             np.asarray(sh.up_proj.weight, np.float32)))
        self.fmt = expert_fmt(self.index)  # the tables' blocks (q4nx, or q2k / q3k, or q4kf)
        if self.fmt == "q4kf":
            gu_t, dn_t = q4kf_tables(gu, down, N, I)
        else:
            imp = expert_importance(self.index, N) if self.fmt != "q4" else None
            gu_t = quantize_experts(tables, self.fmt, imp[0] if imp else None)
            downs = [down[e] for e in range(N)] + [np.asarray(sh.down_proj.weight, np.float32)]
            dn_t = quantize_experts(downs, self.fmt, imp[1] if imp else None)
        self.gu_bytes = gu_t.nbytes // (N + 1)
        self.down_bytes = dn_t.nbytes // (N + 1)
        # the places (POOL), or every expert: a layer outside the pool (Qwen4's MTP layer, pooled False)
        P = self.places = (POOL["places"] or N) if getattr(self, "pooled", True) else N
        if P < N and self.fmt == "q4kf":
            raise SystemExit("--experts-format q4kf: every expert in its place (no --expert-places)")
        if P < N:  # the places zeros (bonsaiai fills them), then the shared expert; every expert's in experts.bin
            gb, db = gu_t.reshape(-1).view(np.uint8), dn_t.reshape(-1).view(np.uint8)
            self.write_pool(gb[: N * self.gu_bytes], db[: N * self.down_bytes])
            self.write_guess(np.asarray(self.gate.weight, np.float32))
            g = np.zeros(((P + 1) * self.gu_bytes,), np.uint8)
            g[P * self.gu_bytes :] = gb[N * self.gu_bytes :]
            d = np.zeros(((P + 1) * self.down_bytes,), np.uint8)
            d[P * self.down_bytes :] = db[N * self.down_bytes :]
            gu_t, dn_t = g.reshape(-1, gu_t.shape[-1]), d.reshape(-1, dn_t.shape[-1])
        elif P != N:
            raise SystemExit(f"--expert-places {P}: more places than the {N} experts")
        self.gu = iron.param(gu_t)
        self.down = iron.param(dn_t)
        # the router's logits, then the shared expert's gate, padded to whole column blocks
        rows = -(-(N + 1) // 64) * 64
        router = np.zeros((rows, E), bfloat16)
        router[:N] = np.asarray(self.gate.weight)
        router[N] = np.asarray(self.shared_expert_gate.weight)[0]
        self.router = iron.param(router)
        # B's scratchpad image: written once the lowering has placed its words (program_rows)
        self.program = iron.param(np.zeros(4 * iron_moe.SLOTS, np.int32))
        # a prompt chunk's shared expert: its own projections (the table's copy is for the
        # decode step's MoEGateUp and MoEDown)
        self.shared = [sh.gate_proj, sh.up_proj, sh.down_proj]
        self.gate = self.experts = self.shared_expert = self.shared_expert_gate = None

    def write_pool(self, gu, dn):
        """Layer index's every expert's tables into experts.bin after the layers before it (their
        sizes differ by their format: EXPERTS_FMT)."""
        from pathlib import Path

        out = Path(POOL["out"])
        out.mkdir(parents=True, exist_ok=True)
        f = out / "experts.bin"
        if not POOL["layers"] and f.exists():
            f.unlink()  # an earlier export's
        layer = gu.size + dn.size
        if sorted(POOL["layers"]) != list(range(self.index)):
            raise SystemExit(f"experts.bin: layer {self.index} after layers {sorted(POOL['layers'])}")
        offset = sum(e["bytes"] for e in POOL["layers"].values())
        with open(f, "r+b" if f.exists() else "w+b") as fh:
            fh.seek(offset)
            fh.write(np.ascontiguousarray(gu).tobytes())
            fh.write(np.ascontiguousarray(dn).tobytes())
        POOL["layers"][self.index] = dict(offset=offset, gu_bytes=int(self.gu_bytes),
                                          dn_bytes=int(self.down_bytes), bytes=int(layer))

    def write_guess(self, router):
        """Layer index's router (experts, hidden) into router-guess.bin, transposed, after the
        layers before it."""
        from pathlib import Path

        f = Path(POOL["out"]) / "router-guess.bin"
        if not GUESS["layers"] and f.exists():
            f.unlink()  # an earlier export's
        if sorted(GUESS["layers"]) != list(range(self.index)):
            raise SystemExit(f"router-guess.bin: layer {self.index} after layers {sorted(GUESS['layers'])}")
        b = np.ascontiguousarray(router.T, "<f4").tobytes()
        with open(f, "ab") as fh:
            GUESS["layers"][self.index] = fh.tell()
            fh.write(b)

    def body(self, hn, h, call):
        if iron_verify.is_rows(hn):
            return self.rows_body(hn, h, call)
        if call.prompt:
            return self.prompt_body(hn, h, call)
        if self.fmt == "q4kf":  # no decode operator of FastFlowLM's units: the prompt's, the host routing
            return self.picked_body(hn, h, call)
        E, I = self.hidden, self.inter
        if self.places < self.n:
            GUESS["names"][self.index] = hn.name
        Route = iron_moe.route_operator()
        logits = F.linear(hn, self.router, precision=self.precision)
        n = self.router.shape[0]
        w, image = Route.step(logits.reshape(n), self.program, n=n, experts=self.n, picked=self.index)
        call.feedback.append((self.index, image.name))
        iron.on_host(lambda: None)  # command B: the experts, at the offsets the image holds
        e = call.experts[self.index]
        # the two in one operator (iron_moe_ops' MoEExperts)
        EX = iron_moe_ops.experts_operator(self.fmt)
        y = EX.step(self.gu, self.down, hn.reshape(E), w, h.reshape(E), grows=self.gu.shape[0],
                    drows=self.down.shape[0], K=E, NE=I, N=E, picked=self.index,
                    **{f"e{i}": e[i] * self.gu_bytes for i in range(min(len(e), iron_moe_ops.TOP))},
                    **{f"d{i}": e[i] * self.down_bytes for i in range(min(len(e), iron_moe_ops.TOP))})
        iron.on_host(lambda: None)
        A = (iron_moe_ops.TOP + 1) * I
        return y[A : A + E].reshape(1, E)

    def rows_body(self, hn, h, call):
        """The version checking drafts (iron_verify): the router's logits of its few rows, the
        host's routing of each (MoEHost's moe_route_rows: the experts as the call's values
        e<layer>_<8 row + i>, the weights into rows_w), then each row's experts as the decode
        step's (MoEExperts), the offsets those values."""
        R, E = hn.shape
        I = self.inter
        # the router's bf16 GEMV of the decode step over the rows at once (its batches, one matrix;
        # a GEMM takes rows in 256s)
        from iron.operators.gemv import GEMV

        n = self.router.shape[0]
        logits = GEMV.step(self.router.reshape(1, n, E), hn, M=n, K=E, num_batches=R, repeat=R)
        iron.on_host(MoEHost("moe_route_rows", self.index, self.n, R, None), logits, writes=(self.rows_w,))
        e = call.experts[self.index]
        EX = iron_moe_ops.experts_operator(self.fmt)
        A = (iron_moe_ops.TOP + 1) * I
        ys = []
        for r in range(R):
            er = e[8 * r : 8 * r + 8]
            ys.append(EX.step(self.gu, self.down, hn[r].reshape(E), self.rows_w[r],
                              h[r].reshape(E), grows=self.gu.shape[0], drows=self.down.shape[0],
                              K=E, NE=I, N=E, **{f"e{i}": er[i] * self.gu_bytes for i in range(8)},
                              **{f"d{i}": er[i] * self.down_bytes for i in range(8)}))
        iron.on_host(lambda: None)
        if iron_verify.ROWS["slots"]:  # Qwen4: its HcInjectNorm reads each row in place (iron_hc.Rows)
            import iron_hc

            return iron_hc.Rows(ys, A, E, self.rows_y)
        for r, y in enumerate(ys):
            self.rows_y[r : r + 1] = y[A : A + E].reshape(1, E)
        return self.rows_y

    def picked_body(self, hn, h, call):
        """A decode step's experts with q4kf tables: a prompt chunk's of one row (prompt_body) whose
        group operators read the row's 8 experts alone, each at its per-call offset of the tables
        (iron_moep's picked form; the host's route gives the call's values e<layer>_<i>, the experts
        in the tables' order, a row each). Streaming every expert's tables past the cores for the 8
        took 16 ms a layer, this 1.4."""
        moe, (C, E), I = call.moe1, hn.shape, self.inter
        T = iron_moep.TOP
        Copy.step(h, moe.h)
        logits = F.linear(hn, self.router, precision=self.precision)
        iron.on_host(MoEHost("moe_route", self.index, self.n, C, moe, picked=T), logits, hn,
                     writes=(moe.counts, moe.xs))
        g, u, d = self.shared
        Copy.step(d(F.silu(g(hn)) * u(hn)), moe.s)
        GU, D = iron_moep.group_operators(T, sb=MOE_SB, fmt=self.fmt, picked=True)
        e = call.experts[self.index]
        a = GU.step(self.gu, moe.counts, moe.xs, rows=self.gu.shape[0], A=T * C, K=E, NE=I,
                    **{f"e{i}": e[i] * self.gu_bytes for i in range(T)})
        y = D.step(self.down, moe.counts[: 2 * iron_moep.COUNTS], a, rows=self.down.shape[0], A=T * C, KE=I, N=E,
                   **{f"d{i}": e[i] * self.down_bytes for i in range(T)})
        iron.on_host(MoEHost("moe_combine", self.index, self.n, C, moe), moe.h, y, moe.s, writes=(moe.out,))
        return moe.out[:C]

    def prompt_body(self, hn, h, call, moe=None, rows=None):
        """A prompt chunk's experts, the host routing them (iron_moep.py): the router's logits
        on the device; the host's route; the shared expert, MoEGroupGateUp and MoEGroupDown;
        the host's combine into ``call.moe.out``.

        IRON's arena does not count a host step's reads as uses: a buffer the host reads must be
        the last step's output, or a state (h and the shared expert's output are copied into
        one), or a later step may have written over it."""
        moe, (C, E), I = moe or call.moe, hn.shape, self.inter
        Copy.step(h, moe.h)
        logits = F.linear(hn, self.router, precision=self.precision)
        iron.on_host(MoEHost("moe_route", self.index, self.n, C, moe), logits, hn,
                     writes=(moe.counts, moe.xs))
        g, u, d = self.shared
        Copy.step(d(F.silu(g(hn)) * u(hn)), moe.s)
        GU, D = iron_moep.group_operators(self.places, sb=MOE_SB, fmt=self.fmt)  # the places' (all the experts, or fewer)
        A = iron_moep.TOP * C
        a = GU.step(self.gu, moe.counts, moe.xs, rows=self.gu.shape[0], A=A, K=E, NE=I)
        y = D.step(self.down, moe.counts[: 2 * iron_moep.COUNTS], a, rows=self.down.shape[0], A=A, KE=I, N=E)
        iron.on_host(MoEHost("moe_combine", self.index, self.n, C, moe), moe.h, y, moe.s,
                     writes=(moe.out,))
        return moe.out[: rows or call.rows]


class MoEStates:
    """A prompt chunk's states the host writes for every layer's experts (one set: the layers
    run in turn): the counts and x's stream (route), the layer's output (combine). With MOE_SB
    the counts are an object of x (MOE_SB k-blocks of a row, MoEGroupDown reading their first
    words) and x's stream is stream_x_tiles' for ``places`` experts."""

    def __init__(self, C: int, E: int, places: int, suffix: str = "", passes: int = 2):
        A = iron_moep.TOP * C
        sb = MOE_SB
        cw = sb * iron_moep.KT if sb else 2 * iron_moep.COUNTS
        self.counts = iron.state((cw,), bfloat16, name="moe_counts" + suffix)
        # x's stream: each object passes times (q4kf's gate and up read together: once)
        xn = passes * (E // iron_moep.KT) * iron_moep.tile_capacity(A, places, sb) * sb * iron_moep.KT if sb else 2 * A * E
        self.passes = passes
        self.xs = iron.state((xn,), bfloat16, name="moe_xs" + suffix)
        self.out = iron.state((C, E), bfloat16, name="moe_out" + suffix)
        self.h = iron.state((C, E), bfloat16, name="moe_h" + suffix)  # the residual, for combine
        self.s = iron.state((C, E), bfloat16, name="moe_s" + suffix)  # the shared expert's output
        self.plans = {}  # by layer: route's plan, for combine (the host reference)


class MoEHost:
    """A host step of a prompt chunk's experts: ``bonsaiai`` names it for bonsaiai (which runs its own
    in Go); called, it is the reference's (iron_moep's route_chunk, plan, stream_x, combine)."""

    def __init__(self, kind: str, layer: int, experts: int, C: int, states: MoEStates, picked: int = 0):
        self.kind, self.layer, self.experts, self.C, self.states = kind, layer, experts, C, states
        self.bonsaiai = dict(kind=kind, layer=layer, experts=experts, top=iron_moep.TOP,
                          cap=iron_moep.CAP, tokens=C)
        if kind == "moe_route_rows":  # C: the rows; the weights' rows of WV (iron_moe_ops)
            self.bonsaiai.update(rows=C, wv=iron_moe_ops.WV)
        if MOE_SB and kind == "moe_route":
            self.bonsaiai["sb"] = MOE_SB
            if states is not None and states.passes != 2:
                self.bonsaiai["passes"] = states.passes
        if "q4kf" in EXPERTS_FMT["plan"].values():  # the operators' cap (group_operators)
            self.bonsaiai["cap"] = min(iron_moep.CAP, 112)
        if picked:  # a decode step's row: its experts the call's values e<layer>_<i>, group i's row
            self.bonsaiai["picked"] = picked
        if POOL["places"] and POOL["places"] < experts:  # the places, filled between passes (pool.go)
            self.bonsaiai["places"] = POOL["places"]

    def __call__(self, *args):
        getattr(self, self.kind)(*args)

    def moe_route(self, logits, hn, counts, xs):
        n, C = len(logits), self.C
        ids, w, sg = iron_moep.route_chunk(logits, self.experts)
        rows, slot, cnt = iron_moep.plan(ids, self.experts, C)  # the rows past the call's: padding
        if MOE_SB:
            P = POOL["places"] or self.experts
            if P < self.experts:
                raise NotImplementedError("the host reference of fewer places than experts")
            xs[:] = iron_moep.stream_x_tiles(hn, rows, cnt, MOE_SB, iron_moep.TOP * C, P, passes=self.states.passes)
            counts[:] = 0
            counts[: 2 * iron_moep.COUNTS] = iron_moep.counts_words(cnt)
        else:
            counts[:] = iron_moep.counts_words(cnt)
            xs[:] = iron_moep.stream_x(hn, rows, cnt)
        self.states.plans[self.layer] = (slot, w, sg)

    def moe_route_rows(self, logits, w):
        for r, row in enumerate(np.asarray(logits)):
            ids, wr = iron_moe.route_reference(row, self.experts, iron_moep.TOP)
            w[r] = wr
            iron_moe_ops.PICKED[1000 * self.layer + r] = [int(i) for i in ids]

    def moe_combine(self, h, y, s, out):
        slot, w, sg = self.states.plans.pop(self.layer)
        n = len(slot)
        h, s = np.asarray(h)[:n], np.asarray(s)[:n]
        out[:n] = iron_moep.combine(h, np.asarray(y).reshape(-1, np.asarray(h).shape[1]), slot, w, s, sg)
        out[n:] = 0


class Qwen35MoeLayer(Qwen35Layer):
    """``Qwen35Layer`` whose feed-forward is ``SparseMoe`` (its residual added in MoEDown)."""

    # Folded: the decode step's GatedDeltaNet runs the convolution and the gated norm in its
    # operator; a prompt chunk (PROMPT) runs IRON's convolution on a state of its own, the host
    # copying the rows between the two (GatedDeltaNet's prompt). With the fold, the next decode
    # step's first command hung on the device after the last layer's experts (B) ran
    # (ERT_CMD_STATE_TIMEOUT; docs/design/moe.md) until bonsaiai ran an empty command in another
    # hardware context before each step (internal/llm/iron's stepBarrier, docs/design/moe.md).
    fold = True
    prompt = PROMPT

    def __init__(self, c: Qwen35Config, i: int):
        super().__init__(c, i)
        self.mlp = SparseMoe(c, i)

    def body(self, x, call):
        # A decode step's residual added in the mixer's last projection's GEMV (out_proj or
        # o_proj, iron_q4's into_linear), not by an add of its own; MoEDown adds the second
        if call.prompt or x.shape[0] != 1 or not QUANT or iron_verify.is_rows(x):
            h = x + self.mix(self.input_layernorm(x), call)
        else:
            import iron_q4

            last = self.linear_attn.out_proj if self.linear_attn is not None else self.self_attn.o_proj
            with iron_q4.into_linear(last, x) as st:
                y = self.mix(self.input_layernorm(x), call)
            h = y if st["used"] else x + y
        return self.mlp(self.post_attention_layernorm(h), h, call)


class Qwen35Moe(Qwen35):
    """Qwen3.6-35B-A3B (``qwen3_5_moe``): ``Qwen35`` with ``SparseMoe`` layers, a decode step only.

    Its body takes a scratchpad value per layer and chosen expert (``e<layer>_<i>``), which no
    host gives: command B's scratchpad is in the feedback argument, where the layer's MoERoute
    writes them (``bonsaiai_fed``)."""

    layer_class = Qwen35MoeLayer
    host_tables = False  # its routed decode step reads the embeddings on the device
    bonsaiai_name = "Qwen35Moe"

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        if "e0_0" in getattr(cls, "_values_made", ()):
            return super().from_checkpoint(path, **kwargs)
        from iron.lm.checkpoint import weights_file

        layers = cls.default_config(weights_file(path)).num_hidden_layers
        if iron_verify.ROWS["mtp"]:  # the MTP layer's experts: values of a layer after the last
            layers += 1
        return moe_class(cls, layers).from_checkpoint(path, **kwargs)

    def shapes(self):
        if not PROMPT:
            return [{}]  # the decode step alone
        return super().shapes()

    def draw(self, logits, call):
        # No draw on the device: its commands end at host steps, so no Emit carries a drawn
        # token, and bonsaiai draws from the logits anyway.
        return logits, iron.carry(token=call.token + 0, position=call.position + 1)

    def record(self, **shapes):
        if not shapes or not hasattr(self, "_fed"):  # the decode step's (a prompt chunk feeds none)
            self._fed = []
        recording = super().record(**shapes)
        if not shapes:
            recording.feedback.extend(name for _, name in self._fed)
        return recording

    def moe_body(self, values, **standard):
        per = 8 * max(1, iron_verify.ROWS["rows"])  # the version checking drafts: 8 a row
        L = self.config.num_hidden_layers + (1 if iron_verify.ROWS["mtp"] else 0)
        experts = [[values[f"e{l}_{i}"] for i in range(per)] for l in range(L)]
        mtp_ids = standard.pop("mtp_ids", None)
        verify_slot = values.get("verify_slot")
        import iron.lm.causal as causal

        made = causal.Call

        def call(**kw):
            c = made(**kw)
            c.experts, c.feedback = experts, self._fed
            c.verify_slot = verify_slot
            if c.prompt:
                c.moe = self._moe_states()
            elif "q4kf" in EXPERTS_FMT["plan"].values():  # a decode step's experts as a prompt's of 1 row
                c.moe1 = self._moe_states(1)
            return c

        causal.Call = call
        try:
            if mtp_ids is not None:  # the MTP layer's version (iron_qwen4's mtp_body)
                return self.mtp_body(mtp_ids, **standard)
            return CausalLM.body(self, **standard)
        finally:
            causal.Call = made

    def bonsaiai_experts_pool(self):
        """The manifest's experts_pool where the layers' tables have fewer places than experts
        (install(places=...)): experts.bin and, by layer, its tables' buffers and place there."""
        if not POOL["layers"]:
            return None
        L = self.config.num_hidden_layers
        if sorted(POOL["layers"]) != list(range(L)):
            raise SystemExit(f"experts.bin holds layers {sorted(POOL['layers'])} of {L}")
        return dict(file="experts.bin", experts=int(self.config.num_experts), places=int(POOL["places"]),
                    layers=[dict(gu=f"model.layers.{l}.mlp.gu", dn=f"model.layers.{l}.mlp.down", **POOL["layers"][l])
                            for l in range(L)], guess=self._experts_guess())

    def _experts_guess(self):
        """experts_pool's guess: router-guess.bin and, by layer, the decode step's buffer of its
        normed input (the host's guesses of the next layer's experts, internal/llm/iron/guess.go)
        and its router's offset in the file."""
        L = self.config.num_hidden_layers
        if sorted(GUESS["layers"]) != list(range(L)) or sorted(GUESS["names"]) != list(range(L)):
            raise SystemExit(f"router-guess.bin holds layers {sorted(GUESS['layers'])}, names {sorted(GUESS['names'])} of {L}")
        return dict(file="router-guess.bin", experts=int(self.config.num_experts), hidden=int(self.config.hidden_size),
                    layers=[dict(x=GUESS["names"][l], offset=int(GUESS["layers"][l])) for l in range(L)])

    def _moe_states(self, C: int = 0) -> "MoEStates":
        """The prompt chunk's states, or (C) a call of C rows' (a decode step's, the names their own)."""
        key = "_moe" if not C else f"_moe{C}"
        if getattr(self, key, None) is None:
            q4kf = set(EXPERTS_FMT["plan"].values()) == {"q4kf"}
            if not q4kf and "q4kf" in EXPERTS_FMT["plan"].values():
                raise SystemExit("--experts-format: q4kf for every layer or none (one x stream for all)")
            # a decode step's (C): its row's 8 experts are the operators' groups (picked_body)
            places = iron_moep.TOP if C else POOL["places"] or int(self.config.num_experts)
            setattr(self, key, MoEStates(C or self.config.prefill_chunk, self.config.hidden_size, places,
                                         f"_{C}" if C else "", 1 if q4kf else 2))
        return getattr(self, key)

    def program_rows(self, kernels) -> list:
        """Fill each layer's MoERoute program from the decode step's commands (the manifest's
        ``kernels``): command B of layer l is the one whose words are layer l's offsets. Returns
        the manifest's ``fed``: by such command, the feedback buffer its scratchpad is."""
        images = dict(self._fed)
        fed = []
        for layer in self.layers:
            l, m = layer.mlp.index, layer.mlp
            if getattr(m, "fmt", "") == "q4kf":  # its decode step's experts routed on the host
                continue
            found = [(k, kern["parameters"]) for k, kern in enumerate(kernels)
                     if any((p.get("form") or {}).get("value", "").startswith(f"e{l}_") for p in kern["parameters"])]
            if len(found) != 1:
                raise SystemExit(f"layer {l}: {len(found)} commands read its experts' offsets")
            k, words = found[0]
            prog = np.zeros((iron_moe.SLOTS, 4), np.int32)
            prog[:, 0] = -1
            for p in words:
                f = p.get("form")
                if not f or not f["value"].startswith(f"e{l}_"):
                    raise SystemExit(f"layer {l}: command {k} reads {p['name']}, which no routing gives")
                plain = (f["down"], f["mul"], f["add"], f["post"], f["lo"], f["hi"], f["mod"]) == (0, 1, 0, 0, None, None, None)
                if not plain or p["index"] >= iron_moe.SLOTS:
                    raise SystemExit(f"layer {l}: {p['name']} at {p['index']} is {f}, not id * scale + bias")
                prog[p["index"]] = (int(f["value"].split("_")[1]), f["scale"], f["bias"],
                                    2 if p["kind"] == "core" else 0)
            np.asarray(m.program).reshape(-1)[: prog.size] = prog.reshape(-1)  # gpt-oss: its bias after
            fed.append(dict(command=k, buffer=images[l], words=len(words)))
        return fed


def moe_class(base, layers: int):
    """``base`` whose body takes the 8 offsets of each of ``layers`` layers as scratchpad values."""
    from iron import Carried, Scratchpad

    names = [f"e{l}_{i}" for l in range(layers) for i in range(8 * max(1, iron_verify.ROWS["rows"]))]
    if iron_verify.ROWS["slots"]:  # the slot a check's recurrent states are read from (rows_body)
        names.append("verify_slot")
    params = ", ".join(f"{n}: Scratchpad[np.int32] = np.int32(0)" for n in names)
    src = (
        "def body(self, ids=None, mtp_ids=None, *, token: Carried[np.int32], position: Carried[np.int32], "
        "start: Scratchpad[np.int32] = np.int32(0), rows: Scratchpad[np.int32] = np.int32(1), "
        f"rope_start: Scratchpad[np.int32] = np.int32(0), {params}):\n"
        "    values = dict(" + ", ".join(f"{n}={n}" for n in names) + ")\n"
        "    return self.moe_body(values, ids=ids, mtp_ids=mtp_ids, token=token, position=position, start=start, "
        "rows=rows, rope_start=rope_start)\n"
    )
    ns = dict(Carried=Carried, Scratchpad=Scratchpad, np=np)
    exec(src, ns)
    return type(base.__name__, (base,), dict(body=ns["body"], _values_made=frozenset(names)))


if __name__ == "__main__":
    lm.main(Qwen35)


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------
# What its models' exports take beyond a CausalLM's is here, not in iron_export_lm.py, which
# every language model's export reads: a change to them changes the keys of this module's exports
# alone (amdtools.LMHash).


def bonsaiai_arguments(ap, name: str) -> None:
    import iron_q4

    iron_q4.format_arguments(ap)
    ap.add_argument("--expert-places", type=int, default=None, metavar="N",
                    help="with --q4, N places of an expert's tables a layer (Qwen3.6: at most its 256; iron_qwen35.POOL), the experts in experts.bin "
                         "and copied into a place when chosen (bonsaiai's pool.go)")


def bonsaiai_model(a, name: str):
    if a.expert_places is not None and not (name == "Qwen35Moe" and a.q4):
        raise SystemExit("--expert-places: Qwen35Moe with --q4")
    if a.q4:
        install(attn=a.attn, mlp=a.mlp, head=a.head, places=a.expert_places or 0, out=a.out)
    if name == "Qwen35":
        install_dense()
    models = {"Qwen35": Qwen35, "Qwen35Moe": Qwen35Moe}
    if name not in models:
        raise SystemExit(f"{__name__} makes Qwen35, Qwen35Moe, not {name}")
    return models[name]
