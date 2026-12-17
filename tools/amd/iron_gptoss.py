"""gpt-oss (``gpt_oss``: openai/gpt-oss-20b) on IRON's shared decoder (``iron.lm``).

An application of amd/IRON kept in bonsaiai (IRON has none for gpt-oss), exported by
``iron_export_lm.py iron_gptoss_lm:GptOss``. The structure follows transformers' modeling_gpt_oss.py (checked
against it in tools/ref/ref_gptoss.py):

- 24 layers, ``sliding_attention`` (a window of 128 positions, its own included) and
  ``full_attention`` alternating; 64 query heads and 8 KV heads of 64; q, k, v and o with
  biases; YaRN RoPE (rotate_half, the table times its attention_scaling); a learned sink logit
  per head in each softmax (iron_sinks.py, on the device at no cost).
- RMSNorm times its weight (no ``1 +``), eps 1e-5.
- 32 experts, 4 a token: the router (a linear with a bias), softmax over the 4 chosen logits;
  each expert's gate and up (interleaved rows in the checkpoint), gate clamped at 7, up to
  [-7, 7], ``(up + 1) * gate * sigmoid(1.702 gate)``, down with its bias. The experts stay MXFP4
  exactly (iron_gptoss_moe.py's mx4); routed on the device in the decode step (iron_moe's
  MoERoute, as Qwen3.6: a layer is two commands), on the host in a prompt chunk (MoEHost, and
  iron_gptoss_moe's group operators streaming every expert's weights once a pass).

The residual is carried 3072 wide (2880 and 192 zeros): 48 column blocks of 64 divide over the 8
columns and the quantized GEMVs take in-features in multiples of 512. Each RMSNorm's mean is over
2880 of the 3072: its weight times sqrt(2880 / 3072) and its eps times 2880 / 3072 give the
same output (``pad_tree``). The head's rows are padded to 201216 (whole blocks a column) and the
logits cut back to 201088.
"""

import dataclasses
import functools
import math
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import iron
import iron.functional as F
from iron import Precision, lm
from iron.lm import Attention, CausalLM, DecoderConfig, DecoderLayer, Linear
from iron.lm.blocks import KVCache
from iron.operators.copy import Copy

import iron_gptoss_moe as moe
import iron_moe
import iron_moe_ops
import iron_sinks

HIDDEN, HP = 2880, 3072

# The experts' MXFP4 blocks and scales are uint8 tensors, which IRON's checkpoint reader lacks.
from iron.lm.checkpoint import _Shard  # noqa: E402

_Shard.DTYPES.setdefault("U8", np.uint8)
HEAD_ROWS = 512  # the head's rows a multiple of this: 64-row blocks whole on 8 columns

# install()'s formats (iron_q4's): the attention's projections and the head. Empty: bf16.
QUANT: dict[str, str] = {}
# With QUANT, the decode step's q, k, v are one operator with the input norm and RoPE (iron_q4's
# QGEMVQKV): q's and k's rows in interleaved pairs (RoPE of Meta's form in the prompt chunk too;
# q and k turned alike, the scores are the same). The decode step's layers are phases of one
# array (iron_gptoss_layer.py's GptOssStep): configured once, where an operator of its own is
# loaded again each time it follows another. Its keys and values of a sliding layer are a ring of
# its window (a row a position, as a full layer's, was 16.5 MiB a layer more).


# Where the experts do not all have a place (moe.EXPERTS, GPTOSS_EXPERT_PLACES, below the
# checkpoint's): every expert's tables go to the export's experts.bin (by layer, the gate-up
# tables of every expert then the down ones, as a layer's tables would be with every expert),
# the places' tables in the image are zeros, and bonsaiai fills them (internal/llm/iron/pool.go).
POOL = dict(out=None, layers={})
# The decode step's routing on the host (GPTOSS_HOST_ROUTE=1, and always for more than 32
# experts, which GptOssStep's router and routing do not hold): a layer's command ends after its
# attention (no R and T phases); bonsaiai reads its residual, runs the router (router.bin: by layer
# the weight transposed (HP, E) and the bias (E), float32) and writes the next command's experts'
# offsets (per-call values) and routing weights (a state) before it submits it. bonsaiai stops after
# each command anyway when the experts have fewer places than experts.
HOST_ROUTE = os.environ.get("GPTOSS_HOST_ROUTE", "0") == "1"
ROUTE = dict(layers={})
# The decode step's full attention on the host (GPTOSS_HOST_ATTN=1): a full layer's command ends
# after its q, k, v (the experts before it, Q's row written into the cache); bonsaiai reads q and
# the cache, attends in float32 (the sinks in the softmax) and writes the heads' outputs and the
# residual, which the next command's O reads (GptOssAttnHost, internal/llm/iron/gptossattn.go)
HOST_ATTN = os.environ.get("GPTOSS_HOST_ATTN", "0") == "1"


class GptOssAttnHost:
    """The host step of a full layer's decode attention (HOST_ATTN): ``bonsaiai`` names it for
    bonsaiai, which runs it in Go. Its reads: q (the Q phase's yq: H x D bf16 with RoPE, before the
    1/sqrt(D) scale), the layer's cache (rows of ROW: the groups' keys then their values) and the
    residual's source (the experts' output ye from res_at, else the step's h); its writes: the
    heads' outputs in ya's layout and the residual."""

    def __init__(self, layer: int, sinks, heads: int, groups: int, dim: int, row: int, res_at: int, hidden: int):
        self.bonsaiai = dict(kind="gptoss_attn", layer=layer, gptoss_attn=dict(
            heads=heads, groups=groups, dim=dim, row=row, res_at=res_at, hidden=hidden,
            sinks=[float(s) for s in sinks]))

    def __call__(self, *args):
        raise NotImplementedError("gptoss_attn runs in bonsaiai (internal/llm/iron/gptossattn.go)")


class GptOssPromptAttnHost:
    """The host step of a full layer's attention in a prompt chunk (HOST_ATTN): bonsaiai puts the
    chunk's keys and values (rows from the call's start) into its copy of the layer's and attends
    the chunk's queries over every key up to each (causally), in float32 with the sinks. Its
    reads: q (chunk x H x D), k and v (chunk x G x D), bf16; its write: the heads' outputs
    (chunk x H*D)."""

    def __init__(self, layer: int, sinks, heads: int, groups: int, dim: int):
        self.bonsaiai = dict(kind="gptoss_prompt_attn", layer=layer, gptoss_attn=dict(
            heads=heads, groups=groups, dim=dim, row=2 * groups * dim, sinks=[float(s) for s in sinks]))

    def __call__(self, *args):
        raise NotImplementedError("gptoss_prompt_attn runs in bonsaiai (internal/llm/iron/gptossattn.go)")


_WINDOW_STATES: dict = {}


def _window_states(C: int, P: int, G: int, D: int):
    """The sliding layers' gptoss_window states (one set, the layers one after another): the
    chunk's keys and values the host reads, the prefix keys and values (2 x P rows) it writes."""
    key = (C, P, G, D)
    if key not in _WINDOW_STATES:
        _WINDOW_STATES[key] = (tuple(iron.state((C, G, D), bfloat16, name=f"win_c{x}") for x in "kv"),
                               tuple(iron.state((2 * P, G, D), bfloat16, name=f"win_p{x}") for x in "kv"))
    return _WINDOW_STATES[key]


class GptOssWindowHost:
    """The host step of a sliding layer's prompt chunk (HOST_ATTN): bonsaiai keeps the layer's
    keys and values (none on the device but the decode step's ring of its window). Its reads:
    the chunk's keys and values (chunk x G x D, bf16, its rows from row 0), put into bonsaiai's
    copy; its writes: keys and values of 2 x prefix rows, the o = min(start, prefix) rows before
    start at [prefix - o, prefix) (the staging span's prefix: _attend_window)."""

    def __init__(self, layer: int, groups: int, dim: int, prefix: int):
        self.bonsaiai = dict(kind="gptoss_window", layer=layer,
                             gptoss_window=dict(groups=groups, dim=dim, prefix=prefix))

    def __call__(self, *args):
        raise NotImplementedError("gptoss_window runs in bonsaiai (internal/llm/iron/gptosswin.go)")


def host_route(experts: int) -> bool:
    """Whether the decode step routes on the host (HOST_ROUTE, or more than GptOssStep's 32)."""
    return HOST_ROUTE or experts > 32


def install(attn: str = "q8", head: str = "q4", out=None) -> None:
    """Build gpt-oss with its attention projections and head in these formats (``q4``, ``q6``,
    ``q8`` or ``bf16``), F.linear running iron_q4's on them. The experts are mx4 either way.
    ``out`` is the export's directory (experts.bin, where the experts have fewer places)."""
    import iron_q4

    POOL.update(out=out, layers={})
    ROUTE.update(layers={})

    for part, fmt in dict(attn=attn, head=head).items():
        if fmt not in ("q4", "q6", "q8", "bf16"):
            raise ValueError(f"{part} in {fmt}: q4, q6, q8 or bf16")
    iron_q4.install_linear()
    QUANT.update(attn=attn, head=head)


def yarn(c: dict):
    """transformers' YaRN (modeling_rope_utils._compute_yarn_parameters) in numpy: the inverse
    frequencies (float32, as torch's) and the attention factor."""
    r = c["rope_scaling"]
    base, dim = float(c["rope_theta"]), int(c["head_dim"])
    factor = float(r["factor"])
    orig = int(r["original_max_position_embeddings"])
    beta_fast, beta_slow = r.get("beta_fast") or 32, r.get("beta_slow") or 1
    attention = r.get("attention_factor")
    if attention is None:
        attention = 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0

    def corr(rot):
        return (dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(base))

    low, high = corr(beta_fast), corr(beta_slow)
    if r.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(high - low), 0, 1)
    pos = np.power(np.float32(base), np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)).astype(np.float32)
    extra = (1.0 / pos).astype(np.float32)
    inter = (1.0 / (np.float32(factor) * pos)).astype(np.float32)
    ef = (1 - ramp).astype(np.float32)
    inv = (inter * (1 - ef) + extra * ef).astype(np.float32)
    return inv, float(attention)


@dataclasses.dataclass(frozen=True)
class GptOssConfig(DecoderConfig):
    """``DecoderConfig`` with gpt-oss's layer kinds and experts; hidden_size is the padded width."""

    layer_types: tuple[str, ...] = dataclasses.field(kw_only=True, metadata={"convert": tuple})
    num_local_experts: int = dataclasses.field(default=32, kw_only=True)
    num_experts_per_tok: int = dataclasses.field(default=4, kw_only=True)
    swiglu_limit: float = dataclasses.field(default=7.0, kw_only=True)
    real_hidden: int = lm.not_json(HIDDEN, kw_only=True)
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "GptOssConfig":
        """``DecoderConfig.from_json`` on gpt-oss's config, hidden_size padded to 3072.

        Raises:
            ValueError: ``data`` asks for what is not built here."""
        if data.get("model_type") != "gpt_oss":
            raise ValueError(f"{source}: model_type {data.get('model_type')!r} is not gpt_oss")
        experts, top = data.get("num_local_experts"), data.get("num_experts_per_tok", data.get("experts_per_token"))
        if top != 4 or experts not in (32, 128):
            raise ValueError(f"{source}: experts other than 4 of 32 or 128 are not built here")
        if experts != 32 and not host_route(experts):
            raise ValueError(f"{source}: {experts} experts route on the host only (GPTOSS_HOST_ROUTE)")
        if data.get("hidden_size") != HIDDEN or data.get("intermediate_size") != moe.INTER:
            raise ValueError(f"{source}: hidden and intermediate sizes other than 2880 are not built here")
        if (data.get("rope_scaling") or {}).get("rope_type") != "yarn":
            raise ValueError(f"{source}: RoPE other than YaRN is not built here")
        if (data.get("num_attention_heads"), data.get("num_key_value_heads"), data.get("head_dim")) != (64, 8, 64):
            raise ValueError(f"{source}: attention other than 64 heads over 8 of 64 is not built here")
        kinds = set(data.get("layer_types", ())) - {"sliding_attention", "full_attention"}
        if kinds:
            raise ValueError(f"{source}: layer kinds {sorted(kinds)} are not built here")
        inv, attention = yarn(data)
        text = {k: v for k, v in data.items() if k not in ("quantization_config", "rope_scaling")}
        # The mean of a norm over 2880 of the padded 3072 (module docstring): eps scales with it.
        text.update(hidden_size=HP, rms_norm_eps=float(data["rms_norm_eps"]) * HIDDEN / HP,
                    intermediate_size=moe.INTER, tie_word_embeddings=False)
        c = super().from_json(text, source)
        object.__setattr__(c, "rope_scaling", lambda _f, inv=inv: inv.astype(np.float64))
        object.__setattr__(c, "rope_attention_scaling", attention)
        return c

    def __post_init__(self):
        super().__post_init__()
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"GptOssConfig: {len(self.layer_types)} layer_types for {self.num_hidden_layers} layers")

    def sliding(self, i: int) -> bool:
        return self.layer_types[i] == "sliding_attention"


def pad_tree(weights):
    """The checkpoint's tensors with the residual's dimension padded to 3072 (module docstring);
    the experts' MXFP4 and the sinks as they are."""
    from iron.lm.checkpoint import leaves, nest

    from iron.common.graph.compiled import param

    norm_scale = np.float32(math.sqrt(HIDDEN / HP))
    out = {}
    for name, leaf in leaves(weights):
        if ".mlp.experts." in name or name.endswith(".sinks"):
            out[name] = leaf
            continue
        a = np.asarray(leaf)
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            w = np.zeros(HP, np.float32)
            w[:HIDDEN] = a.astype(np.float32) * norm_scale
            a = w.astype(a.dtype)
        elif name.endswith("o_proj.weight"):
            a = np.pad(a, ((0, HP - HIDDEN), (0, 0)))
        elif name.endswith("o_proj.bias"):
            a = np.pad(a, (0, HP - HIDDEN))
        elif a.ndim == 2 and a.shape[1] == HIDDEN:  # q, k, v, the router, the embeddings, the head
            a = np.pad(a, ((0, 0), (0, HP - HIDDEN)))
        out[name] = param(np.ascontiguousarray(a))
    return nest(out, getattr(weights, "_path", ""), getattr(weights, "_file", "<padded>"))


class SinkAttention(Attention):
    """``Attention`` with a fused q, k, v projection (one GEMV, one bias add) and each head's
    ``sinks`` in its softmax (iron_sinks)."""

    def __init__(self, c: GptOssConfig, i: int):
        super().__init__(c, i, o_bias=True)
        self.sinks = iron.param(c.num_attention_heads)
        self.config = c

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        ws = [np.asarray(p.weight) for p in (self.q_proj, self.k_proj, self.v_proj)]
        bs = [np.asarray(p.bias) for p in (self.q_proj, self.k_proj, self.v_proj)]
        self.widths = [w.shape[0] for w in ws]
        self.qkv = Linear(ws[0].shape[1], sum(self.widths), True, precision=self.q_proj.precision)
        self.qkv._bound = True
        self.qkv.weight = iron.param(np.ascontiguousarray(np.concatenate(ws)))
        self.qkv.bias = iron.param(np.ascontiguousarray(np.concatenate(bs)))
        self.sink_values = tuple(float(s) for s in np.asarray(self.sinks, np.float32))
        self.interleaved = False
        self.q_proj = self.k_proj = self.v_proj = None
        self.sinks = None
        self.residual = None  # the decode step's residual, which o_proj's GEMV adds (GptOssLayer)

    def fold(self) -> None:
        """q's and k's rows of each head into interleaved pairs (d and d + D / 2 next to each
        other): QGEMVQKV's table (a q8 code's scale is a row's, so the codes are the same)."""
        H, G, D = self.heads, self.groups, self.head_dim
        w = np.asarray(self.qkv.weight, np.float32)
        b = np.asarray(self.qkv.bias, np.float32).copy()
        perm = np.arange(D).reshape(2, D // 2).T.reshape(-1)  # 0, D/2, 1, D/2 + 1, ...
        rows = np.concatenate([h * D + perm for h in range(H + G)])
        w[: (H + G) * D] = w[rows]
        b[: (H + G) * D] = b[rows]
        dt = np.asarray(self.qkv.weight).dtype
        self.qkv.weight = iron.param(np.ascontiguousarray(w.astype(dt)))
        self.qkv.bias = iron.param(np.ascontiguousarray(b.astype(np.asarray(self.qkv.bias).dtype)))
        self.interleaved = True
        # GptOssStep's tables: the same weights (as the q8 the prompt chunk reads) in its blocks
        import iron_gptoss_layer as gl

        self.qkv_x = iron.param(gl.q8x_table(w, b))
        self.o_x = iron.param(gl.q8x_table(np.asarray(self.o_proj.weight, np.float32),
                                           np.asarray(self.o_proj.bias, np.float32)))
        self.sinks_x = iron.param(np.asarray(self.sink_values, np.float32).astype(bfloat16))

    def rotate(self, x, angles):
        if not self.interleaved:
            return super().rotate(x, angles)
        from iron.operators.rope import RoPE

        return RoPE.step(x, angles, two_halves=False)

    def body(self, x, cache, call, angles=None):
        if x.shape[0] == 1 and self.residual is not None and angles is not None and QUANT and self.interleaved:
            # x the layer's input (not normed): QGEMVQKV norms it, adds the bias and turns q and k
            import iron_q4

            H, G, D = self.heads, self.groups, self.head_dim
            y = iron_q4.qkv_linear(x, self.qkv.weight, self.qkv.bias, angles[0], self.norm_weight, (H + G) * D,
                                   self.config.eps).reshape(1, sum(self.widths))
            q = y[:, : H * D].reshape(1, H, D)
            k = y[:, H * D : (H + G) * D].reshape(1, G, D)
            v = y[:, (H + G) * D :].reshape(1, G, D)
            o = cache.attend(call, q, k, v, scale=self.scaling)
            return iron_q4.linear_add(o, self.o_proj.weight, self.o_proj.bias, self.residual)
        if x.shape[0] != 1 or self.residual is None or angles is None or not QUANT:
            return super().body(x, cache, call, angles)
        # The decode step in fewer operators: q, k, v one GEMV with its bias added in it; q's and
        # k's 72 rows one RoPE (they are next to each other in its output); o_proj's GEMV adding
        # its bias and the residual (iron_q4's QGEMVAdd)
        import iron_q4

        H, G, D = self.heads, self.groups, self.head_dim
        y = self.qkv(x).reshape(1, sum(self.widths))
        qk = F.rope(y[:, : (H + G) * D].reshape(H + G, D), angles[0])
        q, k = qk[:H], qk[H:]
        v = y[:, (H + G) * D :].reshape(1, G, D)
        o = cache.attend(call, q.reshape(1, H, D), k.reshape(1, G, D), v, scale=self.scaling)
        return iron_q4.linear_add(o, self.o_proj.weight, self.o_proj.bias, self.residual)

    def tables(self) -> bool:
        """Whether the projections' weights are GptOssStep's q8x tables alone (fold): a prompt
        chunk dequantizes those (no q8 copy of the same codes for it)."""
        return getattr(self, "qkv_x", None) is not None

    def dequantized(self, table, k: int):
        import iron_gptoss_layer as gl

        return gl.dequant_operator().step(table, K=k)[0]

    def project(self, x, **gemv) -> list:
        n = 1 if len(x.shape) == 1 else x.shape[0]
        if n > 1 and self.tables():
            # a prompt chunk on the decode step's table: its bf16 weight once, a GEMM a run of rows
            w = self.dequantized(self.qkv_x, x.shape[-1])
            out, end = [], 0
            for r in self.widths:
                out.append(F.linear(x, w[end : end + r], self.qkv.bias[end : end + r], precision=Precision.MEDIUM))
                end += r
            return out
        if n > 1:  # a prompt chunk: a GEMM a run of the weight's rows (iron_q4's Linear.split)
            return self.qkv.split(x, *self.widths)
        # the decode step: one GEMV and one bias add, the output cut
        y = self.qkv(x).reshape(1, sum(self.widths))
        out, end = [], 0
        for w in self.widths:
            out.append(y[:, end : end + w])
            end += w
        return out


    def output(self, o, x):
        if o.shape[0] > 1 and self.tables():  # a prompt chunk: o_proj from the decode step's table
            w = self.dequantized(self.o_x, o.shape[-1])
            return F.linear(o, w, self.o_proj.bias, precision=Precision.MEDIUM)
        return super().output(o, x)


class SinkCache(KVCache):
    """A layer's ``KVCache`` whose attention takes its layer's sinks (iron_sinks: the MHA classes
    IRON's and iron_window's forms step are the sink classes while it attends)."""

    sinks: tuple | None = None
    kv = None
    kv_ring = False

    layer = -1  # the layer's index (GptOssLayer's), for the host steps
    host = False  # a full layer's attention on the host (HOST_ATTN): no keys and values on the device
    hostwin = False  # a sliding layer's keys and values on the host (HOST_ATTN): the ring alone here

    def __init__(self, c, window=None):
        if HOST_ATTN and window is None:
            # the host keeps the keys and values (gptossStore): none on the device; the decode
            # step's q, k and v come out whole (no cache row written) and the prompt chunk's go to
            # a host step (attend)
            self.chunk, self.window, self.ring, self.host = c.prefill_chunk, None, None, True
            self.groups, self.dim = c.num_key_value_heads, c.head_dim
            return
        if HOST_ATTN:
            # a sliding layer: bonsaiai keeps its keys and values (as a full layer's), the device
            # the decode step's ring of the window and a prompt chunk's staging span (iron_window's,
            # shared by the layers): no cache by position (3 GiB of pinned memory at 128K)
            import iron_gptoss_layer as gl
            import iron_window

            G, D, C = c.num_key_value_heads, c.head_dim, c.prefill_chunk
            self.chunk, self.window, self.ring, self.hostwin = C, window, None, True
            self.groups, self.dim = G, D
            self.span = iron_window.spans(C, window)[0]
            self.kv_ring = window + 1 == gl.TOK
            if not self.kv_ring:
                raise ValueError(f"SinkCache: a window of {window} is no ring of {gl.TOK} rows")
            self.kv = iron.state((gl.TOK, 2, G, D))
            return
        super().__init__(c, window)
        # The decode step's array of the layer's keys and values (GptOssStep reads a group's
        # key and value of a row together; IRON's operators take no such view of one array, so
        # the prompt chunk keeps keys and values, and bonsaiai copies a chunk's rows here and a
        # decode step's back: internal/llm/iron's joinKV and splitKV). A chunk of rows more
        # than the context: the attention's objects reach past the call's row
        _, G, D = self.keys.shape
        import iron_gptoss_layer as gl

        # A sliding layer's is a ring of its window: the rows its attention reads are all the
        # ring holds, in any order (position p's row is p % 128), one object of the attention.
        # bonsaiai fills it from the keys and values where a sequence goes back, and splits the
        # steps' rows before the ring takes their place (rows.go's ringsTo and stepAt)
        self.kv_ring = window is not None and window + 1 == gl.TOK
        self.kv = iron.state((gl.TOK if self.kv_ring else c.max_seq_len + c.prefill_chunk, 2, G, D))

    def attend(self, call, q, k, v, scale=None):
        if self.hostwin:
            return self._attend_window(call, q, k, v, scale)
        if self.host:  # the host's: the chunk's rows into its copy, the attention over it
            n, H, D = q.shape
            G = self.groups
            if getattr(self, "_out", None) is None:
                C = self.chunk
                self._out = iron.state((C, H * D), bfloat16, name=f"attn_po{self.layer}")
                # q, k and v copied into states the host reads (as Qwen4's qsa): the arena's
                # planner gave v's buffer to k, the host step's reads not holding it
                self._in = tuple(iron.state((C, w), bfloat16, name=f"attn_p{x}{self.layer}")
                                 for x, w in (("q", H * D), ("k", G * D), ("v", G * D)))
            for x, dst, w in ((q, self._in[0], H * D), (k, self._in[1], G * D), (v, self._in[2], G * D)):
                Copy.step(x.reshape(n, w), dst[:n])
            iron.on_host(GptOssPromptAttnHost(self.layer, self.sinks, H, G, D), *self._in,
                         writes=(self._out,))
            return self._out[:n]
        import iron_window
        from iron.lm import blocks

        base_mha, base_window = blocks.MHA, iron_window.operator()
        blocks.MHA = iron_sinks.sink_class(base_mha)
        iron_window._MHA = iron_sinks.sink_class(base_window)
        try:
            with iron_sinks.using(self.sinks):
                return super().attend(call, q, k, v, scale)
        finally:
            blocks.MHA, iron_window._MHA = base_mha, base_window


    def _attend_window(self, call, q, k, v, scale):
        """A sliding layer's prompt chunk with the host's keys and values (hostwin): the chunk's
        rows into the staging span at o = min(start, prefix), the host's step puts them into its
        copy and writes the o rows before start at 0, the attention over the span's first o +
        chunk rows (as iron_window's form: the span ends at start + chunk)."""
        import iron_window
        from iron.lm import blocks

        assert call.prompt, "a sliding layer's decode step is GptOssStep's"
        C, span, G = self.chunk, self.span, self.groups
        P = span - C
        n, H, D = q.shape
        staged = iron_window._staging(span, G, D)
        chunk, prefix = _window_states(C, P, G, D)
        # the chunk's rows to the host, which puts them in its copy and writes the o rows before
        # start at [P - o, P) of prefix (a host step writes no state a device step writes: not
        # the staging span itself); P rows from P - o into the span, then the chunk's at o over
        # those past the o
        for x, dst in zip((k, v), chunk):
            Copy.step(x, dst[: call.rows])
        iron.on_host(GptOssWindowHost(self.layer, G, D, P), *chunk, writes=prefix)
        o = iron.clamp(call.start, hi=P)
        for pre, stage in zip(prefix, staged):
            Copy.step(pre[P - o : 2 * P - o], stage[:P])
        for x, stage in zip((k, v), staged):
            stage[o : o + C][: call.rows] = x
        count = iron.clamp(call.start + C, hi=span)
        q = dataclasses.replace(q, valid={})
        base = blocks.MHA
        blocks.MHA = iron_sinks.sink_class(base)
        try:
            with iron_sinks.using(self.sinks):
                out = blocks.MHA.step(q, *(stage[:count] for stage in staged), heads_interleaved=True,
                                      kv_interleaved=True, window=self.window, scale=scale)
        finally:
            blocks.MHA = base
        return out[: call.rows].reshape(n, H * D)


class GptOssMoe(iron.Graph):
    """gpt-oss's ``mlp``: the ``router`` and the ``experts`` (MXFP4), on the device MoERoute,
    MX4GateUp and MX4Down (module docstring)."""

    def __init__(self, c: GptOssConfig, index: int):
        E, N = c.real_hidden, c.num_local_experts
        self.index, self.n, self.top = index, N, c.num_experts_per_tok
        self.router = Linear(c.hidden_size, N, True, precision=c.precision)
        self.experts = iron.Graph()
        I = c.intermediate_size
        u8 = dict(dtype=np.uint8)
        self.experts.gate_up_proj_blocks = iron.param(N, 2 * I, E // 32, 16, **u8)
        self.experts.gate_up_proj_scales = iron.param(N, 2 * I, E // 32, **u8)
        self.experts.gate_up_proj_bias = iron.param(N, 2 * I)
        self.experts.down_proj_blocks = iron.param(N, E, I // 32, 16, **u8)
        self.experts.down_proj_scales = iron.param(N, E, I // 32, **u8)
        self.experts.down_proj_bias = iron.param(N, E)
        self.precision = c.precision

    @staticmethod
    def codes(blocks):
        b = np.asarray(blocks, np.uint8)
        E, N, G, B = b.shape
        return np.stack([b & 15, b >> 4], -1).reshape(E, N, G * 2 * B)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        x = self.experts
        gc, ge = self.codes(x.gate_up_proj_blocks), np.asarray(x.gate_up_proj_scales)
        gb = np.asarray(x.gate_up_proj_bias, np.float32)
        dc, de = self.codes(x.down_proj_blocks), np.asarray(x.down_proj_scales)
        db = np.asarray(x.down_proj_bias, np.float32)
        gu = np.concatenate([moe.gate_up_table(gc[e], ge[e], gb[e]) for e in range(self.n)])
        dn = np.concatenate([moe.down_table(dc[e], de[e], db[e]) for e in range(self.n)])
        self.gu_bytes, self.dn_bytes = gu.size // self.n, dn.size // self.n
        if moe.EXPERTS < self.n:  # the places' tables zeros (bonsaiai fills them), every expert's in experts.bin
            self.write_pool(gu, dn)
            gu = np.zeros(moe.EXPERTS * self.gu_bytes, np.uint8)
            dn = np.zeros(moe.EXPERTS * self.dn_bytes, np.uint8)
        elif moe.EXPERTS != self.n:
            raise SystemExit(f"GPTOSS_EXPERT_PLACES={moe.EXPERTS}: more places than the {self.n} experts")
        self.gu = iron.param(gu.reshape(-1, moe.BLOCK))
        self.dn = iron.param(dn.reshape(-1, moe.BLOCK))
        # the router's 32 rows padded to a column block (MoERoute's logit 32, a shared gate it has
        # none of, is 0), its bias likewise
        rows = -(-self.n // 64) * 64
        w = np.zeros((rows, np.asarray(self.router.weight).shape[1]), bfloat16)
        w[: self.n] = np.asarray(self.router.weight)
        b = np.zeros(rows, bfloat16)
        b[: self.n] = np.asarray(self.router.bias)
        self.router_w, self.router_b = iron.param(w), iron.param(b)
        # MoERoute's program, then the router's bias (bf16) for the decode step's MoERoute to add
        program = np.zeros(4 * iron_moe.SLOTS + self.n // 2, np.int32)
        program[4 * iron_moe.SLOTS :] = np.ascontiguousarray(b[: self.n]).view(np.int32)
        self.program = iron.param(program)
        import iron_gptoss_layer as gl

        # (routed on the host: GptOssStep's operand all the same, unread past 32 experts)
        self.router_x = iron.param(gl.router_table(np.asarray(w, np.float32)[: min(self.n, 32)], np.asarray(b, np.float32)[: min(self.n, 32)]))
        if host_route(self.n):
            self.write_router(np.asarray(w, np.float32)[: self.n], np.asarray(b, np.float32)[: self.n])
        self.prog_x = iron.param(np.zeros(gl.PROG, bfloat16))  # the routing's program (program_rows)
        self.router = self.experts = None

    def write_router(self, w, b):
        """Layer index's router (w (E, HP), b (E)) into router.bin: w transposed, then b, float32."""
        out = POOL["out"]
        if out is None:
            raise SystemExit("GPTOSS_HOST_ROUTE: install(out=...) names the export's directory for router.bin")
        f = Path(out) / "router.bin"
        Path(out).mkdir(parents=True, exist_ok=True)
        if not ROUTE["layers"] and f.exists():
            f.unlink()
        E, K = w.shape
        layer = 4 * (K * E + E)
        with open(f, "r+b" if f.exists() else "w+b") as fh:
            fh.seek(self.index * layer)
            fh.write(np.ascontiguousarray(w.T, np.float32).tobytes())
            fh.write(np.ascontiguousarray(b, np.float32).tobytes())
        ROUTE["layers"][self.index] = dict(offset=self.index * layer)

    def write_pool(self, gu, dn):
        """Layer index's every expert's tables into experts.bin at index × the layer's bytes."""
        out = POOL["out"]
        if out is None:
            raise SystemExit("GPTOSS_EXPERT_PLACES: install(out=...) names the export's directory for experts.bin")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        f = out / "experts.bin"
        if not POOL["layers"] and f.exists():
            f.unlink()  # an earlier export's
        layer = gu.size + dn.size
        with open(f, "r+b" if f.exists() else "w+b") as fh:
            fh.seek(self.index * layer)
            fh.write(np.ascontiguousarray(gu).tobytes())
            fh.write(np.ascontiguousarray(dn).tobytes())
        POOL["layers"][self.index] = dict(offset=self.index * layer, gu_bytes=int(self.gu_bytes), dn_bytes=int(self.dn_bytes))

    def body(self, hn, h, call):
        if call.prompt:
            return self.prompt_body(hn, h, call)
        Route = iron_moe.route_operator()
        # the router's bias added in MoERoute (an add the fewer)
        logits = F.linear(hn, self.router_w, precision=self.precision)
        n = self.router_w.shape[0]
        w, image = Route.step(logits.reshape(n), self.program, n=n, experts=self.n, top=self.top,
                              picked=self.index, bias=True)
        call.feedback.append((self.index, image.name))
        iron.on_host(lambda: None)  # command B: the experts, at the offsets the image holds
        GU, D, EX = moe_operators()
        e = call.experts[self.index]
        # MX4Experts: the gate-up and the down in one operator (their streams' start and end once)
        y = EX.step(self.gu, self.dn, hn.reshape(HP), h.reshape(HP), w, grows=self.gu.shape[0], drows=self.dn.shape[0],
                    picked=self.index, **{f"e{i}": e[i] * self.gu_bytes for i in range(self.top)},
                    **{f"d{i}": e[i] * self.dn_bytes for i in range(self.top)})
        out = y[moe.TOP * moe.IPAD :]
        iron.on_host(lambda: None)
        return out.reshape(1, HP)

    def prompt_body(self, hn, h, call):
        """A prompt chunk's experts, routed on the host: the router's logits on the device; the
        host's route (moe_route_mx4: the counts and x's stream); MX4GroupGateUp and MX4GroupDown
        over every expert's rows; the host's combine into ``call.moe.out`` (the residual plus each
        choice's weight times its expert's output row).

        IRON's arena does not count a host step's reads as uses: what the host reads is the step's
        last output or a state (h is copied into one)."""
        moe, (C, _) = call.moe, hn.shape
        Copy.step(h, moe.h)
        # hn into a state as well: its last device use is the router's, so the arena may put the
        # logits (or what follows) over it before the host reads it (24 layers: cosine 0.98)
        Copy.step(hn, moe.hn)
        logits = F.linear(moe.hn, self.router_w, self.router_b, precision=self.precision)
        iron.on_host(MoEHost("moe_route_mx4", self.index, self.n, self.top, C, moe), logits, moe.hn,
                     writes=(moe.counts, moe.xs))
        GU, D = group_operators()
        # each slot's expert (the graph's slot<i>, which bonsaiai's route sets each pass): its tables' offsets
        slots = call.slots  # the overflow slots' (slot e < 32 is expert e's)
        a = GU.step(self.gu, moe.counts, moe.xs, rows=self.gu.shape[0],
                    **{f"w{i}": s * self.gu_bytes for i, s in slots.items()})
        y = D.step(self.dn, moe.counts, a, rows=self.dn.shape[0],
                   **{f"w{i}": s * self.dn_bytes for i, s in slots.items()})
        iron.on_host(MoEHost("moe_combine", self.index, self.n, self.top, C, moe), moe.h, y,
                     writes=(moe.out,))
        return moe.out[: call.rows]


@functools.cache
def group_operators():
    return moe.group_operators()


class MoEStates:
    """A prompt chunk's states the host writes for every layer's experts (one set: the layers run
    in turn): the counts and x's stream (route), the layer's output (combine), the residual."""

    def __init__(self, C: int):
        self.counts = iron.state((moe.SB * moe.KT,), bfloat16, name="moe_counts")
        self.xs = iron.state((moe.SLOTS * moe.HIDDEN * moe.CAP,), bfloat16, name="moe_xs")
        self.out = iron.state((C, HP), bfloat16, name="moe_out")
        self.h = iron.state((C, HP), bfloat16, name="moe_h")
        self.hn = iron.state((C, HP), bfloat16, name="moe_hn")  # the experts' input, for route
        self.plans = {}


class MoEHost:
    """A host step of a prompt chunk's experts: ``bonsaiai`` names it for bonsaiai (which runs its own
    in Go: internal/llm/iron's moeHostRouteMX4 and moeHostCombine); called, the reference's."""

    def __init__(self, kind: str, layer: int, experts: int, top: int, C: int, states: MoEStates):
        self.kind, self.layer, self.experts, self.top, self.C, self.states = kind, layer, experts, top, C, states
        self.bonsaiai = dict(kind=kind, layer=layer, experts=experts, top=top, cap=moe.CAP, tokens=C,
                          in_features=moe.HIDDEN, kt=moe.KT, slots=moe.SLOTS, places=moe.EXPERTS,
                          slot_values=[""] * moe.EXPERTS + [f"slot{i}" for i in range(moe.EXPERTS, moe.SLOTS)])

    def __call__(self, *args):
        getattr(self, self.kind)(*args)

    def moe_route_mx4(self, logits, hn, counts, xs):
        lg = np.asarray(logits, np.float32)
        x = np.asarray(hn)[:, : moe.HIDDEN]
        n = lg.shape[0]
        ids = np.argsort(-lg[:, : self.experts], axis=1, kind="stable")[:, : self.top]
        v = np.take_along_axis(lg, ids, 1)
        w = np.exp(v - v[:, :1])
        w = (w / w.sum(1, keepdims=True)).astype(bfloat16).astype(np.float32)
        # one pass's slots (the reference's: bonsaiai's route splits a chunk needing more into passes)
        plan = moe.plan_slots(np.bincount(ids.reshape(-1), minlength=self.experts))
        rows = np.zeros((moe.SLOTS, moe.CAP, moe.HIDDEN), bfloat16)
        seen = np.zeros(self.experts, np.int64)
        slot = np.zeros((n, self.top), np.int64)
        where = {(e, r): s for s, (e, r, c) in enumerate(plan) if c}  # (expert, first row) -> slot
        for t in range(n):
            for k in range(self.top):
                e = ids[t, k]
                s, r = where[(e, seen[e] // moe.CAP * moe.CAP)], seen[e] % moe.CAP
                rows[s, r] = x[t]
                slot[t, k] = s * moe.CAP + r
                seen[e] += 1
        counts[:] = moe.counts_object([c for _, _, c in plan])
        xs[:] = moe.stream_x(rows).reshape(-1)
        self.states.plans[self.layer] = (slot, w)

    def moe_combine(self, h, y, out):
        slot, w = self.states.plans.pop(self.layer)
        n = len(slot)
        yy = np.asarray(y, np.float32).reshape(-1, HP)
        acc = np.asarray(h, np.float32)[:n].copy()
        for k in range(self.top):
            acc += w[:, k : k + 1] * yy[slot[:, k]]
        out[:n] = acc.astype(bfloat16)
        out[n:] = 0


@functools.cache
def moe_operators():
    return moe.operators()


class GptOssLayer(DecoderLayer):
    """Layer ``i``: sink attention (windowed on a sliding layer), then the experts."""

    def __init__(self, c: GptOssConfig, i: int):
        cache = SinkCache(c, c.window if c.sliding(i) else None)
        cache.layer = i
        super().__init__(c, i, SinkAttention(c, i), iron.Graph(), cache)
        self.mlp = GptOssMoe(c, i)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        self.cache.sinks = self.self_attn.sink_values
        if QUANT:
            self.self_attn.fold()
            self.self_attn.norm_weight = self.input_layernorm.weight

    def body(self, x, call):
        decode = not call.prompt and x.shape[0] == 1 and bool(QUANT)
        # the decode step: the residual added in o_proj's GEMV (SinkAttention.body)
        self.self_attn.residual = x if decode else None
        # QGEMVQKV norms the decode step's input itself
        fused = decode and self.self_attn.interleaved
        h = self.mix(x if fused else self.input_layernorm(x), call)
        self.self_attn.residual = None
        if not decode:
            h = x + h
        return self.mlp(self.post_attention_layernorm(h), h, call)


class GptOss(CausalLM):
    """gpt-oss on ``config``'s shape and a checkpoint's ``weights`` (module docstring): the decode
    step and a prompt chunk (its experts routed on the host), the body taking each layer's chosen experts' offsets (``e<layer>_<i>``), which
    command B's scratchpad gets from the layer's MoERoute (``bonsaiai_fed``)."""

    config = GptOssConfig
    layer_class = GptOssLayer
    bonsaiai_name = "GptOss"

    def __init__(self, config: GptOssConfig, weights):
        super().__init__(config, pad_tree(weights))
        self.vocab = config.vocab_size
        head = np.asarray(self.lm_head.weight)
        rows = -(-head.shape[0] // HEAD_ROWS) * HEAD_ROWS
        if rows != head.shape[0]:
            self.lm_head.weight = iron.param(np.ascontiguousarray(np.pad(head, ((0, rows - head.shape[0]), (0, 0)))))
        if QUANT:
            self.quantize(QUANT)
        self._rw0 = iron.param(np.zeros(16, bfloat16))  # GptOssStep's first command's routing weights: unread
        self.embed_on_host()

    def quantize(self, fmts: dict) -> None:
        import iron_q4

        def q(holder, name, fmt):
            if fmt != "bf16":
                setattr(holder, name, iron_q4.q_param(np.asarray(getattr(holder, name), np.float32), fmt))

        for layer in self.layers:
            a = layer.self_attn
            if a.tables():
                # GptOssStep's q8x tables are these weights (the prompt chunk dequantizes them):
                # no q8 tables, and nothing left of the float weights
                for lin in (a.qkv, a.o_proj):
                    lin.weight = iron.param(np.zeros((1, 1), bfloat16))
                continue
            q(a.qkv, "weight", fmts["attn"])
            q(a.o_proj, "weight", fmts["attn"])
        q(self.lm_head, "weight", fmts["head"])

    def embed_on_host(self) -> None:
        """The token embeddings to the host (iron_hostple's embed.bin, a call's rows in
        embed_rows), as Qwen3.5's: 201088 x 3072 bf16 is 1.2 GB the device would pin."""
        import iron_hostembed

        iron_hostembed.embed_on_host(self)

    def lookup(self, ids):
        shape = getattr(ids, "shape", ())
        if len(shape) == 0:
            if QUANT:  # GptOssStep reads the row where the host puts it
                return self.embed_rows[:1]
            return Copy.step(self.embed_rows[:1])
        bound = getattr(ids, "valid", None) or {}
        return Copy.step(self.embed_rows[: bound[0]] if 0 in bound else self.embed_rows[: shape[0]])

    def bonsaiai_experts_pool(self):
        """The manifest's experts_pool where the layers' tables have fewer places than experts
        (GPTOSS_EXPERT_PLACES): experts.bin and, by layer, its tables' buffers and place there."""
        if not POOL["layers"]:
            return None
        L = self.config.num_hidden_layers
        if sorted(POOL["layers"]) != list(range(L)):
            raise SystemExit(f"experts.bin holds layers {sorted(POOL['layers'])} of {L}")
        return dict(file="experts.bin", experts=int(self.config.num_local_experts), places=int(moe.EXPERTS),
                    layers=[dict(gu=f"model.layers.{l}.mlp.gu", dn=f"model.layers.{l}.mlp.dn", **POOL["layers"][l])
                            for l in range(L)])

    def bonsaiai_experts_route(self):
        """The manifest's experts_route where the decode step routes on the host (host_route):
        router.bin and, by layer, the buffers of its residual, its norm's weight and the next
        command's routing weights."""
        c = self.config
        if not host_route(c.num_local_experts):
            return None
        L = c.num_hidden_layers
        names = ROUTE.get("names", {})
        if sorted(ROUTE["layers"]) != list(range(L)) or sorted(names) != list(range(L)):
            raise SystemExit(f"router.bin holds layers {sorted(ROUTE['layers'])}, the decode step routes {sorted(names)} of {L}")
        return dict(file="router.bin", experts=int(c.num_local_experts), top=int(c.num_experts_per_tok), hidden=HP,
                    eps=float(c.eps), weights=moe.WV,
                    layers=[dict(norm=f"weights.model.layers.{l}.post_attention_layernorm.weight", **names[l],
                                 **ROUTE["layers"][l]) for l in range(L)])

    def head(self, x):
        # The padded head's logits whole: bonsaiai reads the first vocab_size (iron.Model.logits),
        # and a cut would be a copy of its own.
        return self.lm_head(self.model.norm(x))

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        if "e0_0" in getattr(cls, "_values_made", ()):
            return super().from_checkpoint(path, **kwargs)
        from iron.lm.checkpoint import weights_file

        layers = cls.default_config(weights_file(path)).num_hidden_layers
        return moe_class(cls, layers).from_checkpoint(path, **kwargs)

    def draw(self, logits, call):
        # no draw on the device (its commands end at host steps); bonsaiai draws from the logits
        return logits, iron.carry(token=call.token + 0, position=call.position + 1)

    @functools.wraps(CausalLM.body)
    def body(self, ids=None, **values):
        if ids is not None:
            # a version's input must be read, and no table is left to gather from (iron_hostple)
            Copy.step(ids, dtype=np.int32)
        return super().body(ids, **values)

    def record(self, **shapes):
        if not shapes or not hasattr(self, "_fed"):
            self._fed = []
        recording = super().record(**shapes)
        if not shapes:
            recording.feedback.extend(name for _, name in self._fed)
        return recording

    def moe_body(self, values, **standard):
        top = self.config.num_experts_per_tok
        experts = [[values[f"e{l}_{i}"] for i in range(top)] for l in range(self.config.num_hidden_layers)]
        slots = {i: values[f"slot{i}"] for i in range(moe.EXPERTS, moe.SLOTS)}
        import iron.lm.causal as causal

        made = causal.Call

        def call(**kw):
            c = made(**kw)
            c.experts, c.feedback, c.slots = experts, self._fed, slots
            if c.prompt:
                if getattr(self, "_moe", None) is None:
                    self._moe = MoEStates(self.config.prefill_chunk)
                c.moe = self._moe
            return c

        causal.Call = call
        try:
            if standard.get("ids") is not None:
                # a version's input must be read, and no table is left to gather from (iron_hostple)
                Copy.step(standard["ids"], dtype=np.int32)
            return CausalLM.body(self, **standard)
        finally:
            causal.Call = made

    def forward(self, x, call):
        if call.prompt or not QUANT:
            return super().forward(x, call)
        return self.resident(x, call)

    def resident(self, x, call):
        """The decode step on GptOssStep's array (iron_gptoss_layer.py): a command a layer
        boundary, the experts of the layer before (their offsets the command's scratchpad words,
        written by that layer's routing) then the layer's attention and routing."""
        import iron_gptoss_layer as gl

        gl.unexpanded_loads()
        Step = gl.step_operator()
        c, layers = self.config, self.layers
        L, top = len(layers), c.num_experts_per_tok
        call.embeddings = x
        pos, ROW = call.position, gl.ROW
        h, rw = x.reshape(HP), self._rw0
        if host_route(c.num_local_experts) and getattr(self, "_host_rw", None) is None:
            self._host_rw = [iron.state((moe.WV,), bfloat16, name=f"moe_rw{l}") for l in range(L)]
        ye = None
        if getattr(self, "_zero_ah", None) is None:  # ah of the steps that attend on the device (unread)
            self._zero_ah = iron.param(np.zeros(gl.ATTB, bfloat16))
        # a full layer's cache in segments of gl.SEG objects (the array's, every step's)
        full = [x for x in layers if x.self_attn and x.cache.window is None and not x.cache.host] or layers
        segs = 1 if full[0].cache.host else -(-int(np.prod(full[0].cache.kv.shape)) // ROW // gl.TOK // gl.SEG)
        if HOST_ATTN and getattr(self, "_host_kv", None) is None:
            # the KV operand of the host layers' steps (their Q writes no cache row, A does not run)
            self._host_kv = iron.state((gl.TOK * ROW,), bfloat16, name="attn_kv")
        for l in range(L + 1):
            prev, cur = layers[max(l - 1, 0)], layers[min(l, L - 1)]
            a, m, pm = cur.self_attn, cur.mlp, prev.mlp
            # the last command: the last layer's experts, then the head (its norm's weight in the
            # place of the input norm's)
            hosted = host_route(c.num_local_experts)
            attn = gl.PH_Q | gl.PH_A | gl.PH_O | (0 if hosted else gl.PH_R | gl.PH_T)
            phases = (gl.PH_E if l > 0 else 0) | (attn if l < L else gl.PH_H)
            if hosted and l > 0:  # the routing weights the host wrote for layer l - 1's experts
                rw = self._host_rw[l - 1]
            head = self.lm_head.weight.reshape(-1, gl.HB)
            sliding = cur.cache.window is not None
            n = gl.objects(pos)
            if sliding:  # the window's rows: the 127 before the call's and its own
                n = iron.clamp(n, hi=-(-(cur.cache.window + 1) // gl.TOK))
            values = dict(kw=pos * ROW, apos=pos * gl.D, ntok=pos + 1, nslide=iron.clamp(pos + 1, hi=c.window + 1),
                          nkv1=n - 1)
            if cur.cache.host:  # q, k and v all into yq: no cache row, no attention on the device
                values = {k: x for k, x in values.items() if k in ("apos", "ntok", "nslide")}
            elif not sliding:  # the cache's segments (iron_gptoss_layer's SEG): each reads one object at least
                values["nkv1"] = iron.clamp(n, hi=gl.SEG) - 1
                for s in range(1, segs):
                    values[f"nkv1_{s}"] = iron.clamp(n - s * gl.SEG, lo=1, hi=gl.SEG) - 1
            if sliding and cur.cache.kv_ring:  # the ring's one object, the call's row at its place in it
                del values["nkv1"]
                values["kw"] = pos % gl.TOK * ROW
            elif sliding:
                values["kfirst"] = iron.clamp(pos * ROW - cur.cache.window * ROW, lo=0)
            if l > 0:
                e = call.experts[l - 1]
                values.update({f"e{i}": e[i] * pm.gu_bytes for i in range(top)})
                values.update({f"d{i}": e[i] * pm.dn_bytes for i in range(top)})
            table = cur.rope.table  # the call's row of the angles is read from the table itself
            kv = self._host_kv if cur.cache.host else cur.cache.kv.reshape(int(np.prod(cur.cache.kv.shape)))
            common = dict(grows=pm.gu.shape[0], drows=pm.dn.shape[0], qrows=a.qkv_x.shape[0], orows=a.o_x.shape[0],
                          hrows=head.shape[0], angn=int(np.prod(table.shape)), kvn=int(np.prod(kv.shape)),
                          eps=c.eps, segs=segs, sliding=sliding, picked=l - 1, routed=l if l < L else -1,
                          fed_at=self.fed_at(l), **values)
            ops = lambda h_in, ah_in: (pm.gu, pm.dn, a.qkv_x, a.o_x, m.router_x, head, h_in,  # noqa: E731
                                       prev.post_attention_layernorm.weight,
                                       cur.input_layernorm.weight if l < L else self.model.norm.weight,
                                       cur.post_attention_layernorm.weight, table.reshape(int(np.prod(table.shape))),
                                       a.sinks_x, rw, m.prog_x, kv, ah_in)
            if l < L and HOST_ATTN and not sliding:
                # the experts and q, k, v; the host attends; then o_proj (and the routing)
                if getattr(self, "_host_ah", None) is None:
                    self._host_ah = [iron.state((gl.ATTB,), bfloat16, name=f"attn_ah{i}") for i in range(L)]
                    self._host_res = [iron.state((HP,), bfloat16, name=f"attn_res{i}") for i in range(L)]
                first = (gl.PH_E if l > 0 else 0) | gl.PH_Q
                _, ye, yq, _, _, _, _, _, _, _ = Step.step(*ops(h, self._zero_ah), phases=first, **common)
                src, res_at = (ye, moe.TOP * moe.IPAD) if l > 0 else (h, 0)
                # the host's copy holds the keys and values (no cache on the device): q, k, v in yq
                reads = (yq, src) if cur.cache.host else (yq, kv, src)
                iron.on_host(GptOssAttnHost(l, a.sink_values, c.num_attention_heads, c.num_key_value_heads,
                                            gl.D, ROW, res_at, HP), *reads,
                             writes=(self._host_ah[l], self._host_res[l]))
                second = gl.PH_O | (0 if hosted else gl.PH_R | gl.PH_T)
                _, _, _, _, yo, _, yw, image, _, yh = Step.step(*ops(self._host_res[l], self._host_ah[l]),
                                                                phases=second, hostattn=True, **common)
            else:
                _, ye, _, _, yo, _, yw, image, _, yh = Step.step(*ops(h, self._zero_ah), phases=phases, **common)
            if l < L and hosted:
                ROUTE.setdefault("names", {})[l] = dict(yo=yo.name, rw=self._host_rw[l].name)
                iron.on_host(lambda: None)  # the host routes layer l: the next command's words and weights
            elif l < L:
                call.feedback.append((l, image.name))
                iron.on_host(lambda: None)  # the next command's words are this one's routing's
            h, rw = yo, yw
        # the logits as GptOssStep's head sends them: two partial sums a row, which bonsaiai adds
        self.bonsaiai_logit_parts = 2 * gl.MT
        # one array a step, loaded once: bonsaiai's barrier before a step (another hardware context,
        # which puts the array's configuration back: 2.4 ms a step) is not needed (docs/design/README.md)
        self.bonsaiai_no_step_barrier = True
        return self.draw(yh, call)

    class Recompile(Exception):
        """The versions are to be compiled again (resident_rows found where the routed words are)."""

    def fed_at(self, l: int) -> int:
        """The first word layer l's routing writes of the next command's scratchpad: IRON places
        them after the words the command shares with others, as many as its phases read, so the
        place is known once compiled. A guess first; resident_rows keeps what the compiled
        commands show and asks for the versions again (iron_export_lm.py)."""
        import iron_gptoss_layer as gl

        return getattr(self, "_fed_first", {}).get(l, gl.FED_AT)

    def program_rows(self, kernels) -> list:
        """As iron_qwen35.Qwen35Moe.program_rows: each layer's MoERoute program from the decode
        step's commands; the manifest's ``fed``."""
        if QUANT:
            if host_route(self.config.num_local_experts):
                return []  # no command's words are the device's
            return self.resident_rows(kernels)
        from iron_qwen35 import Qwen35Moe

        return Qwen35Moe.program_rows(self, kernels)

    def resident_rows(self, kernels) -> list:
        """Each layer's routing's program (GptOssStep's T) from the decode step's commands: the
        command reading layer l's experts' offsets takes them as its first words (id * scale +
        bias each), which the routing writes; its other words are the host's."""
        import iron_gptoss_layer as gl

        images = dict(self._fed)
        fed, moved = [], {}
        for layer in self.layers:
            l, m = layer.mlp.index, layer.mlp
            found = [(k, kern["parameters"]) for k, kern in enumerate(kernels)
                     if any((p.get("form") or {}).get("value", "").startswith(f"e{l}_") for p in kern["parameters"])]
            if len(found) != 1:
                raise SystemExit(f"layer {l}: {len(found)} commands read its experts' offsets")
            k, words = found[0]
            prog = np.zeros((gl.PROG // 8, 4), np.int32)
            prog[:, 0] = -1
            routed = [p for p in words if (p.get("form") or {}).get("value", "").startswith(f"e{l}_")]
            at = self.fed_at(l)
            have = sorted(p["index"] for p in routed)
            if have != list(range(have[0], have[0] + gl.FED)):
                raise SystemExit(f"layer {l}: command {k}'s routed words are at {have}, not {gl.FED} in a row")
            if have[0] != at:
                moved[l] = have[0]
                continue
            for p in routed:
                f = p["form"]
                plain = (f["down"], f["mul"], f["add"], f["post"], f["lo"], f["hi"], f["mod"]) == (0, 1, 0, 0, None, None, None)
                if not plain:
                    raise SystemExit(f"layer {l}: {p['name']} is {f}, not id * scale + bias")
                prog[p["index"] - at] = (int(f["value"].split("_")[1]), f["scale"], f["bias"],
                                                2 if p["kind"] == "core" else 0)
            np.asarray(m.prog_x).view(np.int32)[:] = prog.reshape(-1)
            fed.append(dict(command=k, buffer=images[l], words=gl.FED, first=at))
        if moved:
            if getattr(self, "_fed_first", None):
                raise SystemExit(f"the routed words moved again: {moved}")
            self._fed_first = moved
            raise self.Recompile(f"the routed words' places: {moved}")
        return fed


def moe_class(base, layers: int, top: int = 4):
    """``base`` whose body takes the ``top`` offsets of each of ``layers`` layers as scratchpad values."""
    from iron import Carried, Scratchpad

    names = [f"e{l}_{i}" for l in range(layers) for i in range(top)] + [f"slot{i}" for i in range(moe.EXPERTS, moe.SLOTS)]
    params = ", ".join(f"{n}: Scratchpad[np.int32] = np.int32(0)" for n in names)
    src = (
        "def body(self, ids=None, *, token: Carried[np.int32], position: Carried[np.int32], "
        "start: Scratchpad[np.int32] = np.int32(0), rows: Scratchpad[np.int32] = np.int32(1), "
        f"rope_start: Scratchpad[np.int32] = np.int32(0), {params}):\n"
        "    values = dict(" + ", ".join(f"{n}={n}" for n in names) + ")\n"
        "    return self.moe_body(values, ids=ids, token=token, position=position, start=start, "
        "rows=rows, rope_start=rope_start)\n"
    )
    ns = dict(Carried=Carried, Scratchpad=Scratchpad, np=np)
    exec(src, ns)
    return type(base.__name__, (base,), dict(body=ns["body"], _values_made=frozenset(names)))


if __name__ == "__main__":
    lm.main(GptOss)
