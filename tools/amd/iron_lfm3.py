"""LFM3 (Liquid AI's LFM3-1.7B) on IRON's shared decoder (``iron.lm``), its shape read from its checkpoint's ``config.json``.

An application of amd/IRON kept in bonsaiai (IRON has none for LFM3), exported by
``iron_export_lm.py iron_lfm3:Lfm3`` like IRON's own Gemma 4.

LFM3's layers are of three kinds (``layer_types``):

- ``conv``: a gated short convolution. ``in_proj`` gives B, C and x (in that
  order of its rows); B * x through a depth-wise causal convolution of
  ``conv_L_cache`` taps (IRON's ``CausalConv1d``, its state at each
  prompt-chunk boundary as Granite 4.0-H's), then C times it and ``out_proj``.
- ``full_attention``: attention over q and k RMS-normed per head, RoPE on the
  first half of each head's frequencies (the "zero-tail" layout: the pairs
  past ``partial_rotary_factor`` stand still, Gemma 4's proportional RoPE),
  and a sigmoid gate per head on the output before ``o_proj``.
- ``sliding_attention``: the same within ``sliding_window`` positions, with
  full RoPE of its own theta.

Every layer is sandwich-normed (``use_sandwich_norm``): its block's input and
output, and the feed-forward's (``w1``, ``w3``, ``w2``: SwiGLU). The final
norm is ``embedding_norm``; the head is the embedding.

With ``install_q4`` (``iron_export_lm.py iron_lfm3:Lfm3 --q4``) the projections are in iron_q4's
formats, by part: the feed-forward's in q4nx, the attention's and the convolution's in q8,
the head in q4nx. The head is tied to the token embeddings, whose rows then go to the host
(``embed.bin``, iron_hostple's ``bonsaiai_embed_rows``, as Gemma 4's with ``--q4``).
"""

import dataclasses
import functools

import numpy as np

import iron
import iron.functional as F
from iron import Precision, lm
from iron.lm import (
    Attention,
    CausalConv1d,
    CausalLM,
    DecoderConfig,
    KVCache,
    Linear,
    Rope,
    SandwichLayer,
)
from iron.operators.copy import Copy
from iron.operators.sigmoid import Sigmoid
from ml_dtypes import bfloat16

# A decode step's short convolution is one operator (iron_shortconv.ShortConvStep) in place of
# IRON's about 16 (docs/design/amd-llm.md); a prompt chunk's the same (ShortConvChunk, in_proj
# one linear) instead of IRON's about 26 operators a conv layer. ShortConvStep reads and writes
# the convolution's checkpoint slots itself (at per-call offsets). A decode step's post-norm,
# residual and next norm are one operator (iron_sandwich.SandwichAdd) in place of three, or made
# in the GEMV that reads their output (iron_q4.sandwich_linear: a conv layer's in_proj, the MLP's
# QGEMVGlu, the head; docs/design/amd.md). With q4 or q8 the MLP's gate and up are one table
# (iron_q4's glu_param, QGEMVGlu), as iron_qwen35's FUSE_GLU.

# By part of the model (mlp, attn, conv, head), its weights' format: iron_q4's "q4" (q4nx) or
# "q8", or "bf16". Empty: all bf16, IRON's own linear.
QUANT: dict[str, str] = {}
# One cache for the decode step and the prompt chunks (--joined-kv, install_q4's joined): the LFM3
# chat models' recipes. Off, as d1's: their keys and values, and the decode step's kv beside them
JOINED = [False]
# The final norm's output (the hidden state LFM3-Audio's and LFM3-Omni's depth decoder reads, for
# their speech) written to the state bonsaiai_hidden (1, hidden) by the head of each call, a decode
# step's and a prompt chunk's last row (--speech-hidden, install_q4's speech; iron_lfm3tts's
# HIDDEN): the chat models that speak. Off: no state, the exports as before
SPEECH = [False]
HIDDEN = "bonsaiai_hidden"


def install_q4(mlp: str = "q4", attn: str = "q8", conv: str = "q8", head: str = "q4", joined: bool = False,
               speech: bool = False) -> None:
    """Build LFM3 (and the LFM3-VL, Audio and Omni text models) with its projections in these
    formats ("q4", "q8" or "bf16"), F.linear running iron_q4's on them."""
    import iron_hostple
    import iron_q4
    from iron.common.image import packaging

    fmts = dict(mlp=mlp, attn=attn, conv=conv, head=head)
    for part, fmt in fmts.items():
        if fmt not in ("q4", "q8", "bf16"):
            raise ValueError(f"{part} in {fmt}: q4, q8 or bf16")
    iron_q4.install_linear()
    QUANT.update(fmts)
    # Without the gather of the embeddings, a prompt chunk's commands would merge (iron_hostple).
    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, iron_hostple.SCRATCHPAD_WORDS)
    if joined:
        # and a command after each attention layer's (iron_joinedkv: its writes take no words)
        import iron_joinedkv

        iron_joinedkv.install_cuts()
        JOINED[0] = True
    SPEECH[0] = speech


@dataclasses.dataclass(frozen=True)
class Lfm3Config(DecoderConfig):
    """``DecoderConfig`` with LFM3's layer kinds, its two RoPEs and its short convolution."""

    rope_theta: float = dataclasses.field(
        metadata={"json": "rope_parameters.sliding_attention.rope_theta"}
    )
    global_rope_theta: float = dataclasses.field(
        kw_only=True, metadata={"json": "rope_parameters.full_attention.rope_theta"}
    )
    partial_rotary_factor: float = dataclasses.field(
        default=1.0,
        kw_only=True,
        metadata={"json": "rope_parameters.full_attention.partial_rotary_factor"},
    )
    layer_types: tuple[str, ...] = dataclasses.field(
        kw_only=True, metadata={"convert": tuple}
    )
    conv_L_cache: int = dataclasses.field(default=3, kw_only=True)
    conv_bias: bool = dataclasses.field(default=False, kw_only=True)
    use_sandwich_norm: bool = dataclasses.field(default=False, kw_only=True)
    eps: float = dataclasses.field(
        default=1e-5, kw_only=True, metadata={"json": "norm_eps"}
    )
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "Lfm3Config":
        """``DecoderConfig.from_json``.

        Raises:
            ValueError: ``data`` asks for what is not built: RoPE other than
                the default, layers without the sandwich norms, or a layer
                kind other than conv, full and sliding attention.
        """
        # the text model's own object: the root, or text_config (LFM3-VL), lfm (LFM3-Audio)
        text = data.get(cls.json_prefix.rstrip("."), {}) if cls.json_prefix else data
        for kind, params in text.get("rope_parameters", {}).items():
            if params.get("rope_type", "default") != "default":
                raise ValueError(f"{source}: {kind} RoPE {params['rope_type']!r} is not built here")
        if not text.get("use_sandwich_norm"):
            raise ValueError(f"{source}: LFM3 without use_sandwich_norm is not built here")
        kinds = set(text.get("layer_types", ())) - {"conv", "full_attention", "sliding_attention"}
        if kinds:
            raise ValueError(f"{source}: layer kinds {sorted(kinds)} are not built here")
        return super().from_json(data, source)

    def __post_init__(self):
        super().__post_init__()
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"Lfm3Config: {len(self.layer_types)} layer_types for {self.num_hidden_layers} layers"
            )

    def kind(self, i: int) -> str:
        """Layer ``i``'s kind: conv, full_attention or sliding_attention."""
        return self.layer_types[i]


class ShortConv(iron.Graph):
    """LFM2's gated short convolution on ``c``'s shape, named as the checkpoint's ``conv``."""

    # A prompt chunk's as one operator (ShortConvChunk): the language model's layers (Lfm3Layer), not
    # the audio encoder's (iron_lfm3audio), whose calls are its own
    chunked = False

    def __init__(self, c: Lfm3Config):
        E = self.width = c.hidden_size
        self.in_proj = Linear(E, 3 * E, c.conv_bias, precision=c.precision)
        self.conv = CausalConv1d(c, E, c.conv_L_cache, bias=c.conv_bias)
        self.out_proj = Linear(E, E, c.conv_bias, precision=c.precision)

    def body(self, x, call):
        E = self.width
        if not call.prompt and x.shape[0] == 1 and self.conv.bias is None:
            return self.decode_from(self.in_proj(x), call)
        if self.chunked and call.prompt and x.valid.get(0) is not None and self.conv.bias is None:
            if getattr(self, "in_x", None) is not None:
                import iron_lfm3_layer as ll

                w = ll.q8x_dequant_operator().step(self.in_x, K=E)[0]
                return self.chunk_from(F.linear(x, w, precision=self.in_proj.precision), call)
            return self.chunk_from(self.in_proj(x), call)
        b, cg, v = self.in_proj.split(x, E, E, E)
        y = self.conv(b * v, call)
        return self.out_proj(cg * y)


    def decode_from(self, p, call):
        """A decode step's mixer from in_proj's row p (B, C and x): B * x, the convolution and the
        gate as one operator (iron_shortconv), then out_proj."""
        import iron_shortconv

        E, K = self.width, self.conv.taps.shape[0]
        # the operator reads and writes the checkpoint slots itself
        slots = self.conv.state.slots
        ns, size, C = slots.shape[0], (K - 1) * E, self.conv.state.chunk
        whole = slots.reshape(ns * size)
        y, _ = iron_shortconv.short_conv_operator(iron_shortconv.columns(), slots=ns).step(
            p.reshape(1, 3 * E), self.conv.taps, whole, whole, width=E, taps_n=K,
            read_at=((call.start - 1) // C + 1) * size, write_at=(call.position // C + 1) * size)
        return self.out_proj(y)


    def chunk_from(self, p, call):
        """A prompt chunk's mixer from in_proj's rows p (B, C and x, the call's rows bounded): the
        products, the convolution over the rows and the gate as one operator (iron_shortconv's
        ShortConvChunk), then out_proj."""
        import iron_shortconv

        E, K = self.width, self.conv.taps.shape[0]
        read, write = self.conv.state.at(call)
        n = iron_shortconv.columns()
        tile = iron_shortconv.chunk_tile(E, K, n)
        y, final = iron_shortconv.short_conv_chunk_operator(n, tile).step(
            p, self.conv.taps, Copy.step(read), rows=p.shape[0], width=E, taps_n=K)
        Copy.step(final, write)
        if getattr(self, "out_x", None) is not None:
            import iron_lfm3_layer as ll

            w = ll.q8x_dequant_operator().step(self.out_x, K=E)[0]
            return F.linear(y, w, precision=self.out_proj.precision)
        return self.out_proj(y)


def _full_array() -> bool:
    """Whether the bound device has the columns of the resident decode array (Lfm3Step, 8 columns
    of npu2): npu1's 4 decode a layer with the operators of each part instead."""
    import aie.utils as aie_utils
    import iron_lfm3_layer as ll

    dev = aie_utils.get_current_device() if hasattr(aie_utils, "get_current_device") else None
    return dev is None or dev.cols >= ll.COLS


class GatedAttention(Attention):
    """``Attention`` with q and k normed per head and a sigmoid gate per head on its output."""

    def __init__(self, c, i: int):
        super().__init__(c, i, norms="qk")
        self.gate_proj = Linear(c.hidden_size, c.num_attention_heads, False, precision=c.precision)

    def _ensure_gate(self):
        if getattr(self, "gate", None) is None:
            w = np.asarray(self.gate_proj.weight)
            self.gate = iron.param(np.ascontiguousarray(np.repeat(w, self.head_dim, axis=0)))
        return self.gate

    def project(self, x, **gemv) -> list:
        n = 1 if len(x.shape) == 1 else x.shape[0]
        if n > 1 and getattr(self, "qkv_x", None) is not None:
            import iron_lfm3_layer as ll

            w = ll.q8x_dequant_operator().step(self.qkv_x, K=x.shape[-1])[0]
            H, G, D = self.heads, self.groups, self.head_dim
            out, end = [], 0
            for r in (H * D, G * D, G * D):
                out.append(F.linear(x, w[end : end + r], precision=self.o_proj.precision))
                end += r
            return out
        return super().project(x, **gemv)

    def body(self, x, cache, call, angles=None):
        n, H, G, D = x.shape[0], self.heads, self.groups, self.head_dim
        if n <= 1 or getattr(self, "q_norm_w", None) is None:
            return super().body(x, cache, call, angles)
        import iron_headnorm

        q, k, v = self.project(x)
        q = iron_headnorm.rms_norm(q, self.q_norm_w, self.eps, D).reshape(n * H, D)
        k = iron_headnorm.rms_norm(k, self.k_norm_w, self.eps, D).reshape(n * G, D)
        v = v.reshape(n * G, D)
        if angles is not None:
            q = self.rotate(q, angles[0])
            k = self.rotate(k, angles[1])
        k, v = k.reshape(n, G, D), v.reshape(n, G, D)
        o = cache.attend(call, q.reshape(n, H, D), k, v, scale=self.scaling)
        return self.output(o, x)

    def output(self, o, x):
        if o.shape[0] > 1 and o.shape[0] % 8 == 0:
            import iron_lfm3_layer as ll

            g = F.linear(x, self.gate_proj.weight, precision=self.gate_proj.precision)
            gated = ll.head_gate_operator().step(o, g)
            if getattr(self, "o_x", None) is not None:
                w = ll.q8x_dequant_operator().step(self.o_x, K=gated.shape[-1])[0]
                return F.linear(gated, w, precision=self.o_proj.precision)
            return self.o_proj(gated)
        g = Sigmoid.step(F.linear(x, self._ensure_gate(), precision=self.gate_proj.precision))
        return self.o_proj(o * g)


class JoinedCache(iron.Graph):
    """A layer's one cache for the decode step and the prompt chunks alike: ``kv`` ``(rows, 2,
    groups, head_dim)``, a row the position's keys then its values (iron_joinedkv), in its
    ``KVCache``'s place (keys and values no more: the cache held once)."""

    def __init__(self, rows: int, groups: int, head_dim: int, chunk: int, window: int | None):
        self.kv = iron.state((rows, 2, groups, head_dim))
        self.chunk, self.window = chunk, window

    def attend(self, call, q, k, v, scale: float | None = None):
        import iron_joinedkv

        return iron_joinedkv.attend_joined(self.kv, call, q, k, v, self.chunk, scale, self.window)


class Lfm3Layer(SandwichLayer):
    """Layer ``i``: a short convolution or gated attention, then SwiGLU, each sandwich-normed."""

    def __init__(self, c: Lfm3Config, i: int):
        kind = c.kind(i)
        if kind == "conv":
            super().__init__(c, i)
            del self.self_attn, self.cache
            self.conv = ShortConv(c)
            self.conv.chunked = True
        else:
            window = c.window if kind == "sliding_attention" else None
            super().__init__(c, i, GatedAttention(c, i), None, KVCache(c, window))
            self.conv = None
        self.kind = kind

    def mix(self, h, call):
        if self.conv is not None:
            return self.conv(h, call)
        return super().mix(h, call)

    def body(self, x, call):
        if getattr(self.mlp, "gu_paired", False):
            from iron.lm.blocks import residual_add
            import iron_lfm3_layer as ll

            h = self.mix(self.input_layernorm(x), call)
            x = residual_add(x, self.post_attention_layernorm(h), self.residual_multiplier)
            m = self.pre_feedforward_layernorm(x)
            y = F.linear(m, self.mlp.gu, precision=self.mlp.down_proj.precision)
            h = self.mlp.down_proj(ll.swiglu_pairs_operator().step(y))
            return residual_add(x, self.post_feedforward_layernorm(h), self.residual_multiplier)
        return super().body(x, call)

    def fused_body(self, x, pend, call):
        """A decode step's layer on the residual ``x`` and ``pend``: ("normed", the input normed) for the
        first layer, else ("pending", the last block's output, its post norm's weight), the
        residual not yet added. The sandwiches (post norm, residual, next norm) are made in the GEMV
        that reads their output where one does (iron_q4.sandwich_linear: in_proj of a conv layer, the
        MLP's QGEMVGlu), else by SandwichAdd. Returns the residual and the next ("pending", ...)."""
        import iron_q4
        import iron_sandwich

        eps = self.post_attention_layernorm.eps
        win = self.input_layernorm.weight
        if pend[0] == "pending" and self.conv is not None:
            p, x, _ = iron_q4.sandwich_linear(pend[1], x, pend[2], win, eps, self.conv.in_proj.weight)
            h = self.conv.decode_from(p, call)
        else:
            if pend[0] == "pending":
                x, xn = iron_sandwich.sandwich_add(pend[1], x, pend[2], win, eps)
            else:
                xn = pend[1]
            h = self.mix(xn, call)
        gu = getattr(self.mlp, "gu", None)
        if gu is not None:
            g, x, _ = iron_q4.sandwich_linear(h, x, self.post_attention_layernorm.weight,
                                              self.pre_feedforward_layernorm.weight, eps, gu)
            h = self.mlp.down_proj(g)
        else:
            x, m = iron_sandwich.sandwich_add(h, x, self.post_attention_layernorm.weight,
                                              self.pre_feedforward_layernorm.weight, eps)
            h = self.mlp(m)
        return x, ("pending", h, self.post_feedforward_layernorm.weight)


class Lfm3(CausalLM):
    """LFM3 on ``config``'s shape and a checkpoint's ``weights``, from its checkpoint and ``tokenizer.json``."""

    config = Lfm3Config
    layer_class = Lfm3Layer
    renames = {
        "operator_norm": "input_layernorm",
        "post_operator_norm": "post_attention_layernorm",
        "ffn_norm": "pre_feedforward_layernorm",
        "post_ffn_norm": "post_feedforward_layernorm",
        "feed_forward.w1": "mlp.gate_proj",
        "feed_forward.w3": "mlp.up_proj",
        "feed_forward.w2": "mlp.down_proj",
        "embedding_norm": "norm",
    }

    def __init__(self, config: Lfm3Config, weights):
        super().__init__(config, weights)
        c = config
        turned = int(c.partial_rotary_factor * c.head_dim // 2)
        full = dataclasses.replace(
            c,
            rope_theta=c.global_rope_theta,
            # The zero-tail layout: the pairs past ``turned`` stand still.
            rope_scaling=lambda f: np.where(np.arange(f.size) < turned, f, 0),
        )
        rope = Rope(full)
        self.hidden = iron.state((1, c.hidden_size), bfloat16, name=HIDDEN) if SPEECH[0] else None
        for i, layer in enumerate(self.layers):
            if c.kind(i) == "full_attention":
                layer.rope = rope
            elif c.kind(i) == "conv":
                layer.rope = None
        self.embed_rows = None
        if QUANT:
            self.quantize(QUANT)

    def fused(self, call, x) -> bool:
        """Whether this call's layers run fused_body (a decode step's row)."""
        c = self.config
        return (not call.prompt and x.shape[0] == 1
                and getattr(self.model.layers[0], "residual_multiplier", None) in (None, 1, 1.0)
                and all(n.eps == c.eps for l in self.model.layers for n in (
                    l.input_layernorm, l.post_attention_layernorm, l.pre_feedforward_layernorm,
                    l.post_feedforward_layernorm)) and self.model.norm.eps == c.eps)

    def layer(self, call, i: int, w, x):
        if not self.fused(call, x):
            return super().layer(call, i, w, x)
        pend = ("normed", w.input_layernorm(x)) if i == 0 else self._pend
        x, self._pend = w.fused_body(x, pend, call)
        return x

    def keep_hidden(self, xn):
        """Write the last row of the final norm's output to bonsaiai_hidden (SPEECH)."""
        if self.hidden is not None:
            self.hidden[0:1] = xn[xn.shape[0] - 1 :] if xn.shape[0] > 1 else xn

    def head(self, x):
        pend, self._pend = getattr(self, "_pend", None), None
        if pend is None:
            if self.hidden is None:
                return super().head(x)
            xn = self.model.norm(x)
            self.keep_hidden(xn)
            return self.lm_head(xn)
        import iron_q4
        import iron_sandwich

        _, h, wpost = pend
        norm = self.model.norm
        if id(self.lm_head.weight) in iron_q4._Q4:
            # the last layer's sandwich, its next norm the final norm, made in the head's GEMV
            logits, _, xn = iron_q4.sandwich_linear(h, x, wpost, norm.weight, norm.eps, self.lm_head.weight)
            self.keep_hidden(xn)
            return logits.reshape(1, logits.shape[-1])
        _, xn = iron_sandwich.sandwich_add(h, x, wpost, norm.weight, norm.eps)
        self.keep_hidden(xn)
        return self.lm_head(xn)

    def _resident_eligible(self) -> bool:
        c = self.config
        return (
            type(self) is Lfm3
            and _full_array()
            and isinstance(c, Lfm3Config)
            and QUANT == {"mlp": "q4", "attn": "q8", "conv": "q8", "head": "q4"}
            and c.hidden_size == 2048
            and c.intermediate_size == 7680
            and c.num_attention_heads == 16
            and c.num_key_value_heads == 4
            and c.head_dim == 128
            and c.conv_L_cache == 7
            and not c.conv_bias
            and c.vocab_size == 128000
            and c.window == 255
            and getattr(self.layers[0], "residual_multiplier", None) in (None, 1, 1.0)
            and all(
                n.eps == c.eps
                for l in self.layers
                for n in (
                    l.input_layernorm,
                    l.post_attention_layernorm,
                    l.pre_feedforward_layernorm,
                    l.post_feedforward_layernorm,
                )
            )
            and self.model.norm.eps == c.eps
        )

    def draw(self, logits, call):
        if self._resident_eligible() and call.token is not None:
            return logits, iron.carry(token=call.token + 0, position=call.position + call.embeddings.shape[0])
        return super().draw(logits, call)

    def forward(self, x, call):
        if not call.prompt and self._resident_eligible():
            if x.shape[0] == 1:
                return self.resident(x, call, rows=1)
            import iron_verify
            vr = getattr(self, "verify_rows", 0)
            if vr > 1 and iron_verify.is_verify(self, call) and x.shape[0] == vr:
                return self.resident(x, call, rows=vr)
        return super().forward(x, call)

    def resident(self, x, call, rows: int = 1):
        import iron_lfm3_layer as ll

        ll.unexpanded_loads()
        Step = ll.step_operator()
        c, layers = self.config, self.layers
        call.embeddings = x
        conv0 = next(l for l in layers if l.conv is not None)
        attn0 = next(l for l in layers if l.conv is None)
        head = self.lm_head.weight.reshape(self.lm_head.weight.shape[0] // ll.HB, ll.HB)
        pos = call.start if rows > 1 else call.position
        C = conv0.conv.conv.state.chunk
        slots = conv0.conv.conv.state.slots.shape[0]
        csz = (ll.CONV_K - 1) * ll.H
        cs_len = int(np.prod(conv0.conv.conv.state.slots.shape))
        kvn = int(np.prod(attn0.cache.kv.shape))
        angn = int(np.prod(attn0.rope.table.shape))
        gu_rows = layers[0].mlp.gu.shape[0] // ll.HB
        dn_rows = layers[0].mlp.down_proj.weight.shape[0] // ll.HB
        qkv_dummy = iron.param(np.zeros((rows * (ll.H + 2 * ll.G * ll.D),), bfloat16))
        if rows == 1:
            crs_dummy = iron.state((csz,), bfloat16)
        else:
            for layer in layers:
                if layer.conv is not None and not hasattr(layer.conv.conv, "rows_state"):
                    layer.conv.conv.rows_state = iron.state((rows - 1, c.conv_L_cache - 1, ll.H), bfloat16)
        common = dict(
            kvn=kvn,
            **ll.step_args(kvn),
            slots=slots,
            rows=rows,
            angn=angn,
            eps=c.eps,
            conv_read=((call.start - 1) // C + 1) * csz,
            conv_write=((pos + rows - 1) // C + 1) * csz,
            kw=pos * ll.ROW,
            apos=pos * ll.D,
            kfirst_slide=iron.clamp(pos - ll.WIN, lo=0) * ll.ROW,
            nkv_full_1=iron.clamp(pos - 1, lo=0) // ll.kv_chunk(kvn),
            nkv_slide_1=iron.clamp(iron.clamp(pos, hi=ll.WIN) - 1, lo=0) // ll.TOK,
            ntok=pos,
            nslide=pos,
        )
        r_cur = x.reshape(rows * ll.H)
        h_cur = r_cur
        wpost_prev = layers[0].input_layernorm.weight
        for l, layer in enumerate(layers):
            is_conv = layer.conv is not None
            cl = layer if is_conv else conv0
            al = attn0 if is_conv else layer
            crs_buf = crs_dummy if rows == 1 else cl.conv.conv.rows_state.reshape((rows - 1) * csz)
            sliding = layer.kind == "sliding_attention"
            if rows == 1 or is_conv:
                phases = (ll.PH_IN | ll.PH_CONV | ll.PH_OUT | ll.PH_GLU | ll.PH_DN) if is_conv else (ll.PH_QKV | ll.PH_ATT | ll.PH_OUT | ll.PH_GLU | ll.PH_DN)
                outs = Step.step(
                    cl.conv.in_x,
                    cl.conv.out_x if is_conv else al.self_attn.o_x,
                    al.self_attn.qkv_x,
                    al.self_attn.gate_x,
                    layer.mlp.gu.reshape(gu_rows, ll.HB),
                    layer.mlp.down_proj.weight.reshape(dn_rows, ll.HB),
                    head,
                    h_cur,
                    r_cur,
                    qkv_dummy,
                    wpost_prev,
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    layer.pre_feedforward_layernorm.weight,
                    cl.conv.conv.taps,
                    al.self_attn.q_norm.weight,
                    al.self_attn.k_norm.weight,
                    al.rope.table.reshape(angn),
                    cl.conv.conv.state.slots.reshape(cs_len),
                    crs_buf,
                    al.cache.kv.reshape(kvn),
                    has_att=(rows == 1),
                    has_conv=(rows == 1 or is_conv),
                    phases=phases,
                    embed_only=(l == 0),
                    sliding=sliding,
                    use_o_in=(not is_conv),
                    **common,
                )
                r_cur = outs[10]
                h_cur = outs[12]
            else:
                q_outs = Step.step(
                    cl.conv.in_x,
                    al.self_attn.o_x,
                    al.self_attn.qkv_x,
                    al.self_attn.gate_x,
                    layer.mlp.gu.reshape(gu_rows, ll.HB),
                    layer.mlp.down_proj.weight.reshape(dn_rows, ll.HB),
                    head,
                    h_cur,
                    r_cur,
                    qkv_dummy,
                    wpost_prev,
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    layer.pre_feedforward_layernorm.weight,
                    cl.conv.conv.taps,
                    al.self_attn.q_norm.weight,
                    al.self_attn.k_norm.weight,
                    al.rope.table.reshape(angn),
                    cl.conv.conv.state.slots.reshape(cs_len),
                    crs_buf,
                    al.cache.kv.reshape(kvn),
                    has_att=False,
                    has_conv=False,
                    phases=ll.PH_QKV,
                    embed_only=False,
                    sliding=sliding,
                    use_o_in=True,
                    **common,
                )
                a_outs = Step.step(
                    cl.conv.in_x,
                    al.self_attn.o_x,
                    al.self_attn.qkv_x,
                    al.self_attn.gate_x,
                    layer.mlp.gu.reshape(gu_rows, ll.HB),
                    layer.mlp.down_proj.weight.reshape(dn_rows, ll.HB),
                    head,
                    q_outs[6],
                    r_cur,
                    q_outs[5],
                    wpost_prev,
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    layer.pre_feedforward_layernorm.weight,
                    cl.conv.conv.taps,
                    al.self_attn.q_norm.weight,
                    al.self_attn.k_norm.weight,
                    al.rope.table.reshape(angn),
                    cl.conv.conv.state.slots.reshape(cs_len),
                    crs_buf,
                    al.cache.kv.reshape(kvn),
                    has_att=True,
                    has_conv=False,
                    only_att=True,
                    phases=ll.PH_ATT,
                    embed_only=False,
                    sliding=sliding,
                    use_o_in=True,
                    **common,
                )
                d_outs = Step.step(
                    cl.conv.in_x,
                    al.self_attn.o_x,
                    al.self_attn.qkv_x,
                    al.self_attn.gate_x,
                    layer.mlp.gu.reshape(gu_rows, ll.HB),
                    layer.mlp.down_proj.weight.reshape(dn_rows, ll.HB),
                    head,
                    a_outs[7],
                    q_outs[9],
                    qkv_dummy,
                    wpost_prev,
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    layer.pre_feedforward_layernorm.weight,
                    cl.conv.conv.taps,
                    al.self_attn.q_norm.weight,
                    al.self_attn.k_norm.weight,
                    al.rope.table.reshape(angn),
                    cl.conv.conv.state.slots.reshape(cs_len),
                    crs_buf,
                    al.cache.kv.reshape(kvn),
                    has_att=False,
                    has_conv=False,
                    phases=ll.PH_OUT | ll.PH_GLU | ll.PH_DN,
                    embed_only=False,
                    sliding=sliding,
                    use_o_in=True,
                    **common,
                )
                r_cur = d_outs[10]
                h_cur = d_outs[12]
            wpost_prev = layer.post_feedforward_layernorm.weight
        last = layers[-1]
        if self.hidden is not None and rows == 1:
            # the final norm's output, which the step's head makes inside it (PH_H): made again
            # beside it for the speech's depth decoder (SPEECH), from the same pending row
            import iron_sandwich

            _, xn = iron_sandwich.sandwich_add(h_cur.reshape(1, ll.H), r_cur.reshape(1, ll.H), wpost_prev,
                                               self.model.norm.weight, c.eps)
            self.keep_hidden(xn)
        crs_head = crs_dummy if rows == 1 else conv0.conv.conv.rows_state.reshape((rows - 1) * csz)
        yh = Step.step(
            conv0.conv.in_x,
            conv0.conv.out_x,
            attn0.self_attn.qkv_x,
            attn0.self_attn.gate_x,
            last.mlp.gu.reshape(gu_rows, ll.HB),
            last.mlp.down_proj.weight.reshape(dn_rows, ll.HB),
            head,
            h_cur,
            r_cur,
            qkv_dummy,
            last.input_layernorm.weight,
            last.input_layernorm.weight,
            wpost_prev,
            self.model.norm.weight,
            conv0.conv.conv.taps,
            attn0.self_attn.q_norm.weight,
            attn0.self_attn.k_norm.weight,
            attn0.rope.table.reshape(angn),
            conv0.conv.conv.state.slots.reshape(cs_len),
            crs_head,
            attn0.cache.kv.reshape(kvn),
            has_att=(rows == 1),
            has_conv=(rows == 1),
            phases=ll.PH_H,
            embed_only=False,
            sliding=False,
            use_o_in=False,
            **common,
        )[13]
        if rows == 1:
            self.bonsaiai_logit_parts = 2 * ll.MT
            self.bonsaiai_no_step_barrier = True
        else:
            yh = ll.sum_logits_operator().step(yh, rows=rows)
        return self.draw(yh, call)

    def quantize(self, fmts: dict) -> None:
        """Put the loaded weights in ``fmts``' formats (``install_q4``)."""
        import iron_hostembed
        import iron_q4

        def q(w, fmt):
            return iron_q4.q_param(np.asarray(w, np.float32), fmt)

        if self._resident_eligible():
            import iron_headnorm
            import iron_lfm3_layer as ll

            c = self.config
            for layer in self.layers:
                mlp = layer.mlp
                mlp.gu = q(
                    ll.pack_gu_paired(np.asarray(mlp.gate_proj.weight, np.float32), np.asarray(mlp.up_proj.weight, np.float32)),
                    "q4",
                )
                mlp.gu_paired = True
                mlp.gate_proj = mlp.up_proj = None
                mlp.down_proj.weight = q(mlp.down_proj.weight, "q4")
                if layer.conv is not None:
                    conv = layer.conv
                    conv.in_x = iron.param(ll.q8x_table(np.asarray(conv.in_proj.weight, np.float32)))
                    conv.out_x = iron.param(ll.q8x_table(np.asarray(conv.out_proj.weight, np.float32)))
                    conv.in_proj.weight = conv.out_proj.weight = iron.param(np.zeros((1, 1), bfloat16))
                else:
                    a = layer.self_attn
                    w_qkv = np.concatenate([np.asarray(lin.weight, np.float32) for lin in (a.q_proj, a.k_proj, a.v_proj)], axis=0)
                    a.qkv_x = iron.param(ll.q8x_table(w_qkv))
                    a.o_x = iron.param(ll.q8x_table(np.asarray(a.o_proj.weight, np.float32)))
                    a.gate_x = iron.param(ll.pack_gate_w(np.asarray(a.gate_proj.weight)))
                    a.q_norm_w = iron_headnorm.head_weight(a.q_norm.weight, c.num_attention_heads)
                    a.k_norm_w = iron_headnorm.head_weight(a.k_norm.weight, c.num_key_value_heads)
                    for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj):
                        lin.weight = iron.param(np.zeros((1, 1), bfloat16))
                    kv_rows = max(layer.cache.keys.shape[0], c.max_seq_len + c.prefill_chunk)
                    if JOINED[0]:
                        # the decode step's kv is the prompt chunks' too: keys and values go
                        layer.cache = JoinedCache(kv_rows, c.num_key_value_heads, c.head_dim, c.prefill_chunk, layer.cache.window)
                    else:
                        layer.cache.kv = iron.state((kv_rows, 2, c.num_key_value_heads, c.head_dim))
        else:
            for layer in self.layers:
                if fmts["mlp"] != "bf16":
                    mlp = layer.mlp
                    iron_q4.install_glu()
                    mlp.gu = iron_q4.glu_param(
                        np.asarray(mlp.gate_proj.weight, np.float32),
                        np.asarray(mlp.up_proj.weight, np.float32),
                        fmts["mlp"],
                    )
                    mlp.gate_proj = mlp.up_proj = None
                    mlp.down_proj.weight = q(mlp.down_proj.weight, fmts["mlp"])
                if layer.conv is not None:
                    conv, fmt = layer.conv, fmts["conv"]
                    if fmt != "bf16":
                        for lin in (conv.in_proj, conv.out_proj):
                            lin.weight = q(lin.weight, fmt)
                elif fmts["attn"] != "bf16":
                    a, fmt = layer.self_attn, fmts["attn"]
                    for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj):
                        lin.weight = q(lin.weight, fmt)
                    a.gate = q(a._ensure_gate(), fmt)
        if fmts["head"] == "bf16":
            return
        # The head is tied to the embeddings: its own copy quantized, the embeddings to the host.
        embed = np.asarray(self.model.embed_tokens.weight)
        self.lm_head.weight = q(embed, fmts["head"])
        iron_hostembed.embed_on_host(self, embed)

    def lookup(self, ids):
        # From embed_rows, which the host fills with the call's tokens' rows in order.
        if self.embed_rows is None:
            return super().lookup(ids)
        shape = getattr(ids, "shape", ())
        if len(shape) == 0:
            rows = self.embed_rows[:1]
            if self._resident_eligible():
                return rows
        else:
            if self._resident_eligible() and len(shape) == 1 and shape[0] == getattr(self, "verify_rows", 0):
                return self.embed_rows[: shape[0]]
            bound = getattr(ids, "valid", None) or {}
            rows = self.embed_rows[: bound[0]] if 0 in bound else self.embed_rows[: shape[0]]
        return Copy.step(rows)

    @functools.wraps(CausalLM.body)
    def body(self, ids=None, **values):
        if ids is not None and self.embed_rows is not None:
            # A version's input must be read, and no table is left to gather from: a copy of
            # the whole ids (as iron_hostple's Gemma 4), which nothing reads.
            Copy.step(ids, dtype=np.int32)
        return super().body(ids, **values)


if __name__ == "__main__":
    lm.main(Lfm3)


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------
# What its models' exports take beyond a CausalLM's is here, not in iron_export_lm.py, which
# every language model's export reads: a change to them changes the keys of this module's exports
# alone (amdtools.LMHash).


def q4_arguments(ap) -> None:
    """The arguments of LFM3's formats, and of the models on it (LFM3-VL, LFM3-Audio, LFM3-Omni,
    d1, the TTS's text model)."""
    ap.add_argument("--q4", action="store_true",
                    help="the MLP's projections and the head in 4 bits (q4nx, iron_q4), the token embeddings on "
                         "the host; the attention's in --attn")
    ap.add_argument("--attn", choices=("q8", "q4", "bf16"), default="q8",
                    help="with --q4, the attention's projections: q8 (8.5 bits a weight), q4 or bf16")
    ap.add_argument("--conv", choices=("q8", "q4", "bf16"), default="q8",
                    help="with --q4, the short convolutions' projections (in_proj, out_proj)")
    ap.add_argument("--speech-hidden", action="store_true",
                    help="with --q4, the final norm's output of each call's last row in the state bonsaiai_hidden "
                         "(LFM3-Audio's and LFM3-Omni's speech: their depth decoder reads it)")
    ap.add_argument("--joined-kv", action="store_true",
                    help="with --q4, one cache for the decode step and the prompt chunks (iron_joinedkv): "
                         "the prompt's attention reads the decode step's kv, with no keys and values beside it")


def bonsaiai_arguments(ap, name: str) -> None:
    q4_arguments(ap)


def bonsaiai_model(a, name: str):
    if a.q4:
        install_q4(attn=a.attn, conv=a.conv, joined=a.joined_kv)
    models = {"Lfm3": Lfm3}
    if name not in models:
        raise SystemExit(f"{__name__} makes Lfm3, not {name}")
    return models[name]
