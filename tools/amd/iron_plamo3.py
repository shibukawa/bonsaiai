"""PLaMo 3 (Preferred Networks' Plamo3ForCausalLM, e.g. pfnet/plamo-3-translate-2b) on IRON's shared decoder (``iron.lm``).

An application of amd/IRON kept in bonsaiai (IRON has none for PLaMo 3), exported by
``iron_export_lm.py iron_plamo3:Plamo3`` like LFM3's (iron_lfm3.py). Its shape is read from
the checkpoint's ``config.json``; the structure follows its ``modeling_plamo.py``:

- Each layer is sandwich-normed: ``pre_mixer_norm``, the attention (``mixer``),
  ``post_mixer_norm``, the residual; ``pre_mlp_norm``, the SwiGLU MLP,
  ``post_mlp_norm``, the residual. PLaMo's RMSNorm scales by ``offset + weight``
  with an offset of its own per norm (1 for the pre-norms, the query and key
  norms and the final norm; 1/5 after the attention, 1/5^1.5 after the MLP).
  The offsets are folded into the weights once loaded, as Gemma's ``1 +
  weight`` is (``RMSNorm.plus_one``).
- The attention has one fused ``qkv_proj`` (rows q, k, v), grouped keys and
  values, each head's q and k RMS-normed, and rotate_half RoPE. Every
  ``sliding_window_pattern``-th layer attends to the whole context; the
  others to the ``window_size`` positions up to their own, with RoPE of
  ``rope_local_theta``.
- The full layers' RoPE is YaRN of ``rope_scaling_factor`` over
  ``initial_context_length`` (beta_fast 32, beta_slow 1, modeling_plamo.py's
  ``rope_parameters``; the config's own ``rope_parameters`` is not read by it),
  its cos and sin times the "concentration" ``0.1 ln(factor) + 1``
  (``rope_attention_scaling``).
- The MLP's ``gate_up_proj`` holds the gate's rows, then the up projection's.
- No embedding scale (``scale_embedding`` false); the head is ``lm_head``.

Checkpoints without a tokenizer.json (PLaMo's is tokenizer.jsonl) load with no
tokenizer: IRON's command line then takes token ids only, and bonsaiai tokenizes.

With install() (``iron_export_lm.py iron_plamo3:Plamo3 --q4``) the MLP's projections and the head are
q4nx, the attention's in ``attn`` (q8 by default; iron_q4's formats), the fused ``qkv_proj`` and
``gate_up_proj`` each one weight cut into its runs of rows by column block (iron_q4.q_rows). The
token embeddings, a weight of their own (0.55 GB of 2B's bf16), go to the host as Gemma 4's do
(iron_hostple: embed.bin, ``embed_rows`` of a prompt chunk's rows on the device).
"""

import dataclasses
import functools
import math
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import iron
from iron import Precision, lm
from iron.common.graph.compiled import walk
from iron.lm import (
    Attention,
    CausalLM,
    DecoderConfig,
    GatedMLP,
    KVCache,
    Linear,
    RMSNorm,
    Rope,
    SandwichLayer,
)
from iron.lm.checkpoint import Checkpoint, renamed, weights_file
from iron.operators.copy import Copy

# install()'s formats: on, and the attention's (q8, q4 or bf16).
_QUANT = {"on": False, "attn": "q8"}


def install(attn: str = "q8") -> None:
    """Make Plamo3 load its projections and head quantized (iron_q4) and its embeddings on the host."""
    import iron_hostple
    import iron_q4
    from iron.common.image import packaging

    if attn not in ("q8", "q4", "bf16"):
        raise ValueError(f"attention in {attn}: q8, q4 or bf16")
    iron_q4.install_linear()
    _QUANT.update(on=True, attn=attn)
    # Without the gather of the embeddings, a prompt chunk's commands would merge (iron_hostple).
    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, iron_hostple.SCRATCHPAD_WORDS)

# PLaMo's RMSNorm offsets by the norm's name (modeling_plamo.py's Plamo3DecoderLayer).
OFFSETS = {
    "input_layernorm": 1.0,  # pre_mixer_norm
    "post_attention_layernorm": 1.0 / 5,  # post_mixer_norm
    "pre_feedforward_layernorm": 1.0,  # pre_mlp_norm
    "post_feedforward_layernorm": 1.0 / 5**1.5,  # post_mlp_norm
    "q_norm": 1.0,
    "k_norm": 1.0,
    "norm": 1.0,  # the final norm
}


@dataclasses.dataclass(frozen=True)
class Plamo3Config(DecoderConfig):
    """``DecoderConfig`` with PLaMo 3's two RoPEs and its pattern of sliding-window layers."""

    # The sliding-window layers' theta; the full layers' is global_rope_theta.
    rope_theta: float = dataclasses.field(metadata={"json": "rope_local_theta"})
    global_rope_theta: float = dataclasses.field(kw_only=True, metadata={"json": "rope_theta"})
    rope_scaling_factor: float = dataclasses.field(default=1.0, kw_only=True)
    initial_context_length: int | None = dataclasses.field(default=None, kw_only=True)
    sliding_window: int | None = dataclasses.field(default=None, kw_only=True, metadata={"json": "window_size"})
    sliding_window_pattern: int = dataclasses.field(default=8, kw_only=True)
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "Plamo3Config":
        """``DecoderConfig.from_json``.

        Raises:
            ValueError: ``data`` asks for what is not built: a scaled
                embedding, an image projection, FP8 linears, or another model.
        """
        if data.get("model_type") != "plamo3":
            raise ValueError(f"{source}: model_type {data.get('model_type')!r} is not plamo3")
        if data.get("scale_embedding"):
            raise ValueError(f"{source}: scale_embedding is not built here")
        if data.get("image_feature_size") is not None:
            raise ValueError(f"{source}: the image projection is not built here")
        if data.get("linear_type", "normal") != "normal":
            raise ValueError(f"{source}: linear_type {data['linear_type']!r} is not built here")
        if data.get("rope_scaling_factor", 1) != 1 and data.get("initial_context_length") is None:
            raise ValueError(f"{source}: rope_scaling_factor without initial_context_length")
        return super().from_json(data, source)

    def full(self, i: int) -> bool:
        """Whether layer ``i`` attends to the whole context (modeling_plamo.py's ``is_full_attn``)."""
        return (i + 1) % self.sliding_window_pattern == 0


def yarn(c: Plamo3Config):
    """The full layers' RoPE scaling of ``inv_freq`` (modeling_plamo.py's RotaryEmbedding), or None."""
    factor = c.rope_scaling_factor
    if factor == 1:
        return None
    d_h = c.head_dim // 2
    original, beta_fast, beta_slow = c.initial_context_length, 32.0, 1.0
    base = c.global_rope_theta
    low = d_h * math.log(original / (beta_fast * 2 * math.pi)) / math.log(base)
    high = d_h * math.log(original / (beta_slow * 2 * math.pi)) / math.log(base)
    if not 0 < low < high < d_h - 1:
        raise ValueError(f"Plamo3: YaRN's ramp {low}..{high} is outside 0..{d_h - 1}")
    ramp = (np.arange(d_h, dtype=np.float32) - np.float32(low)) / np.float32(high - low)
    mask = 1 - np.clip(ramp, 0, 1)

    def scale(inv_freq):
        return inv_freq / factor * (1.0 - mask) + inv_freq * mask

    return scale


class FusedAttention(Attention):
    """``Attention`` over PLaMo's fused ``qkv_proj``, q and k normed per head."""

    def __init__(self, c, i: int):
        super().__init__(c, i, norms="qk")

    def projections(self, c) -> None:
        E, D = c.hidden_size, self.head_dim
        self.qkv_proj = Linear(E, (self.heads + 2 * self.groups) * D, False, precision=c.precision)

    def project(self, x, **gemv) -> list:
        D = self.head_dim
        return self.qkv_proj.split(x, self.heads * D, self.groups * D, self.groups * D, **gemv)


class FusedMLP(GatedMLP):
    """``GatedMLP`` over PLaMo's fused ``gate_up_proj`` (the gate's rows, then up's)."""

    def projections(self, c) -> None:
        self.gate_up_proj = Linear(c.hidden_size, 2 * c.intermediate_size, False, precision=c.precision)

    def body(self, x):
        if getattr(self, "gu", None) is not None:
            import iron_q4

            return self.down_proj(iron_q4.glu_linear(x, self.gu))
        M = self.down_proj.in_features
        gate, up = self.gate_up_proj.split(x, M, M)
        return self.down_proj(self.act(gate) * up)


class Plamo3Layer(SandwichLayer):
    """Layer ``i``: attention (over the whole context or a window), then SwiGLU, each sandwich-normed."""

    def __init__(self, c: Plamo3Config, i: int):
        window = None if c.full(i) else c.window
        super().__init__(c, i, FusedAttention(c, i), FusedMLP(c), KVCache(c, window))


class Plamo3(CausalLM):
    """PLaMo 3 on ``config``'s shape and a checkpoint's ``weights``."""

    config = Plamo3Config
    layer_class = Plamo3Layer
    renames = {
        "mixer": "self_attn",
        "pre_mixer_norm": "input_layernorm",
        "post_mixer_norm": "post_attention_layernorm",
        "pre_mlp_norm": "pre_feedforward_layernorm",
        "post_mlp_norm": "post_feedforward_layernorm",
    }

    def __init__(self, config: Plamo3Config, weights):
        # The decoder's layers are model.layers.layers.N (Plamo3Decoder within Plamo3Model).
        super().__init__(config, renamed(weights, {"layers.layers": "layers"}))
        c = config
        full = dataclasses.replace(
            c,
            rope_theta=c.global_rope_theta,
            rope_scaling=yarn(c),
            rope_attention_scaling=1.0 if c.rope_scaling_factor == 1 else 0.1 * math.log(c.rope_scaling_factor) + 1.0,
        )
        rope = Rope(full)
        for i, layer in enumerate(self.layers):
            if c.full(i):
                layer.rope = rope
        # PLaMo's norms scale by offset + weight: fold the offsets in, the sum in float32
        # rounded to bf16 as Hugging Face's bf16 parameter plus a Python float is.
        for name, weight, norm, _ in list(walk(self)):
            if isinstance(norm, RMSNorm):
                key = name.rsplit(".", 2)[-2]
                if key not in OFFSETS:
                    raise ValueError(f"Plamo3: no offset known for the norm {name}")
                norm.weight = iron.param((np.asarray(weight, np.float32) + OFFSETS[key]).astype(bfloat16))
        self.host_embed = False
        if _QUANT["on"]:
            self.quantize(_QUANT["attn"])

    def quantize(self, attn: str) -> None:
        """The projections in iron_q4's formats (the MLP's and the head's q4nx, the attention's
        attn), the token embeddings to the host (iron_hostple's embed.bin)."""
        import iron_hostple
        import iron_q4

        def q(lin, fmt):
            lin.weight = iron_q4.q_param(np.asarray(lin.weight, np.float32), fmt)

        c = self.config
        q_per_kv = c.num_attention_heads // c.num_key_value_heads
        q_chunks = 1 if q_per_kv == 2 else -(-q_per_kv // 4)
        fuse = (
            attn in ("q4", "q8")
            and c.hidden_size % 512 == 0
            and c.intermediate_size % 512 == 0
            and c.head_dim == 128
            and c.num_key_value_heads in (2, 4, 8)
            and q_chunks * c.max_seq_len <= 8192
            and all(l.cache.ring is None for l in self.model.layers)
        )
        if fuse:
            iron_q4.install_glu()
        for layer in self.model.layers:
            if attn != "bf16":
                q(layer.self_attn.qkv_proj, attn)
                q(layer.self_attn.o_proj, attn)
            if fuse:
                w = np.asarray(layer.mlp.gate_up_proj.weight, np.float32)
                M = layer.mlp.down_proj.in_features
                layer.mlp.gu = iron_q4.glu_param(w[:M], w[M:], "q4")
                layer.mlp.gate_up_proj = None
            else:
                q(layer.mlp.gate_up_proj, "q4")
            q(layer.mlp.down_proj, "q4")
        if fuse:
            w = np.asarray(self.lm_head.weight, np.float32)
            pad = -len(w) % 512
            self.lm_head.weight = iron_q4.q_param(np.pad(w, ((0, pad), (0, 0))), "q4")
        else:
            q(self.lm_head, "q4")
        m = self.model
        embed = np.asarray(m.embed_tokens.weight).astype(bfloat16)
        iron_hostple._TABLES.setdefault(id(self), {})[iron_hostple.EMBED] = embed
        m.embed_tokens.weight = iron.param(np.zeros((1, c.hidden_size), bfloat16))  # no longer read
        self.embed_rows = iron.state((c.prefill_chunk, c.hidden_size), bfloat16, name=iron_hostple.EMBED)
        self.host_embed = True

    @property
    def bonsaiai_no_step_barrier(self) -> bool:
        return self._resident_eligible()

    def _resident_eligible(self) -> bool:
        c = self.config
        if not _QUANT["on"] or _QUANT["attn"] not in ("q4", "q8"):
            return False
        if c.hidden_size % 512 != 0 or c.intermediate_size % 512 != 0 or c.head_dim != 128:
            return False
        if c.num_key_value_heads not in (2, 4, 8):
            return False
        return (
            all(getattr(l.mlp, "gu", None) is not None for l in self.layers)
            and all(l.cache.ring is None for l in self.layers)
            and all(
                n.eps == c.eps
                for l in self.layers
                for n in (l.input_layernorm, l.post_attention_layernorm, l.pre_feedforward_layernorm, l.post_feedforward_layernorm)
            )
            and self.model.norm.eps == c.eps
        )

    def draw(self, logits, call):
        from aie.iron.kernels.sample import ROW_WORDS
        from iron.operators.sample import Sample

        c, n = self.config, int(np.prod(logits.shape))
        if n == c.vocab_size + c.vocab_size % 2:
            return super().draw(logits, call)
        _, drawn = Sample.step(logits.reshape(n), self.draws, self.drawn, row=call.position * ROW_WORDS,
                               at=call.position, drawable=c.vocab_size)
        return logits, iron.carry(token=drawn, position=call.position + 1)

    def forward(self, x, call):
        if not call.prompt and x.shape[0] == 1 and self._resident_eligible():
            return self.resident(x, call)
        return super().forward(x, call)

    def resident(self, x, call):
        import iron_dense_layer as dl

        dl.unexpanded_loads()
        c, layers = self.config, self.layers
        af, mf, hf = _QUANT["attn"], "q4", "q4"
        ab, mb, hb = dl.FMT_BYTES[af], dl.FMT_BYTES[mf], dl.FMT_BYTES[hf]
        vocab_pad = -(-c.vocab_size // 512) * 512
        win = (c.window - 1) if c.window else 0
        Step = dl.dense_step_operator(
            c.hidden_size,
            c.intermediate_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            vocab_pad,
            attn_fmt=af,
            mlp_fmt=mf,
            head_fmt=hf,
            head_norms=True,
            qkv_bias=False,
            sandwich=True,
            win=win,
            cut=0,
            max_seq=c.max_seq_len,
        )
        call.embeddings = x
        pos = call.position
        row = c.num_key_value_heads * c.head_dim
        head_w = self.lm_head.weight.reshape(-1, hb)
        dummy_b = iron.param(np.zeros((c.num_attention_heads * c.head_dim + 2 * c.num_key_value_heads * c.head_dim,), bfloat16))
        common = dict(
            eps=c.eps,
            kw=pos * row,
            apos=pos * c.head_dim,
            nkv_full_1=iron.clamp(pos - 1, lo=0) // dl.TOK,
            ntok=pos + 1,
        )
        if win > 0:
            common["kfirst_slide"] = iron.clamp(pos - win, lo=0) * row
            common["nkv_slide_1"] = iron.clamp(iron.clamp(pos, hi=win) - 1, lo=0) // dl.TOK
        r_cur = x.reshape(c.hidden_size)
        h_cur = r_cur
        wpost_prev = layers[0].input_layernorm.weight
        yh = None
        for l, layer in enumerate(layers):
            a, mlp = layer.self_attn, layer.mlp
            kvn = int(np.prod(layer.cache.keys.shape))
            angn = int(np.prod(layer.rope.table.shape))
            phases = dl.PH_QKV | dl.PH_ATT | dl.PH_OUT | dl.PH_GLU | dl.PH_DOWN
            if l == len(layers) - 1:
                phases |= dl.PH_H
            outs = Step.step(
                a.qkv_proj.weight.reshape(-1, ab),
                a.o_proj.weight.reshape(-1, ab),
                mlp.gu.reshape(-1, mb),
                mlp.down_proj.weight.reshape(-1, mb),
                mlp.down_proj.weight.reshape(-1, mb),
                head_w,
                h_cur,
                r_cur,
                wpost_prev,
                layer.input_layernorm.weight,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.weight,
                self.model.norm.weight,
                dummy_b,
                a.q_norm.weight,
                a.k_norm.weight,
                layer.rope.table.reshape(angn),
                layer.cache.keys.reshape(kvn),
                layer.cache.values.reshape(kvn),
                kvn=kvn,
                angn=angn,
                phases=phases,
                embed_only=(l == 0),
                sliding=(not c.full(l)),
                **common,
            )
            r_cur = outs[6]
            h_cur = outs[8]
            yh = outs[9]
            wpost_prev = layer.post_feedforward_layernorm.weight
        return self.draw(yh, call)

    def lookup(self, ids):
        # The embeddings from embed_rows, which the host filled with the call's tokens in order.
        if not self.host_embed:
            return super().lookup(ids)
        shape = getattr(ids, "shape", ())
        if len(shape) == 0:
            return Copy.step(self.embed_rows[:1])
        bound = getattr(ids, "valid", None) or {}
        return Copy.step(self.embed_rows[: bound[0]] if 0 in bound else self.embed_rows[: shape[0]])

    @functools.wraps(CausalLM.body)
    def body(self, ids=None, **values):
        if ids is not None and self.host_embed:
            # a version's input must be read, and no table is left to gather from (iron_hostple)
            Copy.step(ids, dtype=np.int32)
        return super().body(ids, **values)

    @classmethod
    def from_checkpoint(cls, path, *, random_weights=None, max_seq_len=None):
        """``Model.from_checkpoint`` for a local checkpoint without a tokenizer.json: no tokenizer."""
        directory = Path(path)
        if (directory / "tokenizer.json").exists():
            return super().from_checkpoint(path, random_weights=random_weights, max_seq_len=max_seq_len)
        weights = weights_file(directory)
        config = cls.default_config(weights)
        if max_seq_len is None:
            config = cls.fit(config, weights)
        else:
            if max_seq_len > config.max_seq_len:
                raise ValueError(f"max_seq_len {max_seq_len} is past the model's {config.max_seq_len}")
            config = dataclasses.replace(config, max_seq_len=max_seq_len)
        checkpoint = Checkpoint(weights)
        tree = checkpoint.tree() if random_weights is None else checkpoint.tree("random", random_weights)
        model = cls(config, tree)
        model.checkpoint, model.random_weights = checkpoint, random_weights
        return model


if __name__ == "__main__":
    lm.main(Plamo3)


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------
# What its models' exports take beyond a CausalLM's is here, not in iron_export_lm.py, which
# every language model's export reads: a change to them changes the keys of this module's exports
# alone (amdtools.LMHash).


def bonsaiai_arguments(ap, name: str) -> None:
    ap.add_argument("--q4", action="store_true",
                    help="the MLP's projections and the head in 4 bits (q4nx, iron_q4), the token embeddings on "
                         "the host; the attention's in --attn")
    ap.add_argument("--attn", choices=("q8", "q4", "bf16"), default="q8",
                    help="with --q4, the attention's projections: q8 (8.5 bits a weight), q4 or bf16")


def bonsaiai_model(a, name: str):
    if a.q4:
        install(attn=a.attn)
    models = {"Plamo3": Plamo3}
    if name not in models:
        raise SystemExit(f"{__name__} makes Plamo3, not {name}")
    return models[name]
