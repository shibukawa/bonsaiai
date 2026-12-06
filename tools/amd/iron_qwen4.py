"""Qwen4-MoE (``qwen4_moe``: Qwen4-35B-A3B) on IRON's shared decoder, exported by
``iron_export_lm.py iron_qwen4:Qwen4Moe``.

Its layers are Qwen3.6's (iron_qwen35's Qwen35Moe: Gated DeltaNet and gated attention, 256 experts
of which 8 a token routed on the device, a shared one), with what Qwen4 adds
(transformers' modeling_qwen4_moe.py; docs/design/llm-qwen.md):

- **Gated residual**: the residual is ``hc_count`` (N) streams of the hidden size side by side,
  (rows, N D). Before each token mixer and each MLP (``Hyper``) the streams are RMS-normed each
  with its own weight (iron_hc's HcNorm), mixed into one through a low rank gate (silu of the down
  projection, the up projection's logits through a sigmoid times the normed streams, their mean:
  HcMix), and the block's output is added to each stream times ``2 sigmoid(inject . hn / N)``
  (HcScale). The 1/N of both are in the projections' rows; the injection's rows ride after the
  down projection's (one projection, cut). The layers have no other norms; the final norm is
  ``hyper_connection_mixer``'s mix, which the head reads.
- **n-gram embedding** (PLE, at ``ple_layer_ids``' layer, one): the host hashes each token and the
  two before it into 16 rows of a table it keeps (bonsaiai's internal/llm/qwen4 NGramTable,
  10.9 GB in MXFP4, mapped) and writes them into the device buffer ``bonsaiai_ngram_rows``
  (prefill_chunk, ple_embed_dim) before each call, as the token embeddings of a --q4 export's
  host table. On the device (``Ple``): a key a stream and a value, each stream's gate
  sigmoid(signed sqrt(key . q / sqrt(D))) (PleGate) weighing the value, plus silu of a causal
  convolution of their norm whose 4 taps are ``ngram_size`` rows apart: IRON's CausalConv1d of 10
  taps with zeros between (its state a slot per prompt-chunk boundary, as every recurrent state).
- **Sparse attention**: up to ``indexer_budget + indexer_compress_ratio - 1`` tokens the indexer
  chooses every token and the attention is the dense causal one, so the export is built for no
  more (--max-seq-len) and has no indexer.
- The Gated DeltaNet's gated norm takes sigmoid(z) (``output_gate_type``), where Qwen3.5's takes
  silu(z): its operators are given w with silu(w) = sigmoid(z) (iron_hc's SigmoidAsSilu).

The MoE block reads the MLP's mix and adds nothing itself: its residual (the decode step's
MoEExperts adds one at its down exit, a prompt chunk's host combine one) is a buffer of zeros, and
the experts' output is injected into the streams as the token mixer's is.
"""

import dataclasses
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import iron
from iron.lm import CausalConv1d, Linear
from iron.lm.causal import Decoder
from iron.operators.copy import Copy

import iron_hc
import iron_qwen35
import iron_silu
from iron_qwen35 import GatedDeltaNet, GatedNorm, Qwen35Config, Qwen35Moe, Qwen35MoeLayer

NGRAM = "bonsaiai_ngram_rows"  # the device buffer of a call's n-gram rows, which the host fills
GATES = iron_hc.GATES  # a row of the injection's logits: N used, padded to a column block
MTP_H = "bonsaiai_mtp_h"  # the model's last streams of the last call's rows, the MTP version's input
DRAFT_VOCAB = "draft-vocab.json"  # the MTP head's rows (draft_vocab), next to the export's manifest
# The MTP layer's head: the rows of these tokens (draft_vocab), set by bonsaiai_model; none: all
MTP_VOCAB = {"ids": None}


def draft_vocab(tokenizer_json, n: int, multiple: int = 512) -> list[int]:
    """internal/chat/draftvocab.go's rule (dv2: the IDs under 32768, the tokens with kana, those of
    one or two kanji and those of ASCII symbols and spaces alone) and code's tokens (ASCII of two
    characters or more led by a symbol, a tab or a newline: ``"os``, ``.Args``, ``\tword``), in
    increasing order, padded with the next IDs to a multiple of ``multiple`` (the head's QGEMVRows:
    whole column blocks over its columns). Drafts outside it are only lost drafts: the model checks
    them. Qwen4: 88864 of 248320 rows; of an answer of Japanese 98.9 % of the tokens, of Go code
    98.9 % (dv2 alone: 74752 rows, code 95.7 %)."""
    import unicodedata

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))

    def keep(s: str) -> bool:
        han = sym = 0
        for ch in s:
            name = unicodedata.name(ch, "")
            if name.startswith(("HIRAGANA", "KATAKANA")):
                return True
            if name.startswith("CJK UNIFIED IDEOGRAPH"):
                han += 1
            elif ord(ch) < 128 and not ch.isalnum():
                sym += 1
        if len(s) > 1 and all(ord(ch) < 128 for ch in s) and not s[0].isalnum() and s[0] != " ":
            return True  # code's: a symbol, a tab or a newline, then more
        return len(s) > 0 and (han == len(s) and len(s) <= 2 or sym == len(s))

    ids = [i for i in range(n) if i < 32768 or keep(tok.decode([i], skip_special_tokens=False))]
    have = set(ids)
    nxt = 32768
    while len(ids) % multiple and nxt < n:
        if nxt not in have:
            ids.append(nxt)
            have.add(nxt)
        nxt += 1
    return sorted(ids)


@dataclasses.dataclass(frozen=True)
class Qwen4Config(Qwen35Config):
    """``Qwen35Config`` with the gated residual's and the n-gram embedding's settings."""

    hc_count: int = dataclasses.field(default=4, kw_only=True)
    hc_lowrank: int = dataclasses.field(default=320, kw_only=True)
    ple_layer_ids: tuple = dataclasses.field(default=(), kw_only=True, metadata={"convert": tuple})
    ple_embed_dim: int = dataclasses.field(default=0, kw_only=True)
    ple_conv_kernel_size: int = dataclasses.field(default=4, kw_only=True)
    ngram_size: int = dataclasses.field(default=3, kw_only=True)
    output_gate_type: str = dataclasses.field(default="silu", kw_only=True)
    indexer_budget: int = dataclasses.field(default=2048, kw_only=True)
    indexer_compress_ratio: int = dataclasses.field(default=4, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "Qwen4Config":
        """The text model's object (``text_config`` of qwen4_moe, or the root of qwen4_moe_text).

        Raises:
            ValueError: what is not built here: another model, RoPE other than the default, attention
                biases, experts other than Qwen3.6's, more than one n-gram layer, another gate.
        """
        text = data.get("text_config", data)
        kind = text.get("model_type")
        if kind not in ("qwen4_moe_text", "qwen4_moe"):
            raise ValueError(f"{source}: model_type {kind!r} is not Qwen4-MoE")
        rope = text.get("rope_parameters", {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"{source}: RoPE {rope['rope_type']!r} is not built here")
        if text.get("attention_bias"):
            raise ValueError(f"{source}: attention biases are not built here")
        kinds = set(text.get("layer_types", ())) - {"linear_attention", "full_attention", "indexed_attention"}
        if kinds:
            raise ValueError(f"{source}: layer kinds {sorted(kinds)} are not built here")
        if (text.get("num_experts_per_tok"), text.get("num_experts")) != (8, 256):
            raise ValueError(f"{source}: experts other than 8 of 256 are not built here")
        if text.get("moe_intermediate_size") != 512 or text.get("shared_expert_intermediate_size") != 512:
            raise ValueError(f"{source}: experts of other than 512 are not built here")
        if text.get("hc_count", 4) != iron_hc.STREAMS:
            raise ValueError(f"{source}: hc_count {text.get('hc_count')}: iron_hc is built for {iron_hc.STREAMS}")
        if len(text.get("ple_layer_ids") or ()) != 1:
            raise ValueError(f"{source}: n-gram embeddings at {text.get('ple_layer_ids')}: one layer is built")
        if text.get("output_gate_type", text.get("hidden_act", "silu")) not in ("sigmoid", "silu"):
            raise ValueError(f"{source}: output_gate_type {text.get('output_gate_type')!r}")
        if text.get("norm_topk_prob") is False:
            raise ValueError(f"{source}: the chosen experts' weights not renormalized are not built here")
        text = {**text, "intermediate_size": text["moe_intermediate_size"],
                "ple_embed_dim": text.get("ple_embed_dim") or text["hidden_size"],
                "output_gate_type": text.get("output_gate_type") or text.get("hidden_act", "silu")}
        # Qwen35Config's own checks name Qwen3.5's model types: Config's reading of the fields
        return super(Qwen35Config, cls).from_json(text, source)

    def __post_init__(self):
        object.__setattr__(self, "layer_types", tuple(
            "full_attention" if t == "indexed_attention" else t for t in self.layer_types))
        super().__post_init__()
        if self.hc_lowrank % 64:
            raise ValueError(f"Qwen4Config: hc_lowrank {self.hc_lowrank} is no whole column blocks")

    @property
    def dense_context(self) -> int:
        """The longest context whose attention is the dense causal one (bonsaiai's Config.DenseContext)."""
        return self.indexer_budget + self.indexer_compress_ratio - 1

    @property
    def ngram_layer(self) -> int:
        """The 0-based layer of the n-gram embedding (ple_layer_ids is 1-based)."""
        return int(self.ple_layer_ids[0]) - 1


def _weight(holder) -> np.ndarray:
    return np.asarray(holder.weight, np.float32)


def _one_plus(holder) -> "iron.param":
    """A zero-centred norm's weight as the device multiplies by it: 1 + w, bf16."""
    return iron.param((_weight(holder) + 1).astype(bfloat16))


def _norm_holder(n: int) -> iron.Graph:
    g = iron.Graph()
    g.weight = iron.param(n)
    return g


# A decode step's injection and the down projection of the gated residual after it in one
# operator (iron_hc.inject_gemv): off with QWEN4_FUSE_DOWN=0
FUSE_DOWN = {"on": os.environ.get("QWEN4_FUSE_DOWN", "1") != "0"}


def inject(h, o, g, hyper, eps, N, one: bool):
    """A fused injection into the streams h and hyper's norm after it: (h, hn, ag), ag hyper's down
    projection of hn already (HcInjectGEMV, a decode step's row) or None."""
    fd = hyper.fused_down() if one else None
    if fd is not None and not isinstance(o, iron_hc.Rows) and not isinstance(g, iron_hc.Within):
        q, n = fd
        h, hn, ag = iron_hc.inject_gemv(h, o, g, hyper.norm_w, eps, q, n, N)
        return h.reshape(1, h.shape[-1]), hn.reshape(1, hn.shape[-1]), ag
    h, hn = iron_hc.inject_norm(h, o, g, hyper.norm_w, eps, N)
    return h, hn, None


class Hyper(iron.Graph):
    """Qwen4MoeTextGatedResidual: the streams' norm, the mix of them and with ``combine`` the
    injection's logits (module docstring), as the checkpoint names them."""

    def __init__(self, c: Qwen4Config, combine: bool):
        N, D, R = c.hc_count, c.hidden_size, c.hc_lowrank
        self.combine, self.config = combine, c
        self.hc_norm = _norm_holder(N * D)
        self.input_mix_weight_down = Linear(N * D, R, False, precision=c.precision)
        self.input_mix_weight_up = Linear(R, N * D, False, precision=c.precision)
        self.block_inject_weight = Linear(N * D, N, False, precision=c.precision) if combine else None

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        c = self.config
        N, D, R = c.hc_count, c.hidden_size, c.hc_lowrank
        self.norm_w = _one_plus(self.hc_norm)
        # silu(down(hn) / N) and inject(hn) / N: the 1 / N (a power of two) in the rows
        rows = [_weight(self.input_mix_weight_down) / N]
        self.runs = (R,)
        if self.combine:
            inj = np.zeros((GATES, N * D), np.float32)
            inj[:N] = _weight(self.block_inject_weight) / N
            rows.append(inj)
            self.runs = (R, GATES)
        down = Linear(N * D, sum(self.runs), False, precision=c.precision)
        down._bound = True
        down.weight = iron.param(np.ascontiguousarray(np.concatenate(rows)).astype(bfloat16))
        # the up projection's rows in HcUpMix's order (iron_hc.up_order): a decode step's mix of a
        # column's streams in the column that computes them
        up = self.input_mix_weight_up
        up.weight = iron.param(np.ascontiguousarray(_weight(up)[iron_hc.up_order(D, N)]).astype(bfloat16))
        self.down, self.up = down, up
        self.hc_norm = self.input_mix_weight_down = self.input_mix_weight_up = self.block_inject_weight = None

    def body(self, h):
        """The mix of the streams h (rows, N D), and with combine the injection's logits (rows, GATES)."""
        c = self.config
        return self.mix(iron_hc.norm(h, self.norm_w, c.eps, c.hc_count))

    def fused_down(self):
        """(q, n): the down projection's q8 blocks and out-features where a decode step's
        injection before this residual can run it (iron_hc.inject_gemv), else None."""
        if not FUSE_DOWN["on"] or not self._q8(self.down.weight):
            return None
        import iron_q4

        _, n, _, _ = iron_q4._Q4[id(self.down.weight)]
        return self.down.weight, n

    def mix(self, hn, ag=None):
        """body on the streams already normed (a decode step's HcInjectNorm gives them); ag the
        down projection's output already (HcInjectGEMV's)."""
        c = self.config
        g = None
        import iron_verify

        rows = iron_verify.is_rows(hn)
        if ag is not None:  # a decode step's row: the down projection's runs cut out of it
            R = self.runs[0]
            a = ag[0:R].reshape(1, R)
            if self.combine:
                g = ag[R : R + self.runs[1]].reshape(1, self.runs[1])
        elif self.combine and rows:  # a few rows: one QGEMVRows of both runs, cut after (split runs one a run)
            both = self.down(hn)
            R = self.runs[0]
            a, g = iron_hc.Within(both, 0, R), iron_hc.Within(both, R, self.runs[1])
        elif self.combine:
            a, g = self.down.split(hn, *self.runs)
        else:
            a = self.down(hn)
        if hn.shape[0] == 1 and self._q8(self.up.weight):
            # silu, the up projection and the mix in one operator (HcUpMix)
            return iron_hc.upmix(a, self.up.weight, hn, c.hc_count), g
        if rows and self._q8(self.up.weight):
            # the version checking drafts: HcUpMix of the few rows (the weights read once)
            return iron_hc.upmix(a, self.up.weight, hn, c.hc_count), g
        u = self.up(iron_silu.silu(a))
        return iron_hc.mix(u, hn, c.hc_count, permuted=True), g

    @staticmethod
    def _q8(w) -> bool:
        """Whether w is a q8 weight of iron_q4.q_param (install's attn format), which HcUpMix reads."""
        import iron_q4

        entry = iron_q4._Q4.get(id(w))
        return entry is not None and entry[0] is w and entry[3] == "q8"


class Ple(iron.Graph):
    """Qwen4MoeTextPLELayer on the streams h and the n-gram rows (module docstring)."""

    def __init__(self, c: Qwen4Config):
        N, D, P, K = c.hc_count, c.hidden_size, c.ple_embed_dim, c.ple_conv_kernel_size
        self.config = c
        self.key_proj = Linear(P, N * D, False, precision=c.precision)
        self.value_proj = Linear(P, D, False, precision=c.precision)
        self.norm_key = _norm_holder(N * D)
        self.norm_query = _norm_holder(N * D)
        self.norm_conv = _norm_holder(N * D)
        self.conv1d = iron.Graph()
        self.conv1d.weight = iron.param(N * D, 1, K)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        c = self.config
        N, D, K, dil = c.hc_count, c.hidden_size, c.ple_conv_kernel_size, c.ngram_size
        self.nk, self.nq, self.nc = (_one_plus(n) for n in (self.norm_key, self.norm_query, self.norm_conv))
        # the dilated convolution as an undilated one of (K - 1) dil + 1 taps, zeros between: tap
        # j of the checkpoint's reads the row (K - 1 - j) dil back, here tap j dil
        w = np.asarray(self.conv1d.weight)
        T = (K - 1) * dil + 1
        taps = np.zeros((N * D, 1, T), w.dtype)
        taps[:, 0, ::dil] = w[:, 0, :]
        self.conv = CausalConv1d(c, N * D, T)
        self.conv._bound = True
        self.conv.weight = iron.param(np.ascontiguousarray(taps))
        self.conv.taps = iron.param(np.ascontiguousarray(taps.reshape(N * D, T).T))
        # the key and the value read the same rows: one projection (a decode step's one GEMV, cut)
        kv = Linear(c.ple_embed_dim, N * D + D, False, precision=c.precision)
        kv._bound = True
        kv.weight = iron.param(np.ascontiguousarray(np.concatenate(
            [_weight(self.key_proj), _weight(self.value_proj)])).astype(bfloat16))
        self.kv, self.runs = kv, (N * D, D)
        self.norm_key = self.norm_query = self.norm_conv = self.conv1d = None
        self.key_proj = self.value_proj = None

    def body(self, h, rows, call):
        """h plus the n-gram embedding of ``rows`` (the call's rows of the table, (rows, P))."""
        c = self.config
        N, eps = c.hc_count, c.eps
        key, val = self.kv.split(rows, *self.runs)
        key = iron_hc.norm(key, self.nk, eps, N)
        gates = iron_hc.gate(key, iron_hc.norm(h, self.nq, eps, N), N)
        gv = iron_hc.scale(val, gates, N, raw=True)
        s = iron_silu.silu(self.conv(iron_hc.norm(gv, self.nc, eps, N), call))
        return h + (gv + s)


class GatedNormSiLUF32(GatedNorm):
    """GatedNorm whose gate's silu is iron_silu's float32 one (z comes as sigmoid_as_silu's w)."""

    def body(self, y, z):
        import iron.functional as F

        n, width = y.shape
        h = F.rms_norm(y.reshape(n * width // self.dim, self.dim), (self.dim,), self.weight, self.eps)
        return h.reshape(n, width) * iron_silu.silu(z)


class Qwen4GatedDeltaNet(GatedDeltaNet):
    """Qwen3.5's GatedDeltaNet with output_gate_type's gate (sigmoid: Qwen4-35B-A3B's).

    Its operators gate the norm by silu (the decode step's GatedDeltaRule in gdn.cc, whose cores
    have no program memory to spare for another activation), so for sigmoid they are given w with
    silu(w) = sigmoid(z) (iron_hc.sigmoid_as_silu) in place of z, and a prompt chunk's norm takes
    silu in float32."""

    def __init__(self, c: Qwen4Config, fold: bool = False, prompt: bool = False):
        super().__init__(c, fold, prompt)
        self.sigmoid = c.output_gate_type == "sigmoid"
        if self.sigmoid:
            self.norm = GatedNormSiLUF32(c.linear_value_head_dim, c.eps)

    def body(self, x, call):
        import iron_verify

        if not self.sigmoid:
            return super().body(x, call)
        lin = self.in_proj
        split = lin.split

        def gated(x, *runs, **gemv):
            p, z = split(x, *runs, **gemv)
            return p, iron_hc.sigmoid_as_silu(z)

        object.__setattr__(lin, "split", gated)
        try:
            return super().body(x, call)
        finally:
            object.__delattr__(lin, "split")


class Qwen4Layer(Qwen35MoeLayer):
    """Layer ``i`` on the streams: the n-gram embedding at its layer, then the token mixer and the
    MoE block, each between its gated residual's mix and injection (module docstring)."""

    def __init__(self, c: Qwen4Config, i: int):
        super().__init__(c, i)
        del self.input_layernorm, self.post_attention_layernorm  # the gated residuals norm
        if self.linear_attn is not None:
            self.linear_attn = Qwen4GatedDeltaNet(c, self.fold, self.fold and self.prompt)
        self.attn_hyper_connection = Hyper(c, True)
        self.mlp_hyper_connection = Hyper(c, True)
        self.ple = Ple(c) if i == c.ngram_layer else None
        self.config = c

    def body(self, h, call):
        """The layer on the streams h. A decode step's row fuses each injection with the norm after it
        (iron_hc's HcInjectNorm, one operator for three): the mixer's into the MLP's gated residual's
        norm, the MLP's into the next one's (``_next_norm``, set by Qwen4Moe; None before the n-gram
        layer, whose embedding comes between) through ``call.hn``. A prompt chunk runs them apart."""
        import iron_verify

        c = self.config
        N, eps = c.hc_count, c.eps
        fused = h.shape[0] == 1 or iron_verify.is_rows(h)  # a decode step's row, or a check's few
        one = h.shape[0] == 1 and not iron_verify.is_rows(h)
        hn, ag = getattr(call, "hn", None), getattr(call, "ag", None)
        call.hn = call.ag = None
        if self.ple is not None:
            h, hn, ag = self.ple(h, call.ngram, call), None, None
        if hn is None:
            hn = iron_hc.norm(h, self.attn_hyper_connection.norm_w, eps, N)
        mixed, g = self.attn_hyper_connection.mix(hn, ag)
        o = self.mix(mixed, call)
        mlp = self.mlp_hyper_connection
        if fused:
            h, hn, ag = inject(h, o, g, mlp, eps, N, one)
        else:
            h = h + iron_hc.scale(o, g, N)
            hn, ag = iron_hc.norm(h, mlp.norm_w, eps, N), None
        mixed, g = mlp.mix(hn, ag)
        o = self.mlp(mixed, call.zeros[: mixed.shape[0]], call)
        if fused and self._next_norm is not None:
            h, call.hn, call.ag = inject(h, o, g, self._next_hyper, eps, N, one)
            return h
        return h + iron_hc.scale(o, g, N)


class Qwen4Decoder(Decoder):
    """The decoder's modules: no final norm, the last gated residual's mix (``hyper_connection_mixer``)."""

    def __init__(self, c: Qwen4Config, layer):
        super().__init__(c, layer)
        del self.norm
        self.hyper_connection_mixer = Hyper(c, False)


class Qwen4MTP(iron.Graph):
    """The multi-token prediction layer (the checkpoint's ``mtp.``; transformers' MtpLayerHC): at
    position t the model's last streams h_t and the embedding of token t+1, its guess of token t+2
    (module docstring of tools/ref/ref_qwen4_mtp.py). Its decoder layer is layer ``L`` (one past the
    model's: its experts' values e<L>_*), a full attention layer with a KV cache of its own."""

    def __init__(self, c: Qwen4Config):
        N, D, L = c.hc_count, c.hidden_size, c.num_hidden_layers
        self.config = c
        self.pre_fc_norm_embedding = _norm_holder(D)
        self.pre_fc_norm_hidden = _norm_holder(N * D)
        self.fc_embedding = Linear(D, D, False, precision=c.precision)
        self.fc_hidden = Linear(D, D, False, precision=c.precision)
        lc = dataclasses.replace(c, layer_types=tuple(c.layer_types) + ("full_attention",), num_hidden_layers=L + 1)
        self.layers = [Qwen4Layer(lc, L)]
        self.layers[0].mlp.pooled = False  # its experts all held (not in experts.bin's places)
        self.hyper_connection_mixer = Hyper(c, False)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        self.enorm_w = _one_plus(self.pre_fc_norm_embedding)
        self.hnorm_w = _one_plus(self.pre_fc_norm_hidden)
        self.pre_fc_norm_embedding = self.pre_fc_norm_hidden = None
        self.layers[0]._next_norm = self.hyper_connection_mixer.norm_w
        self.layers[0]._next_hyper = self.hyper_connection_mixer

    def body(self, emb, h, ones, call):
        """emb (R, D) the next tokens' embeddings, h (R, N D) the model's streams: the mixed rows
        (R, D) for the head."""
        c = self.config
        N, D, eps = c.hc_count, c.hidden_size, c.eps
        R = emb.shape[0]
        e = self.fc_embedding(iron_hc.norm(emb, self.enorm_w, eps, 1))
        hn = iron_hc.norm(h, self.hnorm_w, eps, N)
        x = self.fc_hidden(hn.reshape(R * N, D)).reshape(R, N * D)
        x = x + iron_hc.scale(e, ones, N, raw=True)  # e into each stream
        call.hn = call.ag = None
        x = self.layers[0](x, call)
        hn, ag, call.hn, call.ag = call.hn, call.ag, None, None
        mixer = self.hyper_connection_mixer
        mixed, _ = mixer(x) if hn is None else mixer.mix(hn, ag)
        return mixed


class Qwen4Moe(Qwen35Moe):
    """Qwen4-35B-A3B (``qwen4_moe``): ``Qwen35Moe`` on the streams (module docstring)."""

    config = Qwen4Config
    layer_class = Qwen4Layer
    decoder_class = Qwen4Decoder
    bonsaiai_name = "Qwen4Moe"

    def __init__(self, config: Qwen4Config, weights):
        if config.max_seq_len > config.dense_context:
            raise ValueError(f"Qwen4Moe: max_seq_len {config.max_seq_len}: past {config.dense_context} tokens "
                             "the sparse attention's indexer chooses among them, which is not built")
        # left out: the n-gram table and its hashing buffers (the host's), the indexers (dense up to
        # the context built), besides Qwen35's vision tower and MTP layer
        m = getattr(weights, "model", None)
        text = getattr(m, "language_model", None) if m is not None else None
        for layer in getattr(text, "layers", ()) or ():
            if hasattr(layer, "ple"):
                vars(layer.ple).pop("ple_embedding", None)
            if hasattr(layer, "self_attn"):
                vars(layer.self_attn).pop("indexer", None)
        import iron_verify

        mtp_tree = getattr(weights, "mtp", None) if iron_verify.ROWS["mtp"] else None
        if mtp_tree is not None:  # its indexer as the model's: dense up to the context built
            layers = mtp_tree.layers
            first = layers[0] if isinstance(layers, (list, tuple)) else getattr(layers, "0")
            vars(first.self_attn).pop("indexer", None)
        C, N, E = config.prefill_chunk, config.hc_count, config.hidden_size
        self.ngram_rows = iron.state((C, config.ple_embed_dim), bfloat16, name=NGRAM)
        # never written: the MoE block's residual, and the injection logits that make the
        # streams of the embeddings (2 sigmoid(0) = 1)
        self.zeros = iron.state((C, E), bfloat16, name="hc_zeros")
        self.zero_gates = iron.state((C, GATES), bfloat16, name="hc_zero_gates")
        self.zero_streams = iron.state((1, N * E), bfloat16, name="hc_zero_streams")
        import iron_verify

        R = iron_verify.ROWS["rows"]
        if R:  # the version checking drafts: every row's logits (verify_forward)
            self.rows_x = iron.state((R, E), bfloat16)  # the embeddings, unbounded (all R rows run)
        self.mtp = None
        if mtp_tree is not None:  # made before Qwen35's __init__, which quantizes it with the rest
            if not R:
                raise SystemExit("--mtp: with --verify (the MTP layer's rows are the check's)")
            # the model's last streams of each row of the last call (MTP_H: the decode step's row 0,
            # a prompt chunk's last row at row 0, a check's rows), which the MTP version reads
            self.mtp_h = iron.state((R, N * E), bfloat16, name=MTP_H)
            self.mtp_ones = iron.param(np.ones((R, GATES), bfloat16))
            self.mtp = Qwen4MTP(config)
            self.mtp.load_state_dict(mtp_tree)
        self.mtp_head = None  # the MTP layer's head on the draft vocabulary (quantize)
        super().__init__(config, weights)
        if self.mtp is not None:
            self.mtp.layers[0].rope = self.rotary_emb
        # each layer's next norm, which a decode step fuses its MLP's injection with: the next layer's
        # gated residual's, none before the n-gram layer, the final mixer's after the last
        for i, layer in enumerate(self.layers):
            if i + 1 < len(self.layers):
                nxt = self.layers[i + 1]
                layer._next_norm = None if nxt.ple is not None else nxt.attn_hyper_connection.norm_w
                layer._next_hyper = None if nxt.ple is not None else nxt.attn_hyper_connection
            else:
                layer._next_norm = self.model.hyper_connection_mixer.norm_w
                layer._next_hyper = self.model.hyper_connection_mixer

    def quantize(self, fmts: dict) -> None:
        """Qwen35's formats, and the gated residuals' and the n-gram embedding's projections in
        the mixers' (attn)."""
        import iron_q4

        ids = MTP_VOCAB["ids"]
        if self.mtp is not None and ids is not None:  # the head's rows of the draft vocabulary, before the head's quantized
            rows = np.asarray(self.lm_head.weight, np.float32)[np.asarray(ids)]
            self.mtp_head = Linear(self.config.hidden_size, len(ids), False, precision=self.config.precision)
            self.mtp_head.weight = iron_q4.q_param(rows, fmts["head"])
        super().quantize(fmts)
        fmt = fmts["attn"]
        if fmt == "bf16":
            return

        def q(lin):
            lin.weight = iron_q4.q_param(np.asarray(lin.weight, np.float32), fmt)

        hypers = [self.model.hyper_connection_mixer]
        if self.mtp is not None:  # the MTP layer: its projections as the model's (attn), its experts' tables q4
            m = self.mtp
            a = m.layers[0].self_attn
            for lin in (a.qkvg, a.o_proj, m.fc_embedding, m.fc_hidden):
                q(lin)
            for lin in m.layers[0].mlp.shared:
                lin.weight = iron_q4.q_param(np.asarray(lin.weight, np.float32), fmts["mlp"])
            hypers += [m.hyper_connection_mixer, m.layers[0].attn_hyper_connection, m.layers[0].mlp_hyper_connection]
        for layer in self.layers:
            hypers += [layer.attn_hyper_connection, layer.mlp_hyper_connection]
            if layer.ple is not None:
                q(layer.ple.kv)
        for h in hypers:
            q(h.down)
            q(h.up)

    def moe_body(self, values, **standard):
        import iron.lm.causal as causal

        made = causal.Call

        def call(**kw):
            c = made(**kw)
            c.zeros = self.zeros
            return c

        causal.Call = call
        try:
            return super().moe_body(values, **standard)
        finally:
            causal.Call = made

    def shapes(self):
        out = super().shapes()
        if self.mtp is not None:
            import iron_verify

            out.append(dict(mtp_ids=((iron_verify.ROWS["rows"],), np.int32)))
        return out

    def mtp_body(self, mtp_ids, *, ids=None, token, position, start, rows, rope_start):
        """The MTP layer's version: R ids (the token after each row of the last call, its streams in
        MTP_H), its positions from start (the MTP layer's own: RoPE sees the offsets alone, so the
        host counts them from where its drafting began), every row's logits."""
        import iron.lm.causal as causal
        import iron_verify

        R = mtp_ids.shape[0]
        call = causal.Call(prompt=True, start=start, rows=rows, position=position, rope_start=rope_start,
                           ids=mtp_ids, token=token)
        rope = self.mtp.layers[0].rope
        call.ropes[rope] = iron_verify.rope_rows(rope, call, R)
        emb = self.lookup(mtp_ids)
        mixed = self.mtp(emb, self.mtp_h, self.mtp_ones, call)
        head = self.mtp_head if self.mtp_head is not None else self.lm_head
        logits = head(mixed)  # the draft vocabulary's rows (draft-vocab.json), or all
        _, carried = self.draw(Copy.step(logits[R - 1]).reshape(1, logits.shape[-1]), call)
        return logits, carried

    def verify_forward(self, x, call, R: int):
        """The version checking drafts (iron_verify.install's forward): forward over the call's R
        rows, each to the head (a row at a time: the head's q4 has no few-rows GEMV)."""
        import iron_verify

        c = self.config
        N = c.hc_count
        self.rows_x[0:R] = x  # x is the call's ids' (bounded to its rows): every row runs here
        x = self.rows_x
        call.embeddings = x
        for rope in (layer.rope for layer in self.layers):
            if rope is not None and rope not in call.ropes:
                call.ropes[rope] = iron_verify.rope_rows(rope, call, R)
        call.ngram = Copy.step(self.ngram_rows[:R])
        call.hn = call.ag = None
        h = iron_hc.scale(x, self.zero_gates[:R], N)
        for i, weights in enumerate(self.layers):
            h = self.layer(call, i, weights, h)
        if self.mtp is not None:
            self.mtp_h[0:R] = h
        mixed, _ = self.model.hyper_connection_mixer(h)
        logits = self.lm_head(mixed)  # the rows at once (q4's QGEMVRows: iron_q4.Q4_ROWS)
        last = Copy.step(logits[R - 1]).reshape(1, c.vocab_size)
        _, carried = self.draw(last, call)
        return logits, carried

    def forward(self, x, call):
        """The layers on the streams of the embeddings x, the last row of a prompt chunk's to the head."""
        c = self.config
        N, E = c.hc_count, c.hidden_size
        call.embeddings = x
        for rope in (layer.rope for layer in self.layers):
            if rope is not None and rope not in call.ropes:
                call.ropes[rope] = rope.rows(call)
        n = x.shape[0]
        bound = (getattr(x, "valid", None) or {}).get(0)
        call.ngram = Copy.step(self.ngram_rows[:bound] if bound is not None else self.ngram_rows[:n])
        call.hn = call.ag = None
        first = self.layers[0]
        if n == 1 and first.ple is None:  # the streams of the embeddings and layer 0's norm, fused
            h, call.hn, call.ag = inject(self.zero_streams, x, self.zero_gates[:1], first.attn_hyper_connection,
                                         c.eps, N, True)
        else:
            h = iron_hc.scale(x, self.zero_gates[:n], N)
        for i, weights in enumerate(self.layers):
            h = self.layer(call, i, weights, h)
        if call.prompt:
            h = Copy.step(h[call.rows - 1]).reshape(1, N * E)  # the last row's logits alone
        if self.mtp is not None:  # the MTP version's row 0: the last position's streams
            self.mtp_h[0:1] = h
        hn, ag, call.hn, call.ag = call.hn, getattr(call, "ag", None), None, None
        mixer = self.model.hyper_connection_mixer
        mixed, _ = mixer(h) if hn is None else mixer.mix(hn, ag)
        return self.draw(self.lm_head(mixed), call)


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------


def load_stats(path, layers: int) -> dict:
    """The experts' statistics (In, Act, N by layer) of tools/ref/ref_qwen4_stats.py's npz or of
    internal/llm/experts' Stats file (safetensors: l.in, l.act, l.n in F64, the Mac's)."""
    path = Path(path)
    if path.suffix == ".npz":
        st = np.load(path)
        return {k: st[k] for k in ("In", "Act", "N")}
    import json
    import struct

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        data = np.memmap(path, np.uint8, "r")

    def get(name):
        t = header[name]
        lo, hi = t["data_offsets"]
        return np.frombuffer(data[base + lo : base + hi], "<f8").reshape(t["shape"])

    out = {"In": [], "Act": [], "N": []}
    for l in range(layers):
        for key, name in (("In", "in"), ("Act", "act"), ("N", "n")):
            out[key].append(get(f"{l}.{name}"))
    return {k: np.stack(v) for k, v in out.items()}


def bonsaiai_arguments(ap, name: str) -> None:
    iron_qwen35.bonsaiai_arguments(ap, "Qwen35Moe")
    ap.add_argument("--experts-format", default="",
                    help="with --q4: the experts' tables' format by layer: q2k or q3k for all (2 and 3 bits, "
                         "iron_lowbit), or ranges (0-23:q2k,24-39:q3k); q4 (q4nx) where not given")
    ap.add_argument("--experts-stats", default="",
                    help="with --experts-format: the experts' columns' importance (tools/ref/ref_qwen4_stats.py's "
                         "npz), the weights their 2- and 3-bit rows are rounded with")
    ap.add_argument("--mtp", action="store_true",
                    help="with --verify: the multi-token prediction layer as a version of its own (drafts)")


def bonsaiai_model(a, name: str):
    if name != "Qwen4Moe":
        raise SystemExit(f"{__name__} makes Qwen4Moe, not {name}")
    # the release's tokenizer is tiktoken's (tokenization_qwen4.py); the tokenizer.json bonsaiai
    # reads is its compatible one, in tokenizer-compat/ (the export copies the root's files after)
    import shutil

    root, compat = Path(a.checkpoint), Path(a.checkpoint) / "tokenizer-compat"
    for f in ("tokenizer.json", "chat_template.jinja"):
        if not (root / f).exists() and (compat / f).exists():
            Path(a.out).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(compat / f, Path(a.out) / f)
    import iron_verify

    if getattr(a, "experts_format", ""):
        import json

        cfg = json.loads((root / "config.json").read_text())
        layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])
        iron_qwen35.EXPERTS_FMT["plan"] = plan = iron_qwen35.parse_experts_format(a.experts_format, layers)
        if layers - 1 in plan:  # the MTP layer's experts (layer `layers`) as the last layer's
            plan[layers] = plan[layers - 1]
        if getattr(a, "experts_stats", ""):
            path = Path(a.experts_stats)
            if not path.is_absolute():  # in the checkpoint (bonsaiai puts the experts' statistics there)
                path = root / path
            if path.exists():
                iron_qwen35.EXPERTS_FMT["stats"] = load_stats(path, layers)
                print(f"experts' importance: {path}")
            else:
                print(f"experts' importance: no {path}: the 2- and 3-bit experts rounded alike")
    iron_verify.ROWS["slots"] = True  # a check's GDN states in spare slots (iron_qwen35's rows_body)
    if getattr(a, "mtp", False):
        import json

        iron_verify.ROWS["mtp"] = True
        tj = Path(a.out) / "tokenizer.json"
        if not tj.exists():
            tj = root / "tokenizer.json"
        if tj.exists():  # the MTP head on the draft vocabulary, listed for bonsaiai
            cfg = json.loads((root / "config.json").read_text())
            n = int(cfg.get("text_config", cfg)["vocab_size"])
            MTP_VOCAB["ids"] = draft_vocab(tj, n)
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / DRAFT_VOCAB).write_text(json.dumps(MTP_VOCAB["ids"]) + "\n")
            print(f"MTP head: {len(MTP_VOCAB['ids'])} rows of {n} ({DRAFT_VOCAB})")
    if a.q4:
        import iron_q4

        iron_q4.Q4_ROWS["on"] = True  # a check's head: its rows through one QGEMVRows
        iron_qwen35.install(attn=a.attn, mlp=a.mlp, head=a.head, places=a.expert_places or 0, out=a.out)
    elif a.expert_places is not None:
        raise SystemExit("--expert-places: with --q4")
    return Qwen4Moe
