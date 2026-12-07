"""Gemma 4's per-layer table (PLE) on the host instead of on the device, and its weights in 4 bits.

IRON's Gemma4 gathers each layer's per-layer input (PLE) from a table of vocab_size rows
of num_hidden_layers * ple_dim: 4.4 GiB of bf16 for E2B, 5.25 GiB for E4B, almost half of
the arena. Every byte of the arena is pinned host memory, yet a call reads one row a token.

With install(), the table stays a file (ple.bin: the rows, each layer's columns scaled by
sqrt(ple_dim), the placeholders' rows the pad token's, as Gemma4.load_state_dict makes
them) and the device holds ple_rows, (num_hidden_layers, prefill_chunk, ple_dim): before
each call the host writes row r of every layer from the table row of the call's token r (the
decode step's token at row 0). The layers read their rows from it in order, so no gather
is left; what the layers compute is the same, bit for bit.

With install(q4=True), the MLP's projections of every layer (gate, up, down) and the head are
q4nx, and the attention's (q, k, v, o) are in ``attn``: q8 (the default), q4 or bf16. They are
0.53 GB of E2B's bf16 but most of the error (KL from the bf16 logits on 400 positions of text:
0.229 nats in q4nx, 0.091 in bf16; the head barely matters: 0.2245). The formats are
iron_q4's: q4nx 5 bits a weight, q8 8.5; decode on QGEMV, prefill dequantized on the device. The head is tied to the token embeddings, whose rows the head no
longer gives in bf16: they go to the host the same way (embed.bin, embed_rows of
(prefill_chunk, hidden_size)), times sqrt(hidden_size) on the device as before.

With install(ple="int8") (iron_export_lm's default), ple.bin holds each layer's slice of a row
(ple_dim values) as an fp16 scale and ple_dim int8 values (ple_int8), and the manifest's entry
says format "int8": the host expands a row to bf16 as it writes it. Half the file (E2B 4.4 ->
2.2 GiB, E4B 5.25 -> 2.65), KL 0.00005 from the bf16 table (tools/amd/ple_quant_kl.py,
docs/design/performance.md). The device's buffer and what the layers compute are unchanged.

The tables are iron_hostple's (its _TABLES, written by its write(): ple.bin as WRITERS says
here). The manifest names them in host_tables (iron_export_lm.export). bonsaiai's iron.Model
fills them. This was iron_hostple's, which every language model's module imports for its token
embeddings: Gemma 4's own is here, so that a change to it changes the keys of Gemma 4's exports
alone (amdtools.LMHash).
"""

import functools

import numpy as np
from ml_dtypes import bfloat16

from iron_hostple import _TABLES, EMBED, SCRATCHPAD_WORDS, WRITERS

PLE = "bonsaiai_ple_rows"
# A decode step makes its per-layer inputs, every layer's at once before the first layer (layer
# below; Gemma4's layer computes each layer's: a GEMV, an RMSNorm, a copy, an add and a product,
# each a reconfiguration of the array, docs/design/amd.md).
# The MLP's gate and up stay two tables: as one, run by QGEMVGlu with gelu (iron_q4.glu_param),
# E2B's decode went 9.3 -> 9.9 tokens/s, but its KL from Hugging Face's float32 0.154 -> 0.158
# (median 0.068 -> 0.074, docs/design/amd-llm.md), where LFM3's did not move.
_Q4 = {"on": False, "attn": "q8"}
_PLE = {"fmt": "bf16"}  # how write() stores ple.bin: install's ple
_HOST_EMBED: dict[int, bool] = {}  # by id of the model: its embeddings on the host


def _keep() -> set:
    """What stays bf16 with q4: attention where install's attn is "bf16"."""
    return {"attn"} if _Q4["attn"] == "bf16" else set()


def install(q4: bool = False, attn: str = "q8", words: int = SCRATCHPAD_WORDS, ple: str = "bf16") -> None:
    """Patch IRON's Gemma4 (and so Gemma4Multimodal's text model) to read its PLE from ple_rows;
    with q4, its projections and head in q4nx and its token embeddings from embed_rows. A prompt
    chunk's command reads up to words scratchpad words. ple is how ple.bin stores the table:
    "int8" (ple_int8) or "bf16"."""
    if ple not in ("int8", "bf16"):
        raise ValueError(f"ple.bin in {ple}: int8 or bf16")
    _PLE["fmt"] = ple
    import iron
    from iron.applications.gemma4 import model as g4
    from iron.lm import CausalLM
    from iron.operators.copy import Copy

    G = g4.Gemma4
    if q4:
        import iron_q4

        iron_q4.install_linear()
        _Q4["on"] = True
        if attn not in ("bf16", "q8", "q4"):
            raise ValueError(f"attention in {attn}: bf16, q8 or q4")
        _Q4["attn"] = attn
    if getattr(G, "bonsaiai_host_ple", False):
        return
    base_init = G.__init__

    def __init__(self, config, weights):
        base_init(self, config, weights)
        c = self.config
        self.ple_rows = iron.state((c.num_hidden_layers, c.prefill_chunk, c.ple_dim), bfloat16, name=PLE)
        if _Q4["on"] and "head" not in _keep():
            self.embed_rows = iron.state((c.prefill_chunk, c.hidden_size), bfloat16, name=EMBED)

    def load_state_dict(self, tree, *, path: str = "") -> None:
        CausalLM.load_state_dict(self, tree, path=path)
        c, m = self.config, self.model
        assert m.embed_tokens_per_layer is not None, "loaded once"
        scale = np.float32(bfloat16(np.sqrt(c.ple_dim)))
        table = np.asarray(m.embed_tokens_per_layer.weight)
        # Gemma4.load_state_dict's rows, all layers side by side: a token's row is contiguous
        rows = (table.astype(np.float32) * scale).astype(bfloat16)
        placeholders = [t for t in (c.image_token_id, c.audio_token_id, c.video_token_id) if t is not None]
        rows[placeholders] = rows[c.pad_token_id]
        tables = _TABLES.setdefault(id(self), {})
        tables[PLE] = rows
        m.embed_tokens_per_layer = None
        if _Q4["on"]:
            quantize(self, tables)

    def quantize(self, tables) -> None:
        import iron_q4

        keep = _keep()
        c, m = self.config, self.model
        attn = None if "attn" in keep else _Q4["attn"]
        if "mlp" not in keep:
            iron_q4.install_glu()
        for i, layer in enumerate(m.layers):
            a, mlp = layer.self_attn, layer.mlp
            lins = []
            if attn is not None:
                if c.owner(i) == i and a.k_proj is not None and a.v_proj is not None:
                    # Fuse q, k, v into one quantized table: decode runs one QGEMV (or sandwich_linear),
                    # prompt chunks read each projection's column blocks via q_rows.
                    w_qkv = np.concatenate([
                        np.asarray(a.q_proj.weight, np.float32),
                        np.asarray(a.k_proj.weight, np.float32),
                        np.asarray(a.v_proj.weight, np.float32),
                    ], axis=0)
                    a.qkv_weight = iron_q4.q_param(w_qkv, attn)
                    a.qkv_dims = (a.q_proj.out_features, a.k_proj.out_features, a.v_proj.out_features)
                    a.qkv_fmt = attn
                    dummy = iron.param(np.zeros((1, 1), bfloat16))
                    a.q_proj.weight = dummy
                    a.k_proj.weight = dummy
                    a.v_proj.weight = dummy
                    lins.append((a.o_proj, attn))
                else:
                    lins += [(lin, attn) for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj)]
            if "mlp" not in keep:
                mlp.gu = iron_q4.glu_param(
                    np.asarray(mlp.gate_proj.weight, np.float32),
                    np.asarray(mlp.up_proj.weight, np.float32),
                    "q4",
                    act="gelu",
                )
                dummy = iron.param(np.zeros((1, 1), bfloat16))
                mlp.gate_proj.weight = dummy
                mlp.up_proj.weight = dummy
                lins.append((mlp.down_proj, "q4"))
            # Quantize per-layer input gate and projection to q8 (halves weights and uses QGEMV).
            lins += [(layer.per_layer_input_gate, "q8"), (layer.per_layer_projection, "q8")]
            for lin, fmt in lins:
                if lin is not None:
                    lin.weight = iron_q4.q_param(np.asarray(lin.weight, np.float32), fmt)
        if "head" in keep:
            return
        # the head is tied to the embeddings: its own copy in q4nx, the embeddings to the host
        embed = np.asarray(m.embed_tokens.weight)
        tables[EMBED] = embed.astype(bfloat16)
        self.lm_head.weight = iron_q4.q4_param(embed.astype(np.float32))
        m.embed_tokens.weight = iron.param(np.zeros((1, embed.shape[1]), bfloat16))  # no longer read
        _HOST_EMBED[id(self)] = True

    def lookup(self, ids):
        # The embeddings from embed_rows, which the host filled with the call's tokens in order,
        # times sqrt(hidden_size) in the weights' dtype as Gemma4.lookup.
        if not _HOST_EMBED.get(id(self)):
            return base_lookup(self, ids)
        s = float(bfloat16(np.sqrt(self.config.hidden_size)))
        shape = getattr(ids, "shape", ())
        if len(shape) == 0:
            rows = self.embed_rows[:1]
        else:
            bound = getattr(ids, "valid", None) or {}
            rows = self.embed_rows[: bound[0]] if 0 in bound else self.embed_rows[: shape[0]]
        return Copy.step(rows) * s

    def layer(self, call, i, w, x):
        c, m, P = self.config, self.model, self.config.ple_dim
        if not call.prompt and getattr(call, "row", None) is None:
            # a decode step: every layer's per-layer input at once, before the first layer
            # (five operators in place of five a layer: the same values, docs/design/amd-llm.md)
            batch = getattr(self, "_ple_batch", None)
            if i == 0 or batch is None or batch[0] is not call:
                L = c.num_hidden_layers
                ple = g4.F.linear(call.embeddings, m.per_layer_model_projection.weight, precision=c.precision)
                ple = g4.F.rms_norm(ple.reshape(L, P), (P,), m.per_layer_projection_norm.weight,
                                    c.eps * c.hidden_size)
                token = Copy.step(self.ple_rows[:, :1]).reshape(L, P)
                self._ple_batch = batch = (call, (ple + token) * 2**-0.5)
            ple_i = batch[1][i].reshape(1, P)
            if fused_norms(self, x):
                L = len(m.layers)
                if i == 0:
                    self._pending = None
                x, self._pending = fused_layer(w, x, self._pending, call, ple_i, i == 0)
                return x
            return w(x, call, ple_i)
        projection = m.per_layer_model_projection.weight[i * P : (i + 1) * P]
        ple = g4.F.linear(call.embeddings, projection, precision=c.precision)
        norm = m.per_layer_projection_norm.weight
        ple = g4.F.rms_norm(ple, (P,), norm, c.eps * c.hidden_size)
        if call.prompt:
            token = Copy.step(self.ple_rows[i][: call.rows])
        elif getattr(call, "row", None) is not None:
            # a prompt chunk's last row run alone (iron_gemma4.Gemma4Tail): the host wrote it at
            # its row of the chunk, read as the prompt's layers read theirs, then that row
            rows = Copy.step(self.ple_rows[i][: call.rows])
            token = Copy.step(rows[call.row])
        else:
            token = Copy.step(self.ple_rows[i][:1])
        return w(x, call, (ple + token.reshape(ple.shape)) * 2**-0.5)

    def head(self, x):
        pend, self._pending = getattr(self, "_pending", None), None
        if pend is None:
            return base_head(self, x)
        import iron_q4

        g_prev, x_prev, w_post, w_scale = pend
        norm = self.model.norm
        if _Q4["on"] and "head" not in _keep():
            logits, _, _ = iron_q4.sandwich_linear(
                g_prev, x_prev, w_post, norm.weight, norm.eps, self.lm_head.weight, scale=w_scale
            )
            logits = logits.reshape(1, self.lm_head.out_features)
        else:
            import iron_sandwich

            _, xn = iron_sandwich.sandwich_add(g_prev, x_prev, w_post, norm.weight, norm.eps, scale=w_scale)
            logits = self.lm_head(xn)
        cap = self.config.final_logit_softcapping
        return logits if cap is None else g4.Tanh.step(logits * (1 / cap)) * cap

    base_body = G.body

    @functools.wraps(base_body)
    def body(self, ids=None, **values):
        if ids is not None and _HOST_EMBED.get(id(self)):
            # a version's input must be read, and no table is left to gather from: a copy of
            # the whole ids (4 KiB, unbounded: a bounded copy of 4-byte rows fits no
            # descriptor), which nothing reads
            Copy.step(ids, dtype=np.int32)
        return base_body(self, ids, **values)

    from iron.common.image import packaging
    from iron.lm.blocks import Attention

    if not getattr(Attention.project, "_bonsaiai_qkv", False):
        base_project = Attention.project

        def project(self, x, **gemv):
            qkv = getattr(self, "qkv_weight", None)
            if qkv is None:
                return base_project(self, x, **gemv)
            import iron_q4

            nq, nk, nv = self.qkv_dims
            K = x.shape[-1]
            fmt = self.qkv_fmt
            if len(x.shape) == 1 or x.shape[0] == 1:
                whole = iron_q4.q_linear(x.reshape(K), qkv, nq + nk + nv, K, fmt)
                q, k, v = whole[:nq], whole[nq : nq + nk], whole[nq + nk :]
                if len(x.shape) > 1:
                    q, k, v = q.reshape(1, nq), k.reshape(1, nk), v.reshape(1, nv)
                return [q, k, v]
            q = iron_q4.q_linear(x, iron_q4.q_rows(qkv, 0, nq, K, fmt), nq, K, fmt)
            k = iron_q4.q_linear(x, iron_q4.q_rows(qkv, nq, nq + nk, K, fmt), nk, K, fmt)
            v = iron_q4.q_linear(x, iron_q4.q_rows(qkv, nq + nk, nq + nk + nv, K, fmt), nv, K, fmt)
            return [q, k, v]

        project._bonsaiai_qkv = True
        Attention.project = project

    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, words)
    base_lookup = G.lookup
    base_head = G.head
    G.head = head
    G.__init__ = __init__
    G.load_state_dict = load_state_dict
    G.lookup = lookup
    G.body = body
    G.layer = layer
    G.bonsaiai_host_ple = True


# A decode step's post-norms, residuals and next norms fused into the GEMVs that read them
# (iron_q4.sandwich_linear, QGEMVGlu with gelu, fused qkv + HeadRMSNorm + single RoPE).


def fused_norms(model, x) -> bool:
    c, m = model.config, model.model
    if x.shape[0] != 1:
        return False
    norms = [m.norm] + [n for l in m.layers for n in (
        l.input_layernorm, l.post_attention_layernorm, l.pre_feedforward_layernorm,
        l.post_feedforward_layernorm, l.post_per_layer_input_norm)]
    return all(n.eps == c.eps for n in norms) and all(l.residual_multiplier == 1 for l in m.layers)


def _decode_attn_from(w, whole, call):
    """A decode step's attention from the fused qkv (or shared layer's q) output ``whole``:
    HeadRMSNorm over q/k/v in one op, single RoPE over q+k, then cache.attend and o_proj."""
    import iron
    import iron_headnorm

    a = w.self_attn
    H, G, D = a.heads, a.groups, a.head_dim
    angles = None if w.rope is None else call.ropes[w.rope]
    if getattr(a, "qkv_weight", None) is not None:
        Q, K, V = H * D, G * D, G * D
        QKV = Q + K + V
        QK = Q + K
        whole = whole.reshape(QKV)
        if QKV <= 4096:
            if getattr(a, "_qkv_norm_buf", None) is None:
                qn = np.tile(np.asarray(a.q_norm.weight, np.float32), H)
                kn = np.tile(np.asarray(a.k_norm.weight, np.float32), G)
                vn = np.ones(V, np.float32)
                a._qkvn = iron.param(np.concatenate([qn, kn, vn]).astype(bfloat16))
                a._qkv_norm_buf = iron.state((QKV,), bfloat16)
            iron_headnorm.HeadRMSNorm.step(
                whole.reshape(1, QKV), a._qkv_norm_buf.reshape(1, QKV),
                weight=a._qkvn, epsilon=a.eps, head_dim=D,
            )
            normed = a._qkv_norm_buf
            qk = normed[:QK].reshape(H + G, D)
            v = normed[QK:].reshape(1, G, D)
            if angles is not None:
                qk = a.rotate(qk, angles[0])
            q, k = qk[:H].reshape(1, H, D), qk[H:].reshape(1, G, D)
        else:
            # Weighted HeadRMSNorm tile_size is capped at 4096: norm q (4096) and kv (1024) separately.
            q = a.q_norm(whole[:Q].reshape(H, D))
            if getattr(a, "_kv_norm_buf", None) is None:
                kn = np.tile(np.asarray(a.k_norm.weight, np.float32), G)
                vn = np.ones(V, np.float32)
                a._kvn = iron.param(np.concatenate([kn, vn]).astype(bfloat16))
                a._kv_norm_buf = iron.state((K + V,), bfloat16)
            iron_headnorm.HeadRMSNorm.step(
                whole[Q:].reshape(1, K + V), a._kv_norm_buf.reshape(1, K + V),
                weight=a._kvn, epsilon=a.eps, head_dim=D,
            )
            k = a._kv_norm_buf[:K].reshape(G, D)
            v = a._kv_norm_buf[K:].reshape(1, G, D)
            if angles is not None:
                q = a.rotate(q, angles[0])
                k = a.rotate(k, angles[0])
            q, k = q.reshape(1, H, D), k.reshape(1, G, D)
        o = w.cache.attend(call, q, k, v, scale=a.scaling)
        return a.o_proj(o)
    # KV-shared layer: q only
    q = whole.reshape(H, D)
    if a.q_norm is not None:
        q = a.q_norm(q)
    if angles is not None:
        q = a.rotate(q, angles[0])
    o = w.cache.attend(call, q.reshape(1, H, D), None, None, scale=a.scaling)
    return a.o_proj(o)


def fused_layer(w, x, pend, call, ple, first: bool):
    """Gemma 4's decode layer with sandwich_linear into qkv/q and MLP QGEMVGlu (gelu)."""
    import iron_q4
    import iron_sandwich

    a, mlp, eps = w.self_attn, w.mlp, w.post_attention_layernorm.eps
    q_weight = getattr(a, "qkv_weight", None)
    if q_weight is None:
        q_weight = a.q_proj.weight
    if pend is not None and id(q_weight) in iron_q4._Q4:
        g_prev, x_prev, w_post, w_scale = pend
        whole, x, _ = iron_q4.sandwich_linear(
            g_prev, x_prev, w_post, w.input_layernorm.weight, eps, q_weight, scale=w_scale
        )
        h = _decode_attn_from(w, whole, call)
    else:
        if pend is not None:
            g_prev, x_prev, w_post, w_scale = pend
            x, xn = iron_sandwich.sandwich_add(
                g_prev, x_prev, w_post, w.input_layernorm.weight, eps, scale=w_scale
            )
        else:
            xn = w.input_layernorm(x)
        if id(q_weight) in iron_q4._Q4:
            _, nout, K, fmt = iron_q4._Q4[id(q_weight)]
            whole = iron_q4.q_linear(xn.reshape(K), q_weight, nout, K, fmt)
            h = _decode_attn_from(w, whole, call)
        else:
            h = w.mix(xn, call)

    if getattr(mlp, "gu", None) is not None:
        g_mlp, x, _ = iron_q4.sandwich_linear(
            h, x, w.post_attention_layernorm.weight, w.pre_feedforward_layernorm.weight, eps, mlp.gu
        )
        h = mlp.down_proj(g_mlp).reshape(x.shape)
    else:
        x, n = iron_sandwich.sandwich_add(
            h, x, w.post_attention_layernorm.weight, w.pre_feedforward_layernorm.weight, eps
        )
        h = mlp(n)
    x = x + w.post_feedforward_layernorm(h).reshape(x.shape)
    g = w.mlp.act(w.per_layer_input_gate(x)) * ple
    g = w.per_layer_projection(g)
    return x, (g, x, w.post_per_layer_input_norm.weight, w.scale)


def ple_int8(rows: np.ndarray, layers: int, path, chunk: int = 8192) -> None:
    """Write the table rows (vocab, layers * ple_dim, bf16) to path as ple.bin's format "int8": a
    row is layers parts, each an fp16 scale (the slice's largest magnitude / 127) followed by its
    ple_dim values rounded to int8. bonsaiai expands a value to bf16(q * scale)."""
    n, width = rows.shape
    e = width // layers
    with open(path, "wb") as f:
        for i in range(0, n, chunk):
            x = np.asarray(rows[i : i + chunk]).astype(np.float32).reshape(-1, layers, e)
            s = (np.abs(x).max(-1) / 127).astype(np.float16)
            d = s.astype(np.float32)
            d[d == 0] = 1
            q = np.clip(np.rint(x / d[..., None]), -127, 127).astype(np.int8)
            part = np.empty((x.shape[0], layers, 2 + e), np.uint8)
            part[..., :2] = s.view(np.uint8).reshape(x.shape[0], layers, 2)
            part[..., 2:] = q.view(np.uint8)
            part.tofile(f)


def _write_ple(rows: np.ndarray, layers: int, path) -> dict:
    """ple.bin as install's ple says: format "int8" (ple_int8), or the bf16 rows as they are."""
    if _PLE["fmt"] == "int8":
        ple_int8(rows, layers, path)
        return {"format": "int8"}
    np.ascontiguousarray(rows).view(np.uint8).tofile(path)
    return {}


# ple.bin: a row is the token's every layer's part (num_hidden_layers of them)
WRITERS[PLE] = ("ple.bin", lambda c: int(c.num_hidden_layers), _write_ple)
