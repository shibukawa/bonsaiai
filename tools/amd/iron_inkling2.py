"""Inkling 2 (thinkingmachines/Inkling-2-Mini: inkling2_loop) on AMD's NPU through IRON.

An application of amd/IRON kept in bonsaiai, exported by ``iron_export_lm.py iron_inkling2:Inkling2``
from the checkpoint bonsaiai-dev mxfp4 writes (internal/llm/inkling2's DeriveHostExperts: the
experts NVFP4 as released, the MXFP8 layers made Q8). The structure follows transformers'
modeling_inkling2_loop.py, as tools/amd/inkling2_ref.py does in numpy (checked against it):

- 24 layers, 6 to 17 run three times (48 layer runs a token). Every layer runs an attention
  residual over the block states (a softmax over them, by learned queries) for the attention's
  input and the experts'; passes after the first gate those inputs with messages from the pass
  before.
- Attention: sliding window layers (1024) and full ones; q and the relative states L2 clipped
  per head after a learned scale, k L2 clipped, v RMS normed; k and v through short causal
  convolutions (the full layers' with per-token taps); a relative position bias, a learned sink
  per head and token, a sigmoid output gate. The keys and values of a layer run are rows of
  (groups, key and value, head_dim) by position (iron_inkling2_ops.InkAttention).
- The attention's output and the experts' through short convolutions (their windows a state of
  the run), the experts 8 of 128 by sigmoid plus a bias, softcapped SwiGLU.

The decode step (one token) only: a prompt is run a token at a time. A MoE layer run is two
commands, as LFM2-MoE's (iron_lfm2moe.py): A ends with the router and the routing
(MoERouteSigmoid), which writes command B's scratchpad (the chosen experts' offsets); B is the
experts (InkExpertsGU and InkExpertsDown), read in place. The projections are q8 (iron_q4), the
router bf16, the experts the release's 4 bits (iron_inkling2_ops). The token embeddings are on the
host (iron_hostple's embed.bin); the logits' soft cap (final_logit_softcapping) is the host's.

The full attention layers' log scale is 1 below log_scaling_n_floor (8192): the context is held
under it.
"""

import dataclasses
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import iron  # noqa: E402
import iron.functional as F  # noqa: E402
from iron import Precision, lm  # noqa: E402
from iron.lm import CausalLM, DecoderConfig  # noqa: E402
from iron.operators.copy import Copy  # noqa: E402

import inkling2_ref as ref  # noqa: E402
import iron_inkling2_ops as ops  # noqa: E402

TOP = ops.TOP
SLOTS = 32  # command B's scratchpad words (the route's image)
# A command's words: IRON cuts one where they would pass this
SCRATCHPAD_WORDS = 24
# The token embeddings on the device (a check of the graph on the host, which fills no host table);
# bonsaiai's exports keep them on the host. BONSAIAI_INKLING_DEVICE_EMBED=1.
DEVICE_EMBED = os.environ.get("BONSAIAI_INKLING_DEVICE_EMBED", "0") == "1"
# A check: the step's output is the hidden state after this many layer runs (0: the logits).
DEBUG_RUNS = int(os.environ.get("BONSAIAI_INKLING_DEBUG_RUNS", "0"))
# A check with DEBUG_RUNS: the last run's experts' input ("moe_x") or its residual ("resid") in
# place of its output (tools/ref/ref_inkling2.py writes both)
DEBUG_WHAT = os.environ.get("BONSAIAI_INKLING_DEBUG_WHAT", "")
# install()'s formats (iron_q4's) of the projections and the head
QUANT = dict(attn="q8", head="q8")


# A measurement (BONSAIAI_INKLING_STEP_CUTS=DIR): the decode step a command a step, the steps'
# operators in DIR/steps.json, so that BONSAIAI_DEV=iron.timing's times are each operator's. The
# routing feeds only the first command of each run's experts (the down's read expert 0).
STEP_CUTS = os.environ.get("BONSAIAI_INKLING_STEP_CUTS", "")


def install_step_cuts(out) -> None:
    from iron.common.graph import compiled

    if getattr(compiled.plan, "_bonsaiai_inkling", False):
        return
    base = compiled.plan

    def plan(dev, recording, *args, **kwargs):
        p = base(dev, recording, *args, **kwargs)
        if p.full_elf and len(recording.steps) > 1:
            p = dataclasses.replace(p, commands=tuple(range(1, len(recording.steps))))
            names = [type(st.op).__name__ for st in recording.steps]
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "steps.json").write_text(json.dumps(names, indent=0))
        return p

    plan._bonsaiai_inkling = True
    compiled.plan = plan


def install(attn: str = "q8", head: str = "q8") -> None:
    import iron_hostple
    import iron_q4
    from iron.common.image import packaging

    iron_q4.install_linear()
    QUANT.update(attn=attn, head=head)
    if STEP_CUTS:
        install_step_cuts(STEP_CUTS)
    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, SCRATCHPAD_WORDS, iron_hostple.SCRATCHPAD_WORDS)


@dataclasses.dataclass(frozen=True)
class Inkling2Config(DecoderConfig):
    """DecoderConfig with the checkpoint's directory: everything else is inkling2_ref.Config's."""

    checkpoint_dir: str = lm.not_json("", kw_only=True)
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @functools.cached_property
    def ink(self) -> ref.Config:
        return ref.Config(json.loads((Path(self.checkpoint_dir) / "config.json").read_text()))


# An attention residual's packed object and output at most (a core's 64 KB holds them and its
# stack): past it the norms after it run apart
ATTNRES_BYTES = 52000
COL_ROWS = 512  # a projection's rows padded to whole column blocks of 64 on each of the 8 columns


def q8(w, pad: bool = True):
    """A projection's weight in QUANT["attn"], its rows padded to COL_ROWS: QGEMV takes the most
    columns its column blocks divide over (6592 rows, 103 blocks, ran on one column)."""
    import iron_q4

    w = np.asarray(w, np.float32)
    if pad:
        w = pad_rows(w, -(-w.shape[0] // COL_ROWS) * COL_ROWS)
    return iron_q4.q_param(w, QUANT["attn"]) if QUANT["attn"] != "bf16" else iron.param(w.astype(bfloat16))


def pad_rows(w, rows: int):
    w = np.asarray(w, np.float32)
    out = np.zeros((rows, w.shape[1]), np.float32)
    out[: w.shape[0]] = w
    return out


def pad_cols(w, cols: int):
    w = np.asarray(w, np.float32)
    out = np.zeros((w.shape[0], cols), np.float32)
    out[:, : w.shape[1]] = w
    return out


def bfp(a):
    return iron.param(np.ascontiguousarray(np.asarray(a, np.float32).astype(bfloat16)))


class Gate(iron.Graph):
    """A message gate (a layer's controllers.<g>.): down (rank, 2 d) padded to 256 out-features,
    forget and gain (d, rank) side by side as one projection of the 256 (its columns past rank 0)."""

    def __init__(self, ck, p: str, d: int, rank: int):
        self.down = q8(pad_rows(ck.get(p + "down_weight"), 256), pad=False)  # 4 blocks: 4 columns
        fg = np.concatenate([ck.get(p + "forget_weight"), ck.get(p + "gain_weight")])
        self.fg = q8(pad_cols(fg, 256))


class Layer(iron.Graph):
    """Weight layer l's parameters (every pass of a loop layer reads them)."""

    def __init__(self, c: ref.Config, ck, l: int, places=None):
        P = ref.layer_prefix(l)
        A = P + "attn."
        d, H, G, D = c.hidden, c.heads, c.kv_heads, c.head_dim
        g = ck.get
        self.index, self.sliding = l, c.sliding(l)
        self.aq = bfp(g(f"{ref.PREFIX}attn_res.attn_queries.{l - 1}").reshape(-1, d)) if l > 0 else None
        self.mq = bfp(g(f"{ref.PREFIX}attn_res.mlp_queries.{l}").reshape(1, d))
        if self.sliding:
            self.norm_attn = bfp(g(P + "attn_norm.weight"))
            self.norm_attn_1 = bfp(g(P + "attn_norm.weight").reshape(1, d))  # an attention residual's norm
        else:
            self.norm_q, self.norm_k, self.norm_v = (bfp(g(P + f"{x}_input_norm.weight")) for x in "qkv")
            self.norm_qkv = bfp(np.stack([g(P + f"{x}_input_norm.weight") for x in "qkv"]))
        self.norm_mlp = bfp(g(P + "mlp_norm.weight"))
        self.norm_mlp_1 = bfp(g(P + "mlp_norm.weight").reshape(1, d))
        # q, the output gate, the relative states and the sinks (8 rows a group, its heads first)
        sinks = np.zeros((G, 8, d), np.float32)
        sinks[:, : H // G] = g(A + "attn_sink_proj.weight").reshape(G, H // G, d)
        wq = np.concatenate([g(A + "wq_du.weight"), g(A + "gate_attn.weight"), g(A + "wr_du.weight"),
                             sinks.reshape(G * 8, d)])
        self.q_rows = [H * D, H * D, H * 16, G * 8]
        kv = []
        for x in "kv":
            w = g(A + f"w{x}_dv.weight")
            if not self.sliding:  # the dynamic convolution's per-token taps, padded to 64 rows
                w = np.concatenate([w, pad_rows(g(A + f"{x}_sconv.weight_proj"), 64)])
            kv.append(w)
        # a sliding window layer outside the loop reads q, k and v of one input: one projection
        # (fused, the rows of q's part padded to whole column blocks, then k's, then v's). A full
        # attention layer's three come of attention residuals and norms of their own, and the
        # loop's passes after the first gate them with messages apart
        self.fused = self.sliding and not (c.loop_start <= l < c.loop_end)
        if self.fused:
            wq = pad_rows(wq, -(-wq.shape[0] // COL_ROWS) * COL_ROWS)
            self.kv_at = (wq.shape[0], wq.shape[0] + kv[0].shape[0])
            self.wqkv = q8(np.concatenate([wq, kv[0], kv[1]]))
            self.wq = self.wk = self.wv = None
        else:
            self.wq, self.wk, self.wv = q8(wq), q8(kv[0]), q8(kv[1])
            self.wqkv = None
        self.wo = q8(g(A + "wo_ud.weight"))
        self.qscale = bfp(g(A + "q_l2_clip.scale"))
        self.rscale = bfp(g(A + "rel_l2_clip.scale"))
        self.proj = bfp(g(A + "rel_logits_proj.proj"))
        # the keys' and the values' convolutions as one (ConvStep's parts): their taps side by side
        if self.sliding:
            tk, tv = ops.conv_taps(g(A + "k_sconv.weight")), ops.conv_taps(g(A + "v_sconv.weight"))
        else:
            tk = ops.conv_taps(g(A + "k_sconv.static_w"), dynamic=True)
            tv = ops.conv_taps(g(A + "v_sconv.static_w"), dynamic=True)
        self.taps_kv = bfp(np.concatenate([tk, tv], 1))
        self.taps_a = bfp(ops.conv_taps(g(P + "attn_sconv.weight")))
        self.taps_m = bfp(ops.conv_taps(g(P + "mlp_sconv.weight")))
        # the router (bf16) and the routing's program: command B's words (program_rows), the bias
        self.router = bfp(g(P + "mlp.gate.weight"))
        bias = ck.get(P + "mlp.gate.bias").astype(np.float32)
        prog = np.zeros(4 * SLOTS + c.experts // 2, np.int32)
        prog[4 * SLOTS :] = bias.astype(bfloat16).view(np.int32)
        self.program = iron.param(prog)
        gu, dn, self.q8 = ops.layer_tables(ck, l, c.inter, d)
        self.gu, self.dn = iron.param(gu), iron.param(dn)
        if c.loop_start <= l < c.loop_end:
            self.gates = [Gate(ck, P + f"controllers.{x}.", d, c.rank) for x in ("attn", "k", "v", "mlp")]
            i = l - c.loop_start
            qm, kvq = g(ref.PREFIX + "middle_cycle_cross_pass_queries"), g(ref.PREFIX + "middle_cycle_cross_pass_kv_queries")
            self.msgq = bfp(np.stack([qm[2 * i], kvq[2 * i], kvq[2 * i + 1], qm[2 * i + 1]]))
        else:
            self.gates = None


class Caches(iron.Graph):
    """A layer run's state, all of it rows by position (bonsaiai's iron.Model takes buffers named
    .cache. as such: a sequence goes back by its position): ``att`` its keys and values (a row
    the groups' key and value; TOK rows more for the attention's last object), and the inputs of
    its four short convolutions, which read the rows of the positions before (ConvStep)."""

    def __init__(self, c: ref.Config, rows: int):
        G, D = c.kv_heads, c.head_dim
        self.att = iron.state((rows + ops.TOK, G * 2 * D))
        self.convkv = iron.state((rows, 2 * G * D))  # the keys' inputs, then the values
        self.conva = iron.state((rows, c.hidden))
        self.convm = iron.state((rows, c.hidden))


class Run(iron.Graph):
    def __init__(self, c: ref.Config, rows: int):
        self.cache = Caches(c, rows)


class Inkling2(CausalLM):
    """Inkling 2's decode step on the device (module docstring)."""

    config = Inkling2Config
    bonsaiai_name = "Inkling2"

    @classmethod
    def default_config(cls, weights_path) -> Inkling2Config:
        d = Path(weights_path).parent
        c = ref.Config(json.loads((d / "config.json").read_text()))
        return Inkling2Config(vocab_size=c.unpadded, hidden_size=c.hidden, num_hidden_layers=c.layers,
                              num_attention_heads=c.heads, num_key_value_heads=c.kv_heads, head_dim=c.head_dim,
                              intermediate_size=c.inter, rope_theta=None,
                              max_seq_len=int(min(c.floor, 1 << 20)), eps=c.eps, prefill_chunk=1,
                              tie_word_embeddings=False, checkpoint_dir=str(d))

    @classmethod
    def from_checkpoint(cls, path, *, random_weights=None, max_seq_len=None):
        if random_weights is not None:
            raise SystemExit("Inkling2: random weights are not made here (tools/amd/inkling2_tiny.py makes a checkpoint)")
        if getattr(cls, "_values_made", None) is None:
            return moe_class(cls, cls.default_config(Path(path) / "config.json")).from_checkpoint(
                path, max_seq_len=max_seq_len)
        from iron.lm.checkpoint import weights_file

        config = cls.default_config(weights_file(path))
        if max_seq_len is not None:
            if max_seq_len > config.max_seq_len:
                raise ValueError(f"max_seq_len {max_seq_len}: the log scale is 1 below {config.max_seq_len} alone")
            config = dataclasses.replace(config, max_seq_len=max_seq_len)
        model = cls(config, None)
        model.checkpoint, model.random_weights = None, None
        return model

    def __init__(self, config: Inkling2Config, weights):
        from iron.lm.session import Session

        self.config = config
        self.weights = weights
        self.rotary_emb = None
        self.prompt_chunk = self.decode_step = self.placed_chunk = None
        self.placeholders = ()
        self._loops, self.holder = {}, None
        self.session = Session(self)
        c = self.ink = config.ink
        if config.max_seq_len % ops.TOK or config.max_seq_len > ops.TOK * 64:
            raise ValueError(f"Inkling2: a context of {config.max_seq_len}: whole objects of {ops.TOK}, "
                             f"{ops.TOK * 64} at most (InkAttention's descriptor)")
        ck = ref.Checkpoint(config.checkpoint_dir)
        install(**QUANT)
        d = c.hidden
        self.wlayers = [Layer(c, ck, l) for l in range(c.layers)]
        self.runs = [Run(c, config.max_seq_len) for _ in range(c.runs())]
        self.embed_norm = bfp(ck.get(ref.PREFIX + "embed_norm.weight"))
        self.norm_1 = bfp(ck.get(ref.PREFIX + "norm.weight").reshape(1, d))
        self.out_q = bfp(ck.get(ref.PREFIX + "attn_res.output_query").reshape(1, d))
        # the head's rows padded to whole column blocks of the 8 columns; the logits are cut back
        rows = -(-c.vocab // 512) * 512
        head = pad_rows(ck.get(ref.PREFIX + "unembed.weight"), rows)
        import iron_q4

        self.head = iron_q4.q_param(head, QUANT["head"]) if QUANT["head"] != "bf16" else bfp(head)
        self.head_rows = rows
        # the block states of the pass running (by place in blocks_of), and the message bank
        nb = max(len(c.blocks_of(v)) for v in range(c.runs() + 1)) + 2
        self.blocks = iron.state((nb, d))
        self.bank = iron.state((max(len(c.message_bank(p)[0]) for p in range(1, c.passes)) + 1 if c.passes > 1 else 1, d))
        if DEVICE_EMBED:
            self.embed_table = bfp(ck.get(ref.PREFIX + "embed.weight"))
            self.host_embed = False
        else:
            self.embed_on_host(ck)
        self.layers = []

    def embed_on_host(self, ck) -> None:
        import iron_hostple

        table = ck.get(ref.PREFIX + "embed.weight").astype(bfloat16)
        iron_hostple._TABLES.setdefault(id(self), {})[iron_hostple.EMBED] = table
        self.embed_rows = iron.state((1, self.ink.hidden), bfloat16, name=iron_hostple.EMBED)
        self.host_embed = True

    def shapes(self) -> list[dict]:
        return [{}]  # the decode step alone

    def lookup(self, ids):
        if not self.host_embed:  # a check on the host: the table on the device (DEVICE_EMBED)
            return Copy.step(iron.weight(self.embed_table)[ids])
        return Copy.step(self.embed_rows[:1])

    def draw(self, logits, call):
        # no draw on the device (its commands end at host steps): bonsaiai draws from the logits
        return logits, iron.carry(token=call.token + 0, position=call.position + 1)

    def record(self, **shapes):
        self._fed = []
        recording = super().record(**shapes)
        recording.feedback.extend(name for _, name in self._fed)
        return recording

    def moe_body(self, values, **standard):
        c = self.ink
        experts = {v: [values[f"e{v}_{i}"] for i in range(TOP)] for v in range(c.runs())}
        import iron.lm.causal as causal

        made = causal.Call

        def call(**kw):
            cl = made(**kw)
            cl.experts = experts
            return cl

        causal.Call = call
        try:
            return CausalLM.body(self, None, **standard)
        finally:
            causal.Call = made

    # --- the decode step ---

    def forward(self, x, call):
        c = self.ink
        d = c.hidden
        h = F.rms_norm(x.reshape(1, d), (d,), self.embed_norm, c.eps)
        self.blocks[0:1] = h  # run 0 starts the first block
        for v in range(c.runs()):
            p = c.pass_of(v)
            k = len(c.blocks_of(v))
            if p > 0 and v == c.pass_start(p):
                # the bank of pass p's messages: the pass before's block state after its first
                # (the run of message_bank's place among the blocks) and its output; then the
                # input of the loop again (block k, which the first pass's first run wrote)
                bank, _ = c.message_bank(p)
                for i, b in enumerate(bank):
                    kb = len(c.blocks_of(b))
                    self.bank[i : i + 1] = Copy.step(self.blocks[kb : kb + 1])
                self.bank[len(bank) : len(bank) + 1] = h
                h = self.blocks[k : k + 1]  # block k, as it is
            elif c.starts_block(v) and v > 0:
                self.blocks[k : k + 1] = h
            h = self.layer(v, h, k, call)
            if DEBUG_RUNS and v + 1 == DEBUG_RUNS:  # a check: the hidden state after that many runs
                return h, iron.carry(token=call.token + 0, position=call.position + 1)
        h = self.attn_res(len(c.blocks_of(c.runs())), h, self.out_q, 1, self.norm_1)
        logits = F.linear(h, self.head, precision=Precision.MEDIUM)
        return self.draw(logits.reshape(1, self.head_rows), call)

    def attn_res(self, k: int, x, q, n: int, w=None, ws=None):
        """The attention residual over the k block states and x (the state of the layer running),
        RMS normed times w's rows where given."""
        c = self.ink
        if w is not None and (k + 1 + 3 * n) * c.hidden * 2 > ATTNRES_BYTES:
            # the states, queries, weights and outputs past a core's memory: the norms apart
            y = self.attn_res(k, x, q, n)
            # each row's own weight parameter (ws): a row of w as a view gave the device the first
            # row's weight for every row (Inkling-2-Mini's layer 23: logits KL 0.21 from transformers)
            ws = ws or [w.reshape(c.hidden)]
            rows = [F.rms_norm(y[i : i + 1], (c.hidden,), ws[i], c.eps) for i in range(n)]
            return rows[0] if n == 1 else rows  # the rows apart (a full layer's q, k and v inputs)
        spec = ops.attnres_spec(c.hidden, k + 1, n, split=True, norm_eps=None if w is None else c.eps)
        t = dict(x=x, Q=q)
        if k:
            t["S"] = self.blocks[:k]
        if w is not None:
            t["w"] = w
        return ops.run(spec, **t)["y"]

    def gate(self, gt: Gate, x, m):
        """Inkling2LoopMessageGate of x and the message m (1, d) each."""
        c = self.ink
        d = c.hidden
        nm = ops.run(ops.norm2_spec(d, c.eps), h=x, m=m)["y"]
        r = F.linear(nm.reshape(1, 2 * d), gt.down, precision=Precision.MEDIUM)
        fg = F.linear(r, gt.fg, precision=Precision.MEDIUM)
        return ops.run(ops.mgate_spec(d), h=x, m=m, fg=fg.reshape(2, d))["y"]

    def layer(self, v: int, h, k: int, call):
        c = self.ink
        d = c.hidden
        L = self.wlayers[c.weight_layer(v)]
        R = self.runs[v]
        p = c.pass_of(v)
        msgs = None
        if p > 0:
            nb = len(c.message_bank(p)[0]) + 1
            msgs = ops.run(ops.attnres_spec(d, nb, 4), S=self.bank[:nb], Q=L.msgq)["y"]
        starts = c.starts_block(v)  # then h is block k already (forward wrote it)
        # the attention's inputs: an attention residual (with the input norms, where no message
        # gate comes between)
        if L.sliding:
            if L.index == 0:
                hq = F.rms_norm(h, (d,), L.norm_attn, c.eps)
                hk = hv = hq
            elif msgs is None:
                hq = hk = hv = self.attn_res(k, h, L.aq, 1, L.norm_attn_1)
            else:
                a = self.attn_res(k, h, L.aq, 1)
                hq, hk, hv = (F.rms_norm(self.gate(L.gates[i], a, msgs[i : i + 1]), (d,), L.norm_attn, c.eps)
                              for i in range(3))
        elif msgs is None:
            y = self.attn_res(k, h, L.aq, 3, L.norm_qkv, ws=[L.norm_q, L.norm_k, L.norm_v])
            hq, hk, hv = y if isinstance(y, list) else (y[0:1], y[1:2], y[2:3])
        else:
            y = self.attn_res(k, h, L.aq, 3)
            qa, ka, va = (self.gate(L.gates[i], y[i : i + 1], msgs[i : i + 1]) for i in range(3))
            hq = F.rms_norm(qa, (d,), L.norm_q, c.eps)
            hk = F.rms_norm(ka, (d,), L.norm_k, c.eps)
            hv = F.rms_norm(va, (d,), L.norm_v, c.eps)
        att = self.attention(L, R, hq, hk, hv, call)
        if starts:
            # the layer's input stays block k; the residual is the convolution's output alone
            residual = self.conv(att, L.taps_a, R.cache.conva, call)
            kk = k + 1
        else:
            residual = self.conv(att, L.taps_a, R.cache.conva, call, res=h)
            kk = k
        if msgs is None:
            f = self.attn_res(kk, residual, L.mq, 1, L.norm_mlp_1)
        else:
            f = self.gate(L.gates[3], self.attn_res(kk, residual, L.mq, 1), msgs[3:4])
            f = F.rms_norm(f, (d,), L.norm_mlp, c.eps)
        if DEBUG_RUNS and v + 1 == DEBUG_RUNS and DEBUG_WHAT:
            return f if DEBUG_WHAT == "moe_x" else residual
        o = self.moe(v, L, f, call)
        return self.conv(o, L.taps_m, R.cache.convm, call, res=residual)  # o the 8 experts' parts, summed

    def conv(self, x, taps, cache, call, dyn=None, res=None, parts=None):
        """A short convolution of x (rows summed) over the positions before, whose inputs cache
        holds; parts (xa, xb) and dyn (da, db) for the keys' and values' together; plus res."""
        c = self.ink
        if parts is not None:
            C = parts[0].shape[-1] * 2
            xs = list(parts)
            rows = 1
        else:
            C = x.shape[-1]
            xs = [x]
            rows = x.shape[0]
        heads = 0 if dyn is None else 2 * c.kv_heads
        Op = ops.conv_operator(C, c.taps, self.config.max_seq_len, heads=heads, xrows=rows,
                               parts=parts is not None, res=res is not None)
        args = xs + [taps] + (list(dyn) if dyn is not None else []) + [cache] + ([res] if res is not None else [])
        _, y = Op.step(*args, **ops.conv_values(call.position, C, c.taps))
        return y

    def attention(self, L: Layer, R: Run, hq, hk, hv, call):
        c = self.ink
        H, G, D, d = c.heads, c.kv_heads, c.head_dim, c.hidden
        pos = call.position
        kv = G * D
        if L.fused:  # one input: one projection
            qc = F.linear(hq, L.wqkv, precision=Precision.MEDIUM)
            k0, v0 = L.kv_at
            kc, vc = qc[:, k0:v0], qc[:, v0:]
        else:
            qc = F.linear(hq, L.wq, precision=Precision.MEDIUM)
            kc = F.linear(hk, L.wk, precision=Precision.MEDIUM)
            vc = F.linear(hv, L.wv, precision=Precision.MEDIUM)
        n0, n1, n2, _ = L.q_rows
        q = qc[:, :n0].reshape(H, D)
        gt = qc[:, n0 : n0 + n1]
        r = qc[:, n0 + n1 : n0 + n1 + n2].reshape(H, 16)
        sinks = qc[:, n0 + n1 + n2 : n0 + n1 + n2 + G * 8].reshape(G, 8)
        dyn = None
        if not L.sliding:
            dyn = (kc[:, kv : kv + G * c.taps].reshape(G, c.taps), vc[:, kv : kv + G * c.taps].reshape(G, c.taps))
        kvc = self.conv(None, L.taps_kv, R.cache.convkv, call, dyn=dyn, parts=(kc[:, :kv], vc[:, :kv]))
        Prep = ops.prep_operator(H, G, D, 16, R.cache.att.shape[0], c.qk_clip, c.rel_clip, c.eps)
        _, q, r = Prep.step(q, L.qscale, r, L.rscale, kvc, R.cache.att, at=pos * (G * 2 * D))
        rel = ops.run(ops.rel_spec(H, c.rel_extent_of(L.index)), r=r, proj=L.proj)["y"]
        Att = ops.attention_operator(H, G, D, c.rel_extent_of(L.index), self.config.max_seq_len + ops.TOK)
        o = Att.step(q, rel, sinks, R.cache.att,
                     **ops.attention_values(pos, G, D, c.window if L.sliding else 0))
        o = ops.run(ops.ogate_spec(H * D), o=o.reshape(1, H * D), g=gt)["y"]
        return F.linear(o, L.wo, precision=Precision.MEDIUM)[:, :d]

    def moe(self, v: int, L: Layer, f, call):
        import iron_lfm2moe

        c = self.ink
        d = c.hidden
        Route = iron_lfm2moe.route_operator()
        logits = F.linear(f, L.router, precision=Precision.MEDIUM)
        w, image = Route.step(logits.reshape(c.experts), L.program, n=c.experts, experts=c.experts, top=TOP,
                              scale=float(c.route_scale), picked=v)
        self._fed.append((v, image.name))
        iron.on_host(lambda: None)  # command B: the experts, at the offsets the image holds
        GU, DN, gb, db = ops.expert_operators(d, c.inter, L.q8, float(c.gate_cap), float(c.up_cap))
        e = call.experts[v]
        a = GU.step(L.gu, f.reshape(d), w, rows=L.gu.shape[0], picked=v, **{f"e{i}": e[i] * gb for i in range(TOP)})
        y = DN.step(L.dn, a, rows=L.dn.shape[0], picked=v, **{f"d{i}": e[i] * db for i in range(TOP)})
        iron.on_host(lambda: None)
        return y.reshape(TOP, d)

    def program_rows(self, kernels) -> list:
        """Each run's MoERouteSigmoid program from the decode step's commands: the manifest's fed
        (iron_lfm2moe.Lfm2Moe.program_rows)."""
        images = dict(self._fed)
        fed = []
        c = self.ink
        progs = {}
        for v in sorted(images):  # the runs the step holds (all but in a check of DEBUG_RUNS)
            found = [(k, kern["parameters"]) for k, kern in enumerate(kernels)
                     if any((p.get("form") or {}).get("value", "").startswith(f"e{v}_") for p in kern["parameters"])]
            if STEP_CUTS and found:
                found = found[:1]
            if len(found) != 1:
                raise SystemExit(f"run {v}: {len(found)} commands read its experts' offsets")
            k, words = found[0]
            prog = np.zeros((SLOTS, 4), np.int32)
            prog[:, 0] = -1
            for p in words:
                f = p.get("form")
                if STEP_CUTS and (not f or not f["value"].startswith(f"e{v}_")):
                    continue
                if not f or not f["value"].startswith(f"e{v}_"):
                    raise SystemExit(f"run {v}: command {k} reads {p['name']}, which no routing gives")
                plain = (f["down"], f["mul"], f["add"], f["post"], f["lo"], f["hi"], f["mod"]) == (0, 1, 0, 0, None, None, None)
                if not plain or p["index"] >= SLOTS:
                    raise SystemExit(f"run {v}: {p['name']} at {p['index']} is {f}, not id * scale + bias")
                prog[p["index"]] = (int(f["value"].split("_")[1]), f["scale"], f["bias"], 2 if p["kind"] == "core" else 0)
            l = c.weight_layer(v)
            if l in progs and not np.array_equal(progs[l], prog) and not STEP_CUTS:
                raise SystemExit(f"run {v}: its words are placed apart from weight layer {l}'s other runs'")
            progs[l] = prog
            np.asarray(self.wlayers[l].program).reshape(-1)[: prog.size] = prog.reshape(-1)  # the bias after
            fed.append(dict(command=k, buffer=images[v], words=len(words)))
        return fed


def moe_class(base, config):
    """``base`` whose body takes the 8 experts of each layer run as scratchpad values."""
    from iron import Carried, Scratchpad

    c = config.ink
    names = [f"e{v}_{i}" for v in range(c.runs()) for i in range(TOP)]
    params = ", ".join(f"{n}: Scratchpad[np.int32] = np.int32(0)" for n in names)
    src = (
        "def body(self, ids=None, *, token: Carried[np.int32], position: Carried[np.int32], "
        "start: Scratchpad[np.int32] = np.int32(0), rows: Scratchpad[np.int32] = np.int32(1), "
        f"rope_start: Scratchpad[np.int32] = np.int32(0), {params}):\n"
        "    values = dict(" + ", ".join(f"{n}={n}" for n in names) + ")\n"
        "    return self.moe_body(values, token=token, position=position, start=start, "
        "rows=rows, rope_start=rope_start)\n"
    )
    ns = dict(Carried=Carried, Scratchpad=Scratchpad, np=np)
    exec(src, ns)
    return type(base.__name__, (base,), dict(body=ns["body"], _values_made=frozenset(names)))


# --- iron_export_lm.py's hooks ---------------------------------------------------------------


def bonsaiai_arguments(ap, name: str) -> None:
    ap.add_argument("--attn", choices=("q8", "bf16"), default="q8", help="the attention's projections")
    ap.add_argument("--head", choices=("q4", "q8", "bf16"), default="q8", help="the output head")


def bonsaiai_model(a, name: str):
    QUANT.update(attn=a.attn, head=a.head)
    if name != "Inkling2":
        raise SystemExit(f"{__name__} makes Inkling2, not {name}")
    return Inkling2


if __name__ == "__main__":
    lm.main(Inkling2)
