"""Inkling 2's decode step as InkStep commands (iron_inkling2_step.py): one resident array.

A command a layer run v (48), each one call of InkStep's phases:

    [E1 E2 (run v-1's experts, at the words run v-1's routing wrote) | CVm (its mlp convolution:
    run v's input) | the attention's inputs (an attention residual; in the loop's passes after
    the first, message gates) | the projections | AP AA (the attention) | o_proj | CVa | the
    mlp's input (an attention residual, gated likewise) | R T T2 (the routing: the next
    command's words)]

and a last one [E1 E2 CVm of run 47 | the output's attention residual | the head]. The first
command copies the token's embedding (the host's table normed by embed_norm) into the block
states' row 0.

States: the block states (blocks: a row a run that starts a block, and the passes' ends for
the message banks), each run's caches (its keys and values, its keys' and values' inputs, its
convolutions' inputs). Rows of 2304 channels are InkStep's wide rows (a column's 576).

    python tools/amd/iron_export_lm.py iron_inkling2_resident:Inkling2 ~/models/Inkling-2-Mini.derived OUT \\
        --max-seq-len 2048
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import iron  # noqa: E402
from iron import Scratchpad  # noqa: E402,F401  (_profile's graph)

import inkling2_ref as ref  # noqa: E402
import iron_inkling2 as base  # noqa: E402
import iron_inkling2_ops as ops  # noqa: E402
import iron_inkling2_step as S  # noqa: E402
from iron_inkling2_step import (  # noqa: E402
    A_SRC, AP_OUT, AT_D, AT_R, AT_TOK, COLS, CORES, CS, CW, D, EXPERTS, F_DYN, F_NORM, F_Q8, F_RES, F_SHARED,
    K_AA, K_AP, K_AR1, K_AR2, K_AR3, K_CV, K_E1, K_E2, K_G, K_MG1, K_MG2, K_R, K_T, K_T2, KQ, KT, KVR, MG_OUT, MT,
    PART, RK, RKT, SLACK, T_OUT, TAPS, TOP, WC, WD, YO, Z_SRC, bf, f32)

# the block states' rows: a run that starts a block, its input; then the passes' ends (the
# message banks' last states)
BROW = {0: 0, 6: 1, 12: 2, 24: 3, 36: 4, 42: 5}
PEND = {0: 6, 1: 7}  # pass p's output (the bank of pass p + 1's second state)
NB = 8
WIDE = (WC, WD, CS)  # a row phase's out (cs, rs, of)
ZBLK = Z_SRC + 2  # the block states (Z2)


def mg_lay(n: int):
    """MG2's out: column c's core 3 region of n rows (CW a row)."""
    return (CORES * CW * n, CW, 3 * CW * n)


class RLayer(iron.Graph):
    """Weight layer l's tables (every pass of a loop layer reads them)."""

    def __init__(self, c: ref.Config, ck, l: int):
        P = ref.layer_prefix(l)
        A = P + "attn."
        d, H, G, Dh = c.hidden, c.heads, c.kv_heads, c.head_dim
        g = ck.get
        self.index, self.sliding = l, c.sliding(l)
        self.loop = c.loop_start <= l < c.loop_end
        nq = 1 if self.sliding else 3
        aq = g(f"{ref.PREFIX}attn_res.attn_queries.{l - 1}").reshape(-1, d) if l > 0 else np.zeros((nq, d))
        self.aq = iron.param(bf(aq))
        self.mq = iron.param(bf(g(f"{ref.PREFIX}attn_res.mlp_queries.{l}").reshape(1, d)))
        if self.sliding:
            self.norm_a = iron.param(bf(np.stack([g(P + "attn_norm.weight")] * 3)))
        else:
            self.norm_a = iron.param(bf(np.stack([g(P + f"{x}_input_norm.weight") for x in "qkv"])))
        self.norm_m = iron.param(bf(g(P + "mlp_norm.weight").reshape(1, d)))
        # q, the output gate, the relative states, the sinks (a group's 8, its heads first)
        sinks = np.zeros((G, 8, d), np.float32)
        sinks[:, : H // G] = g(A + "attn_sink_proj.weight").reshape(G, H // G, d)
        wq = np.concatenate([g(A + "wq_du.weight"), g(A + "gate_attn.weight"), g(A + "wr_du.weight"),
                             sinks.reshape(G * 8, d)])  # 6592 rows: q 0, gate 3072, r 6144, sinks 6528
        kv = []
        for x in "kv":
            w = g(A + f"w{x}_dv.weight")
            if not self.sliding:  # the dynamic convolution's per-token taps after
                w = np.concatenate([w, g(A + f"{x}_sconv.weight_proj")])
            kv.append(w)
        self.fused = self.sliding and not self.loop
        if self.fused:
            w = np.concatenate([wq, kv[0], kv[1]])
            self.wqkv = iron.param(S.g_table(w))
            self.qkv_rows = S.g_rows(w.shape[0])
            self.ko, self.vo = wq.shape[0], wq.shape[0] + G * Dh
        else:
            self.wq, self.wk, self.wv = (iron.param(S.g_table(w)) for w in (wq, kv[0], kv[1]))
            self.q_rows, self.k_rows = S.g_rows(wq.shape[0]), S.g_rows(kv[0].shape[0])
        self.wo = iron.param(S.g_table(g(A + "wo_ud.weight")))
        self.o_rows = S.g_rows(d)
        # AP's constants: by column [q's clip scales | r's | the taps by lag ([k | v]) | ones |
        # zeros], then the relative logits' projection
        qs = g(A + "q_l2_clip.scale").reshape(H, Dh)
        rs = g(A + "rel_l2_clip.scale").reshape(H, 16)
        K = c.taps
        if self.sliding:
            wk, wv = g(A + "k_sconv.weight")[:, 0], g(A + "v_sconv.weight")[:, 0]
            tk = np.stack([wk[:, K - 1 - j] + (j == 0) for j in range(K)]) / math.sqrt(K + 1)
            tv = np.stack([wv[:, K - 1 - j] + (j == 0) for j in range(K)]) / math.sqrt(K + 1)
        else:
            sk, sv = g(A + "k_sconv.static_w"), g(A + "v_sconv.static_w")
            tk = np.stack([sk[j] + (j == 0) for j in range(K)]) / math.sqrt(2 * K + 1)
            tv = np.stack([sv[j] + (j == 0) for j in range(K)]) / math.sqrt(2 * K + 1)
        consts = []
        for col in range(COLS):
            taps = np.concatenate([np.concatenate([tk[j, col * Dh:(col + 1) * Dh], tv[j, col * Dh:(col + 1) * Dh]])
                                   for j in range(K)])
            consts.append(np.concatenate([qs[AT_R * col:AT_R * (col + 1)].ravel(), rs[AT_R * col:AT_R * (col + 1)].ravel(),
                                          taps, np.ones(16), np.zeros(16)]))
        proj = g(A + "rel_logits_proj.proj").reshape(16, -1)
        self.consts = iron.param(bf(np.concatenate(consts + [proj.ravel()])))
        self.taps_a = iron.param(bf(ops.conv_taps(g(P + "attn_sconv.weight"))))
        self.taps_m = iron.param(bf(ops.conv_taps(g(P + "mlp_sconv.weight"))))
        self.router = iron.param(S.router_table(g(P + "mlp.gate.weight")))
        self._bias = ck.get(P + "mlp.gate.bias").astype(np.float32)
        gu, dn, self.q8, _, _ = S.expert_tables(ck, l, c.inter, d)  # (the factors in gu's blocks)
        self.gu, self.dn = iron.param(gu), iron.param(dn)
        self.gub, self.dnb = gu.shape[0] // EXPERTS * S.B, dn.shape[0] // EXPERTS * S.B
        if self.loop:
            gates = [tuple(f32(bf(g(P + f"controllers.{x}.{w}_weight"))) for w in ("down", "forget", "gain"))
                     for x in ("attn", "k", "v", "mlp")]
            self.ga1, self.ga2 = (iron.param(w) for w in S.gate_weights(gates[:3]))
            self.gm1, self.gm2 = (iron.param(w) for w in S.gate_weights(gates[3:]))
            i = l - c.loop_start
            qm = g(ref.PREFIX + "middle_cycle_cross_pass_queries")
            kvq = g(ref.PREFIX + "middle_cycle_cross_pass_kv_queries")
            self.msgq = iron.param(bf(np.stack([qm[2 * i], kvq[2 * i], kvq[2 * i + 1], qm[2 * i + 1]])))


class RRun(iron.Graph):
    """A layer run's caches: its keys and values (AA's last object's rows past them), its keys'
    and values' inputs (AP's convolution), its attention's and mlp's convolutions' inputs."""

    def __init__(self, rows: int, bias):
        self.program = iron.param(S.route_program(bias, []))  # the routing's (program_rows fills it)
        self.kv = iron.state((rows + AT_TOK, KVR))
        self.ckv = iron.state((rows, KVR))
        self.conva = iron.state((rows, WD))
        self.convm = iron.state((rows, WD))


class Cmd:
    """A call's phases: In inputs (a buffer, or a phase of this call's out), their slots."""

    def __init__(self):
        self.ph = []

    def add(self, desc_, **kw):
        p = dict(d=desc_)
        for x, src in list(kw.items()):
            if x in ("a", "b", "c", "d"):
                kw.pop(x)
                self.input(p, x, src)
        p.update(kw)
        self.ph.append(p)
        return len(self.ph) - 1

    @staticmethod
    def input(p, x, src):
        """src: a buffer, or (buffer or code, layout (cs, rs, of) or None, first row or rows)."""
        if not isinstance(src, tuple):
            src = (src, None, 0)
        what, lay, row = src
        if isinstance(what, int):
            p[f"s{x}"] = what
        else:
            p[f"X{x.upper()}"] = what
        if lay is not None:
            p.setdefault("lay", {})[x] = lay
        if isinstance(row, (list, tuple)):
            p.setdefault("rl", {})[x] = list(row)
        elif row:
            p.setdefault("first", {})[x] = row


def Y(i):
    return 2 * i


def YB(i):
    return 2 * i + 1


def A(i):
    return A_SRC + i


class Inkling2(base.Inkling2):
    """Inkling 2's decode step on one resident array (the module docstring)."""

    def __init__(self, config, weights):
        from iron.lm.session import Session

        self.config = config
        self.weights = weights
        self.rotary_emb = None
        self.prompt_chunk = self.decode_step = self.placed_chunk = None
        self.placeholders = ()
        self._loops, self.holder = {}, None
        self.session = Session(self)
        c = self.ink = config.ink
        rows = config.max_seq_len
        if rows % AT_TOK or rows > AT_TOK * 64:
            raise ValueError(f"Inkling2: a context of {rows}: whole objects of {AT_TOK}, {AT_TOK * 64} at most "
                             "(AA's descriptor)")
        if c.window < rows and c.window % AT_TOK:
            raise ValueError("Inkling2: the window in whole objects of AA")
        ck = ref.Checkpoint(config.checkpoint_dir)
        d = c.hidden
        self.wl = [RLayer(c, ck, l) for l in range(c.layers)]
        self.rr = [RRun(rows, self.wl[c.weight_layer(v)]._bias) for v in range(c.runs())]
        self.blocks = iron.state((NB, WD))
        self.copyc = iron.state((4, WD))  # the embedding copy's cache (row 0, always)
        self.out_q = iron.param(bf(ck.get(ref.PREFIX + "attn_res.output_query").reshape(1, d)))
        self.norm_o = iron.param(bf(ck.get(ref.PREFIX + "norm.weight").reshape(1, d)))
        self.head = iron.param(S.g_table(ck.get(ref.PREFIX + "unembed.weight")))
        self.head_rows = S.g_rows(c.vocab)
        ident = np.zeros((TAPS, d), np.float32)
        ident[0] = 1  # the embedding copy: lag 0 alone
        self.ident = iron.param(bf(ident))
        # the log scaling by position (a full layer's), and ones (a sliding layer's)
        self.ls_full = iron.param(bf(np.repeat([[c.log_scale(p)] for p in range(rows)], 16, 1)))
        self.ls_one = iron.param(bf(np.ones((rows, 16))))
        self.embed_on_host(ck)
        self.layers = []
        self.step_op = S.step_operator(float(c.gate_cap), float(c.up_cap), float(c.route_scale), float(c.eps))
        self.caller = S.Caller(self.step_op)

    def embed_on_host(self, ck) -> None:
        import iron_hostple

        # the table normed (embed_norm) row by row: the decode step's first op on the host's side
        e = ck.get(ref.PREFIX + "embed.weight")
        w = ck.get(ref.PREFIX + "embed_norm.weight")
        table = (ref.unit_norm(e, self.ink.eps) * w).astype(bfloat16)
        iron_hostple._TABLES.setdefault(id(self), {})[iron_hostple.EMBED] = table
        # (a row a slot of the prefill chunk: bonsaiai's host table; the decode reads the first)
        self.embed_rows = iron.state((self.config.prefill_chunk, self.ink.hidden), bfloat16, name=iron_hostple.EMBED)
        self.host_embed = True

    def lookup(self, ids):
        return self.embed_rows[:1]

    # --- the decode step ---

    def forward(self, x, call):
        c = self.ink
        pos = call.position
        self._fed = []
        self._expert_cmds = {}
        dz = self.caller.dz
        prev = None
        out = None
        for v in range(c.runs() + 1):
            m = Cmd()
            vals = dict(zat=pos * WD, zfirst=iron.clamp(pos * WD - 3 * WD, lo=0), nprev=iron.clamp(pos, hi=3))
            zs = [dz, dz, self.blocks, self.copyc]
            if v == 0:  # the embedding into the block states' row 0
                m.add((K_CV, S.F_ROW0, 0, 1), a=x, b=self.ident, z=3, yd=2, yat=BROW[0] * WD, yn=16)
                h = (ZBLK, WIDE, BROW[0])
            else:
                h = self.experts_and_conv(m, v, prev, vals)
                zs[1] = self.rr[v - 1].convm
            if v < c.runs():
                zs[0] = self.rr[v].conva
                vals.update(kvat=pos * KVR, cfirst=iron.clamp(pos * KVR - 3 * KVR, lo=0), lsat=pos * 16)
                prev = self.layer(m, v, h, vals, pos)
                za = [self.rr[v].kv, self.rr[v].ckv]
            else:
                logits = self.final(m, h)
                za = [dz, dz]
            r = self.caller(m.ph, vals, z=zs, za=za)
            if v < c.runs():
                prev = dict(f=r["Y"][prev["f"]], residual=r["Y"][prev["residual"]], rwo=r["rwo"], v=v)
                self._fed.append((v, r["image"].name))
                iron.on_host(lambda: None)  # the next command reads the routing's words
            else:
                out = r["Y"][logits]
        return self.draw(out.reshape(1, self.head_rows), call)

    def experts_and_conv(self, m: Cmd, v: int, prev: dict, vals: dict):
        """Run v-1's experts (E1 E2: the routing's words in this command's scratchpad) and mlp
        convolution: run v's input (or the step's output's attention residual's x)."""
        c = self.ink
        L = self.wl[c.weight_layer(v - 1)]
        e = self.ids[v - 1]
        for col in range(COLS):
            vals[f"e{col}"] = e[col] * L.gub
            vals[f"d{col}"] = e[col] * L.dnb
        fq = F_Q8 if L.q8 else 0
        kq = KQ if L.q8 else KT
        e1 = m.add((K_E1, fq, c.inter // MT // CORES, D // kq), W=L.gu, a=(prev["f"], WIDE, 0), b=prev["rwo"],
                   yn=TOP * c.inter)
        e2 = m.add((K_E2, fq, D // MT // CORES, c.inter // kq), W=L.dn, a=(Y(e1), None, 0), yn=TOP * D)
        p = c.pass_of(v) if v < c.runs() else -1
        kw = dict(yn=WD)
        if v < c.runs() and p > 0 and v == c.pass_start(p):  # the pass's end: the bank's second state
            kw = dict(yd=2, yat=PEND[p - 1] * WD, yn=16)
            h = (ZBLK, WIDE, BROW[6])  # the loop's input again
        elif v < c.runs() and c.starts_block(v):
            kw = dict(yd=2, yat=BROW[v] * WD, yn=16)
            h = (ZBLK, WIDE, BROW[v])
        else:
            h = None
        cv = m.add((K_CV, F_RES, 0, TOP), a=(Y(e2), None, 0), b=L.taps_m, c=(prev["residual"], WIDE, 0), z=1, **kw)
        return h if h is not None else (Y(cv), WIDE, 0)

    def ar(self, m: Cmd, states: list, x, q, n: int, w=None, keep_raw=False):
        """An attention residual over the block states' rows states and x, n queries q: (the
        out's slot, its squares' slot), normed times w's rows (an AR3) where given."""
        k = len(states)
        st = (ZBLK, WIDE, states) if k else None
        a1 = m.add((K_AR1, 0, n, k), **({"a": st} if k else {}), b=x, c=q, yn=COLS * CORES * PART)
        a2 = m.add((K_AR2, F_NORM if w is not None else 0, n, k), a=(Y(a1), None, 0), **({"b": st} if k else {}),
                   c=x, yn=n * WD, ybn=COLS * CORES * YO)
        if w is None:
            return a2
        return m.add((K_AR3, F_NORM, n, 0), a=(YB(a2), None, 0), b=(Y(a2), WIDE, 0), c=w, yn=n * WD)

    def gated(self, m: Cmd, n: int, shared: bool, hsrc, msrc, w1, w2, norm):
        """n message gates (MG1 MG2) of h rows and m rows, then normed times norm's rows (AR3)."""
        fl = F_SHARED if shared else 0
        g1 = m.add((K_MG1, fl, n, 0), a=hsrc, b=msrc, d=w1, an=COLS * CORES * 2 * MG_OUT)
        g2 = m.add((K_MG2, fl, n, 0), a=hsrc, b=msrc, c=(A(g1), None, 0), d=w2, yn=COLS * CORES * CW * n,
                   ybn=COLS * CORES * YO)
        return m.add((K_AR3, F_NORM, n, 0), a=(YB(g2), None, 0), b=(Y(g2), mg_lay(n), 0), c=norm, yn=n * WD)

    def layer(self, m: Cmd, v: int, h, vals: dict, pos):
        c = self.ink
        l = c.weight_layer(v)
        L = self.wl[l]
        p = c.pass_of(v)
        rows = [BROW[u] if u in BROW else None for u in c.blocks_of(v)]
        assert None not in rows, (v, c.blocks_of(v))
        nq = 1 if L.sliding else 3
        msgs = None
        if p > 0:  # the bank: run 12's (24's) input and the pass before's output
            bank, _ = c.message_bank(p)
            assert len(bank) == 1
            msgs = self.ar(m, [BROW[bank[0]]], (ZBLK, WIDE, PEND[p - 1]), L.msgq, 4)
        # the attention's inputs
        if msgs is None:
            hn = self.ar(m, rows, h, L.aq, nq, L.norm_a)
        else:
            a = self.ar(m, rows, h, L.aq, nq)
            hn = self.gated(m, 3, L.sliding, (Y(a), WIDE, 0), (Y(msgs), WIDE, 0), L.ga1, L.ga2, L.norm_a)
        row = (lambda i: 0) if (L.sliding and msgs is None) else (lambda i: i)
        # the projections
        if L.fused:
            gq = m.add((K_G, 0, L.qkv_rows // (COLS * CORES * MT), D // KT), W=L.wqkv, a=(Y(hn), WIDE, 0),
                       yn=L.qkv_rows)
            gk = gv = gq
            ko, vo, dko = L.ko, L.vo, 0
        else:
            gq = m.add((K_G, 0, L.q_rows // (COLS * CORES * MT), D // KT), W=L.wq, a=(Y(hn), WIDE, row(0)),
                       yn=L.q_rows)
            gk = m.add((K_G, 0, L.k_rows // (COLS * CORES * MT), D // KT), W=L.wk, a=(Y(hn), WIDE, row(1)),
                       yn=L.k_rows)
            gv = m.add((K_G, 0, L.k_rows // (COLS * CORES * MT), D // KT), W=L.wv, a=(Y(hn), WIDE, row(2)),
                       yn=L.k_rows)
            ko, vo, dko = 0, 0, c.kv_heads * c.head_dim
        # the attention
        ap = m.add((K_AP, 0 if L.sliding else F_DYN, 0, 0), a=(Y(gq), None, 0), b=(Y(gk), None, 0), c=(Y(gv), None, 0),
                   d=L.consts, an=COLS * (AP_OUT + SLACK), qo=0, ro=6144, ko=ko, vo=vo, dko=dko)
        if L.sliding and c.window < self.config.max_seq_len:
            W_ = c.window
            vals.update(nvalid=iron.clamp(pos + 1, hi=W_), nkv=iron.clamp((pos + AT_TOK) // AT_TOK, hi=W_ // AT_TOK),
                        kfirst=iron.clamp(pos * KVR - (W_ - 1) * KVR, lo=0))
        else:
            vals.update(nvalid=pos + 1, nkv=(pos + AT_TOK) // AT_TOK, kfirst=pos * 0)
        vals["nkv1"] = vals["nkv"] - 1
        aa = m.add((K_AA, 0, 0, 0), a=(A(ap), None, 0), b=(Y(gq), None, 0), c=self.ls_one if L.sliding else self.ls_full,
                   so=6528, go=3072, an=COLS * (AT_R * AT_D + SLACK))
        go = m.add((K_G, 0, L.o_rows // (COLS * CORES * MT), (AT_R * AT_D * COLS) // KT), W=L.wo,
                   a=(A(aa), (AT_R * AT_D + SLACK, 0, 0), 0), yn=L.o_rows)
        starts = c.starts_block(v)
        cva = m.add((K_CV, 0 if starts else F_RES, 0, 1), a=(Y(go), None, 0), b=L.taps_a,
                    **({} if starts else {"c": h}), z=0, yn=WD)
        # the mlp's input
        # a run that starts a block: its input (a block state row: its own, or at a pass's start
        # the loop's input) the mlp's attention residual's state too
        if starts:
            p_ = c.pass_of(v)
            hrow = BROW[6] if (p_ > 0 and v == c.pass_start(p_)) else BROW[v]
            assert h == (ZBLK, WIDE, hrow), (v, h)
        mrows = rows + ([hrow] if starts else [])
        if msgs is None:
            f = self.ar(m, mrows, (Y(cva), WIDE, 0), L.mq, 1, L.norm_m)
        else:
            a = self.ar(m, mrows, (Y(cva), WIDE, 0), L.mq, 1)
            f = self.gated(m, 1, False, (Y(a), WIDE, 0), (Y(msgs), WIDE, 3), L.gm1, L.gm2, L.norm_m)
        # the routing: the next command's words
        rr = m.add((K_R, 0, 1, RK // RKT), W=L.router, a=(Y(f), WIDE, 0), yn=COLS * EXPERTS * 2)
        t = m.add((K_T, 0, 0, 0), b=self.rr[v].program, a=(Y(rr), None, 0), an=CORES * T_OUT)
        m.add((K_T2, 0, 0, 0), a=(A(t), None, 0), imat=self.img_first(v + 1))
        return dict(f=f, residual=cva)

    def img_first(self, k: int) -> int:
        """Command k's first routed scratchpad word (its position words before them: IRON's
        order; program_rows checks it)."""
        return 3 if k == self.ink.runs() else 10

    def final(self, m: Cmd, h):
        c = self.ink
        rows = [BROW[u] for u in c.blocks_of(c.runs())]
        o = self.ar(m, rows, h, self.out_q, 1, self.norm_o)
        return m.add((K_G, 0, self.head_rows // (COLS * CORES * MT), D // KT), W=self.head, a=(Y(o), WIDE, 0),
                     yn=self.head_rows)

    def moe_body(self, values, **standard):
        c = self.ink
        self.ids = {v: [values[f"e{v}_{i}"] for i in range(TOP)] for v in range(c.runs())}
        from iron.lm.causal import CausalLM

        return CausalLM.body(self, None, **standard)

    def program_rows(self, kernels) -> list:
        """Each run's routing program (T's): the slots of the scratchpad words of the command that
        reads its experts' offsets (the next command), from the manifest."""
        images = dict(self._fed)
        fed = []
        c = self.ink
        for v in sorted(images):
            found = [(k, kern["parameters"]) for k, kern in enumerate(kernels)
                     if any((p.get("form") or {}).get("value", "").startswith(f"e{v}_") for p in kern["parameters"])]
            if len(found) != 1:
                raise SystemExit(f"run {v}: {len(found)} commands read its experts' offsets")
            k, words = found[0]
            slots = []
            routed = 0
            first = min(p["index"] for p in words if (p.get("form") or {}).get("value", "").startswith(f"e{v}_"))
            if first != self.img_first(k):
                raise SystemExit(f"run {v}: command {k}'s routed words from {first}, not {self.img_first(k)} (img_first)")
            for p in sorted(words, key=lambda p: p["index"]):
                f = p.get("form")
                if not f or not f["value"].startswith(f"e{v}_"):
                    continue
                plain = (f["down"], f["mul"], f["add"], f["post"], f["lo"], f["hi"], f["mod"]) == (0, 1, 0, 0, None, None, None)
                if not plain or p["index"] - first >= S.ROUTE_SLOTS:
                    raise SystemExit(f"run {v}: {p['name']} at {p['index']} is {f}, not id * scale + bias")
                while len(slots) < p["index"] - first:
                    slots.append((-1, 0, 0, 0))
                slots.append((int(f["value"].split("_")[1]), f["scale"], f["bias"], 2 if p["kind"] == "core" else 0))
                routed += 1
            if routed != len(slots):
                raise SystemExit(f"run {v}: the routed words are not the first of command {k}'s scratchpad")
            prog = S.route_program(self.wl[c.weight_layer(v)]._bias, slots)
            np.asarray(self.rr[v].program)[:] = prog
            fed.append(dict(command=k, buffer=images[v], words=len(slots), first=first))
        return fed


def bonsaiai_arguments(ap, name: str) -> None:
    pass


def bonsaiai_model(a, name: str):
    if name != "Inkling2":
        raise SystemExit(f"{__name__} makes Inkling2, not {name}")
    return Inkling2


# --- a measurement: one command of the step alone ------------------------------------------------


def _profile(argv=None) -> int:
    """One command (run v's) of the decode step as a graph of its own, its phases cut to the first
    n (BONSAIAI_INKSTEP_PHASES): irongraph times it."""
    import argparse
    import json as _json
    import os

    from iron import Scratchpad
    from iron_graph import bind_device, export_graph

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--run", type=int, default=7)
    ap.add_argument("--rows", type=int, default=2048)
    a = ap.parse_args(argv)
    bind_device("npu2", 8)
    c = ref.Config(_json.loads((Path(a.checkpoint) / "config.json").read_text()))
    ck = ref.Checkpoint(a.checkpoint)
    v = a.run
    md = object.__new__(Inkling2)
    md.ink = c
    md.config = type("C", (), dict(max_seq_len=a.rows))()
    ls = sorted({c.weight_layer(v), c.weight_layer(v - 1)})
    wl = {l: RLayer(c, ck, l) for l in ls}
    md.wl = type("W", (), dict(__getitem__=lambda self, l: wl[l]))()
    rr = {u: RRun(a.rows, wl[c.weight_layer(u)]._bias) for u in (v - 1, v)}
    md.rr = type("R", (), dict(__getitem__=lambda self, u: rr[u]))()
    md.ls_full = iron.param(bf(np.ones((a.rows, 16))))
    md.ls_one = md.ls_full
    md.step_op = S.step_operator(float(c.gate_cap), float(c.up_cap), float(c.route_scale), float(c.eps))
    md.caller = S.Caller(md.step_op)
    nph = int(os.environ.get("BONSAIAI_INKSTEP_PHASES", "99"))
    f_in = iron.param(bf(np.zeros((1, WD))))
    rwo = iron.param(bf(np.zeros(S.WV + S.RWO_PAD)))

    class Graph(iron.Graph):
        def __init__(self):
            self.blocks = iron.state((NB, WD))
            md.blocks = self.blocks

        def body(self, x, *, p: Scratchpad[np.int32], e0: Scratchpad[np.int32]):
            md.ids = {v - 1: [e0 + i for i in range(TOP)]}
            m = Cmd()
            pos = p
            vals = dict(zat=pos * WD, zfirst=iron.clamp(pos * WD - 3 * WD, lo=0), nprev=iron.clamp(pos, hi=3))
            prev = dict(f=f_in, residual=x, rwo=rwo)
            h = md.experts_and_conv(m, v, prev, vals)
            vals.update(kvat=pos * KVR, cfirst=iron.clamp(pos * KVR - 3 * KVR, lo=0), lsat=pos * 16)
            md.layer(m, v, h, vals, pos)
            dz = md.caller.dz
            r = md.caller(m.ph[:nph], vals, z=[rr[v].conva, rr[v - 1].convm, self.blocks, dz],
                          za=[rr[v].kv, rr[v].ckv])
            return r["Y"][0]

    gr = Graph()
    cg = gr.compile(x=(1, WD))
    export_graph(cg, a.out, "inkcmd", dict(run=v))
    print(f"{a.out}: run {v}'s command, {nph} phases")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "profile":
    sys.exit(_profile(sys.argv[2:]))
