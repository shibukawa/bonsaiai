"""Inkling 2's decode step as the phases of one array (InkStep), configured once.

An operator of its own is configured again every time it follows another one: a 32-core GEMV of
Inkling's about 0.5 ms (iron_inkling2_ops's measurement: the same GEMV again in a row 0.2 ms, 8.3 MB
at 45 GB/s). iron_inkling2.py's decode step was about 19 operators a layer run, most of a token's
255 ms their configuring. So, as iron_gptoss_layer.py's GptOssStep, the operators become phases of
one core program on 8 columns x 4 cores (kernels/inkling2_step.cc), a step a run of phases.

The step's operands are slots: a phase i reads the weights W<i> (blocks of ST_B bytes, rows a
column), x from XA<i> (and XB<i>: a gated projection's gate, the experts' routing weights, the
routing's program) and writes Y<i>; a step of fewer phases passes small stand-ins for the slots it
leaves. A slot's sizes are parameters of the step, not of the array: every step is one design.

    python tools/amd/iron_inkling2_step.py check CHECKPOINT OUT   # a step of the phases on layer 0
    go run ./tools/amd/irongraph OUT
"""

import argparse
import functools
import os
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inkling2_ref as ref  # noqa: E402
import iron_inkling2_ops as ops  # noqa: E402

CORES, COLS = 4, 8
MT = 32
B = 7680  # a weight block's bytes (every form padded to it)
XO = 8192  # x's object (bf16)
KT = 384  # I4's and NV's in-features a block (Q8's 192)
KQ = KT // 2
SLOTS = 6  # phases a step at most
RKT, RK = 96, 288  # R: in-features a block, a column's
EXPERTS, TOP, WV = 128, 8, 16
PROG_AT = 2048  # T: the program's place in x's object
ROUTE_SLOTS = 32  # the next command's scratchpad words the routing writes
K_G, K_E1, K_E2, K_R, K_T = 1, 2, 3, 4, 5
F_GATED, F_Q8 = 1, 2


def desc(kind: int, flags: int = 0, groups: int = 0, kbs: int = 0) -> int:
    return kind | (flags << 4) | (groups << 8) | (kbs << 20)


# --- tables -----------------------------------------------------------------------------------


def pad_blocks(b) -> np.ndarray:
    """Blocks (..., bytes) padded to B bytes."""
    b = np.asarray(b, np.uint8)
    if b.shape[-1] == B:
        return b
    out = np.zeros(b.shape[:-1] + (B,), np.uint8)
    out[..., : b.shape[-1]] = b
    return out


def g_rows(N: int) -> int:
    return -(-N // (COLS * CORES * MT)) * (COLS * CORES * MT)


def g_table(w) -> np.ndarray:
    """A projection (N, K) float32 as G's table: I4 blocks (ops.quant_i4), the rows padded to
    g_rows, by column, by group of 4 out-blocks, by k-block, by core."""
    return ops.gemv_table(w, "i4", KT, CORES)


def g_weight(table, N: int, K: int) -> np.ndarray:
    return ops.gemv_untable(table, g_rows(N), K, "i4", KT, CORES)[:N]


def router_table(w) -> np.ndarray:
    """The router (128, 2304) float32 as R's table: by column (its 288 in-features), by core (its
    32 experts), by block of 96 in-features [in-feature][expert] bf16, padded to B."""
    w = np.asarray(w, np.float32).reshape(CORES, MT, COLS, RK // RKT, RKT)  # (core, e, col, kb, k)
    t = w.transpose(2, 0, 3, 4, 1).astype(bfloat16)  # (col, core, kb, k, e)
    return pad_blocks(np.ascontiguousarray(t).reshape(COLS * CORES * (RK // RKT), -1).view(np.uint8))


def router_weight(table) -> np.ndarray:
    t = np.asarray(table, np.uint8)[:, : RKT * MT * 2].copy().view(bfloat16).astype(np.float32)
    return t.reshape(COLS, CORES, RK // RKT, RKT, MT).transpose(1, 4, 0, 2, 3).reshape(EXPERTS, COLS * RK)


def expert_tables(ck, l: int, inter: int, hidden: int):
    """Weight layer l's experts as E1's and E2's tables (ops.layer_tables' order, every block
    padded to B: Q8's in blocks of KQ in-features)."""
    p = ref.layer_prefix(l) + "mlp.experts."
    q8 = ck.dtype(p + "w13_values") == "I8"
    if not q8:
        gu, dn, _ = ops.layer_tables(ck, l, inter, hidden)
        return gu, dn, False
    v13, s13, v2, s2 = (ck.raw(p + n) for n in ("w13_values", "w13_scales", "w2_values", "w2_scales"))
    gus, dns = [], []
    for e in range(v13.shape[0]):
        a = np.asarray(v13[e]).reshape(2 * inter, hidden)
        sa = np.asarray(s13[e]).reshape(2 * inter, -1)
        gate, up = ops.pack_q8(a[0::2], sa[0::2], KQ), ops.pack_q8(a[1::2], sa[1::2], KQ)
        dn = ops.pack_q8(np.asarray(v2[e]).reshape(hidden, inter), np.asarray(s2[e]).reshape(hidden, -1), KQ)
        gus.append(pad_blocks(ops.gu_blocks(gate, up)))
        dns.append(pad_blocks(ops.dn_blocks(dn)))
    return np.concatenate(gus), np.concatenate(dns), True


def expert_unblock(table_e, q8: bool, kbs: int, gu: bool):
    """An expert's table (blocks, B) back to its weights: gate and up (gu), else down."""
    kt = KQ if q8 else KT
    nb = ops.ex_block_bytes(q8, kt)
    t = np.asarray(table_e, np.uint8)[:, :nb]
    if gu:
        g, u = ops.gu_unblocks(t, kbs)
        return ops.unpack(g, q8, kt), ops.unpack(u, q8, kt)
    return ops.unpack(ops.dn_unblocks(t, kbs), q8, kt)


# --- the operator -----------------------------------------------------------------------------


@functools.cache
def step_operator(gcap: float = 4.0, ucap: float = 25.0, scale: float = 8.0):
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, widths, tunable
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp

    blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    y_t = np.ndarray[(MT,), np.dtype[bfloat16]]
    st_t = np.ndarray[(2048,), np.dtype[np.float32]]
    cnt_t = np.ndarray[(12,), np.dtype[np.int32]]

    def kernels(col: int, core: int):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        route = (col, core) == (0, CORES - 1)
        tag = "route" if route else "base"
        flags = [f"-DST_KT={KT}", f"-DST_GCAP={float(gcap)!r}f", f"-DST_UCAP={float(ucap)!r}f",
                 f"-DST_SCALE={float(scale)!r}f", f"-DST_TAG={tag}"] + (["-DST_ROUTE=1"] if route else [])
        common = dict(source_file=str(here / "inkling2_step.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                      compile_flags=flags, object_file_name=f"inkling2_step_{tag}_{abs(hash((gcap, ucap, scale))) % 10**8}.o")
        f = lambda name, args: ExternalFunction(f"{tag}_{name}", arg_types=args, **common)  # noqa: E731
        i32 = np.int32
        return [f("st_plan", [cnt_t, i32] + [i32] * SLOTS), f("st_begin", [x_t, st_t, cnt_t]),
                f("st_block", [blk_t, x_t, st_t, cnt_t, i32, i32]), f("st_emit", [st_t, x_t, cnt_t, i32, i32, y_t]),
                f("st_xblock", [x_t, st_t, cnt_t, i32]), f("st_tail", [st_t, cnt_t, i32, y_t])]

    ns = {"__module__": __name__, "aiecc_flags": ("--reclaim-runtime-bds",)}
    ann = {}
    cols = ns["num_aie_columns"] = tunable(domain=widths)
    ann["num_aie_columns"] = int
    ns["kinds"] = param(default=(0,) * SLOTS, repr=True)  # the step's phases' words (not the array's)
    ann["kinds"] = tuple
    for i in range(SLOTS):
        for nm in (f"wr{i}", f"xa{i}", f"xb{i}", f"yn{i}"):
            ns[nm] = param(default=16)
            ann[nm] = int
        ns[f"src{i}"] = param(default=-1)  # x from this step's Y<src> (a phase before), not XA<i>
        ann[f"src{i}"] = int
    for i in range(SLOTS):
        ns[f"W{i}"] = In(ns[f"wr{i}"], B, dtype=np.uint8, obj_shape=(CORES, B), per=(cols,))
        ns[f"XA{i}"] = In(ns[f"xa{i}"], obj_shape=(XO,), per=(cols,), replicate=True)
        ns[f"XB{i}"] = In(ns[f"xb{i}"], obj_shape=(XO,), per=(cols,), replicate=True)
    for i in range(SLOTS):
        ns[f"Y{i}"] = Out(ns[f"yn{i}"], obj_shape=(CORES * MT,), per=(cols,))
    ns["image"] = Out(ROUTE_SLOTS, dtype=np.int32, obj_shape=(CORES * MT,), per=(cols,))
    ns["rwo"] = Out(MT, obj_shape=(CORES * MT,), per=(cols,))
    ns["junk"] = Out(CORES * MT, obj_shape=(CORES * MT,), per=(cols,))
    for nm in [f"e{i}" for i in range(COLS)] + [f"d{i}" for i in range(COLS)]:
        ns[nm] = per_call(derive=lambda op: 0)
    ns["n_ph"] = per_call(derive=lambda op: sum(1 for k in op.kinds if k))
    for i in range(SLOTS):
        ns[f"k{i}"] = per_call(derive=lambda op, i=i: op.kinds[i])
    ns["__annotations__"] = ann

    def resolve(self, dev):
        return self.replace(num_aie_columns=COLS)

    def build(self) -> Built:
        n = COLS
        w3 = [ObjectFifo(self.W0.obj_type, depth=2) for _ in range(n)]
        w1 = [f.cons().split([B * c for c in range(CORES)], obj_types=[blk_t] * CORES, depths=[2] * CORES,
                             tile=AnyMemTile) for f in w3]
        x3 = [ObjectFifo(x_t, depth=1) for _ in range(n)]
        x1 = [f.cons().forward(obj_type=x_t, tile=AnyMemTile) for f in x3]
        y3 = [ObjectFifo(self.Y0.obj_type, depth=2) for _ in range(n)]
        y1 = [f.prod().join([MT * c for c in range(CORES)], obj_types=[y_t] * CORES, depths=[1] * CORES,
                            tile=AnyMemTile) for f in y3]

        def i32(v):
            return index.casts(T.i32(), v)

        words = [self.n_ph] + [getattr(self, f"k{i}") for i in range(SLOTS)]

        def core(w_f, x_f, y_f, rtp, st, cnt, plan, begin, block, emit, xblock, tail):
            wd = rtp.read()
            for ph in range_(wd[self.n_ph]):
                # the phase's word chosen by the kernel from the step's six
                plan(cnt, i32(ph), *(wd[getattr(self, f"k{i}")] for i in range(SLOTS)))
                for _ in range_(cnt[8]):
                    x = x_f.acquire(1)
                    begin(x, st, cnt)
                    for o in range_(cnt[1]):
                        for b in range_(cnt[2]):
                            blk = w_f.acquire(1)
                            block(blk, x, st, cnt, i32(o), i32(b))
                            w_f.release(1)
                        for q in range_(cnt[3]):
                            y = y_f.acquire(1)
                            emit(st, x, cnt, i32(o), i32(q), y)
                            y_f.release(1)
                    x_f.release(1)
                    for b in range_(cnt[4]):
                        xb = x_f.acquire(1)
                        xblock(xb, st, cnt, i32(b))
                        x_f.release(1)
                    for q in range_(cnt[5]):
                        y = y_f.acquire(1)
                        tail(st, cnt, i32(q), y)
                        y_f.release(1)

        workers, rtps = [], []
        for i in range(n):
            for j in range(CORES):
                rtp = Rtp(words)
                rtps.append(rtp)
                place = Buffer(initial_value=np.array([0] * 6 + [i, j] + [0] * 4, np.int32))
                workers.append(Worker(core, [w1[i][j].cons(), x1[i].cons(), y1[i][j].prod(), rtp, Buffer(st_t), place,
                                             *kernels(i, j)]))
        for k in range(SLOTS):
            getattr(self, f"W{k}").bind([f.prod() for f in w3])
            getattr(self, f"XA{k}").bind([f.prod() for f in x3])
            getattr(self, f"XB{k}").bind([f.prod() for f in x3])
            getattr(self, f"Y{k}").bind([f.cons() for f in y3])
        for nm in ("image", "rwo", "junk"):
            getattr(self, nm).bind([f.cons() for f in y3])
        return Built(workers, rtps)

    def value(op, name):
        v = op.value(name)
        return v if v.per_call else None

    def x_pad(op, xa, lane, at, count):
        """x's object's rest after count values: from xa again (unread)."""
        rest = XO - count
        while rest > 0:
            take = min(rest, 1024)
            xa.fill(TAP((xa_len(op, xa),), 0, [take], [1]), lane=lane, managed=False)
            rest -= take

    def xa_len(op, operand):
        return int(np.prod(operand.shape))

    def fill_x(op, i, at, count, lane):
        """count of phase i's x from at: XA<i>, or this step's Y<src<i>>."""
        XA = getattr(op, f"XA{i}")
        src = getattr(op, f"src{i}")
        if src < 0:
            XA.fill(TAP((xa_len(op, XA),), at, [count], [1]), lane=lane, managed=False)
        else:
            Ys = getattr(op, f"Y{src}")
            XA.fill(TAP((xa_len(op, Ys),), at, [count], [1]), lane=lane, source=Ys, managed=False)

    def sequence(self, rt):
        for i, w in enumerate(self.kinds):
            if not w:
                continue
            kind, flags, groups, kbs = w & 15, (w >> 4) & 15, (w >> 8) & 4095, (w >> 20) & 255
            W, XA, XB, Y = (getattr(self, f"{p}{i}") for p in ("W", "XA", "XB", "Y"))
            total = int(np.prod(W.shape))
            if kind == K_G:
                k = kbs * KT
                N = groups * CORES * MT * COLS
                run = groups * CORES * kbs  # a column's blocks
                drains = [Y.drain(TAP((xa_len(self, Y),), c * N // COLS, [N // COLS], [1]), lane=c, wait=True,
                                  managed=False) for c in range(COLS)]
                for c in range(COLS):
                    fill_x(self, i, 0, k, c)
                    used = k
                    if flags & F_GATED:
                        XB.fill(TAP((xa_len(self, XB),), 0, [k], [1]), lane=c, managed=False)
                        used += k
                    x_pad(self, XA, c, 0, used)
                for c in range(COLS):
                    W.fill(TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
                for d in drains:
                    d.await_()
            elif kind in (K_E1, K_E2):
                gu = kind == K_E1
                inter = groups * CORES * MT  # E1: an expert's intermediates; E2: its out-features
                eb = (2 if gu else 1) * groups * CORES * kbs * B  # an expert's table's bytes
                drains = [Y.drain(TAP((xa_len(self, Y),), c * inter, [inter], [1]), lane=c, wait=True, managed=False)
                          for c in range(COLS)]
                kin = kbs * (KQ if flags & F_Q8 else KT)
                for c in range(COLS):
                    if gu:
                        fill_x(self, i, 0, kin, c)
                        XB.fill(TAP((xa_len(self, XB),), 0, [WV], [1]), lane=c, managed=False)
                        x_pad(self, XA, c, 0, kin + WV)
                    else:
                        fill_x(self, i, c * kin, kin, c)
                        x_pad(self, XA, c, 0, kin)
                for c in range(COLS):
                    off = value(self, f"{'e' if gu else 'd'}{c}")
                    W.fill(TAP((total,), 0, [eb // B, 2, B // 2], [B, B // 2, 1]), lane=c, offset_parameter=off,
                           managed=False)
                for d in drains:
                    d.await_()
            elif kind == K_R:
                # each column's 2 objects ([core][16 float32] twice) into the partial sums in the
                # experts' order: [column][core][32 float32]
                drains = [Y.drain(TAP((xa_len(self, Y),), c * 2 * CORES * MT, [2, CORES, MT], [MT, 2 * MT, 1]), lane=c,
                                  wait=True, managed=False) for c in range(COLS)]
                for c in range(COLS):
                    fill_x(self, i, 0, COLS * RK, c)
                    x_pad(self, XA, c, 0, COLS * RK)
                for c in range(COLS):
                    run = CORES * (RK // RKT)
                    W.fill(TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
                for d in drains:
                    d.await_()
            elif kind == K_T:
                # column 0: the partial sums (2048 bf16 places), the program as bf16; out three
                # objects of its 4 cores, the last core's part the words (twice 16) and the weights
                lead = (CORES - 1) * MT
                ds = []
                for q in range(3):
                    ds.append(self.junk.drain(TAP((CORES * MT,), 0, [lead], [1]), lane=0, wait=True, managed=False))
                    if q < 2:
                        ds.append(self.image.drain(TAP((ROUTE_SLOTS,), 16 * q, [16], [1]), lane=0, wait=True, managed=False))
                    else:
                        ds.append(self.rwo.drain(TAP((MT,), 0, [MT], [1]), lane=0, wait=True, managed=False))
                fill_x(self, i, 0, PROG_AT, 0)
                XB.fill(TAP((xa_len(self, XB),), 0, [xa_len(self, XB)], [1]), lane=0, managed=False)
                x_pad(self, XA, 0, 0, PROG_AT + xa_len(self, XB))
                for d in ds:
                    d.await_()

    def ops_(self) -> int:
        return 1

    def tolerance(self):
        return Tolerance.relative(0.03, 1e-2, note="int8 x quantized by 16, bf16 parts")

    ns.update(resolve=resolve, build=build, sequence=sequence, ops=ops_, tolerance=tolerance)
    return type("InkStep", (Operator,), ns)


# --- a check ------------------------------------------------------------------------------------


def _check(a) -> int:
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    ck = ref.Checkpoint(a.checkpoint)
    l, d, I = a.layer, 2304, 1152
    P = ref.layer_prefix(l)
    A = P + "attn."
    wq = np.concatenate([ck.get(A + "wq_du.weight"), ck.get(A + "gate_attn.weight")])  # 6144 rows
    Wq = iron.param(g_table(wq))
    Rt = iron.param(router_table(ck.get(P + "mlp.gate.weight")))
    gu, dn, q8 = expert_tables(ck, l, I, d)
    E = gu.shape[0] // EXPERTS
    gu, dn = gu[: a.experts * E], dn[: a.experts * (dn.shape[0] // EXPERTS)]
    Wg, Wd = iron.param(gu), iron.param(dn)
    bias = ck.get(P + "mlp.gate.bias").astype(np.float32)
    prog = np.zeros(4 * ROUTE_SLOTS + EXPERTS // 2, np.int32)
    prog[: 4 * ROUTE_SLOTS : 4] = -1
    for s_ in range(8):  # words 0..7 the chosen experts' ids (scale 1)
        prog[4 * s_ : 4 * s_ + 4] = (s_, 1, 0, 0)
    prog[4 * ROUTE_SLOTS :] = bias.astype(bfloat16).view(np.int32)
    Prog = iron.param(prog.view(bfloat16))
    St = step_operator()
    kq, kbs_e = (KQ, d // KQ) if q8 else (KT, d // KT)
    kbs_d = I // (KQ if q8 else KT)
    gub, dnb = gu.shape[0] // a.experts * B, dn.shape[0] // a.experts * B
    dummy_w = iron.param(np.zeros((16, B), np.uint8))
    dummy_x = iron.param(np.zeros(16, bfloat16))

    def call(phases, values):
        """phases: (kind, flags, groups, kbs, W, XA, XB, yn, src) a slot."""
        args, kw = [], dict(kinds=tuple(desc(*p[:4]) for p in phases) + (0,) * (SLOTS - len(phases)))
        for i in range(SLOTS):
            p = phases[i] if i < len(phases) else None
            Wi, XAi, XBi = (p[4], p[5], p[6]) if p else (dummy_w, dummy_x, dummy_x)
            args += [Wi, XAi, XBi]
            kw.update({f"wr{i}": Wi.shape[0], f"xa{i}": int(np.prod(XAi.shape)), f"xb{i}": int(np.prod(XBi.shape)),
                       f"yn{i}": p[7] if p else 16, f"src{i}": p[8] if p else -1})
        return St.step(*args, **kw, **values)

    class Graph(iron.Graph):
        def body(self, x, *, x0: Scratchpad[np.int32], x1: Scratchpad[np.int32], x2: Scratchpad[np.int32],
                 x3: Scratchpad[np.int32], x4: Scratchpad[np.int32], x5: Scratchpad[np.int32],
                 x6: Scratchpad[np.int32], x7: Scratchpad[np.int32]):
            ids = [x0, x1, x2, x3, x4, x5, x6, x7]
            gq = g_rows(6144) // (COLS * CORES * MT)
            bench = os.environ.get("BONSAIAI_INKSTEP_BENCH", "")
            if bench:  # a measurement: the phase alone, reps steps in a row
                reps = int(os.environ.get("BONSAIAI_INKSTEP_REPS", "1"))
                ev = {**{f"e{c}": ids[c] * gub for c in range(COLS)}, **{f"d{c}": ids[c] * dnb for c in range(COLS)}}
                for _ in range(reps):
                    if bench == "G":
                        o = call([(K_G, 0, gq, d // KT, Wq, x, dummy_x, g_rows(6144), -1)], {})
                    elif bench == "E1":
                        o = call([(K_E1, F_Q8 if q8 else 0, I // MT // CORES, kbs_e, Wg, x, x, TOP * I, -1)], ev)
                    else:
                        o = call([(K_E2, F_Q8 if q8 else 0, d // MT // CORES, kbs_d, Wd, x, dummy_x, TOP * d, -1)], ev)
                return o[0]
            outs = call([(K_G, 0, gq, d // KT, Wq, x, dummy_x, g_rows(6144), -1),
                         (K_R, 0, 1, RK // RKT, Rt, x, dummy_x, COLS * EXPERTS * 2, -1),
                         (K_T, 0, 0, 0, dummy_w, dummy_x, Prog, 16, 1)], {})
            yq, ypart, image, rwo = outs[0], outs[1], outs[SLOTS], outs[SLOTS + 1]
            o2 = call([(K_E1, F_Q8 if q8 else 0, I // MT // CORES, kbs_e, Wg, x, rwo, TOP * I, -1),
                       (K_E2, F_Q8 if q8 else 0, d // MT // CORES, kbs_d, Wd, dummy_x, dummy_x, TOP * d, 0)],
                      {**{f"e{c}": ids[c] * gub for c in range(COLS)}, **{f"d{c}": ids[c] * dnb for c in range(COLS)}})
            return yq, image, rwo, o2[0], o2[1]

        def reference(self, x, **ids):
            xs = f32(x)
            yq = g_weight(np.asarray(Wq), 6144, d) @ xs
            rw = router_weight(np.asarray(Rt))
            logits = rw @ xs
            chosen, w = ref.route(logits, bias.astype(np.float64), TOP, 8.0)
            img = np.zeros(ROUTE_SLOTS, np.int32)
            img[:8] = chosen
            wv = np.zeros(MT, np.float32)
            wv[:TOP] = w
            pick = [ids[f"x{c}"] for c in range(COLS)]
            acts = []
            for c, e in enumerate(pick):
                g_, u_ = expert_unblock(np.asarray(Wg)[e * (gub // B) : (e + 1) * (gub // B)], q8, kbs_e, True)
                acts.append(ref.softcap_swiglu(g_ @ xs, u_ @ xs, 4.0, 25.0) * f32(bf(wv))[c])
            act = bf(np.concatenate(acts))
            parts = []
            for c, e in enumerate(pick):
                dw = expert_unblock(np.asarray(Wd)[e * (dnb // B) : (e + 1) * (dnb // B)], q8, kbs_d, False)
                parts.append(dw @ f32(act).reshape(TOP, I)[c])
            yqp = np.zeros(g_rows(6144), np.float32)
            yqp[:6144] = yq
            return bf(yqp), img, bf(wv), act, bf(np.concatenate(parts))

    gr = Graph()
    cg = gr.compile(x=(TOP * I if os.environ.get("BONSAIAI_INKSTEP_BENCH") == "E2" else d,))
    m = export_graph(cg, a.out, "inkstep", dict(layer=l))
    print(cg.plan.report("inkstep"))
    if os.environ.get("BONSAIAI_INKSTEP_BENCH"):  # the inputs alone: irongraph -check=false
        import json

        dd = a.out / "check"
        dd.mkdir(exist_ok=True)
        n = TOP * I if os.environ.get("BONSAIAI_INKSTEP_BENCH") == "E2" else d
        bf(np.random.default_rng(3).standard_normal(n)).tofile(dd / "in_x.bin")
        (dd / "values.json").write_text(json.dumps({f"x{c}": c for c in range(COLS)}) + "\n")
        print(f"{a.out}: a measurement (no check)")
        return 0
    rng = np.random.default_rng(3)
    x = bf(rng.standard_normal(d))
    picks = [int(v) for v in rng.choice(a.experts, TOP, replace=False)]
    write_check(gr, m, a.out, dict(x=x), {f"x{c}": picks[c] for c in range(COLS)})
    print(f"{a.out}: InkStep (G, R, T; E1, E2) on layer {l}, experts {picks}")
    return 0


def f32(x):
    return np.asarray(x, np.float32)


def bf(x):
    return np.asarray(x, np.float32).astype(bfloat16)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("checkpoint")
    c.add_argument("out", type=Path)
    c.add_argument("--layer", type=int, default=0)
    c.add_argument("--experts", type=int, default=16)
    a = ap.parse_args(argv)
    return _check(a)


if __name__ == "__main__":
    sys.exit(main())
