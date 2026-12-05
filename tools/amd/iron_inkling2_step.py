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
SLOTS = 10  # phases a step at most
ZSLOTS = 4  # caches a step writes at per-call places (InOut): a CV phase's
YO = 8  # a core's object out (bf16)
D, CW, CS = 2304, 288, 72  # a row's channels, a column's, a core's (the row phases)
PART = 64  # AR1: a core's partial sums (bf16 places)
TAPS = 4
RKT, RK = 96, 288  # R: in-features a block, a column's
EXPERTS, TOP, WV = 128, 8, 16
PROG_AT = 2048  # T: the program's place in x's object
ROUTE_SLOTS = 32  # the next command's scratchpad words the routing writes
K_G, K_E1, K_E2, K_R, K_T, K_CV, K_AR1, K_AR2, K_AR3 = 1, 2, 3, 4, 5, 6, 7, 8, 9
F_GATED, F_Q8, F_RES, F_NORM = 1, 2, 4, 8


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
def step_operator(gcap: float = 4.0, ucap: float = 25.0, scale: float = 8.0, eps: float = 1e-6):
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, InOut, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, widths, tunable
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp

    blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    y_t = np.ndarray[(YO,), np.dtype[bfloat16]]
    st_t = np.ndarray[(2048,), np.dtype[np.float32]]
    cnt_t = np.ndarray[(16,), np.dtype[np.int32]]

    def kernels(col: int, core: int):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        route = (col, core) == (0, CORES - 1)
        tag = "route" if route else "base"
        flags = [f"-DST_KT={KT}", f"-DST_GCAP={float(gcap)!r}f", f"-DST_UCAP={float(ucap)!r}f",
                 f"-DST_SCALE={float(scale)!r}f", f"-DST_EPS={float(eps)!r}f", f"-DST_TAG={tag}"] + \
            (["-DST_ROUTE=1"] if route else [])
        common = dict(source_file=str(here / "inkling2_step.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                      compile_flags=flags, object_file_name=f"inkling2_step_{tag}_{abs(hash((gcap, ucap, scale, eps))) % 10**8}.o")
        f = lambda name, args: ExternalFunction(f"{tag}_{name}", arg_types=args, **common)  # noqa: E731
        i32 = np.int32
        return [f("st_plan", [cnt_t, i32] + [i32] * (SLOTS + 1)), f("st_begin", [x_t, st_t, cnt_t]),
                f("st_block", [blk_t, x_t, st_t, cnt_t, i32, i32]), f("st_emit", [st_t, x_t, cnt_t, i32, i32, y_t]),
                f("st_xblock", [x_t, st_t, cnt_t, i32]), f("st_tail", [st_t, cnt_t, i32, y_t])]

    ns = {"__module__": __name__, "aiecc_flags": ("--reclaim-runtime-bds",)}
    ann = {}

    def P(name, **kw):
        ns[name] = param(**kw)
        ann[name] = type(kw.get("default", 0))
        return ns[name]

    cols = ns["num_aie_columns"] = tunable(domain=widths)
    ann["num_aie_columns"] = int
    P("kinds", default=(0,) * SLOTS)  # the step's phases' words (not the array's)
    for i in range(SLOTS):
        for nm in ("wr", "xa", "xb", "xc", "xd", "yn", "ybn"):
            P(f"{nm}{i}", default=16)
        for nm in ("sa", "sb", "sc", "sd"):  # an input from this step's out: 2 j (Y<j>), 2 j + 1 (YB<j>)
            P(f"{nm}{i}", default=-1)
        P(f"z{i}", default=0)  # CV: the cache slot
    for k in range(ZSLOTS):
        P(f"zr{k}", default=16)
    for i in range(SLOTS):
        ns[f"W{i}"] = In(ns[f"wr{i}"], B, dtype=np.uint8, obj_shape=(CORES, B), per=(cols,))
        for x in "abcd":
            ns[f"X{x.upper()}{i}"] = In(ns[f"x{x}{i}"], obj_shape=(XO,), per=(cols,), replicate=True)
    for k in range(ZSLOTS):
        ns[f"Z{k}"] = InOut(ns[f"zr{k}"], obj_shape=(CORES * YO,), per=(cols,))
    for i in range(SLOTS):
        ns[f"Y{i}"] = Out(ns[f"yn{i}"], obj_shape=(CORES * YO,), per=(cols,))
        ns[f"YB{i}"] = Out(ns[f"ybn{i}"], obj_shape=(CORES * YO,), per=(cols,))
    ns["image"] = Out(ROUTE_SLOTS, dtype=np.int32, obj_shape=(CORES * YO,), per=(cols,))
    ns["rwo"] = Out(WV, obj_shape=(CORES * YO,), per=(cols,))
    ns["junk"] = Out(CORES * YO, obj_shape=(CORES * YO,), per=(cols,))
    for nm in [f"e{i}" for i in range(COLS)] + [f"d{i}" for i in range(COLS)] + \
            [f"zat{k}" for k in range(ZSLOTS)] + [f"zfirst{k}" for k in range(ZSLOTS)]:
        ns[nm] = per_call(derive=lambda op: 0)
    ns["nprev"] = per_call(derive=lambda op: 0)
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
        y1 = [f.prod().join([YO * c for c in range(CORES)], obj_types=[y_t] * CORES, depths=[2] * CORES,
                            tile=AnyMemTile) for f in y3]

        def i32(v):
            return index.casts(T.i32(), v)

        words = [self.n_ph, self.nprev] + [getattr(self, f"k{i}") for i in range(SLOTS)]

        def core(w_f, x_f, y_f, rtp, st, cnt, plan, begin, block, emit, xblock, tail):
            wd = rtp.read()
            for ph in range_(wd[self.n_ph]):
                plan(cnt, i32(ph), *(wd[getattr(self, f"k{i}")] for i in range(SLOTS)), wd[self.nprev])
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
                place = Buffer(initial_value=np.array([0] * 6 + [i, j] + [0] * 8, np.int32))
                workers.append(Worker(core, [w1[i][j].cons(), x1[i].cons(), y1[i][j].prod(), rtp, Buffer(st_t), place,
                                             *kernels(i, j)]))
        for k in range(SLOTS):
            getattr(self, f"W{k}").bind([f.prod() for f in w3])
            for x in "ABCD":
                getattr(self, f"X{x}{k}").bind([f.prod() for f in x3])
            getattr(self, f"Y{k}").bind([f.cons() for f in y3])
            getattr(self, f"YB{k}").bind([f.cons() for f in y3])
        for k in range(ZSLOTS):
            getattr(self, f"Z{k}").bind([f.cons() for f in y3])
        for nm in ("image", "rwo", "junk"):
            getattr(self, nm).bind([f.cons() for f in y3])
        return Built(workers, rtps)

    def value(op, name):
        v = op.value(name)
        return v if v.per_call else None

    def size(operand):
        return int(np.prod(operand.shape))

    def source(op, i, x):
        """Phase i's input x ("a" .. "d"): (the operand whose lane it goes down, the source
        operand or None)."""
        lane = getattr(op, f"X{x.upper()}{i}")
        s = getattr(op, f"s{x}{i}")
        if s < 0:
            return lane, None
        return lane, getattr(op, f"{'YB' if s % 2 else 'Y'}{s // 2}")

    def fill(op, i, x, c, at, sizes, strides):
        lane, src = source(op, i, x)
        whole = size(src if src is not None else lane)
        lane.fill(TAP((whole,), at, sizes, strides), lane=c, source=src, managed=False)

    def pad(op, i, c, used):
        """x's object's rest after used values: XA's first values again (unread)."""
        rest = XO - used
        lane, src = source(op, i, "a")
        whole = size(src if src is not None else lane)
        while rest > 0:
            take = min(rest, 1024, whole)
            lane.fill(TAP((whole,), 0, [take], [1]), lane=c, source=src, managed=False)
            rest -= take

    def drain_gemv(Y, c, base, groups):
        """A column's out-groups (4 objects of its 4 cores' 8) into rows base + 32 (4 g + core) + 8 q."""
        return Y.drain(TAP((size(Y),), base, [groups, 4, CORES, YO], [CORES * MT, YO, MT, 1]), lane=c, wait=True,
                       managed=False)

    def drain_row(Y, c, base, offset=None):
        """A row phase's 9 objects into the row's channels: column c's 288, its core j's 72 at 72 j."""
        return Y.drain(TAP((size(Y),), base + c * CW, [CS // YO, CORES, YO], [YO, CS, 1]), lane=c, wait=True,
                       offset_parameter=offset, managed=False)

    def sequence(self, rt):
        for i, w in enumerate(self.kinds):
            if not w:
                continue
            kind, flags, groups, kbs = w & 15, (w >> 4) & 15, (w >> 8) & 4095, (w >> 20) & 255
            W, Y, YB = (getattr(self, f"{p}{i}") for p in ("W", "Y", "YB"))
            total = size(W) // 1 if size(W) else 0
            ds = []
            if kind == K_G:
                k = kbs * KT
                N = groups * CORES * MT * COLS
                run = groups * CORES * kbs
                ds = [drain_gemv(Y, c, c * N // COLS, groups) for c in range(COLS)]
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [k], [1])
                    used = k
                    if flags & F_GATED:
                        fill(self, i, "b", c, 0, [k], [1])
                        used += k
                    pad(self, i, c, used)
                for c in range(COLS):
                    W.fill(TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
            elif kind in (K_E1, K_E2):
                gu = kind == K_E1
                rows = groups * CORES * MT
                eb = (2 if gu else 1) * groups * CORES * kbs * B
                ds = [drain_gemv(Y, c, c * rows, groups) for c in range(COLS)]
                kin = kbs * (KQ if flags & F_Q8 else KT)
                for c in range(COLS):
                    if gu:
                        fill(self, i, "a", c, 0, [kin], [1])
                        fill(self, i, "b", c, 0, [WV], [1])
                        pad(self, i, c, kin + WV)
                    else:
                        fill(self, i, "a", c, c * kin, [kin], [1])
                        pad(self, i, c, kin)
                for c in range(COLS):
                    off = value(self, f"{'e' if gu else 'd'}{c}")
                    W.fill(TAP((total,), 0, [eb // B, 2, B // 2], [B, B // 2, 1]), lane=c, offset_parameter=off,
                           managed=False)
            elif kind == K_R:
                ds = [Y.drain(TAP((size(Y),), c * 2 * CORES * MT, [8, CORES, YO], [YO, 2 * MT, 1]), lane=c, wait=True,
                              managed=False) for c in range(COLS)]
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [COLS * RK], [1])
                    pad(self, i, c, COLS * RK)
                for c in range(COLS):
                    run = CORES * (RK // RKT)
                    W.fill(TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
            elif kind == K_T:
                lead = (CORES - 1) * YO
                for q in range(10):
                    ds.append(self.junk.drain(TAP((CORES * YO,), 0, [lead], [1]), lane=0, wait=True, managed=False))
                    if q < 8:
                        ds.append(self.image.drain(TAP((ROUTE_SLOTS,), 4 * q, [4], [1]), lane=0, wait=True, managed=False))
                    else:
                        ds.append(self.rwo.drain(TAP((WV,), 8 * (q - 8), [8], [1]), lane=0, wait=True, managed=False))
                fill(self, i, "a", 0, 0, [PROG_AT], [1])
                lane_b, _ = source(self, i, "b")
                fill(self, i, "b", 0, 0, [size(lane_b)], [1])
                pad(self, i, 0, PROG_AT + size(lane_b))
            elif kind == K_CV:
                Z = getattr(self, f"Z{getattr(self, f'z{i}')}")
                zk = getattr(self, f"z{i}")
                C = D
                ds = [drain_row(Y, c, 0) for c in range(COLS)]
                ds += [drain_row(Z, c, 0, value(self, f"zat{zk}")) for c in range(COLS)]
                for c in range(COLS):
                    fill(self, i, "a", c, c * CW, [kbs, CW], [C, 1])
                    fill(self, i, "b", c, c * CW, [TAPS, CW], [C, 1])
                    lane_a, _ = source(self, i, "a")
                    lane_a.fill(TAP((size(Z),), c * CW, [TAPS - 1, CW], [C, 1]), lane=c, source=Z,
                                offset_parameter=value(self, f"zfirst{zk}"), managed=False)
                    used = (kbs + TAPS + TAPS - 1) * CW
                    if flags & F_RES:
                        fill(self, i, "c", c, c * CW, [CW], [1])
                        used += CW
                    pad(self, i, c, used)
            elif kind == K_AR1:
                ds = [Y.drain(TAP((size(Y),), c * CORES * PART, [8, CORES, YO], [YO, PART, 1]), lane=c, wait=True,
                              managed=False) for c in range(COLS)]
                for c in range(COLS):
                    used = 0
                    if kbs:
                        fill(self, i, "a", c, c * CW, [kbs, CW], [D, 1])
                        used += kbs * CW
                    fill(self, i, "b", c, c * CW, [CW], [1])
                    fill(self, i, "c", c, c * CW, [groups, CW], [D, 1])
                    pad(self, i, c, used + (1 + groups) * CW)
            elif kind == K_AR2:
                for qi in range(groups):
                    ds += [drain_row(Y, c, qi * D) for c in range(COLS)]
                if flags & F_NORM:
                    ds += [YB.drain(TAP((size(YB),), c * CORES * YO, [CORES * YO], [1]), lane=c, wait=True, managed=False)
                           for c in range(COLS)]
                # every column's cores' objects in turn (the drains above are by column: a column's own)
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [COLS * CORES * PART], [1])
                    if kbs:
                        fill(self, i, "b", c, c * CW, [kbs, CW], [D, 1])
                    fill(self, i, "c", c, c * CW, [CW], [1])
                    pad(self, i, c, COLS * CORES * PART + (kbs + 1) * CW)
            elif kind == K_AR3:
                for qi in range(groups):
                    ds += [drain_row(Y, c, qi * D) for c in range(COLS)]
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [COLS * CORES * YO], [1])
                    fill(self, i, "b", c, c * CW, [groups, CW], [D, 1])
                    fill(self, i, "c", c, c * CW, [groups, CW], [D, 1])
                    pad(self, i, c, COLS * CORES * YO + 2 * groups * CW)
            for d_ in ds:
                d_.await_()

    def ops_(self) -> int:
        return 1

    def tolerance(self):
        return Tolerance.relative(0.03, 1e-2, note="int8 x quantized by 16, bf16 parts")

    ns.update(resolve=resolve, build=build, sequence=sequence, ops=ops_, tolerance=tolerance)
    return type("InkStep", (Operator,), ns)


# --- a check ------------------------------------------------------------------------------------


class Caller:
    """InkStep's steps on slots: phases (kind, flags, groups, kbs, W, XA, XB, XC, XD, yn, ybn,
    sources, zslot) and the caches Z0.. a step writes."""

    def __init__(self, op):
        import iron

        self.op = op
        self.dw = iron.param(np.zeros((16, B), np.uint8))
        self.dx = iron.param(np.zeros(16, bfloat16))
        self.dz = iron.state((16,))

    def __call__(self, phases, values=None, z=()):
        dw, dx = self.dw, self.dx
        args, kw = [], dict(kinds=tuple(desc(*p["d"]) for p in phases) + (0,) * (SLOTS - len(phases)))
        for i in range(SLOTS):
            p = phases[i] if i < len(phases) else {}
            Wi = p.get("W", dw)
            xs = [p.get(x, dx) for x in ("XA", "XB", "XC", "XD")]
            args += [Wi] + xs
            kw[f"wr{i}"] = Wi.shape[0]
            for nm, x in zip(("xa", "xb", "xc", "xd"), xs):
                kw[f"{nm}{i}"] = int(np.prod(x.shape))
            kw[f"yn{i}"] = p.get("yn", 16)
            kw[f"ybn{i}"] = p.get("ybn", 16)
            for nm in ("sa", "sb", "sc", "sd"):
                kw[f"{nm}{i}"] = p.get(nm, -1)
            kw[f"z{i}"] = p.get("z", 0)
        zs = list(z) + [self.dz] * (ZSLOTS - len(z))
        args += zs
        for k, zz in enumerate(zs):
            kw[f"zr{k}"] = int(np.prod(zz.shape))
        outs = self.op.step(*args, **kw, **(values or {}))
        # the step's outputs: the caches (InOut) first, then Y<i>, YB<i> by slot, image, rwo, junk
        outs = list(outs)
        res = dict(z=outs[:ZSLOTS])
        rest = outs[ZSLOTS:]
        res["Y"] = [rest[2 * k] for k in range(SLOTS)]
        res["YB"] = [rest[2 * k + 1] for k in range(SLOTS)]
        res["image"], res["rwo"] = rest[2 * SLOTS], rest[2 * SLOTS + 1]
        return res


def _check(a) -> int:
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    ck = ref.Checkpoint(a.checkpoint)
    l, d, I = a.layer, D, 1152
    Pfx = ref.layer_prefix(l)
    A = Pfx + "attn."
    wq = np.concatenate([ck.get(A + "wq_du.weight"), ck.get(A + "gate_attn.weight")])  # 6144 rows
    Wq = iron.param(g_table(wq))
    Rt = iron.param(router_table(ck.get(Pfx + "mlp.gate.weight")))
    gu, dn, q8 = expert_tables(ck, l, I, d)
    E = gu.shape[0] // EXPERTS
    gu, dn = gu[: a.experts * E], dn[: a.experts * (dn.shape[0] // EXPERTS)]
    Wg, Wd = iron.param(gu), iron.param(dn)
    bias = ck.get(Pfx + "mlp.gate.bias").astype(np.float32)
    prog = np.zeros(4 * ROUTE_SLOTS + EXPERTS // 2, np.int32)
    prog[: 4 * ROUTE_SLOTS : 4] = -1
    for s_ in range(8):
        prog[4 * s_ : 4 * s_ + 4] = (s_, 1, 0, 0)
    prog[4 * ROUTE_SLOTS :] = bias.astype(bfloat16).view(np.int32)
    Prog = iron.param(prog.view(bfloat16))
    rng = np.random.default_rng(3)
    # the row phases' operands: 4 block states, 3 queries and norms; a convolution's taps and cache
    blocks_v = bf(rng.standard_normal((4, d)) * 3)
    Blocks = iron.param(blocks_v)
    Qv = bf(rng.standard_normal((3, d)) * 0.3)
    Qs = iron.param(Qv)
    Wn = bf(rng.standard_normal((3, d)) * 0.1 + 1)
    Wns = iron.param(Wn)
    taps_v = bf(ops.conv_taps(rng.standard_normal((d, 1, TAPS)) * 0.3))
    Taps = iron.param(taps_v)
    pos = 5
    cache_v = bf(rng.standard_normal((16, d)))
    St = step_operator()
    call = Caller(St)
    kbs_e = d // (KQ if q8 else KT)
    kbs_d = I // (KQ if q8 else KT)
    gub, dnb = gu.shape[0] // a.experts * B, dn.shape[0] // a.experts * B

    class Graph(iron.Graph):
        def __init__(self):
            self.cache = iron.state((16, d))

        def body(self, x, *, x0: Scratchpad[np.int32], x1: Scratchpad[np.int32], x2: Scratchpad[np.int32],
                 x3: Scratchpad[np.int32], x4: Scratchpad[np.int32], x5: Scratchpad[np.int32],
                 x6: Scratchpad[np.int32], x7: Scratchpad[np.int32], p: Scratchpad[np.int32]):
            ids = [x0, x1, x2, x3, x4, x5, x6, x7]
            gq = g_rows(6144) // (COLS * CORES * MT)
            r1 = call([dict(d=(K_G, 0, gq, d // KT), W=Wq, XA=x, yn=g_rows(6144)),
                       dict(d=(K_R, 0, 1, RK // RKT), W=Rt, XA=x, yn=COLS * EXPERTS * 2),
                       dict(d=(K_T, 0, 0, 0), XB=Prog, sa=2 * 1),
                       # the attention residual over 4 block states and x, 3 queries, normed
                       dict(d=(K_AR1, 0, 3, 4), XA=Blocks, XB=x, XC=Qs, yn=COLS * CORES * PART),
                       dict(d=(K_AR2, F_NORM, 3, 4), XB=Blocks, XC=x, sa=2 * 3, yn=3 * d, ybn=COLS * CORES * YO),
                       dict(d=(K_AR3, F_NORM, 3, 0), XC=Wns, sa=2 * 4 + 1, sb=2 * 4, yn=3 * d)])
            ev = {**{f"e{c}": ids[c] * gub for c in range(COLS)}, **{f"d{c}": ids[c] * dnb for c in range(COLS)}}
            r2 = call([dict(d=(K_E1, F_Q8 if q8 else 0, I // MT // CORES, kbs_e), W=Wg, XA=x, XB=r1["rwo"], yn=TOP * I),
                       dict(d=(K_E2, F_Q8 if q8 else 0, d // MT // CORES, kbs_d), W=Wd, sa=0, yn=TOP * d),
                       # the experts' parts summed, convolved over the cache, plus x as the residual
                       dict(d=(K_CV, F_RES, 0, TOP), XB=Taps, XC=x, sa=2 * 1, yn=d, z=0)],
                      {**ev, "zat0": p * d, "zfirst0": iron.clamp(p * d - 3 * d, lo=0),
                                                              "nprev": iron.clamp(p, hi=3)}, z=[self.cache])
            return (r1["Y"][0], r1["image"], r1["rwo"], r2["Y"][0], r2["Y"][1], r1["Y"][5], r2["Y"][2])

        def reference(self, x, p=None, **ids):
            xs = f32(x)
            yq = g_weight(np.asarray(Wq), 6144, d) @ xs
            rw = router_weight(np.asarray(Rt))
            chosen, w = ref.route(rw @ xs, bias.astype(np.float64), TOP, 8.0)
            img = np.zeros(ROUTE_SLOTS, np.int32)
            img[:8] = chosen
            wv = np.zeros(WV, np.float32)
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
            parts = bf(np.stack(parts))
            yqp = np.zeros(g_rows(6144), np.float32)
            yqp[:6144] = yq
            ar = ref.attn_res(np.concatenate([f32(blocks_v), xs[None]]), f32(Qv))
            ar = ref.unit_norm(ar, 1e-6) * f32(Wn)
            xsum = f32(bf(f32(parts).sum(0)))
            win = f32(cache_v[pos - 3 : pos])
            conv = sum(np.concatenate([win, xsum[None]])[TAPS - 1 - k] * f32(taps_v)[k] for k in range(TAPS)) + xs
            return (bf(yqp), img, bf(wv), act, parts, bf(ar), bf(conv))

    gr = Graph()
    cg = gr.compile(x=(d,))
    m = export_graph(cg, a.out, "inkstep", dict(layer=l))
    print(cg.plan.report("inkstep"))
    x = bf(rng.standard_normal(d))
    picks = [int(v) for v in rng.choice(a.experts, TOP, replace=False)]
    # the cache's initial contents: the state's image in the bank (export_graph wrote zeros)
    write_check(gr, m, a.out, dict(x=x), {**{f"x{c}": picks[c] for c in range(COLS)}, "p": pos})
    print(f"{a.out}: InkStep on layer {l}, experts {picks}")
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
