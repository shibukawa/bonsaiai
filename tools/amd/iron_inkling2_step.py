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
import math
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
B = 6976  # a weight block's bytes (every form padded to it: I4's, the largest)
XO = 8192  # x's object (bf16)
KT = 384  # I4's and NV's in-features a block (Q8's 192)
KQ = KT // 2
SLOTS = 32  # phases a step at most
ZSLOTS = 4  # caches a step writes at per-call places (InOut): a CV phase's
YO = 8  # a core's object out (bf16)
D, CW, CS = 2304, 288, 144  # a row's channels, a column's, a row core's (cores 1 and 2)
# a row phase's out is a wide row: a column's 576 channels, core 0's 144 zeros, cores 1 and 2's
# (the column's 288), core 3's zeros
WC, WD = CORES * CS, COLS * CORES * CS
ROW_OBJ = CS // YO


def widen(rows) -> np.ndarray:
    """Rows of 2304 channels in the wide layout (the zeros of a column's core 0 first)."""
    r = np.asarray(rows).reshape(-1, COLS, CW)
    w = np.zeros((r.shape[0], COLS, WC), r.dtype)
    w[:, :, CS:CS + CW] = r
    return w.reshape(np.asarray(rows).shape[:-1] + (WD,))


def narrow(rows) -> np.ndarray:
    r = np.asarray(rows).reshape(-1, COLS, WC)[:, :, CS:CS + CW]
    return r.reshape(np.asarray(rows).shape[:-1] + (D,))
PART = 160  # AR1: a core's partial sums (bf16 places: 80 float32)
TAPS = 4
RKT, RK = 96, 288  # R: in-features a block, a column's
EXPERTS, TOP, WV = 128, 8, 16
IMAGE_PAD = (CORES - 1) * YO // 2  # int32
IMAGE_FIRST = 32  # the routing's words at most this far into the image (the host's words before them)
RWO_PAD = (CORES - 1) * YO
FACTOR_AT = 6912  # an expert's gate-up factors in its first block (past every form's codes and scales)
PROG_AT = 2048  # T: the program's place in x's object
ROUTE_SLOTS = 32  # the next command's scratchpad words the routing writes
K_G, K_E1, K_E2, K_R, K_T, K_CV, K_AR1, K_AR2, K_AR3, K_AP, K_AA, K_T2, K_MG1, K_MG2 = range(1, 15)
F_SHARED = 1  # MG's: one h row the gates share
MG_R, MG_OUT = 64, 400  # a gate's rank; MG1's out a core (float32: rh, rm (3 x 64 each), squares)
MG_W = 2 * MG_R * CW  # a gate's weights a column (MG1: down's h and m parts; MG2: F and G)
T_OUT = 80  # T's out a core (64 bf16 places of the 32 words, 16 of the weights): T2's in
F_GATED, F_Q8, F_RES, F_NORM = 1, 2, 4, 8
F_DYN = 1  # AP's: a full layer's dynamic convolution
F_ROW0 = 2  # CV's: its cache's row 0 alone (no offset words)
ZASLOTS = 2  # caches AP writes (the attention's, the convolution's)
A_SRC = 100  # an input's source code past it: A<code - 100>; Z<code - 200>, ZA<code - 300>
Z_SRC, ZA_SRC = 200, 300
AT_D, AT_R, AT_E = 128, 3, 1024  # a head's, a group's heads, the relative bias's distances
AT_TOK = XO // (2 * AT_D)  # AA: cache rows an object
AP_IN = 2944  # AP's x values
AP_CONSTS = 1488  # AP's constants a column (XD): q's clip scales, r's, the taps, ones, zeros
AP_OUT = AT_R * AT_D + AT_R * AT_E  # AP's out to A: q', rel (then the two cache rows)
SLACK = (CORES - 1) * YO  # past a column's region of AP's and AA's outs: the last object's zeros
KVC = 2 * AT_D + SLACK  # a column's place in a row of the attention's and the convolution's caches
KVR = COLS * KVC


def desc(kind: int, flags: int = 0, groups: int = 0, kbs: int = 0) -> int:
    return kind | (flags << 4) | (groups << 8) | (kbs << 20)


# --- the blocks: one form of tiles for every kind of weight -----------------------------------
#
# A block holds 32 out-features by kt in-features: codes [kt / 16 groups][4 tiles of 8
# out-features][16 in-features][8] (4 bits a code, element 2 i in the low half of byte i; or
# 8), then scales [kt / 16][32]. A tile is one int8 matrix instruction's B (kernels/
# inkling2_step.cc's acc_block: 16 by 8, x's group of 16 in A's first row). By form:
#   NV  NVFP4's e2m1 index (sign, magnitude 0..7), the kernel's value twice e2m1; scales the
#       release's FP8 (e4m3) bytes, which the kernel halves; the expert's factors apart (E1 reads
#       its expert's from factor_table: the gate-up's before the activation, the down's into
#       the routing weight), kt 384
#   I4  int4 -7..7 (two's complement), kt 384 (a projection rounded here); scales e4m3 bytes,
#       then each of the 32 rows' factor (bf16), which the out-group's sums take at the end
#   Q8  int8 (the derived checkpoint's Q8, its scale a 32's on both 16s, bf16), kt 192
FMT_NV, FMT_I4, FMT_Q8 = 0, 1, 2
FMT_KT = {FMT_NV: KT, FMT_I4: KT, FMT_Q8: KQ}


E4M3 = ref.fp8_e4m3(np.arange(256, dtype=np.uint8))
E4M3_NORMAL = np.arange(0x08, 0x7F, dtype=np.uint8)  # the positive normal codes (the kernel's)


def e4m3_codes(v) -> np.ndarray:
    """Positive values rounded to the nearest positive normal e4m3 code (clamped to its range)."""
    grid = E4M3[E4M3_NORMAL]
    v = np.clip(np.asarray(v, np.float32), grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, v), 1, len(grid) - 1)
    lo, hi = grid[i - 1], grid[i]
    return E4M3_NORMAL[np.where(v - lo <= hi - v, i - 1, i)]


def tile_blocks(codes, scales, fmt: int, rowf=None) -> np.ndarray:
    """codes (rows, cols) small ints (NV's indices, I4's int4, Q8's int8) and scales (rows, cols /
    16: e4m3 bytes for NV and I4, float32 for Q8; I4's rowf (rows,) bf16) as blocks (rows / 32,
    cols / kt, B)."""
    kt = FMT_KT[fmt]
    c = np.asarray(codes)
    rows, cols = c.shape
    ob, kb = rows // MT, cols // kt
    g = kt // 16
    t = c.reshape(ob, 4, 8, kb, g, 16).transpose(0, 3, 4, 1, 5, 2)  # (ob, kb, g, tile, k, n)
    if fmt == FMT_Q8:
        cb = np.ascontiguousarray(t).astype(np.int8).reshape(ob, kb, -1).view(np.uint8)
    else:
        u = (np.ascontiguousarray(t).astype(np.int16) & 15).astype(np.uint8).reshape(ob, kb, -1)
        cb = (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8)
    out = np.zeros((ob, kb, B), np.uint8)
    out[..., : cb.shape[-1]] = cb
    at = cb.shape[-1]
    if fmt == FMT_Q8:
        sc = np.asarray(scales, np.float32).reshape(ob, MT, kb, g).transpose(0, 2, 3, 1).astype(bfloat16)
        out[..., at : at + g * MT * 2] = np.ascontiguousarray(sc).reshape(ob, kb, -1).view(np.uint8)
        return out
    sc = np.asarray(scales, np.uint8).reshape(ob, MT, kb, g).transpose(0, 2, 3, 1)
    out[..., at : at + g * MT] = np.ascontiguousarray(sc).reshape(ob, kb, -1)
    if fmt == FMT_I4:
        rf = np.asarray(rowf).astype(bfloat16).reshape(ob, 1, MT)
        out[..., at + g * MT : at + g * MT + 2 * MT] = np.broadcast_to(rf, (ob, kb, MT)).copy().view(np.uint8)
    return out


def untile_blocks(blocks, fmt: int) -> np.ndarray:
    """tile_blocks' inverse: the weight (rows, cols) float32 the kernel computes with."""
    kt = FMT_KT[fmt]
    b = np.asarray(blocks, np.uint8)
    ob, kb = b.shape[:2]
    g = kt // 16
    n = g * 4 * 16 * 8
    if fmt == FMT_Q8:
        c = b[..., :n].copy().view(np.int8).astype(np.float32)
        cb = n
    else:
        nb = b[..., : n // 2]
        nib = np.stack([nb & 15, nb >> 4], -1).reshape(ob, kb, n).astype(np.int16)
        c = 2 * ref.E2M1[nib] if fmt == FMT_NV else np.where(nib >= 8, nib - 16, nib).astype(np.float32)
        cb = n // 2
    c = c.reshape(ob, kb, g, 4, 16, 8)
    if fmt == FMT_Q8:
        sc = b[..., cb : cb + g * MT * 2].copy().view(bfloat16).astype(np.float32).reshape(ob, kb, g, 4, 8)
    else:
        sc = E4M3[b[..., cb : cb + g * MT]].reshape(ob, kb, g, 4, 8)
        if fmt == FMT_NV:
            sc = sc / 2  # the codes doubled
        else:
            rf = b[..., cb + g * MT : cb + g * MT + 2 * MT].copy().view(bfloat16).astype(np.float32)
            sc = sc * rf.reshape(ob, kb, 1, 4, 8)
    w = c * sc[:, :, :, :, None, :]  # (ob, kb, g, tile, k, n)
    return w.transpose(0, 3, 5, 1, 2, 4).reshape(ob * MT, kb * kt)


def nv_tiles(values, scales) -> np.ndarray:
    """An expert tensor's NVFP4 (rows, cols / 2 codes, rows, cols / 16 FP8 scales; its factor
    apart)."""
    s = np.asarray(scales, np.uint8)
    if ((s & 0x80) | ((s & 0x78) == 0)).any():
        raise ValueError("an NVFP4 scale that is negative, zero or subnormal (the kernel's are positive normal)")
    return tile_blocks(ops._nibbles(values), s, FMT_NV)


def q8_tiles(values, scales) -> np.ndarray:
    """An expert tensor's derived Q8 (rows, cols int8 in the derived order; rows, cols / 32 fp16)."""
    rows = values.shape[0]
    v = np.asarray(values).view(np.int8).reshape(rows, -1, 2, 16).transpose(0, 1, 3, 2).reshape(rows, -1)
    sc = np.asarray(scales, np.uint8).reshape(rows, -1, 2).copy().view(np.float16)[..., 0].astype(np.float32)
    return tile_blocks(v, np.repeat(sc, 2, 1), FMT_Q8)


def i4_tiles(w, tries=tuple(np.linspace(0.8, 1.1, 13))) -> np.ndarray:
    """A weight (rows, cols) float32 rounded to I4: each 16's scale an e4m3 code times the row's
    bf16 factor, the one of a few around amax / 7 with the least squared error."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    g = w.reshape(rows, cols // 16, 16)
    amax = np.abs(g).max(-1)
    # a row's factor: its largest scale (tries included) at e4m3's largest, rounded up to a bf16
    top = amax.max(-1) / 7 * max(tries) / float(E4M3[0x7E])
    rf = np.where(top > 0, top, 1).astype(np.float32)
    rfb = rf.astype(bfloat16).astype(np.float32)
    rfb = np.where(rfb < rf, (rf * (1 + 2.0**-7)).astype(bfloat16).astype(np.float32), rfb)
    best_err = np.full(amax.shape, np.inf, np.float32)
    best_c = np.zeros(amax.shape, np.uint8)
    best_q = np.zeros(g.shape, np.int8)
    for t in tries:
        code = e4m3_codes(amax / 7 * t / rfb[:, None])
        sc = E4M3[code] * rfb[:, None]
        q = np.clip(np.rint(g / sc[..., None]), -7, 7)
        err = ((q * sc[..., None] - g) ** 2).sum(-1)
        better = err < best_err
        best_err, best_c = np.where(better, err, best_err), np.where(better, code, best_c)
        best_q = np.where(better[..., None], q.astype(np.int8), best_q)
    return tile_blocks(best_q.reshape(rows, cols), best_c, FMT_I4, rowf=rfb)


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
    """A projection (N, K) float32 as G's table: I4 blocks, the rows padded to g_rows, by column,
    by group of 4 out-blocks, by k-block, by core."""
    w = np.asarray(w, np.float32)
    N, K = w.shape
    n = g_rows(N)
    if n > N:
        w = np.concatenate([w, np.zeros((n - N, K), np.float32)])
    b = i4_tiles(w)  # (ob, kb, B)
    ob, kb, _ = b.shape
    t = b.reshape(COLS, ob // COLS // CORES, CORES, kb, B).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(t).reshape(-1, B)


def g_weight(table, N: int, K: int) -> np.ndarray:
    kb = K // KT
    b = np.asarray(table).reshape(COLS, -1, kb, CORES, B).transpose(0, 1, 3, 2, 4).reshape(-1, kb, B)
    return untile_blocks(b, FMT_I4)[:N]


def router_table(w) -> np.ndarray:
    """The router (128, 2304) float32 as R's table: by column (its 288 in-features), by core (its
    32 experts), by block of 96 in-features [in-feature][expert] bf16, padded to B; a column's
    blocks by k-block, then core (the memtile hands core j every 4th block from j)."""
    w = np.asarray(w, np.float32).reshape(CORES, MT, COLS, RK // RKT, RKT)  # (core, e, col, kb, k)
    t = w.transpose(2, 3, 0, 4, 1).astype(bfloat16)  # (col, kb, core, k, e)
    return pad_blocks(np.ascontiguousarray(t).reshape(COLS * CORES * (RK // RKT), -1).view(np.uint8))


def router_weight(table) -> np.ndarray:
    t = np.asarray(table, np.uint8)[:, : RKT * MT * 2].copy().view(bfloat16).astype(np.float32)
    return t.reshape(COLS, RK // RKT, CORES, RKT, MT).transpose(2, 4, 0, 1, 3).reshape(EXPERTS, COLS * RK)


def expert_tables(ck, l: int, inter: int, hidden: int):
    """Weight layer l's experts as E1's and E2's tables (ops.gu_blocks' and ops.dn_blocks' orders of
    the tiled blocks: NV, or Q8 in blocks of KQ in-features)."""
    p = ref.layer_prefix(l) + "mlp.experts."
    q8 = ck.dtype(p + "w13_values") == "I8"
    v13, s13, v2, s2 = (ck.raw(p + n) for n in ("w13_values", "w13_scales", "w2_values", "w2_scales"))
    f13 = None if q8 else ck.get(p + "w13_factor")
    f2 = None if q8 else ck.get(p + "w2_factor")
    gus, dns = [], []
    for e in range(v13.shape[0]):
        if q8:
            a = np.asarray(v13[e]).reshape(2 * inter, hidden)
            sa = np.asarray(s13[e]).reshape(2 * inter, -1)
            gate, up = q8_tiles(a[0::2], sa[0::2]), q8_tiles(a[1::2], sa[1::2])
            dn = q8_tiles(np.asarray(v2[e]).reshape(hidden, inter), np.asarray(s2[e]).reshape(hidden, -1))
        else:
            a = np.asarray(v13[e]).reshape(2 * inter, hidden // 2)
            sa = np.asarray(s13[e]).reshape(2 * inter, hidden // 16)
            gate, up = nv_tiles(a[0::2], sa[0::2]), nv_tiles(a[1::2], sa[1::2])
            dn = nv_tiles(np.asarray(v2[e]).reshape(hidden, inter // 2), np.asarray(s2[e]).reshape(hidden, inter // 16))
        gus.append(ops.gu_blocks(gate, up))
        dns.append(ops.dn_blocks(dn))
    if q8:
        f13 = f2 = np.ones(v13.shape[0], np.float32)
    # each expert's factors in its first gate-up block's free bytes (E1 reads them at its own
    # offset word: FACTOR_AT past it)
    ft = factor_table(f13, f2).reshape(-1, 4)
    for e in range(len(gus)):
        gus[e] = np.array(gus[e])
        gus[e].reshape(-1, B)[0, FACTOR_AT:FACTOR_AT + 8] = ft[e].view(np.uint8)
    return np.concatenate(gus), np.concatenate(dns), q8, np.asarray(f13, np.float32), np.asarray(f2, np.float32)


def split_bf(v) -> np.ndarray:
    """float32 values as bf16 pairs (the bf16, then the bf16 of the rest): 16 bits of each."""
    v = np.asarray(v, np.float32)
    hi = v.astype(bfloat16)
    lo = (v - hi.astype(np.float32)).astype(bfloat16)
    return np.stack([hi, lo], -1).reshape(-1)


def route_out(w) -> np.ndarray:
    """T's weights out (bf16, WV and the pad): the chosen experts' routing weights, zeros."""
    out = np.zeros(WV + RWO_PAD, np.float32).astype(bfloat16)
    out[:TOP] = np.asarray(w, np.float32).astype(bfloat16)
    return out


def factor_table(f13, f2) -> np.ndarray:
    """Each expert's gate-up and down factors (split_bf's pairs: 4 bf16 an expert), which E1 reads
    at the routing's word 4 e."""
    return np.stack([split_bf(f13).reshape(-1, 2), split_bf(f2).reshape(-1, 2)], 1).reshape(-1)


def route_program(bias, slots) -> np.ndarray:
    """T's program (bf16 places): the slots' words (4 int32 each: expert's index or -1, its
    multiplier, the addend, the shift), the routing's bias (bf16)."""
    prog = np.zeros(4 * ROUTE_SLOTS, np.int32)
    prog[0::4] = -1
    for s_, w4 in enumerate(slots):
        prog[4 * s_ : 4 * s_ + 4] = w4
    return np.concatenate([prog.view(bfloat16), np.asarray(bias, np.float32).astype(bfloat16)])


def expert_unblock(table_e, q8: bool, kbs: int, gu: bool):
    """An expert's table (blocks, B) back to its weights: gate and up (gu), else down."""
    fmt = FMT_Q8 if q8 else FMT_NV
    t = np.asarray(table_e, np.uint8)
    if gu:
        g, u = ops.gu_unblocks(t, kbs)
        return untile_blocks(g, fmt), untile_blocks(u, fmt)
    return untile_blocks(ops.dn_unblocks(t, kbs), fmt)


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
    ks_t = np.ndarray[(SLOTS,), np.dtype[np.int32]]  # the call's phase words (a core's copy)

    def kernels(col: int, core: int):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        # core 0: the attention; cores 1..3: the row phases, column 0's core 1 the routing too (T;
        # core 0 sends its out on in T2: the first in each object)
        route = (col, core) == (0, 1)
        gate = core == 3  # the message gates
        tag = "route" if route else "head" if core == 0 else "gate" if gate else "rows"  # (core 0: the attention)
        flags = [f"-DST_KT={KT}", f"-DST_GCAP={float(gcap)!r}f", f"-DST_UCAP={float(ucap)!r}f",
                 f"-DST_SCALE={float(scale)!r}f", f"-DST_EPS={float(eps)!r}f", f"-DST_TAG={tag}"] + \
            (["-DST_ROUTE=1"] if route else []) + (["-DST_ROWS=1"] if core in (1, 2) else []) + (["-DST_HEAD=1"] if core == 0 else []) + \
            (["-DST_GATE=1"] if gate else []) + \
            (["-DST_NOCOMPUTE=1"] if os.environ.get("BONSAIAI_INKSTEP_NOCOMPUTE") else []) + \
            (["-DST_APDBG=1"] if os.environ.get("BONSAIAI_INKSTEP_APDBG") else [])  # measurements
        common = dict(source_file=str(here / "inkling2_step.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                      compile_flags=flags, object_file_name=f"inkling2_step_{tag}_{abs(hash((gcap, ucap, scale, eps))) % 10**8}.o")
        f = lambda name, args: ExternalFunction(f"{tag}_{name}", arg_types=args, **common)  # noqa: E731
        i32 = np.int32
        fns = [f("st_plan", [cnt_t, i32, ks_t, i32, i32, i32]), f("st_begin", [x_t, st_t, cnt_t]),
               f("st_block", [blk_t, x_t, st_t, cnt_t, i32, i32]), f("st_emit", [st_t, x_t, cnt_t, i32, i32, y_t]),
               f("st_xblock", [x_t, st_t, cnt_t, i32]), f("st_tail", [st_t, cnt_t, i32, y_t])]
        return fns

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
        for x in "abcd":
            # an input's rows: column c's channels at of + c cs + r rs (compact 288, 2304, 0; a
            # row phase's wide rows 384, 3072, 96); its first row ro, or the rows of the mask rl
            P(f"cs{x}{i}", default=CW)
            P(f"rs{x}{i}", default=D)
            P(f"of{x}{i}", default=0)
            P(f"ro{x}{i}", default=0)
            P(f"rl{x}{i}", default=0)
        P(f"yd{i}", default=-1)  # CV: its out into Z<yd> at element yat (a state's row) for Y
        P(f"yat{i}", default=0)
        P(f"imat{i}", default=0)  # T2: the image's word its words start at
        P(f"z{i}", default=0)  # CV: the cache slot
        P(f"an{i}", default=16)  # A<i>'s size (AP's or AA's out)
        for nm in ("qo", "ro", "so", "go", "ko", "vo", "dko"):  # AP's and AA's places in their sources
            P(f"{nm}{i}", default=0)
    for k in range(ZSLOTS):
        P(f"zr{k}", default=16)
    for k in range(ZASLOTS):
        P(f"zar{k}", default=16)
    for i in range(SLOTS):
        ns[f"W{i}"] = In(ns[f"wr{i}"], B, dtype=np.uint8, obj_shape=(CORES, B), per=(cols,))
        for x in "abcd":
            ns[f"X{x.upper()}{i}"] = In(ns[f"x{x}{i}"], obj_shape=(XO,), per=(cols,), replicate=True)
    for k in range(ZSLOTS):
        ns[f"Z{k}"] = InOut(ns[f"zr{k}"], obj_shape=(CORES * YO,), per=(cols,))
    for k in range(ZASLOTS):
        ns[f"ZA{k}"] = InOut(ns[f"zar{k}"], obj_shape=(CORES * YO,), per=(cols,))
    for i in range(SLOTS):
        ns[f"Y{i}"] = Out(ns[f"yn{i}"], obj_shape=(CORES * YO,), per=(cols,))
        ns[f"YB{i}"] = Out(ns[f"ybn{i}"], obj_shape=(CORES * YO,), per=(cols,))
    # T's outs, each with room past its end for the last object's other 3 cores' zeros
    ns["image"] = Out(IMAGE_FIRST + ROUTE_SLOTS + IMAGE_PAD, dtype=np.int32, obj_shape=(CORES * YO,), per=(cols,))
    ns["rwo"] = Out(WV + RWO_PAD, obj_shape=(CORES * YO,), per=(cols,))
    ns["junk"] = Out(CORES * YO, obj_shape=(CORES * YO,), per=(cols,))
    for i in range(SLOTS):
        ns[f"A{i}"] = Out(ns[f"an{i}"], obj_shape=(CORES * YO,), per=(cols,))
    # the experts' offsets; the convolutions' caches' row (zat) and the first of the rows
    # before (zfirst): every CV's but a ROW0 one's (row 0)
    for nm in [f"e{i}" for i in range(COLS)] + [f"d{i}" for i in range(COLS)] + ["zat", "zfirst"]:
        ns[nm] = per_call(derive=lambda op: 0)
    ns["nprev"] = per_call(derive=lambda op: 0)
    ns["nvalid"] = per_call(derive=lambda op: 1)  # AA: the keys (the last at distance 0)
    ns["nkv"] = per_call(derive=lambda op: 1)  # AA: the cache's objects read
    for nm in ("kvat", "kfirst", "nkv1", "lsat", "cfirst"):  # AP's and AA's places (kvat both caches' row)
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
        # one x object a core (16 KB of its 64: the attention's state needs the room)
        x1 = [f.cons().forward(obj_type=x_t, depth=1, tile=AnyMemTile) for f in x3]
        y3 = [ObjectFifo(self.Y0.obj_type, depth=2) for _ in range(n)]
        y1 = [f.prod().join([YO * c for c in range(CORES)], obj_types=[y_t] * CORES, depths=[2] * CORES,
                            tile=AnyMemTile) for f in y3]

        def i32(v):
            return index.casts(T.i32(), v)

        words = [self.n_ph, self.nprev] + [getattr(self, f"k{i}") for i in range(SLOTS)] + [self.nvalid, self.nkv]

        def core(w_f, x_f, y_f, rtp, st, cnt, ks, plan, begin, block, emit, xblock, tail):
            wd = rtp.read()
            for i in range(SLOTS):
                ks[i] = wd[getattr(self, f"k{i}")]
            for ph in range_(wd[self.n_ph]):
                plan(cnt, i32(ph), ks, wd[self.nprev], wd[self.nvalid], wd[self.nkv])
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
                # core 0's static data: the attention's state (and column 0's routing's)
                kw_ = dict(data_size=14336) if j in (0, 3) else dict(data_size=2048) if (i, j) == (0, 1) else {}
                workers.append(Worker(core, [w1[i][j].cons(), x1[i].cons(), y1[i][j].prod(), rtp, Buffer(st_t), place,
                                             Buffer(ks_t), *kernels(i, j)], **kw_))
        for k in range(SLOTS):
            getattr(self, f"W{k}").bind([f.prod() for f in w3])
            for x in "ABCD":
                getattr(self, f"X{x}{k}").bind([f.prod() for f in x3])
            getattr(self, f"Y{k}").bind([f.cons() for f in y3])
            getattr(self, f"YB{k}").bind([f.cons() for f in y3])
        for k in range(ZSLOTS):
            getattr(self, f"Z{k}").bind([f.cons() for f in y3])
        for k in range(ZASLOTS):
            getattr(self, f"ZA{k}").bind([f.cons() for f in y3])
        for k in range(SLOTS):
            getattr(self, f"A{k}").bind([f.cons() for f in y3])
        for nm in ("image", "rwo", "junk"):
            getattr(self, nm).bind([f.cons() for f in y3])
        return Built(workers, rtps)

    FILLS = []  # a phase's fill tasks, freed after its drains
    DEFER = {}  # a phase's fills by column (lane), issued in turn across the columns (flush)

    def put(operand, tap, **kw):
        DEFER.setdefault(kw["lane"], []).append((operand, tap, kw))

    def flush():
        """The phase's fills, the columns' in turn (each column's in order): a column's task
        queue (4) full stalls the controller there, and the other columns' next fills wait
        behind it when a column's come all at once."""
        lanes = sorted(DEFER)
        for j in range(max((len(DEFER[c]) for c in lanes), default=0)):
            for c in lanes:
                if j < len(DEFER[c]):
                    operand, tap, kw = DEFER[c][j]
                    FILLS.append(operand.fill(tap, **kw))
        DEFER.clear()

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
        if s >= ZA_SRC:
            return lane, getattr(op, f"ZA{s - ZA_SRC}")
        if s >= Z_SRC:
            return lane, getattr(op, f"Z{s - Z_SRC}")
        if s >= A_SRC:
            return lane, getattr(op, f"A{s - A_SRC}")
        return lane, getattr(op, f"{'YB' if s % 2 else 'Y'}{s // 2}")

    def fill(op, i, x, c, at, sizes, strides):
        lane, src = source(op, i, x)
        whole = size(src if src is not None else lane)
        put(lane, TAP((whole,), at, sizes, strides), lane=c, source=src, managed=False)

    def pad(op, i, c, used):
        """x's object's rest after used values: XA's first values again (unread)."""
        rest = XO - used
        lane, src = source(op, i, "a")
        whole = size(src if src is not None else lane)
        # one fill of the same values again and again (a shim descriptor is scarce: 16 a tile),
        # then the remainder
        take = min(rest, 1024, whole)
        for t in range(take, 0, -1):  # a chunk the rest is whole of (one descriptor), if there is one
            if rest % t == 0 and rest // t <= 1023:
                take = t
                break
        n = rest // take if take else 0
        if n:
            put(lane, TAP((whole,), 0, [n, take], [0, 1]), lane=c, source=src, managed=False)
            rest -= n * take
        if rest:
            put(lane, TAP((whole,), 0, [rest], [1]), lane=c, source=src, managed=False)

    def drain_gemv(Y, c, base, groups):
        """A column's out-groups (4 objects of its 4 cores' 8) into rows base + 32 (4 g + core) + 8 q."""
        return Y.drain(TAP((size(Y),), base, [groups, 4, CORES, YO], [CORES * MT, YO, MT, 1]), lane=c, wait=True,
                       managed=False)

    def drain_row(Y, c, base, offset=None):
        """A row phase's 12 objects into a wide row: column c's 384, its core j's 96 at 96 j."""
        return Y.drain(TAP((size(Y),), base + c * WC, [ROW_OBJ, CORES, YO], [YO, CS, 1]), lane=c, wait=True,
                       offset_parameter=offset, managed=False)

    def lay(op, i, x):
        return tuple(getattr(op, f"{nm}{x}{i}") for nm in ("cs", "rs", "of", "ro", "rl"))

    def rowfill(op, i, x, c, n, at=0):
        """Column c's 288 channels of n rows of input x (its layout: lay), from row at past its
        first (or the mask's rows)."""
        cs, rs, of, ro, rl = lay(op, i, x)
        rows = [r for r in range(32) if rl >> r & 1] if rl else list(range(ro + at, ro + at + n))
        assert len(rows) == n, (x, i, rows, n)
        if all(b - a == 1 for a, b in zip(rows, rows[1:])):
            fill(op, i, x, c, of + c * cs + rows[0] * rs, [n, CW], [rs, 1])
        else:
            for r in rows:
                fill(op, i, x, c, of + c * cs + r * rs, [CW], [1])

    def whole(op, i, x, c, k):
        """A GEMV's x: k values (its first row; a layout of columns: k / 8 a column)."""
        cs, rs, of, ro, rl = lay(op, i, x)
        if (cs, of) == (CW, 0) and k != D:  # compact, another length: k as they are
            fill(op, i, x, c, ro * k, [k], [1])
        else:
            fill(op, i, x, c, of + ro * rs, [COLS, k // COLS], [cs, 1])

    def sequence(self, rt):
        # A phase's drains are awaited only before a later phase reads its out (or once two
        # phases have come after it), so that an independent phase's inputs go while the one
        # before still runs: an await before each phase cost about 0.05 ms a phase (the array
        # idle until the next phase's fills were issued and arrived)
        pending = []  # (phase, drains, fills)
        zwriter = {}  # a state's last writer this call: ("Z" or "ZA", slot) -> phase

        def settle(before, need):
            for ent in list(pending):
                if ent[0] < before or ent[0] in need:
                    for d_ in ent[1]:
                        d_.await_()
                    # its fills are done once its drains are: the cores took every object of
                    # the phase's inputs before their last out (a sequence must not end with
                    # transfers neither awaited nor freed)
                    for f_ in ent[2]:
                        f_.free()
                    pending.remove(ent)

        for i, w in enumerate(self.kinds):
            if not w:
                continue
            kind, flags, groups, kbs = w & 15, (w >> 4) & 15, (w >> 8) & 4095, (w >> 20) & 255
            srcs = [getattr(self, f"s{x}{i}") for x in "abcd"]
            need = set()
            for sv in srcs:  # the phases whose outs it reads (a state's: its last writer)
                if sv >= ZA_SRC:
                    need.add(zwriter.get(("ZA", sv - ZA_SRC), -1))
                elif sv >= Z_SRC:
                    need.add(zwriter.get(("Z", sv - Z_SRC), -1))
                elif sv >= A_SRC:
                    need.add(sv - A_SRC)
                elif sv >= 0:
                    need.add(sv // 2)
            settle(i - 2 if os.environ.get("BONSAIAI_INKSTEP_AWAIT") != "1" else i, need)
            W, Y, YB = (getattr(self, f"{p}{i}") for p in ("W", "Y", "YB"))
            total = size(W) // 1 if size(W) else 0
            ds = []
            if kind == K_G:
                k = kbs * KT
                N = groups * CORES * MT * COLS
                run = groups * CORES * kbs
                ds = [drain_gemv(Y, c, c * N // COLS, groups) for c in range(COLS)]
                for c in range(COLS):
                    whole(self, i, "a", c, k)
                    used = k
                    if flags & F_GATED:
                        fill(self, i, "b", c, 0, [k], [1])
                        used += k
                    pad(self, i, c, used)
                for c in range(COLS):
                    put(W, TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
            elif kind in (K_E1, K_E2):
                gu = kind == K_E1
                rows = groups * CORES * MT
                eb = (2 if gu else 1) * groups * CORES * kbs * B
                ds = [drain_gemv(Y, c, c * rows, groups) for c in range(COLS)]
                kin = kbs * (KQ if flags & F_Q8 else KT)
                for c in range(COLS):
                    if gu:
                        whole(self, i, "a", c, kin)
                        fill(self, i, "b", c, 0, [WV], [1])
                        lane_c, _ = source(self, i, "c")  # the column's expert's factors (4 bf16)
                        put(lane_c, TAP((size(W),), FACTOR_AT, [8], [1]), lane=c, source=W,
                                                 offset_parameter=value(self, f"e{c}"), managed=False)
                        pad(self, i, c, kin + WV + 4)
                    else:
                        fill(self, i, "a", c, c * kin, [kin], [1])
                        pad(self, i, c, kin)
                for c in range(COLS):
                    off = value(self, f"{'e' if gu else 'd'}{c}")
                    put(W, TAP((total,), 0, [eb // B, 2, B // 2], [B, B // 2, 1]), lane=c, offset_parameter=off,
                           managed=False)
            elif kind == K_R:
                ds = [Y.drain(TAP((size(Y),), c * 2 * CORES * MT, [8, CORES, YO], [YO, 2 * MT, 1]), lane=c, wait=True,
                              managed=False) for c in range(COLS)]
                for c in range(COLS):
                    whole(self, i, "a", c, COLS * RK)
                    pad(self, i, c, COLS * RK)
                for c in range(COLS):
                    run = CORES * (RK // RKT)
                    put(W, TAP((total,), c * run * B, [run, 2, B // 2], [B, B // 2, 1]), lane=c, managed=False)
            elif kind == K_T:
                # column 0's 10 objects (8 of the words, 2 of the weights) into A, each core's T_OUT
                # apart (the routing core's at T_OUT, core 1's)
                A_ = getattr(self, f"A{i}")
                ds = [A_.drain(TAP((size(A_),), 0, [T_OUT // YO, CORES, YO], [YO, T_OUT, 1]), lane=0, wait=True,
                               managed=False)]
                fill(self, i, "a", 0, 0, [PROG_AT], [1])
                lane_b, _ = source(self, i, "b")
                fill(self, i, "b", 0, 0, [size(lane_b)], [1])
                pad(self, i, 0, PROG_AT + size(lane_b))
            elif kind == K_T2:
                # T's out (x: A of T, the routing core's region) from core 0, first in each object,
                # the other 3 cores' zeros after it: an object's zeros land on the next objects'
                # places, which they write after (the last's past the words' end)
                # (the words at imat: the next command's scratchpad's first routed word)
                ds = [self.image.drain(TAP((size(self.image),), getattr(self, f"imat{i}"), [8, CORES * YO // 2],
                                           [YO // 2, 1]), lane=0,
                                       wait=True, managed=False),
                      self.rwo.drain(TAP((size(self.rwo),), 0, [WV // YO, CORES * YO], [YO, 1]), lane=0, wait=True,
                                     managed=False)]
                fill(self, i, "a", 0, T_OUT, [T_OUT], [1])
                pad(self, i, 0, T_OUT)
            elif kind == K_AP:
                # x [q | r | k | v | dyn (16) | consts (XD: q's and r's clip scales, the taps, the
                # log scaling, 1472) | the rows before], then XD's projection in 2 objects; out q'
                # and rel to A, the rows to the attention's cache (ZA0) and the convolution's (ZA1)
                A_ = getattr(self, f"A{i}")
                ZK, ZC = self.ZA0, self.ZA1
                zwriter[("ZA", 0)] = zwriter[("ZA", 1)] = i
                # core 0's values first in each object, the other 3 cores' zeros after them: an
                # object's zeros land on the next objects' places (the last's in the column's
                # SLACK)
                ds = []
                for c in range(COLS):
                    ds += [A_.drain(TAP((size(A_),), c * (AP_OUT + SLACK), [AP_OUT // YO, CORES * YO], [YO, 1]), lane=c,
                                    wait=True, managed=False),
                           ZK.drain(TAP((size(ZK),), c * KVC, [2 * AT_D // YO, CORES * YO], [YO, 1]), lane=c, wait=True,
                                    offset_parameter=value(self, "kvat"), managed=False),
                           ZC.drain(TAP((size(ZC),), c * KVC, [2 * AT_D // YO, CORES * YO], [YO, 1]), lane=c, wait=True,
                                    offset_parameter=value(self, "kvat"), managed=False)]
                cb = AP_CONSTS
                for c in range(COLS):
                    g = lambda nm: getattr(self, f"{nm}{i}")  # noqa: E731
                    fill(self, i, "a", c, g("qo") + c * AT_R * AT_D, [AT_R * AT_D], [1])
                    fill(self, i, "a", c, g("ro") + c * AT_R * 16, [AT_R * 16], [1])
                    fill(self, i, "b", c, g("ko") + c * AT_D, [AT_D], [1])
                    fill(self, i, "c", c, g("vo") + c * AT_D, [AT_D], [1])
                    if flags & F_DYN:
                        fill(self, i, "b", c, g("dko") + c * 4, [4], [1])
                        fill(self, i, "c", c, g("dko") + c * 4, [4], [1])
                        fill(self, i, "d", c, c * cb + cb - 16, [8], [1])
                    else:
                        fill(self, i, "d", c, c * cb + cb - 16, [16], [1])
                    fill(self, i, "d", c, c * cb, [cb - 16], [1])
                    lane_a, _ = source(self, i, "a")
                    put(lane_a, TAP((size(ZC),), c * KVC, [3, 2 * AT_D], [KVR, 1]), lane=c,
                                             source=ZC, offset_parameter=value(self, "cfirst"), managed=False)
                    pad(self, i, c, AP_IN)
                    fill(self, i, "d", c, COLS * cb, [2, 16, AT_E // 2], [AT_E // 2, AT_E, 1])
            elif kind == K_AA:
                # x [q' and rel (A of AP) | sinks (8) | the log scaling (8) | the output gate (384)],
                # then the cache's rows
                A_ = getattr(self, f"A{i}")
                ZK = self.ZA0
                ds = [A_.drain(TAP((size(A_),), c * (AT_R * AT_D + SLACK), [AT_R * AT_D // YO, CORES * YO], [YO, 1]),
                               lane=c, wait=True, managed=False) for c in range(COLS)]
                rows = size(ZK) // KVR
                nk = min(rows // AT_TOK, 64)
                for c in range(COLS):
                    fill(self, i, "a", c, c * (AP_OUT + SLACK), [AP_OUT], [1])
                    fill(self, i, "b", c, getattr(self, f"so{i}") + c * 8, [8], [1])
                    lane_c, _ = source(self, i, "c")
                    put(lane_c, TAP((size(lane_c),), 0, [8], [1]), lane=c, offset_parameter=value(self, "lsat"),
                                             managed=False)
                    fill(self, i, "b", c, getattr(self, f"go{i}") + c * AT_R * AT_D, [AT_R * AT_D], [1])
                    pad(self, i, c, AP_OUT + 16 + AT_R * AT_D)
                    lane_a, _ = source(self, i, "a")
                    # an object a run of the descriptor (its iterations the objects: repeat_parameter
                    # the runs; a 3-d pattern would be one run of all nk)
                    put(lane_a, TAP((size(ZK),), c * KVC, [nk, 1, AT_TOK, 2 * AT_D], [AT_TOK * KVR, 0, KVR, 1]),
                                             lane=c, source=ZK,
                                             offset_parameter=value(self, "kfirst"),
                                             repeat_parameter=value(self, "nkv1"), managed=False)
            elif kind in (K_MG1, K_MG2):
                # core 3's (the column's 288 channels): x [MG2: the 8 columns' MG1 outs (core 3's
                # region of A) | h rows (1 shared, or n) | m rows (n)], then XD's weights (the
                # column's, xblocks objects of them)
                n = groups
                hr = 1 if flags & F_SHARED else n
                nxb = -(-n * MG_W // XO)
                if kind == K_MG1:
                    R = 2 * MG_OUT  # a core's region of A (bf16 places)
                    A_ = getattr(self, f"A{i}")
                    ds = [A_.drain(TAP((size(A_),), c * CORES * R, [MG_OUT // 4, CORES, YO], [YO, R, 1]), lane=c,
                                   wait=True, managed=False) for c in range(COLS)]
                else:
                    RR = CW * n  # a core's region of Y: the gated rows
                    ds = [Y.drain(TAP((size(Y),), c * CORES * RR, [RR // YO, CORES, YO], [YO, RR, 1]), lane=c, wait=True,
                                  managed=False) for c in range(COLS)]
                    ds += [YB.drain(TAP((size(YB),), c * CORES * YO, [CORES * YO], [1]), lane=c, wait=True,
                                    managed=False) for c in range(COLS)]
                for c in range(COLS):
                    used = 0
                    if kind == K_MG2:
                        R = 2 * MG_OUT
                        fill(self, i, "c", c, 3 * R, [COLS, R], [CORES * R, 1])
                        used += COLS * R
                    rowfill(self, i, "a", c, hr)
                    rowfill(self, i, "b", c, n)
                    used += (hr + n) * CW
                    pad(self, i, c, used)
                    fill(self, i, "d", c, c * nxb * XO, [nxb * XO], [1])
            elif kind == K_CV:
                Z = getattr(self, f"Z{getattr(self, f'z{i}')}")
                zk = getattr(self, f"z{i}")
                yd = getattr(self, f"yd{i}")
                Yd = Y if yd < 0 else getattr(self, f"Z{yd}")  # the out, or a state's row
                ds = [drain_row(Yd, c, getattr(self, f"yat{i}") if yd >= 0 else 0) for c in range(COLS)]
                row0 = flags & F_ROW0  # the cache's row 0 (no offset word)
                ds += [drain_row(Z, c, 0, None if row0 else value(self, "zat")) for c in range(COLS)]
                zwriter[("Z", zk)] = i
                if yd >= 0:
                    zwriter[("Z", yd)] = i
                for c in range(COLS):
                    rowfill(self, i, "a", c, kbs)
                    rowfill(self, i, "b", c, TAPS)
                    lane_a, _ = source(self, i, "a")  # the cache: wide rows
                    put(lane_a, TAP((size(Z),), c * WC + CS, [TAPS - 1, CW], [WD, 1]), lane=c, source=Z,
                                offset_parameter=None if row0 else value(self, "zfirst"), managed=False)
                    used = (kbs + TAPS + TAPS - 1) * CW
                    if flags & F_RES:
                        rowfill(self, i, "c", c, 1)
                        used += CW
                    pad(self, i, c, used)
            elif kind == K_AR1:
                ds = [Y.drain(TAP((size(Y),), c * CORES * PART, [PART // YO, CORES, YO], [YO, PART, 1]), lane=c, wait=True,
                              managed=False) for c in range(COLS)]
                for c in range(COLS):
                    used = 0
                    if kbs:
                        rowfill(self, i, "a", c, kbs)
                        used += kbs * CW
                    rowfill(self, i, "b", c, 1)
                    rowfill(self, i, "c", c, groups)
                    pad(self, i, c, used + (1 + groups) * CW)
            elif kind == K_AR2:
                for qi in range(groups):
                    ds += [drain_row(Y, c, qi * WD) for c in range(COLS)]
                if flags & F_NORM:
                    ds += [YB.drain(TAP((size(YB),), c * CORES * YO, [CORES * YO], [1]), lane=c, wait=True, managed=False)
                           for c in range(COLS)]
                # every column's cores' objects in turn (the drains above are by column: a column's own)
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [COLS * CORES * PART], [1])
                    if kbs:
                        rowfill(self, i, "b", c, kbs)
                    rowfill(self, i, "c", c, 1)
                    pad(self, i, c, COLS * CORES * PART + (kbs + 1) * CW)
            elif kind == K_AR3:
                for qi in range(groups):
                    ds += [drain_row(Y, c, qi * WD) for c in range(COLS)]
                for c in range(COLS):
                    fill(self, i, "a", c, 0, [COLS * CORES * YO], [1])
                    rowfill(self, i, "b", c, groups)
                    rowfill(self, i, "c", c, groups)
                    pad(self, i, c, COLS * CORES * YO + 2 * groups * CW)
            if os.environ.get("BONSAIAI_INKSTEP_BDLOG"):  # a measurement: a phase's descriptors
                print(f"bdlog phase {i} kind {kind} fills {sum(len(v) for v in DEFER.values())} drains {len(ds)}",
                      file=sys.stderr)
            flush()
            pending.append((i, ds, list(FILLS)))
            FILLS.clear()
        settle(SLOTS, set())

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

    def __call__(self, phases, values=None, z=(), za=()):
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
            lays = dict(p.get("lay", {}))
            for x in p.get("wide", ""):
                lays[x] = "wide"
            for x in "abcd":
                lx = lays.get(x, "compact")
                cs, rs, of = (WC, WD, CS) if lx == "wide" else (CW, D, 0) if lx == "compact" else lx
                kw.update({f"cs{x}{i}": cs, f"rs{x}{i}": rs, f"of{x}{i}": of,
                           f"ro{x}{i}": p.get("first", {}).get(x, 0),
                           f"rl{x}{i}": sum(1 << r for r in p.get("rl", {}).get(x, ()))})
            kw[f"yd{i}"] = p.get("yd", -1)
            kw[f"yat{i}"] = p.get("yat", 0)
            kw[f"imat{i}"] = p.get("imat", 0)
            kw[f"z{i}"] = p.get("z", 0)
            kw[f"an{i}"] = p.get("an", 16)
            for nm in ("qo", "ro", "so", "go", "ko", "vo", "dko"):
                kw[f"{nm}{i}"] = p.get(nm, 0)
        zs = list(z) + [self.dz] * (ZSLOTS - len(z))
        args += zs
        for k, zz in enumerate(zs):
            kw[f"zr{k}"] = int(np.prod(zz.shape))
        zas = list(za) + [self.dz] * (ZASLOTS - len(za))
        args += zas
        for k, zz in enumerate(zas):
            kw[f"zar{k}"] = int(np.prod(zz.shape))
        outs = self.op.step(*args, **kw, **(values or {}))
        # the step's outputs: the caches (InOut) first, then Y<i>, YB<i> by slot, image, rwo, junk
        outs = list(outs)
        res = dict(z=outs[:ZSLOTS], za=outs[ZSLOTS:ZSLOTS + ZASLOTS])
        rest = outs[ZSLOTS + ZASLOTS:]
        res["Y"] = [rest[2 * k] for k in range(SLOTS)]
        res["YB"] = [rest[2 * k + 1] for k in range(SLOTS)]
        res["image"], res["rwo"] = rest[2 * SLOTS], rest[2 * SLOTS + 1]
        res["A"] = [rest[2 * SLOTS + 3 + k] for k in range(SLOTS)]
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
    gu, dn, q8, f13, f2 = expert_tables(ck, l, I, d)
    E = gu.shape[0] // EXPERTS
    gu, dn = gu[: a.experts * E], dn[: a.experts * (dn.shape[0] // EXPERTS)]
    Wg, Wd = iron.param(gu), iron.param(dn)
    bias = ck.get(Pfx + "mlp.gate.bias").astype(np.float32)
    Prog = iron.param(route_program(bias, [(s_, 1, 0, 0) for s_ in range(8)]))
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

    # the previous command's routing weights (E1's), as T leaves them: 8 and zeros
    # (with the experts the check's scratchpad words pick: their down factors in the weights,
    # their gate-up factors after)
    picks = [int(v) for v in rng.choice(a.experts, TOP, replace=False)]
    rw_v = route_out(rng.uniform(0.5, 1.5, TOP))
    Rw = iron.param(rw_v)
    # a measurement: the command's first n phases alone
    NPH = int(os.environ.get("BONSAIAI_INKSTEP_PHASES", "10"))
    # (phase, the output's name in the step's results) of each output, in the reference's order
    OUTS = [(0, "act"), (2, "parts"), (4, "conv"), (5, "ar"), (7, "yq"), (9, "img"), (9, "wv")]

    class Graph(iron.Graph):
        def __init__(self):
            self.cache = iron.state((16, WD))

        def body(self, x, *, x0: Scratchpad[np.int32], x1: Scratchpad[np.int32], x2: Scratchpad[np.int32],
                 x3: Scratchpad[np.int32], x4: Scratchpad[np.int32], x5: Scratchpad[np.int32],
                 x6: Scratchpad[np.int32], x7: Scratchpad[np.int32], p: Scratchpad[np.int32]):
            ids = [x0, x1, x2, x3, x4, x5, x6, x7]
            gq = g_rows(6144) // (COLS * CORES * MT)
            fq = F_Q8 if q8 else 0
            # a layer's command: the previous layer's experts (by this command's scratchpad words)
            # and their convolution, the attention residual, a projection, the router, the routing
            # ordered so that a phase's input is two phases back or more (its drains settle
            # while an independent phase runs)
            ph = [dict(d=(K_E1, fq, I // MT // CORES, kbs_e), W=Wg, XA=x, XB=Rw, yn=TOP * I),
                  # the attention residual over 4 block states and x, 3 queries, normed
                  dict(d=(K_AR1, 0, 3, 4), XA=Blocks, XB=x, XC=Qs, yn=COLS * CORES * PART),
                  dict(d=(K_E2, fq, d // MT // CORES, kbs_d), W=Wd, sa=0, yn=TOP * d),
                  dict(d=(K_AR2, F_NORM, 3, 4), XB=Blocks, XC=x, sa=2 * 1, yn=3 * WD, ybn=COLS * CORES * YO),
                  # the experts' parts summed, convolved over the cache, plus x as the residual
                  dict(d=(K_CV, F_RES, 0, TOP), XB=Taps, XC=x, sa=2 * 2, yn=WD, z=0),
                  dict(d=(K_AR3, F_NORM, 3, 0), XC=Wns, sa=2 * 3 + 1, sb=2 * 3, wide="b", yn=3 * WD),
                  dict(d=(K_R, 0, 1, RK // RKT), W=Rt, XA=x, yn=COLS * EXPERTS * 2),
                  dict(d=(K_G, 0, gq, d // KT), W=Wq, XA=x, yn=g_rows(6144)),
                  dict(d=(K_T, 0, 0, 0), XB=Prog, sa=2 * 6, an=CORES * T_OUT),
                  dict(d=(K_T2, 0, 0, 0), sa=A_SRC + 8)]
            values = {**{f"e{c}": ids[c] * gub for c in range(COLS)}, **{f"d{c}": ids[c] * dnb for c in range(COLS)},
                      "zat": p * WD, "zfirst": iron.clamp(p * WD - 3 * WD, lo=0), "nprev": iron.clamp(p, hi=3)}
            # a measurement: the command n times (commands cut between: a step's layers)
            for _ in range(int(os.environ.get("BONSAIAI_INKSTEP_CMDS", "1")) - 1):
                call(ph[:NPH], values, z=[self.cache])
                iron.on_host(lambda: None)
            r = call(ph[:NPH], values, z=[self.cache])
            got = dict(act=lambda: r["Y"][0], parts=lambda: r["Y"][2], conv=lambda: r["Y"][4], ar=lambda: r["Y"][5],
                       yq=lambda: r["Y"][7], img=lambda: r["image"], wv=lambda: r["rwo"])
            return tuple(got[nm]() for k, nm in OUTS if k < NPH)

        def reference(self, x, p=None, **ids):
            xs = f32(x)
            yq = g_weight(np.asarray(Wq), 6144, d) @ xs
            rw = router_weight(np.asarray(Rt))
            chosen, w = ref.route(rw @ xs, bias.astype(np.float64), TOP, 8.0)
            img = np.zeros(IMAGE_FIRST + ROUTE_SLOTS + IMAGE_PAD, np.int32)
            img[:8] = chosen
            wv = route_out(w)
            pick = [ids[f"x{c}"] for c in range(COLS)]
            acts = []
            for c, e in enumerate(pick):
                g_, u_ = expert_unblock(np.asarray(Wg)[e * (gub // B) : (e + 1) * (gub // B)], q8, kbs_e, True)
                acts.append(ref.softcap_swiglu(f13[e] * (g_ @ xs), f13[e] * (u_ @ xs), 4.0, 25.0)
                            * f32(bf(f32(rw_v)[c] * f2[e])))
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
            want = dict(act=act, parts=parts, conv=widen(bf(conv)), ar=widen(bf(ar)), yq=bf(yqp), img=img, wv=wv)
            return tuple(want[nm] for k, nm in OUTS if k < NPH)

    gr = Graph()
    cg = gr.compile(x=(d,))
    m = export_graph(cg, a.out, "inkstep", dict(layer=l))
    print(cg.plan.report("inkstep"))
    x = bf(rng.standard_normal(d))
    # the cache's initial contents: the state's image in the bank (export_graph wrote zeros)
    write_check(gr, m, a.out, dict(x=x), {**{f"x{c}": picks[c] for c in range(COLS)}, "p": pos})
    cb = m["graph"]["buffers"]["cache"]
    with open(a.out / m["banks"]["scratch"]["image"], "r+b") as fh:
        fh.seek(cb["offset"])
        fh.write(widen(cache_v).tobytes())
    print(f"{a.out}: InkStep on layer {l}, experts {picks}")
    return 0


def _check_attn(a) -> int:
    """AP and AA on a layer's constants, random projections and caches: q' and the bias, and o."""
    import json as _json

    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    ck = ref.Checkpoint(a.checkpoint)
    cfg = ref.Config(_json.loads((Path(a.checkpoint) / "config.json").read_text()))
    l = a.layer
    sliding = cfg.sliding(l)
    A = ref.layer_prefix(l) + "attn."
    H, G, D, K = cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.taps
    assert (H, G, D, cfg.rel_extent_of(l)) == (G * AT_R, COLS, AT_D, AT_E)
    rng = np.random.default_rng(5)
    pos, rows = 5, int(os.environ.get("BONSAIAI_INKSTEP_ROWS", "64"))
    qs = ck.get(A + "q_l2_clip.scale").reshape(H, D)
    rs = ck.get(A + "rel_l2_clip.scale").reshape(H, 16)
    proj = ck.get(A + "rel_logits_proj.proj").reshape(16, AT_E)
    # the taps by lag (0 the token), the residual and the scale in
    if sliding:
        wk, wv = ck.get(A + "k_sconv.weight")[:, 0], ck.get(A + "v_sconv.weight")[:, 0]  # (C, K), K-1 the token
        tk = np.stack([wk[:, K - 1 - g] + (g == 0) for g in range(K)]) / math.sqrt(K + 1)
        tv = np.stack([wv[:, K - 1 - g] + (g == 0) for g in range(K)]) / math.sqrt(K + 1)
    else:
        sk, sv = ck.get(A + "k_sconv.static_w"), ck.get(A + "v_sconv.static_w")  # (K, C), 0 the token
        tk = np.stack([sk[g] + (g == 0) for g in range(K)]) / math.sqrt(2 * K + 1)
        tv = np.stack([sv[g] + (g == 0) for g in range(K)]) / math.sqrt(2 * K + 1)
    consts = []
    for c in range(COLS):
        taps = np.concatenate([np.concatenate([tk[g, c * D:(c + 1) * D], tv[g, c * D:(c + 1) * D]]) for g in range(K)])
        consts.append(np.concatenate([qs[AT_R * c:AT_R * (c + 1)].ravel(), rs[AT_R * c:AT_R * (c + 1)].ravel(), taps,
                                      np.ones(16), np.zeros(16)]))
    Consts = iron.param(bf(np.concatenate(consts + [proj.ravel()])))
    qc = bf(rng.standard_normal(8640) * 0.5)  # [q | gate | r | sinks (G x 8) | k | v]: a fused projection's
    kp = bf(rng.standard_normal(G * D + G * K) * 0.5)  # a full layer's k and its dynamic taps
    vp = bf(rng.standard_normal(G * D + G * K) * 0.5)
    KP, VP = iron.param(kp), iron.param(vp)
    ls_v = 1.0 if sliding else 1.7  # the log scaling at pos (a long context's, to see it)
    LS = iron.param(bf(np.full((rows, 16), ls_v)))
    kv0 = np.concatenate([ref.l2_clip(rng.standard_normal((rows, G, D)), cfg.qk_clip),
                          ref.unit_norm(rng.standard_normal((rows, G, D)))], -1)  # (rows, G, 2D)
    cc0 = bf(rng.standard_normal((rows, G, 2 * D)) * 0.5)

    def slack(v, n):  # (rows, G, n) in the caches' and outs' columns (SLACK after each)
        v = np.asarray(v).reshape(-1, G, n)
        return np.concatenate([v, np.zeros(v.shape[:-1] + (SLACK,), v.dtype)], -1).reshape(v.shape[0], -1)
    St = step_operator()
    call = Caller(St)

    class Graph(iron.Graph):
        def __init__(self):
            self.kv = iron.state((rows, KVR))
            self.cc = iron.state((rows, KVR))

        def body(self, x, *, p: Scratchpad[np.int32]):
            if sliding:
                ap = dict(d=(K_AP, 0, 0, 0), XA=x, XB=x, XC=x, XD=Consts, an=COLS * (AP_OUT + SLACK), qo=0, ro=6144,
                          ko=6592, vo=7616)
            else:
                ap = dict(d=(K_AP, F_DYN, 0, 0), XA=x, XB=KP, XC=VP, XD=Consts, an=COLS * (AP_OUT + SLACK), qo=0, ro=6144,
                          ko=0, vo=0, dko=G * D)
            aa = dict(d=(K_AA, 0, 0, 0), sa=A_SRC + 0, XB=x, XC=LS, so=6528, go=3072, an=COLS * (AT_R * D + SLACK))
            nkv = (p + AT_TOK) // AT_TOK
            only = os.environ.get("BONSAIAI_INKSTEP_APONLY") == "1"  # a measurement
            r = call([ap] if only else [ap, aa], dict(kvat=p * KVR, cfirst=iron.clamp(p * KVR - 3 * KVR, lo=0),
                                    nprev=iron.clamp(p, hi=3), nvalid=p + 1, nkv=nkv, nkv1=nkv - 1, kfirst=p * 0,
                                    lsat=p * 16), za=[self.kv, self.cc])
            return (r["A"][0],) if only else (r["A"][0], r["A"][1])

        def reference(self, x, p=None):
            qc_ = x  # noqa: F841
            q = f32(qc[:H * D]).reshape(H, D)
            rr = f32(qc[6144:6528]).reshape(H, 16)
            sinks = f32(qc[6528:6592]).reshape(G, 8)[:, :AT_R].reshape(H)
            if sliding:
                kraw, vraw = f32(qc[6592:7616]), f32(qc[7616:8640])
                dk = dv = np.zeros((G, K), np.float32)
            else:
                kraw, vraw = f32(kp[:G * D]), f32(vp[:G * D])
                dk, dv = f32(kp[G * D:]).reshape(G, K), f32(vp[G * D:]).reshape(G, K)
            win = f32(cc0[pos - 3:pos]).reshape(3, G, 2, D)  # (the caches' contents without the slack)

            def conv(xr, w, t, dyn):
                ext = np.concatenate([w, xr[None]], 0)  # (K, C), K-1 the token
                tt = f32(bf(t))
                acc = sum(ext[K - 1 - g] * tt[g] for g in range(K))
                if not sliding:
                    acc = acc + sum(ext[K - 1 - g] * np.repeat(dyn[:, g], D) for g in range(K)) / math.sqrt(2 * K + 1)
                return acc

            kc = conv(kraw, win[:, :, 0].reshape(3, G * D), tk, dk)
            vc = conv(vraw, win[:, :, 1].reshape(3, G * D), tv, dv)
            k = ref.l2_clip(kc.reshape(G, D), cfg.qk_clip)
            v = ref.unit_norm(vc.reshape(G, D), cfg.eps)
            q1 = ref.l2_clip(q, cfg.qk_clip, f32(bf(qs)))
            r1 = ref.l2_clip(rr, cfg.rel_clip, f32(bf(rs)))
            rel = f32(bf(r1)) @ f32(bf(proj))  # (H, E)
            ap_out = slack(np.concatenate([np.concatenate([q1[AT_R * c:AT_R * (c + 1)].ravel(),
                                                           rel[AT_R * c:AT_R * (c + 1)].ravel()]) for c in range(COLS)]),
                           AP_OUT)
            keys = np.concatenate([kv0[:pos, :, :D], k[None]])
            vals = np.concatenate([kv0[:pos, :, D:], v[None]])
            dist = pos - np.arange(pos + 1)
            bias = rel[:, np.clip(dist, 0, AT_E - 1)] * ls_v
            o = ref.attention(f32(bf(q1)) * ls_v, f32(bf(keys)), f32(bf(vals)), bias, sinks, 1 / math.sqrt(D))
            o = o.reshape(-1) / (1 + np.exp(-f32(qc[H * D:2 * H * D])))  # the output gate
            if os.environ.get("BONSAIAI_INKSTEP_APONLY") == "1":
                return (bf(ap_out),)
            return bf(ap_out), bf(slack(o.reshape(-1), AT_R * D))

    gr = Graph()
    cg = gr.compile(x=(8640,))
    m = export_graph(cg, a.out, "inkattn", dict(layer=l))
    print(cg.plan.report("inkattn"))
    write_check(gr, m, a.out, dict(x=qc), {"p": pos})
    with open(a.out / m["banks"]["scratch"]["image"], "r+b") as fh:
        for nm, v in (("kv", bf(slack(kv0, 2 * D))), ("cc", slack(cc0, 2 * D))):
            fh.seek(m["graph"]["buffers"][nm]["offset"])
            fh.write(np.asarray(v).tobytes())
    print(f"{a.out}: AP and AA on layer {l} ({'sliding' if sliding else 'full'})")
    return 0


def gate_weights(gates) -> tuple:
    """Message gates' (down (64, 2d), forget (d, 64), gain (d, 64)) as MG1's and MG2's XD: by
    column, by gate: MG1 the down's h part's rows by channel ([288][64]), then its m part's; MG2
    F's rows by rank ([64][288]), then G's; a column's padded to whole x objects."""
    n = len(gates)
    nxb = -(-n * MG_W // XO)
    w1, w2 = [], []
    for c in range(COLS):
        ch = slice(c * CW, (c + 1) * CW)
        a = np.concatenate([np.concatenate([np.asarray(dn)[:, :D][:, ch].T.ravel(), np.asarray(dn)[:, D:][:, ch].T.ravel()])
                            for dn, _, _ in gates])
        b = np.concatenate([np.concatenate([np.asarray(f)[ch].T.ravel(), np.asarray(g)[ch].T.ravel()])
                            for _, f, g in gates])
        w1.append(np.pad(a, (0, nxb * XO - a.size)))
        w2.append(np.pad(b, (0, nxb * XO - b.size)))
    return bf(np.concatenate(w1)), bf(np.concatenate(w2))


def mg_rows(y, n) -> np.ndarray:
    """MG2's out (column c's core 3 region) as rows (n, 2304)."""
    y = np.asarray(y).reshape(COLS, CORES, n, CW)[:, 3]
    return y.transpose(1, 0, 2).reshape(n, D)


def _check_gate(a) -> int:
    """MG1 and MG2: 3 message gates on one h (a sliding layer's), layer's own weights."""
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    ck = ref.Checkpoint(a.checkpoint)
    P = ref.layer_prefix(a.layer)
    gates = [(ck.get(P + f"controllers.{x}.down_weight"), ck.get(P + f"controllers.{x}.forget_weight"),
              ck.get(P + f"controllers.{x}.gain_weight")) for x in ("attn", "k", "v")]
    gates = [tuple(f32(bf(w)) for w in g) for g in gates]
    W1, W2 = (iron.param(w) for w in gate_weights(gates))
    rng = np.random.default_rng(7)
    m_v = bf(rng.standard_normal((3, D)) * 2)
    M = iron.param(m_v)
    St = step_operator()
    call = Caller(St)
    n = 3

    class Graph(iron.Graph):
        def body(self, x):
            r = call([dict(d=(K_MG1, F_SHARED, n, 0), XA=x, XB=M, XD=W1, an=COLS * CORES * 2 * MG_OUT),
                      dict(d=(K_MG2, F_SHARED, n, 0), XA=x, XB=M, sc=A_SRC + 0, XD=W2, yn=COLS * CORES * CW * n,
                           ybn=COLS * CORES * YO)])
            return r["Y"][1]

        def reference(self, x):
            h = f32(x)
            out = np.stack([ref.message_gate(h, f32(m_v[j]), *gates[j], 1e-6) for j in range(n)])
            y = np.zeros((COLS, CORES, n, CW), np.float32)
            y[:, 3] = out.reshape(n, COLS, CW).transpose(1, 0, 2)
            return bf(y.reshape(-1))

    gr = Graph()
    cg = gr.compile(x=(D,))
    m = export_graph(cg, a.out, "inkgate", dict(layer=a.layer))
    write_check(gr, m, a.out, dict(x=bf(rng.standard_normal(D) * 3)))
    print(f"{a.out}: MG1 and MG2 on layer {a.layer}'s gates")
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
    c = sub.add_parser("attn")
    c.add_argument("checkpoint")
    c.add_argument("out", type=Path)
    c.add_argument("--layer", type=int, default=0)
    c = sub.add_parser("gate")
    c.add_argument("checkpoint")
    c.add_argument("out", type=Path)
    c.add_argument("--layer", type=int, default=6)
    a = ap.parse_args(argv)
    return dict(attn=_check_attn, gate=_check_gate).get(a.cmd, _check)(a)


if __name__ == "__main__":
    sys.exit(main())
