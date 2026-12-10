"""A mixture of experts for prompt chunks (Qwen3.6-35B-A3B's), the host routing the chunk.

A decode step routes on the device (iron_moe.py): command B's scratchpad (16 words) takes the
8 experts' offsets. A prompt chunk of T tokens needs 8 T, so here the host routes it, between
two commands of the layer:

  A    ... the mixer, the residual h, the post-attention norm hn, the router's logits (T, n)
  host route: the top 8 of each token (route_chunk), the 8 T rows sorted by expert (plan), the
       experts' row counts and x's stream (stream_x): each expert's rows' k-blocks in turn
  B    MoEGroupGateUp: every expert's gate and up stream through the cores once, each expert's
       rows through its blocks as they pass (a = silu(G x) U x, the rows sorted by expert); then
       MoEGroupDown: every expert's down the same way (y_e = D a)
  host combine: h + the shared expert's output times its gate + each token's 8 rows of y times
       their routing weights (combine)

The streams are static: 8 T rows whatever the routing, the counts (data, the first objects on x's
channel) telling the cores how many of them each expert has. A core keeps an expert's rows'
accumulators (MOE_CAP rows); the host splits a chunk whose routing gives an expert more.

    python tools/amd/iron_moep.py check OUT [--experts 32] [--tokens 16]
    go run ./tools/amd/irongraph -tol 0.05 OUT
"""

import functools
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

TOP = 8
CAP = 256  # rows of one expert a core keeps (kernels/moe_rows.cc's MOE_CAP): a 256-token chunk's all
COUNTS = 512  # int32 words of the counts: each expert's (256 at most), then the padding rows' (256)
PAD = 256  # the counts' word of the padding rows
KT = 256  # in-features a k-block (iron_q4.K_TILE)


def route_chunk(logits, experts: int, top: int = TOP):
    """Each row's chosen experts (descending logit, ties to the lower index), their routing
    weights (softmax over the chosen, float32) and the shared expert's gate (sigmoid of logit
    ``experts``), as MoERoute does one row."""
    x = np.asarray(logits, np.float32)
    ids = np.argsort(-x[:, :experts], axis=1, kind="stable")[:, :top]
    v = np.take_along_axis(x, ids, axis=1)
    e = np.exp(v - v[:, :1])
    w = (e / e.sum(1, keepdims=True)).astype(bfloat16).astype(np.float32)
    shared = (1 / (1 + np.exp(-x[:, experts]))).astype(bfloat16).astype(np.float32)
    return ids.astype(np.int32), w, shared


def plan(ids, experts: int, C: int | None = None):
    """The rows sorted by expert: ``rows`` (8 C) the token of each, ``slot`` (T, 8) the row of
    each choice, and the counts (COUNTS int32: each expert's rows, then at PAD the padding rows'
    after them, 8 (C - T), whose x is zero and output unread)."""
    T, k = ids.shape
    C = T if C is None else C
    flat = ids.reshape(-1)
    order = np.argsort(flat, kind="stable")  # by expert, then by token
    rows = np.concatenate([order // k, np.full(k * (C - T), -1)]).astype(np.int32)
    slot = np.empty(T * k, np.int32)
    slot[order] = np.arange(T * k)
    counts = np.zeros(COUNTS, np.int32)
    counts[:experts] = np.bincount(flat, minlength=experts)[:experts]
    counts[PAD] = k * (C - T)
    return rows, slot.reshape(T, k), counts


def stream_x(hn, rows, counts, kt: int = 256):
    """MoEGroupGateUp's x: each expert's rows of hn, a k-block of all of them at a time, twice
    (the gate's pass over the expert's k-blocks, then the up's)."""
    hn = np.asarray(hn, bfloat16)
    K = hn.shape[1]
    out, at = [], 0
    for n in list(counts[:PAD]) + [counts[PAD]]:  # the padding rows' x last, zero
        if n:
            r = rows[at : at + n]
            x = np.where((r >= 0)[:, None], hn[np.maximum(r, 0)], bfloat16(0))
            x = x.reshape(n, K // kt, kt).transpose(1, 0, 2).reshape(-1)
            out += [x, x]
            at += n
    return np.concatenate(out) if out else np.zeros(0, bfloat16)


def counts_words(counts) -> np.ndarray:
    """The counts as the bf16 elements the x channel carries (their bytes)."""
    return np.asarray(counts, np.int32).view(bfloat16)


def combine(h, y, slot, w, shared_out, shared_gate):
    """h + shared_gate * shared_out + sum_k w[t, k] y[slot[t, k]], float32, rounded to bf16."""
    out = np.asarray(h, np.float32).copy()
    out += np.asarray(shared_gate, np.float32)[:, None] * np.asarray(shared_out, np.float32)
    yv = np.asarray(y, np.float32)
    for k in range(slot.shape[1]):
        out += w[:, k : k + 1] * yv[slot[:, k]]
    return out.astype(bfloat16)


def rows_of(xs, counts, K: int, kt: int = 256):
    """stream_x's inverse: the rows (8 T, K), sorted by expert (from the gate's pass)."""
    xs = np.asarray(xs)
    out, at = [], 0
    for n in list(counts[:PAD]) + [counts[PAD]]:
        if n:
            out.append(xs[at : at + n * K].reshape(K // kt, n, kt).transpose(1, 0, 2).reshape(n, K))
            at += 2 * n * K
    return np.concatenate(out)


TAIL = PAD + 1  # the counts' word of the tail objects (tiles: the x stream's fixed length's rest)


def tile_capacity(A: int, experts: int, sb: int) -> int:
    """The objects of sb rows a k-block's pass of the tiled x stream holds at most: every row, each
    expert's padded to sb."""
    return -(-(A + (sb - 1) * experts) // sb)


def stream_x_tiles(hn, rows, counts, sb: int, A: int, experts: int, kt: int = 256, passes: int = 2):
    """MoEGroupGateUp's x with objects of sb rows (group_operators' sb): each expert's rows' k-block
    an object of sb rows (zeros past its count), every k-block for the gate then for the up; then
    zero objects to the stream's fixed length, their count in counts[TAIL] (set here). The padding
    rows (counts[PAD]) have no x."""
    hn = np.asarray(hn, bfloat16)
    K = hn.shape[1]
    kbs = K // kt
    out, at, objs = [], 0, 0
    for n in counts[:PAD]:
        if n:
            r = rows[at : at + n]
            tiles = -(-n // sb)
            x = np.zeros((tiles * sb, K), bfloat16)
            x[:n] = np.where((r >= 0)[:, None], hn[np.maximum(r, 0)], bfloat16(0))
            # [kb][tile][row][kt]
            x = x.reshape(tiles, sb, kbs, kt).transpose(2, 0, 1, 3).reshape(-1)
            out += [x] * passes
            objs += passes * kbs * tiles
            at += n
    total = passes * kbs * tile_capacity(A, experts, sb)
    counts[TAIL] = total - objs
    out.append(np.zeros((total - objs) * sb * kt, bfloat16))
    return np.concatenate(out)


def rows_of_tiles(xs, counts, K: int, sb: int, kt: int = 256, passes: int = 2):
    """stream_x_tiles' inverse: the real rows (sorted by expert), from the gate's pass."""
    xs = np.asarray(xs)
    kbs = K // kt
    out, at = [], 0
    for n in counts[:PAD]:
        if n:
            tiles = -(-n // sb)
            x = xs[at : at + tiles * sb * K].reshape(kbs, tiles, sb, kt).transpose(1, 2, 0, 3).reshape(tiles * sb, K)
            out.append(x[:n])
            at += passes * tiles * sb * K
    return np.concatenate(out)


def _piece(n: int) -> int:
    """The largest length of 2048 bytes or under dividing n, in whole words (a BD dimension's
    pieces of a table's runs: q4nx's runs are whole 2048s, q2k's and q3k's blocks 2368 and 3392)."""
    for p in range(2048, 3, -4):
        if n % p == 0:
            return p
    raise ValueError(f"no piece of {n} bytes")


# FastFlowLM's Q4_K units (its Qwen4 decode overlay's experts, bonsaiai's internal/llm/flmdec): 32 rows x
# 256 in-features a unit; an expert's gate | up units [half 2][g 8][cb 8][gate, up], its down units
# [half 2][g 16][cb 2][2 row blocks] ("q4kf": the prompt chunk's operators read the same tables).
Q4KF_BYTES = 4736
Q4KF_GU_UNITS = 2 * 8 * 8 * 2  # an expert's gate | up units
Q4KF_DN_UNITS = 2 * 16 * 2 * 2


@functools.cache
def _q4kf_maps():
    """Index maps of a unit: each (row, col)'s code byte and shift, its scale's and minimum's bytes."""
    row = np.arange(32)[:, None].repeat(256, 1)
    col = np.arange(256)[None, :].repeat(32, 0)
    H, r, par = row // 16, (row % 16) // 2, row % 2
    hp = 2 * H + par
    kt, k = col // 8, col % 8
    g, i = kt // 4, r * 8 + k
    qb = 512 + 2048 * H + 1024 * par + 32 * kt + i // 2
    return qb, (i % 2) * 4, 64 * hp + 8 * g + r, 4608 + 16 * hp + 2 * r, 4672 + 16 * hp + 2 * r


def q4kf_unit(u) -> np.ndarray:
    """A Q4_K unit's (32, 256) float64 weights: q (S sc) + M mn."""
    u = np.asarray(u, np.uint8)
    qb, sh, sc, Si, Mi = _q4kf_maps()
    q = (u[qb] >> sh) & 15
    bf = lambda o: (u[o].astype(np.uint32) | (u[o + 1].astype(np.uint32) << 8)) << 16  # noqa: E731
    S = bf(Si).view(np.float32).astype(np.float64)
    M = bf(Mi).view(np.float32).astype(np.float64)
    return q * (S * u[sc]) + M * u[256 + sc]


def q4kf_gu_unit(e: int, h: int, g: int, cb: int, t: int) -> int:
    """The unit of expert e's half h, 32-row block g, in-features 256 cb .., gate (t 0) or up (t 1): a
    half's units [pair 4][cb 8][block 2][gate, up] (g = 2 pair + block; flmdec.GUUnit)."""
    return ((e * 2 + h) * 64 + (g // 2) * 16 + cb * 2 + g % 2) * 2 + t


def q4kf_gate_up(table, e: int, K: int = 2048, I: int = 512):
    """Expert e's gate (I, K) and up (I, K) from a gate | up table of Q4_K units."""
    t = np.asarray(table, np.uint8).reshape(-1, Q4KF_BYTES)
    g, u = np.zeros((I, K)), np.zeros((I, K))
    for h in range(2):
        for gg in range(8):
            for cb in range(8):
                rows = slice(256 * h + 32 * gg, 256 * h + 32 * gg + 32)
                g[rows, 256 * cb : 256 * cb + 256] = q4kf_unit(t[q4kf_gu_unit(e, h, gg, cb, 0)])
                u[rows, 256 * cb : 256 * cb + 256] = q4kf_unit(t[q4kf_gu_unit(e, h, gg, cb, 1)])
    return g, u


def q4kf_down(table, e: int, N: int = 2048, I: int = 512):
    """Expert e's down (N, I) from a down table of Q4_K units."""
    t = np.asarray(table, np.uint8).reshape(-1, Q4KF_BYTES)
    d = np.zeros((N, I))
    for h in range(2):
        for gg in range(16):
            for cb in range(2):
                for b in range(2):
                    u = (((e * 2 + h) * 16 + gg) * 2 + cb) * 2 + b
                    r0 = 1024 * h + 64 * gg + 32 * b
                    d[r0 : r0 + 32, 256 * cb : 256 * cb + 256] = q4kf_unit(t[u])
    return d


def _round_away(x):
    """Go's math.Round: halves away from zero."""
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


_FIT = [(np.float32(f), np.float32(sh)) for f in (1, 0.96, 0.92, 0.88, 0.84, 0.8) for sh in (0, 0.25, 0.5)]


def q4kf_quantize(w) -> np.ndarray:
    """Q4_K units (uint8 (rows/32, K/256, Q4KF_BYTES)) of w (rows, K), each 32 rows x 256 in-features
    as flmdec.QuantizeQ4KUnit makes them (the same float32 steps): a group of 32 in-features on 16
    levels spanning [min(lo, 0), hi], of a few step and offset candidates the least squared error;
    S and M a row's (bf16), sc and mn a group's."""
    from ml_dtypes import bfloat16 as bf

    w = np.asarray(w, np.float32)
    R, K = w.shape
    nb, nc = R // 32, K // 256
    # (nb, nc, 32 rows, 8 groups, 32)
    v = w.reshape(nb, 32, nc, 8, 32).transpose(0, 2, 1, 3, 4)
    lo = np.minimum(v.min(-1), np.float32(0))
    hi = np.maximum(v.max(-1), lo)
    step0 = (hi - lo) / np.float32(15)
    off0 = -lo
    best = np.full(step0.shape, np.inf, np.float32)
    bs, bo = step0.copy(), off0.copy()
    nz = step0 != 0
    safe = np.where(nz, step0, np.float32(1))
    for f, sh in _FIT:
        s = safe * f
        o = np.maximum(np.float32(0), off0 - sh * s)
        q = np.clip(_round_away((v + o[..., None]) / s[..., None]), 0, 15)
        d = q * s[..., None] - o[..., None] - v
        e = np.zeros(best.shape, np.float32)
        for k in range(32):  # Go's order of the sum
            e += d[..., k] * d[..., k]
        take = nz & (e < best)
        best = np.where(take, e, best)
        bs = np.where(take, s, bs)
        bo = np.where(take, o, bo)
    step, off = bs, bo
    S = (step.max(-1) / np.float32(255)).astype(bf).astype(np.float32)  # (nb, nc, 32)
    M = (off.max(-1) / np.float32(255)).astype(bf).astype(np.float32)
    Sg, Mg = S[..., None], M[..., None]
    sc = np.where(Sg > 0, np.minimum(255, _round_away(step / np.where(Sg > 0, Sg, 1))), 0).astype(np.int64)
    mn = np.where(Mg > 0, np.minimum(255, _round_away(off / np.where(Mg > 0, Mg, 1))), 0).astype(np.int64)
    a = Sg * sc.astype(np.float32)
    b = -Mg * mn.astype(np.float32)
    q = np.where(a[..., None] > 0, np.clip(_round_away((v - b[..., None]) / np.where(a > 0, a, 1)[..., None]), 0, 15), 0)
    q = q.astype(np.uint8).reshape(nb, nc, 32, 256)
    qb, shf, sci, Si, Mi = _q4kf_maps()
    out = np.zeros((nb, nc, Q4KF_BYTES), np.uint8)
    # the codes: two a byte (low nibble the even i)
    lowm = shf == 0
    np.add.at(out, (slice(None), slice(None), qb[lowm]), q[:, :, lowm])
    np.add.at(out, (slice(None), slice(None), qb[~lowm]), (q[:, :, ~lowm] << 4).astype(np.uint8))
    rows = np.arange(32)
    H, r, par = rows // 16, (rows % 16) // 2, rows % 2
    hp = 2 * H + par
    for g in range(8):
        out[:, :, 64 * hp + 8 * g + r] = sc[:, :, :, g]
        out[:, :, 256 + 64 * hp + 8 * g + r] = mn[:, :, :, g]
    Sb = S.astype(bf).view(np.uint16)
    Mb = (-M).astype(bf).view(np.uint16)
    so = 4608 + 16 * hp + 2 * r
    mo = 4672 + 16 * hp + 2 * r
    out[:, :, so] = (Sb & 255).astype(np.uint8)
    out[:, :, so + 1] = (Sb >> 8).astype(np.uint8)
    out[:, :, mo] = (Mb & 255).astype(np.uint8)
    out[:, :, mo + 1] = (Mb >> 8).astype(np.uint8)
    return out


def q4kf_expert(gate, up, down) -> tuple[np.ndarray, np.ndarray]:
    """An expert's gate | up units (Q4KF_GU_UNITS, in q4kf_gu_unit's order for expert 0) and its
    down units (Q4KF_DN_UNITS) from gate, up (I, K) and down (N, I)."""
    g, u, d = q4kf_quantize(gate), q4kf_quantize(up), q4kf_quantize(down)
    gu = np.zeros((Q4KF_GU_UNITS, Q4KF_BYTES), np.uint8)
    for h in range(2):
        for gg in range(8):
            for cb in range(8):
                gu[q4kf_gu_unit(0, h, gg, cb, 0)] = g[8 * h + gg, cb]
                gu[q4kf_gu_unit(0, h, gg, cb, 1)] = u[8 * h + gg, cb]
    dn = np.zeros((Q4KF_DN_UNITS, Q4KF_BYTES), np.uint8)
    for h in range(2):
        for gg in range(16):
            for cb in range(2):
                for b in range(2):
                    dn[(((h * 16) + gg) * 2 + cb) * 2 + b] = d[(1024 * h + 64 * gg + 32 * b) // 32, cb]
    return gu, dn


def rand_q4kf(rng, units: int) -> np.ndarray:
    """Random Q4_K units (the test host's fill_q4k): codes and 6-bit sub-scales, S about 2e-4 and
    M about -1e-3 a row; uint8 (units, Q4KF_BYTES)."""
    from ml_dtypes import bfloat16 as bf

    u = rng.integers(0, 256, (units, Q4KF_BYTES), dtype=np.uint8)
    u[:, :512] &= 63
    u[:, 4608:4672] = (2e-4 * (1 + rng.random((units, 32)))).astype(bf).view(np.uint8).reshape(units, 64)
    u[:, 4672:4736] = (-1e-3 * rng.random((units, 32))).astype(bf).view(np.uint8).reshape(units, 64)
    return u


def await_all(drains, fills) -> None:
    """A group operator's sequence ends once its outputs are drained AND its inputs are all sent.
    The outputs alone do not say so: with no padding rows (a chunk of exactly its rows' tokens, a
    decode step's one row) the cores still read the rest of x's stream and the tables of the experts
    after the last one with rows when the last output leaves, and the command ended with those
    transfers on the shim's channels: about one such command in a thousand then hung until amdxdna's
    timeout (4 to 7 of 2000 chunks of 256 tokens of a 4-layer model; the operators alone, 256 tokens
    and no padding, within 6000 runs, and never in 12000 with padding rows, whose zeros the cores
    write after reading everything)."""
    for d in drains:
        d.await_()
    for f in fills:
        f.await_()


def _picked_values(ns, letter: str, n: int) -> None:
    """A picked form's per-call byte offsets <letter>0 .. <letter>n-1 into a class body's namespace."""
    from aie.utils.compile.jit.params import per_call

    for i in range(n):
        ns[f"{letter}{i}"] = per_call(derive=lambda op: 0)


def _picked_value(op, name: str):
    """A picked group's offset: (the per-call value, 0), or (None, the bytes) where it is fixed."""
    v = op.value(name)
    return (v, 0) if v.per_call else (None, int(getattr(op, name)))


# Transfers a shim channel holds queued at once (its task queue is 4 deep: docs/design/moe.md)
QUEUED = 3


@functools.cache
def group_operators(experts: int = 256, cap: int = CAP, sb: int = 0, fmt: str = "q4", picked: bool = False):
    """MoEGroupGateUp and MoEGroupDown for tables of ``experts`` routed experts (the shared one
    after them is not read). ``sb`` > 0: MoEGroupGateUp's x in objects of sb rows
    (stream_x_tiles), multiplied on the matrix unit (moe_rows.cc's moe_gu_mm), and MoEGroupDown's
    rows four at a time on it (moe_dn_rows): each core expands an expert's strip of a block to bf16
    once (moe_gu_deq, moe_dn_deq) for all of the expert's rows."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator
    from iron_q4 import CB, FORMATS, K_TILE, KQ_BITS, dequantize_fmt

    if fmt != "q4" and not sb:
        raise ValueError(f"group_operators: {fmt} tables with the tiles (sb) alone")
    flm = fmt == "q4kf"  # FastFlowLM's Q4_K units in its layout (the decode overlay's tables)
    # picked: the tables hold every expert, and the operators read ``experts`` of them (a decode
    # step's 8), group i the expert at the per-call byte offset e<i> of the gate | up table and
    # d<i> of the down's: a run of the table a group, not the whole table past the cores
    if picked and not flm:
        raise ValueError("group_operators: picked experts with q4kf tables alone")
    if flm:  # a core holds the gate's and the up's expansions and a block's 2 units twice: its rows'
        cap = min(cap, 112)  # accumulators fit for 112
    B = Q4KF_BYTES if flm else FORMATS[fmt]
    table_fmt = fmt  # the operators' param of the same name hides fmt in their bodies

    def dequantize(q, n, k):
        return dequantize_fmt(q, n, k, table_fmt)
    from iron_moe_ops import silu

    MT = CB // 2
    cols = 8
    blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
    half_t = np.ndarray[(MT,), np.dtype[bfloat16]]
    cnt_t = np.ndarray[(COUNTS,), np.dtype[np.int32]]
    ST = MT // 2  # a gate-up core's strip of a block (moe_rows.cc's ST)
    strip_t = np.ndarray[(ST,), np.dtype[bfloat16]]
    acc_t = np.ndarray[(cap * ST,), np.dtype[np.float32]]

    def kernel(name, args):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        return ExternalFunction(
            name, arg_types=args, source_file=str(here / "moe_rows.cc"),
            include_dirs=[str(kdir / "flm_gemma4"), str(kdir), config.cxx_header_path()],
            compile_flags=[f"-DMOE_CAP={cap}"] + ([f"-DMOE_SB={sb}"] if sb else [])
            + ([f"-DKQ_BITS={KQ_BITS[fmt]}"] if fmt in KQ_BITS else []) + (["-DQ4KF"] if flm else []),
            object_file_name=f"moe_rows_{cap}" + (f"_sb{sb}" if sb else "") + ("" if fmt == "q4" else f"_{fmt}") + ".o")

    def i32(v):
        return index.casts(T.i32(), v)

    def i32c(v: int):
        from aie.extras.dialects import arith

        return arith.constant(v, T.i32())

    def count_of(cnt, e):
        return index.casts(T.index(), cnt[e])

    def halves(n):
        """n // 2 and n % 2 (index values)."""
        from aie.extras.dialects import arith

        two = arith.constant(2, index=True)
        return arith.divui(n, two), arith.remui(n, two)

    def arith_mulc(p, k: int):
        from aie.extras.dialects import arith

        return arith.muli(p, arith.constant(k, index=True))

    def ceil_div(n, k: int):
        """(n + k - 1) // k (index values)."""
        from aie.extras.dialects import arith

        return arith.divui(arith.addi(n, arith.constant(k - 1, index=True)), arith.constant(k, index=True))

    def arith_mul2(p):
        from aie.extras.dialects import arith

        return arith.muli(p, arith.constant(2, index=True))

    def arith_sub1(n):
        from aie.extras.dialects import arith

        return arith.subi(n, arith.constant(1, index=True))

    class MoEGroupGateUp(Operator):
        """``a = silu(G_e x) * (U_e x)`` for each of the A rows, the rows sorted by expert and
        ``x`` in stream_x's order, ``counts`` the experts' rows. Column c reads every expert's
        column blocks 2c and 2c + 1 (gate and up of out-features 64 c ..), each block to two of
        its four cores, a strip (16 out-features) each: a core keeps 16 accumulators of the gate
        and of the up a row, so cap rows of an expert fit; a is (A, NE)."""

        rows: int = param(array=True)  # blocks in the table
        A: int = param(array=True)  # rows: 8 a token
        K: int = param(array=True)
        NE: int = param(array=True)
        columns: int = param(default=cols, init=False, array=True)
        fmt: str = param(default=table_fmt, init=False, array=True)  # the tables' blocks
        AK: int = param(derive=lambda op: 2 * op.A * op.K, repr=False)  # x twice
        ANE: int = param(derive=lambda op: op.A * op.NE, repr=False)

        W = In(rows, B, dtype=np.uint8, obj_shape=(2, B), per=(columns,))
        counts = In(2 * COUNTS, obj_shape=(K_TILE,), per=(columns,), replicate=True)  # 4 objects
        x = In(AK, obj_shape=(K_TILE,), per=(columns,), replicate=True)
        a = Out(ANE, obj_shape=(CB,), per=(columns,))

        def validate(self):
            if self.NE != cols * CB:
                raise ValueError(f"MoEGroupGateUp: NE {self.NE} is 64 out-features a column")

        def expert_bytes(self) -> int:
            return 2 * self.NE // CB * (self.K // K_TILE) * 2 * B

        def build(self) -> Built:
            kbs = self.K // K_TILE
            k_counts = kernel("moe_rows_counts", [self.counts.obj_type, cnt_t, np.int32, np.int32])
            k_pad = kernel("moe_gu_pad", [strip_t])
            k_zero = kernel("moe_gu_zero", [acc_t, acc_t])
            k_acc = kernel("moe_gu_acc", [blk_t, self.x.obj_type, acc_t, np.int32, np.int32])
            k_acc2 = kernel("moe_gu_acc2", [blk_t, self.x.obj_type, self.x.obj_type, acc_t, np.int32, np.int32])
            k_glu = kernel("moe_gu_glu", [acc_t, acc_t, np.int32, strip_t])
            w_l3 = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(cols)]
            w_l1 = [f.cons().split([0, B], obj_types=[blk_t, blk_t], depths=[2, 2], tile=AnyMemTile)
                    for f in w_l3]
            x_l3 = [ObjectFifo(self.x.obj_type, depth=2) for _ in range(cols)]
            x_l1 = [f.cons().forward(obj_type=self.x.obj_type, depth=4, tile=AnyMemTile) for f in x_l3]
            a_l3 = [ObjectFifo(self.a.obj_type, depth=2) for _ in range(cols)]
            a_l1 = [f.prod().join([0, ST, 2 * ST, 3 * ST], obj_types=[strip_t] * 4, depths=[2] * 4,
                                  tile=AnyMemTile) for f in a_l3]

            def core(w_f, x_f, y_f, cnt, g, u, kc, kz, kacc, kacc2, kglu, kpad, h):
                for part in range(4):
                    c = x_f.acquire(1)
                    kc(c, cnt, i32c(part), i32c(COUNTS // 4))
                    x_f.release(1)
                kz(g, u)
                for e in range_(experts):
                    n = count_of(cnt, e)
                    two, one = halves(n)  # rows two at a time, then the odd one
                    for acc in (g, u):  # the table's order: the gate's k-blocks, then the up's
                        for _ in range_(kbs):
                            b = w_f.acquire(1)
                            for p in range_(two):
                                xt = x_f.acquire(2)
                                kacc2(b, xt[0], xt[1], acc, i32(arith_mul2(p)), i32c(h))
                                x_f.release(2)
                            for _ in range_(one):
                                xt = x_f.acquire(1)
                                kacc(b, xt, acc, i32(arith_sub1(n)), i32c(h))
                                x_f.release(1)
                            w_f.release(1)
                    for r in range_(n):
                        y = y_f.acquire(1)
                        kglu(g, u, i32(r), y)
                        y_f.release(1)
                pad = count_of(cnt, PAD)  # the padding rows: their x read past, zeros out
                for _ in range_(2 * kbs):
                    for _ in range_(pad):
                        x_f.acquire(1)
                        x_f.release(1)
                for _ in range_(pad):
                    y = y_f.acquire(1)
                    kpad(y)
                    y_f.release(1)

            workers = []
            for i in range(cols):
                for j in range(2):  # the block, then its strip: out-features 32 j + 16 h ..
                    for h in range(2):
                        cnt, g, u = Buffer(cnt_t), Buffer(acc_t), Buffer(acc_t)
                        fn = lambda w_f, x_f, y_f, cnt, g, u, kc, kz, ka, ka2, kg, kp, h=h: core(  # noqa: E731
                            w_f, x_f, y_f, cnt, g, u, kc, kz, ka, ka2, kg, kp, h)
                        workers.append(Worker(fn, [w_l1[i][j].cons(), x_l1[i].cons(), a_l1[i][2 * j + h].prod(),
                                                   cnt, g, u, k_counts, k_zero, k_acc, k_acc2, k_glu, k_pad]))
            self.W.bind([f.prod() for f in w_l3])
            self.counts.bind([f.prod() for f in x_l3])
            self.x.bind([f.prod() for f in x_l3])
            self.a.bind([f.cons() for f in a_l3])
            return Built(workers, [])

        def sequence(self, rt):
            A, K, NE = self.A, self.K, self.NE
            eb = self.expert_bytes()
            cbb = (K // K_TILE) * 2 * B  # a column block's bytes
            total = self.rows * B
            drains = [self.a.drain(TAP((A * NE,), c * CB, [A, CB], [NE, 1]), lane=c, wait=True,
                                   managed=False) for c in range(cols)]
            fills = []
            for c in range(cols):
                self.counts.fill(TAP((2 * COUNTS,), 0, [2 * COUNTS], [1]), lane=c, managed=False)
                fills.append(self.x.fill(TAP((2 * A * K,), 0, [2 * A * K], [1]), lane=c, wait=True, managed=False))
            run = 2 * cbb
            piece = _piece(run)  # each expert's two column blocks, in pieces a BD dimension takes
            for c in range(cols):
                fills.append(self.W.fill(TAP((total,), 2 * c * cbb, [experts, run // piece, piece], [eb, piece, 1]),
                                         lane=c, wait=True, managed=False))
            await_all(drains, fills)

        def ops(self) -> int:
            return 2 * 2 * self.A * self.NE * self.K

        def reference(self, W, counts, x):
            eb = self.expert_bytes()
            flat = np.asarray(W, np.uint8).reshape(-1)
            allc = np.asarray(counts).view(np.int32)
            cnt = allc[:experts]
            xr = rows_of(np.asarray(x, np.float64), allc, self.K)
            out, at = [], 0
            for e, n in enumerate(cnt):
                if not n:
                    continue
                gu = dequantize(flat[e * eb : (e + 1) * eb], 2 * self.NE, self.K).astype(np.float64)
                gu = gu.reshape(self.NE // CB, 2, CB, self.K)
                xe = xr[at : at + n]
                g = xe @ gu[:, 0].reshape(self.NE, self.K).T
                u = xe @ gu[:, 1].reshape(self.NE, self.K).T
                out.append(silu(g) * u)
                at += n
            out.append(np.zeros((allc[PAD], self.NE)))
            return np.concatenate(out).astype(bfloat16).reshape(-1)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.05, 1e-2, note="q4nx partial sums in bf16, SiLU's tanh")

    class MoEGroupGateUpTiles(Operator):
        """MoEGroupGateUp with x in objects of ``sb`` rows (stream_x_tiles): a core takes an
        expert's rows ``sb`` at a time through each block of its strip on the matrix unit
        (moe_gu_deq once a block and expert, then moe_gu_mm a tile), the objects past the experts'
        (counts[TAIL]) read past. a is (A, NE) as MoEGroupGateUp's, the padding rows' zeros."""

        rows: int = param(array=True)  # blocks in the table
        A: int = param(array=True)  # rows: 8 a token
        K: int = param(array=True)
        NE: int = param(array=True)
        columns: int = param(default=cols, init=False, array=True)
        fmt: str = param(default=table_fmt, init=False, array=True)  # the tables' blocks
        SB: int = param(default=sb, init=False, array=True)
        PICKED: int = param(default=experts if picked else 0, init=False, array=True)
        if picked:
            _picked_values(locals(), "e", experts)
        OBJ: int = param(derive=lambda op: sb * K_TILE, repr=False)
        AK: int = param(derive=lambda op: (1 if flm else 2) * (op.K // K_TILE) * tile_capacity(op.A, experts, sb) * sb * K_TILE,
                        repr=False)
        ANE: int = param(derive=lambda op: op.A * op.NE, repr=False)

        W = In(rows, B, dtype=np.uint8, obj_shape=(4 if flm else 2, B), per=(columns,))
        counts = In(OBJ, obj_shape=(OBJ,), per=(columns,), replicate=True)  # one object
        x = In(AK, obj_shape=(OBJ,), per=(columns,), replicate=True)
        a = Out(ANE, obj_shape=(CB,), per=(columns,))

        def validate(self):
            if self.NE != cols * CB or 2 * COUNTS > self.OBJ:
                raise ValueError(f"MoEGroupGateUpTiles: NE {self.NE}, objects of {self.OBJ}")

        def expert_bytes(self) -> int:
            if flm:
                return Q4KF_GU_UNITS * B
            return 2 * self.NE // CB * (self.K // K_TILE) * 2 * B

        def build(self) -> Built:
            kbs = self.K // K_TILE
            obj_t = np.ndarray[(self.OBJ,), np.dtype[bfloat16]]
            acc_tt = np.ndarray[((cap + sb) * ST,), np.dtype[np.float32]]
            k_counts = kernel("moe_rows_counts", [obj_t, cnt_t, np.int32, np.int32])
            k_pad = kernel("moe_gu_pad", [strip_t])
            k_zero = kernel("moe_gu_zero", [acc_tt, acc_tt])
            wg_t = np.ndarray[(K_TILE // 8 * 128,), np.dtype[bfloat16]]
            k_deq = kernel("moe_gu_deq", [blk_t, wg_t, np.int32])
            k_deq2 = kernel("moe_gu_deq2", [np.ndarray[(2 * B,), np.dtype[np.uint8]], wg_t, wg_t, np.int32]) if flm else None
            k_mm = kernel("moe_gu_mm", [wg_t, obj_t, acc_tt, np.int32])
            k_glu = kernel("moe_gu_glu", [acc_tt, acc_tt, np.int32, strip_t])
            w_l3 = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(cols)]
            pair_t = np.ndarray[(2 * B,), np.dtype[np.uint8]]
            if flm:  # a k-block's 4 units [block][gate, up]: a block's 2 to its 2 cores
                w_l1 = [f.cons().split([0, 2 * B], obj_types=[pair_t, pair_t], depths=[2, 2], tile=AnyMemTile)
                        for f in w_l3]
            else:
                w_l1 = [f.cons().split([0, B], obj_types=[blk_t, blk_t], depths=[2, 2], tile=AnyMemTile)
                        for f in w_l3]
            x_l3 = [ObjectFifo(obj_t, depth=2) for _ in range(cols)]
            x_l1 = [f.cons().forward(obj_type=obj_t, depth=2, tile=AnyMemTile) for f in x_l3]
            a_l3 = [ObjectFifo(self.a.obj_type, depth=2) for _ in range(cols)]
            a_l1 = [f.prod().join([0, ST, 2 * ST, 3 * ST], obj_types=[strip_t] * 4, depths=[2] * 4,
                                  tile=AnyMemTile) for f in a_l3]

            def core(w_f, x_f, y_f, cnt, g, u, wg, kc, kz, kdeq, kmm, kg, kp, h):
                c = x_f.acquire(1)
                kc(c, cnt, i32c(0), i32c(COUNTS))
                x_f.release(1)
                kz(g, u)
                for e in range_(experts):
                    n = count_of(cnt, e)
                    tiles = ceil_div(n, sb)
                    for acc in (g, u):  # the table's order: the gate's k-blocks, then the up's
                        for _ in range_(kbs):
                            b = w_f.acquire(1)
                            kdeq(b, wg, i32c(h))  # the strip's weights once, for every tile
                            w_f.release(1)
                            for t in range_(tiles):
                                xt = x_f.acquire(1)
                                kmm(wg, xt, acc, i32(arith_mulc(t, sb)))
                                x_f.release(1)
                    for r in range_(n):
                        y = y_f.acquire(1)
                        kg(g, u, i32(r), y)
                        y_f.release(1)
                for _ in range_(count_of(cnt, TAIL)):  # the stream's fixed length's rest
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(count_of(cnt, PAD)):  # the padding rows: zeros out
                    y = y_f.acquire(1)
                    kp(y)
                    y_f.release(1)

            def core_flm(w_f, x_f, y_f, cnt, g, u, wg, wu, kc, kz, kdeq2, kmm, kg, kp, h):
                """FastFlowLM's units in bonsaiai's layout: a k-block's gate and up of the core's block
                expanded once (strip h), x's k-block tiles once, used for both."""
                c = x_f.acquire(1)
                kc(c, cnt, i32c(0), i32c(COUNTS))
                x_f.release(1)
                kz(g, u)
                for e in range_(experts):
                    n = count_of(cnt, e)
                    tiles = ceil_div(n, sb)
                    for _ in range_(kbs):
                        b = w_f.acquire(1)
                        kdeq2(b, wg, wu, i32c(h))
                        w_f.release(1)
                        for t in range_(tiles):
                            xt = x_f.acquire(1)
                            kmm(wg, xt, g, i32(arith_mulc(t, sb)))
                            kmm(wu, xt, u, i32(arith_mulc(t, sb)))
                            x_f.release(1)
                    for r in range_(n):
                        y = y_f.acquire(1)
                        kg(g, u, i32(r), y)
                        y_f.release(1)
                for _ in range_(count_of(cnt, TAIL)):
                    x_f.acquire(1)
                    x_f.release(1)
                for _ in range_(count_of(cnt, PAD)):
                    y = y_f.acquire(1)
                    kp(y)
                    y_f.release(1)

            workers = []
            for i in range(cols):
                for j in range(2):  # the block, then its strip: out-features 32 j + 16 h ..
                    for h in range(2):
                        cnt, g, u, wg = Buffer(cnt_t), Buffer(acc_tt), Buffer(acc_tt), Buffer(wg_t)
                        if flm:
                            wu = Buffer(wg_t)
                            fn = lambda w_f, x_f, y_f, cnt, g, u, wg, wu, kc, kz, kq, km, kg, kp, h=h: core_flm(  # noqa: E731
                                w_f, x_f, y_f, cnt, g, u, wg, wu, kc, kz, kq, km, kg, kp, h)
                            workers.append(Worker(fn, [w_l1[i][j].cons(), x_l1[i].cons(), a_l1[i][2 * j + h].prod(),
                                                       cnt, g, u, wg, wu, k_counts, k_zero, k_deq2, k_mm, k_glu, k_pad]))
                            continue
                        fn = lambda w_f, x_f, y_f, cnt, g, u, wg, kc, kz, kq, km, kg, kp, h=h: core(  # noqa: E731
                            w_f, x_f, y_f, cnt, g, u, wg, kc, kz, kq, km, kg, kp, h)
                        workers.append(Worker(fn, [w_l1[i][j].cons(), x_l1[i].cons(), a_l1[i][2 * j + h].prod(),
                                                   cnt, g, u, wg, k_counts, k_zero, k_deq, k_mm, k_glu, k_pad]))
            self.W.bind([f.prod() for f in w_l3])
            self.counts.bind([f.prod() for f in x_l3])
            self.x.bind([f.prod() for f in x_l3])
            self.a.bind([f.cons() for f in a_l3])
            return Built(workers, [])

        def sequence(self, rt):
            A, K, NE = self.A, self.K, self.NE
            eb = self.expert_bytes()
            cbb = (K // K_TILE) * 2 * B
            total = self.rows * B
            drains = [self.a.drain(TAP((A * NE,), c * CB, [A, CB], [NE, 1]), lane=c, wait=True,
                                   managed=False) for c in range(cols)]
            fills = []
            for c in range(cols):
                self.counts.fill(TAP((self.OBJ,), 0, [self.OBJ], [1]), lane=c, managed=False)
                fills.append(self.x.fill(TAP((self.AK,), 0, [self.AK // 1024, 1024], [1024, 1]), lane=c, wait=True,
                                         managed=False))
            if flm and picked:  # an expert's run at its per-call offset, QUEUED of them a channel at once
                run, piece = 32 * B, B // 2
                for e0 in range(0, experts, QUEUED):
                    wave = []
                    last = min(experts, e0 + QUEUED) - 1
                    for e in range(e0, last + 1):
                        v, fixed = _picked_value(self, f"e{e}")
                        for c in range(cols):
                            at = ((c // 4) * 64 + (c % 4) * 16) * 2 * B + fixed
                            f = self.W.fill(TAP((total,), at, [run // piece, piece], [piece, 1]), lane=c,
                                            offset_parameter=v, wait=e == last, managed=False)
                            if e == last:  # a channel's transfers end in turn: its last one's end
                                wave.append(f)
                    for f in wave:
                        f.await_()
            elif flm:  # column c: half c / 4's pair c % 4 (blocks 2 (c % 4), + 1), 32 units of an expert
                run, piece = 32 * B, B // 2
                for c in range(cols):
                    at = ((c // 4) * 64 + (c % 4) * 16) * 2 * B
                    fills.append(self.W.fill(TAP((total,), at, [experts, run // piece, piece], [eb, piece, 1]), lane=c,
                                             wait=True, managed=False))
            else:
                run = 2 * cbb
                piece = _piece(run)
                for c in range(cols):
                    fills.append(self.W.fill(TAP((total,), 2 * c * cbb, [experts, run // piece, piece], [eb, piece, 1]),
                                             lane=c, wait=True, managed=False))
            await_all(drains, fills)

        def ops(self) -> int:
            return 2 * 2 * self.A * self.NE * self.K

        def reference(self, W, counts, x, **off):
            eb = self.expert_bytes()
            flat = np.asarray(W, np.uint8).reshape(-1)
            allc = np.asarray(counts).view(np.int32)
            cnt = allc[:experts]
            xr = rows_of_tiles(np.asarray(x, np.float64), allc, self.K, sb, passes=1 if flm else 2)
            out, at = [], 0
            for e, n in enumerate(cnt):
                if not n:
                    continue
                xe = xr[at : at + n]
                if flm:
                    gw, uw = q4kf_gate_up(flat, int(off[f"e{e}"]) // eb if picked else e, self.K, self.NE)
                    g, u = xe @ gw.T, xe @ uw.T
                else:
                    gu = dequantize(flat[e * eb : (e + 1) * eb], 2 * self.NE, self.K).astype(np.float64)
                    gu = gu.reshape(self.NE // CB, 2, CB, self.K)
                    g = xe @ gu[:, 0].reshape(self.NE, self.K).T
                    u = xe @ gu[:, 1].reshape(self.NE, self.K).T
                out.append(silu(g) * u)
                at += n
            out.append(np.zeros((allc[PAD], self.NE)))
            return np.concatenate(out).astype(bfloat16).reshape(-1)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.05, 1e-2, note="q4nx dequantized to bf16, the matrix unit's float sums")

    class MoEGroupDown(Operator):
        """``y = D_e a`` for each of the A rows (sorted by expert, a (A, KE)): column c keeps
        out-features 256 c .. 256 c + 255, a column block (64) of every expert at a time, its
        two blocks of 32 each to two of its four cores, a strip (16) each; y is (A, N), without
        the routing weights or the residual (the host's combine). With ``sb``, a core expands its
        strip of an expert's column block to bf16 once (moe_dn_deq) and takes the expert's rows
        four at a time on the matrix unit (moe_dn_rows; the rest one at a time)."""

        aiecc_flags = ("--reclaim-runtime-bds",)

        rows: int = param(array=True)
        A: int = param(array=True)
        KE: int = param(array=True)
        N: int = param(array=True)
        columns: int = param(default=cols, init=False, array=True)
        fmt: str = param(default=table_fmt, init=False, array=True)  # the tables' blocks
        AKE: int = param(derive=lambda op: op.A * op.KE, repr=False)
        AN: int = param(derive=lambda op: op.A * op.N, repr=False)
        PICKED: int = param(default=experts if picked else 0, init=False, array=True)
        if picked:
            _picked_values(locals(), "d", experts)

        W = In(rows, B, dtype=np.uint8, obj_shape=(2, B), per=(columns,))
        counts = In(2 * COUNTS, obj_shape=(KE,), per=(columns,), replicate=True)  # 2 objects
        a = In(AKE, obj_shape=(KE,), per=(columns,), replicate=True)
        y = Out(AN, obj_shape=(CB,), per=(columns,))

        def validate(self):
            if self.KE != 2 * K_TILE:
                raise ValueError(f"MoEGroupDown: KE {self.KE} is two k-blocks")
            if self.N % (cols * CB):
                raise ValueError(f"MoEGroupDown: N {self.N} is whole column blocks a column")

        def expert_bytes(self) -> int:
            if flm:
                return Q4KF_DN_UNITS * B
            return self.N // CB * (self.KE // K_TILE) * 2 * B

        def build(self) -> Built:
            per = self.N // CB // cols  # column blocks a column
            k_counts = kernel("moe_rows_counts", [self.counts.obj_type, cnt_t, np.int32, np.int32])
            k_down = kernel("moe_dn", [blk_t, blk_t, self.a.obj_type, strip_t, np.int32])
            k_down2 = kernel("moe_dn2", [blk_t, blk_t, self.a.obj_type, self.a.obj_type, strip_t, strip_t,
                                         np.int32])
            k_pad = kernel("moe_gu_pad", [strip_t])
            wd_t = np.ndarray[(2 * K_TILE // 8 * 128,), np.dtype[bfloat16]]
            k_deq = kernel("moe_dn_deq", [blk_t, blk_t, wd_t, np.int32]) if sb else None
            k_rows = kernel("moe_dn_rows", [wd_t] + [self.a.obj_type] * 4 + [strip_t] * 4) if sb else None
            dx = 8 if sb else 4  # rows a core holds: tiles of 4 double-buffered
            w_l3 = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(cols)]
            w_l1 = [f.cons().split([0, B], obj_types=[blk_t, blk_t], depths=[2, 2], tile=AnyMemTile)
                    for f in w_l3]
            x_l3 = [ObjectFifo(self.a.obj_type, depth=2) for _ in range(cols)]
            x_l1 = [f.cons().forward(obj_type=self.a.obj_type, depth=dx, tile=AnyMemTile) for f in x_l3]
            y_l3 = [ObjectFifo(self.y.obj_type, depth=2) for _ in range(cols)]
            y_l1 = [f.prod().join([0, ST, 2 * ST, 3 * ST], obj_types=[strip_t] * 4, depths=[dx] * 4,
                                  tile=AnyMemTile) for f in y_l3]

            def core_tiles(w_f, x_f, y_f, cnt, wd, kc, kdeq, krows, kpad, h):
                """An expert's strip as bf16 weights once (moe_dn_deq), then its rows four at a time
                on the matrix unit (moe_dn_rows), the rest one at a time."""
                from aie.extras.dialects import arith

                for part in range(2):
                    c = x_f.acquire(1)
                    kc(c, cnt, i32c(part), i32c(COUNTS // 2))
                    x_f.release(1)
                pad = count_of(cnt, PAD)
                four = arith.constant(4, index=True)
                for _ in range_(per):
                    for e in range_(experts):
                        n = count_of(cnt, e)
                        b = w_f.acquire(2)  # k-blocks 0 and 1 of the column block
                        kdeq(b[0], b[1], wd, i32c(h))
                        w_f.release(2)
                        for _ in range_(arith.divui(n, four)):
                            xt, y = x_f.acquire(4), y_f.acquire(4)
                            krows(wd, xt[0], xt[1], xt[2], xt[3], y[0], y[1], y[2], y[3])
                            x_f.release(4)
                            y_f.release(4)
                        for _ in range_(arith.remui(n, four)):
                            xt, y = x_f.acquire(1), y_f.acquire(1)
                            krows(wd, xt, xt, xt, xt, y, y, y, y)
                            x_f.release(1)
                            y_f.release(1)
                    for _ in range_(pad):  # the padding rows: x read past, zeros out
                        x_f.acquire(1)
                        y = y_f.acquire(1)
                        kpad(y)
                        x_f.release(1)
                        y_f.release(1)

            def core(w_f, x_f, y_f, cnt, kc, kd, kd2, kpad, h):
                for part in range(2):
                    c = x_f.acquire(1)
                    kc(c, cnt, i32c(part), i32c(COUNTS // 2))
                    x_f.release(1)
                pad = count_of(cnt, PAD)
                for _ in range_(per):
                    for e in range_(experts):
                        n = count_of(cnt, e)
                        two, one = halves(n)
                        b = w_f.acquire(2)  # k-blocks 0 and 1 of the column block
                        for _ in range_(two):
                            xt, y = x_f.acquire(2), y_f.acquire(2)
                            kd2(b[0], b[1], xt[0], xt[1], y[0], y[1], i32c(h))
                            x_f.release(2)
                            y_f.release(2)
                        for _ in range_(one):
                            xt, y = x_f.acquire(1), y_f.acquire(1)
                            kd(b[0], b[1], xt, y, i32c(h))
                            x_f.release(1)
                            y_f.release(1)
                        w_f.release(2)
                    for _ in range_(pad):  # the padding rows: x read past, zeros out
                        x_f.acquire(1)
                        y = y_f.acquire(1)
                        kpad(y)
                        x_f.release(1)
                        y_f.release(1)

            workers = []
            for i in range(cols):
                for j in range(2):  # the block, then its strip: out-features 32 j + 16 h ..
                    for h in range(2):
                        cnt = Buffer(cnt_t)
                        if sb:
                            wd = Buffer(wd_t)
                            fn = lambda w_f, x_f, y_f, cnt, wd, kc, kq, kr, kp, h=h: core_tiles(  # noqa: E731
                                w_f, x_f, y_f, cnt, wd, kc, kq, kr, kp, h)
                            workers.append(Worker(fn, [w_l1[i][j].cons(), x_l1[i].cons(),
                                                       y_l1[i][2 * j + h].prod(), cnt, wd, k_counts, k_deq,
                                                       k_rows, k_pad]))
                            continue
                        fn = lambda w_f, x_f, y_f, cnt, kc, kd, kd2, kp, h=h: core(  # noqa: E731
                            w_f, x_f, y_f, cnt, kc, kd, kd2, kp, h)
                        workers.append(Worker(fn, [w_l1[i][j].cons(), x_l1[i].cons(), y_l1[i][2 * j + h].prod(),
                                                   cnt, k_counts, k_down, k_down2, k_pad]))
            self.W.bind([f.prod() for f in w_l3])
            self.counts.bind([f.prod() for f in x_l3])
            self.a.bind([f.prod() for f in x_l3])
            self.y.bind([f.cons() for f in y_l3])
            return Built(workers, [])

        def sequence(self, rt):
            A, KE, N = self.A, self.KE, self.N
            per = N // CB // cols
            eb = self.expert_bytes()
            cbb = (KE // K_TILE) * 2 * B
            total = self.rows * B
            drains = [self.y.drain(TAP((A * N,), c * per * CB, [per, A, CB], [CB, N, 1]), lane=c,
                                   wait=True, managed=False) for c in range(cols)]
            fills = []
            for c in range(cols):
                self.counts.fill(TAP((2 * COUNTS,), 0, [2 * COUNTS], [1]), lane=c, managed=False)
                fills.append(self.a.fill(TAP((A * KE,), 0, [per, A, KE], [0, KE, 1]), lane=c, wait=True, managed=False))
            if flm and picked:  # a column block's 4 units of an expert at its per-call offset
                piece = B // 2
                runs = [(p, e) for p in range(per) for e in range(experts)]
                for r0 in range(0, len(runs), QUEUED):
                    wave = []
                    part = runs[r0 : r0 + QUEUED]
                    for i, (p, e) in enumerate(part):
                        v, fixed = _picked_value(self, f"d{e}")
                        for c in range(cols):
                            at = ((c // 4) * 16 + 4 * (c % 4) + p) * 4 * B + fixed
                            f = self.W.fill(TAP((total,), at, [4 * B // piece, piece], [piece, 1]), lane=c,
                                            offset_parameter=v, wait=i == len(part) - 1, managed=False)
                            if i == len(part) - 1:
                                wave.append(f)
                    for f in wave:
                        f.await_()
            elif flm:  # column block p of column c: half (4 c + p) / 16, its 64-row group's 4 units [cb][block]
                piece = B // 2
                for c in range(cols):
                    at = ((c // 4) * 16 + 4 * (c % 4)) * 4 * B
                    fills.append(self.W.fill(TAP((total,), at, [per, experts, 4 * B // piece, piece],
                                                 [4 * B, eb, piece, 1]), lane=c, wait=True, managed=False))
            else:
                piece = _piece(cbb)
                for c in range(cols):  # a column block of every expert at a time
                    fills.append(self.W.fill(TAP((total,), c * per * cbb, [per, experts, cbb // piece, piece],
                                                 [cbb, eb, piece, 1]), lane=c, wait=True, managed=False))
            await_all(drains, fills)

        def ops(self) -> int:
            return 2 * self.A * self.N * self.KE

        def reference(self, W, counts, a, **off):
            eb = self.expert_bytes()
            flat = np.asarray(W, np.uint8).reshape(-1)
            allc = np.asarray(counts).view(np.int32)
            cnt = allc[:experts]
            av = np.asarray(a, np.float64).reshape(self.A, self.KE)
            out, at = [], 0
            for e, n in enumerate(cnt):
                if not n:
                    continue
                d = q4kf_down(flat, int(off[f"d{e}"]) // eb if picked else e, self.N, self.KE) if flm else dequantize(flat[e * eb : (e + 1) * eb], self.N, self.KE).astype(np.float64)
                out.append(av[at : at + n] @ d.T)
                at += n
            out.append(np.zeros((allc[PAD], self.N)))
            return np.concatenate(out).astype(bfloat16).reshape(-1)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.05, 1e-2, note="q4nx partial sums in bf16")

    return (MoEGroupGateUpTiles if sb else MoEGroupGateUp), MoEGroupDown


def _check(args) -> int:
    """A graph of MoEGroupGateUp then MoEGroupDown on random tables and a random routing."""
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check
    from iron_moe_ops import rand_q4
    from iron_q4 import FORMATS

    bind_device("npu2", 8)
    E, T, K, NE, N = args.experts, args.tokens, 2048, 512, 2048
    sb = args.sb
    P = TOP if args.picked else E  # --picked: a decode step's row, its 8 experts by their offsets
    if args.picked and (T != 1 or args.pad or args.fmt != "q4kf" or not sb):
        raise SystemExit("--picked: --tokens 1 --pad 0 --fmt q4kf --sb 8")
    GU, D = group_operators(P, sb=sb, fmt=args.fmt, picked=args.picked)
    BLOCK_BYTES = Q4KF_BYTES if args.fmt == "q4kf" else FORMATS[args.fmt]
    rng = np.random.default_rng(args.seed)
    if args.fmt == "q4kf":
        gu, down = rand_q4kf(rng, E * Q4KF_GU_UNITS), rand_q4kf(rng, E * Q4KF_DN_UNITS)
    else:
        gu = rand_q4(rng, 2 * NE, K, E, 0.02, args.fmt)
        down = rand_q4(rng, N, NE, E, 0.02, args.fmt)
    logits = rng.standard_normal((T, E + 1)).astype(np.float32)
    logits[:, : args.hot] += 4  # experts nearly every token chooses
    ids, w, sg = route_chunk(logits, E)
    real = T - args.pad
    rows, slot, counts = plan(ids[:real], E, T)
    if counts[:E].max() > CAP:
        raise SystemExit(f"an expert has {counts[:E].max()} rows, past {CAP}")
    hn = (rng.standard_normal((T, K)) * 0.5).astype(bfloat16)
    A = TOP * T
    chosen = []
    if args.picked:  # group j the j-th of the row's experts in the tables' order
        chosen = [e for e in range(E) if counts[e]]
        counts = np.concatenate([np.ones(TOP, counts.dtype), np.zeros(E - TOP, counts.dtype), counts[E:]])
    if sb:
        xs = stream_x_tiles(hn, rows, counts, sb, A, P, passes=1 if args.fmt == "q4kf" else 2)
        cw = np.zeros(sb * 256, bfloat16)
        cw[: 2 * COUNTS] = counts_words(counts)
    else:
        xs = stream_x(hn, rows, counts)
        cw = counts_words(counts)
    gu_rows, d_rows = gu.size // BLOCK_BYTES, down.size // BLOCK_BYTES

    GE, DE = Q4KF_GU_UNITS * Q4KF_BYTES, Q4KF_DN_UNITS * Q4KF_BYTES

    class Graph(iron.Graph):
        def __init__(self):
            self.gu = iron.param(gu)
            self.down = iron.param(down)

        def body(self, counts, cgu, x):  # cgu: the counts in an object of x (tiles), else counts
            a = GU.step(self.gu, cgu, x, rows=gu_rows, A=A, K=K, NE=NE)
            return D.step(self.down, counts, a, rows=d_rows, A=A, KE=NE, N=N)

        def reference(self, counts, cgu, x):
            a = GU(rows=gu_rows, A=A, K=K, NE=NE).reference(gu, cgu, x)
            return D(rows=d_rows, A=A, KE=NE, N=N).reference(down, counts, a)

    class Picked(Graph):  # the 8 experts' ids the call's values e0 .. e7
        def body(self, counts, cgu, x, *, e0: Scratchpad[np.int32] = np.int32(0), e1: Scratchpad[np.int32] = np.int32(0),
                 e2: Scratchpad[np.int32] = np.int32(0), e3: Scratchpad[np.int32] = np.int32(0),
                 e4: Scratchpad[np.int32] = np.int32(0), e5: Scratchpad[np.int32] = np.int32(0),
                 e6: Scratchpad[np.int32] = np.int32(0), e7: Scratchpad[np.int32] = np.int32(0)):
            es = [e0, e1, e2, e3, e4, e5, e6, e7]
            a = GU.step(self.gu, cgu, x, rows=gu_rows, A=A, K=K, NE=NE, **{f"e{i}": es[i] * GE for i in range(TOP)})
            return D.step(self.down, counts, a, rows=d_rows, A=A, KE=NE, N=N, **{f"d{i}": es[i] * DE for i in range(TOP)})

        def reference(self, counts, cgu, x, e0=0, e1=0, e2=0, e3=0, e4=0, e5=0, e6=0, e7=0):
            es = [e0, e1, e2, e3, e4, e5, e6, e7]
            a = GU(rows=gu_rows, A=A, K=K, NE=NE).reference(gu, cgu, x, **{f"e{i}": int(es[i]) * GE for i in range(TOP)})
            return D(rows=d_rows, A=A, KE=NE, N=N).reference(down, counts, a, **{f"d{i}": int(es[i]) * DE for i in range(TOP)})

    g = Picked() if args.picked else Graph()
    cg = g.compile(counts=(2 * COUNTS,), cgu=cw.shape, x=xs.shape)
    m = export_graph(cg, args.out, "moep", dict(experts=E, tokens=T))
    print(cg.plan.report("moep"))
    write_check(g, m, args.out, dict(counts=counts_words(counts), cgu=cw, x=xs),
                {f"e{j}": int(e) for j, e in enumerate(chosen)} if args.picked else None)
    print(f"{args.out}: MoEGroupGateUp and MoEGroupDown, {T} tokens over {E} experts (most {counts[:E].max()} rows)")
    return 0


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="export a graph of the two operators and its check")
    c.add_argument("out", type=Path)
    c.add_argument("--experts", type=int, default=32)
    c.add_argument("--tokens", type=int, default=16)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--pad", type=int, default=3, help="tokens of the chunk past the call's (padding)")
    c.add_argument("--fmt", default="q4", choices=("q4", "q2k", "q3k", "q4kf"), help="the tables' blocks")
    c.add_argument("--sb", type=int, default=0, help="x in objects of this many rows (the matrix unit's gate-up)")
    c.add_argument("--picked", action="store_true", help="a decode step's row: 8 experts of the tables by per-call offsets")
    c.add_argument("--hot", type=int, default=0, help="experts favoured by every token (rows past 128)")
    return _check(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
