"""Qwen4's gated residual and n-gram gate as operators (kernels/hc.cc), for iron_qwen4.py.

Qwen4's residual is ``hc_count`` (N) streams of the hidden size D side by side in a row (N D). IRON
has no operator that mixes them into one or adds a row to each with a weight of its own (a per-row
scalar times a row), so these are bonsaiai's:

- ``HcMix``: ``sum_k sigmoid(u_k) hn_k / N`` (u the mixing gate's logits, hn the normed streams),
  each of ``columns`` cores HC_S = D / columns channels of every stream.
- ``HcScale``: ``w_k o`` for each stream k, one row ``o`` (D) to the N streams; the weight
  ``2 sigmoid(g_k)`` (the injection's: its 1 / N is in the weight's rows), or with ``raw`` g_k
  itself. ``g`` is a row of HC_G (the first N used), which every core reads whole.
- ``PleGate``: the n-gram embedding's gate of each stream, ``sigmoid(sign(s) sqrt(max(|s|, 1e-6)))``,
  s = key_k . q_k / sqrt(D), on one core (a stream's dot product is the whole row), out as a row of
  HC_G (the first N the gates, the rest zeros).
- ``HcNorm``: each stream RMS-normed times its weight, a core a stream (IRON's weighted RMSNorm takes
  rows of at most 4096).
- ``SigmoidAsSilu``: w with silu(w) = sigmoid(z), for an operator that gates by silu to gate by sigmoid
  (Qwen4's Gated DeltaNet in Qwen3.5's GatedDeltaRule, whose cores have no room for another activation).

    python tools/amd/iron_hc.py check OUT [--rows R]   # the four on random rows, then irongraph
"""

import argparse
import functools
import math
from typing import ClassVar
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

STREAMS = 4  # Qwen4-35B-A3B's hc_count
GATES = 64   # a row of gates (HC_G): the injection's rows padded to a whole column block
COLUMNS = 8  # npu2's
MIX_CORES = 2  # HcMix's cores a column (a row each, of every MIX_CORES consecutive rows): with 4 the
# memory tiles have too few DMA channels for its two inputs' splits
GATE_CORES = 4  # GateSilu's cores a column (a row each, of every GATE_CORES consecutive rows)
NORM_CORES = 4  # HcNorm's cores a stream (a row each, of every NORM_CORES consecutive rows)


def bf16(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(bfloat16)


def _sigmoid(x):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def mix_reference(u, hn, streams: int = STREAMS):
    """HcMix in numpy (float64 inside): (rows, N D) twice to (rows, D), bf16."""
    u = np.asarray(u, np.float64)
    hn = np.asarray(hn, np.float64)
    r, w = u.shape
    d = w // streams
    p = (_sigmoid(u) * hn).reshape(r, streams, d)
    return bf16(p.mean(axis=1))


def scale_reference(o, g, streams: int = STREAMS, raw: bool = False):
    """HcScale in numpy: o (rows, D), g (rows, G) to (rows, N D), bf16."""
    o = np.asarray(o, np.float64)
    g = np.asarray(g, np.float64)[:, :streams]
    w = g if raw else 2 * _sigmoid(g)
    return bf16((w[:, :, None] * o[:, None, :]).reshape(o.shape[0], -1))


def gate_reference(key, q, streams: int = STREAMS, gates: int = GATES):
    """PleGate in numpy: key, q (rows, N D) to (rows, G), bf16."""
    key = np.asarray(key, np.float64)
    q = np.asarray(q, np.float64)
    r, w = key.shape
    d = w // streams
    s = (key * q).reshape(r, streams, d).sum(-1) / math.sqrt(d)
    s = np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))
    out = np.zeros((r, gates))
    out[:, :streams] = _sigmoid(s)
    return bf16(out)


def _common(name: str, flags: list[str]) -> dict:
    from aie.utils import config

    kdir = Path(config.aie_kernels_dir())
    here = Path(__file__).resolve().parent / "kernels"
    return dict(source_file=str(here / "hc.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                compile_flags=["-ffp-contract=off", "-fno-fast-math", *flags],
                object_file_name=f"hc_{name}_" + "_".join(f.lstrip("-D").replace("=", "") for f in flags) + ".o")


@functools.cache
def mix_operator(n: int = COLUMNS, streams: int = STREAMS, permuted: bool = False):
    """``out = HcMix(u, hn)``: (rows, streams D) twice to (rows, D), over ``n`` columns. With
    ``permuted`` u's channels are in up_order's (column c's streams' parts side by side)."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class HcMix(Operator):
        """``out = HcMix(u, hn)``: sum_k sigmoid(u_k) hn_k / streams (module docstring)."""

        rows: int = param(array=True)
        dim: int = param(array=True)
        columns: int = param(default=n, init=False, array=True)
        part: int = param(derive=lambda op: op.dim // n, array=True)
        parts: int = param(derive=lambda op: streams * (op.dim // n), repr=False)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)
        order: str = param(default="permuted" if permuted else "streams", init=False, array=True)
        cores: int = param(derive=lambda op: MIX_CORES if op.rows % MIX_CORES == 0 else 1, array=True)

        u = In(rows, wide, obj_shape=(parts,), per=(columns,))
        hn = In(rows, wide, obj_shape=(parts,), per=(columns,))
        out = Out(rows, dim, obj_shape=(part,), per=(columns,))
        # a prompt chunk's rows past the call's come through too (the cores run every row)
        valid = per_call(bounds=rows)

        def validate(self):
            if self.dim % (16 * n):
                raise ValueError(f"HcMix: {self.dim} channels over {n} columns, whole vectors")

        def build(self) -> Built:
            S = self.part
            t4 = np.ndarray[(streams * S,), np.dtype[bfloat16]]
            t1 = np.ndarray[(S,), np.dtype[bfloat16]]
            kern = ExternalFunction("hc_mix", arg_types=[t4, t4, t1],
                                    **_common("mix", [f"-DHC_S={S}", f"-DHC_N={streams}"]))
            # MIX_CORES consecutive rows an object, split at the memory tile a row a core: the
            # sigmoids (streams x part a row) are what the cores spend their time on
            q = MIX_CORES if self.rows % MIX_CORES == 0 else 1
            tq4 = np.ndarray[(q * streams * S,), np.dtype[bfloat16]]
            tq1 = np.ndarray[(q * S,), np.dtype[bfloat16]]
            uf = [ObjectFifo(tq4, depth=2) for _ in range(n)]
            hf = [ObjectFifo(tq4, depth=2) for _ in range(n)]
            of = [ObjectFifo(tq1, depth=2) for _ in range(n)]
            if q > 1:
                cuts4, cuts1 = [j * streams * S for j in range(q)], [j * S for j in range(q)]
                ul = [f.cons().split(cuts4, obj_types=[t4] * q, depths=[2] * q, tile=AnyMemTile) for f in uf]
                hl = [f.cons().split(cuts4, obj_types=[t4] * q, depths=[2] * q, tile=AnyMemTile) for f in hf]
                ol = [f.prod().join(cuts1, obj_types=[t1] * q, depths=[2] * q, tile=AnyMemTile) for f in of]
            else:
                ul, hl, ol = [[f] for f in uf], [[f] for f in hf], [[f] for f in of]
            rows = self.rows // q

            def core(a, b, c, k):
                for _ in range_(rows):
                    x, y, z = a.acquire(1), b.acquire(1), c.acquire(1)
                    k(x, y, z)
                    a.release(1)
                    b.release(1)
                    c.release(1)

            workers = [Worker(core, [ul[c][j].cons(), hl[c][j].cons(), ol[c][j].prod(), kern])
                       for c in range(n) for j in range(q)]
            self.u.bind([f.prod() for f in uf])
            self.hn.bind([f.prod() for f in hf])
            self.out.bind([f.cons() for f in of])
            return Built(workers, [])

        def sequence(self, rt):
            R, D, S = self.rows, self.dim, self.part
            W = streams * D
            for c in range(n):
                tap = TAP((R, W), c * S, [R, streams, S], [W, D, 1])
                self.u.fill(TAP((R, W), c * streams * S, [R, streams * S], [W, 1]) if permuted else tap,
                            lane=c, managed=False)
                self.hn.fill(tap, lane=c, managed=False)
            drains = [self.out.drain(TAP((R, D), c * S, [R, S], [D, 1]), lane=c, wait=True, managed=False)
                      for c in range(n)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 8 * self.rows * streams * self.dim

        def reference(self, u, hn):
            if permuted:
                u = np.asarray(u)[:, up_order(self.dim, streams, n).argsort()]
            return mix_reference(u, hn, streams)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="exp_f32 and a float inverse, sums in float32")

    return HcMix


def up_order(dim: int, streams: int = STREAMS, n: int = COLUMNS) -> np.ndarray:
    """The rows of the mixing gate's up projection (streams dim out) in HcUpMix's order: column c's
    1/n of the rows are each stream's channels c dim/n on, so that a column's outputs are the parts
    of the streams it mixes. Row i of the permuted weight is row up_order[i] of the checkpoint's."""
    S = dim // n
    return np.array([s * dim + c * S + j for c in range(n) for s in range(streams) for j in range(S)])


@functools.cache
def upmix_operator(n: int = COLUMNS, streams: int = STREAMS):
    """``out = HcUpMix(W, a, hn)``: a decode step's mixing gate after its down projection, in one
    operator: silu(a), the up projection (W, q8 blocks of the weight in up_order's rows: iron_q4's
    q_param of it) and HcMix, which as SiLUF32, QGEMV and HcMix are three (each a configuration of
    the array, about 0.1 to 0.2 ms of a decode step; 81 a token). Column c's core holds a, its streams'
    parts of hn and their sums, and runs iron_q4's q8 GEMV calls (kernels/q8_mv.cc) a column block at
    a time, mixing each block's 64 outputs as they come (kernels/hc.cc's hc_upmix_*)."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param
    from aie.utils.verify import Tolerance

    import iron_q4
    from iron.common import Built, Operator

    B = iron_q4.FORMATS["q8"]

    class HcUpMix(Operator):
        """``out = HcUpMix(W, a, hn)``: mean_k sigmoid(up(silu(a))_k) hn_k, one row (upmix_operator)."""

        K: int = param(array=True)
        dim: int = param(array=True)
        rows: int = param(default=1, array=True)  # a few rows (a check of drafts): the weights read once
        aw: int = param(default=0, array=True)  # a's rows' width (0: K), a the first K of each
        columns: int = param(default=n, init=False, array=True)
        arow: int = param(derive=lambda op: op.aw or op.K, repr=False)
        blocks: int = param(derive=lambda op: streams * op.dim // iron_q4.CB * 2 * (op.K // iron_q4.K_TILE),
                            array=True)
        block_bytes: int = param(derive=lambda op: B, array=True)
        part: int = param(derive=lambda op: op.dim // n, array=True)
        xw: int = param(derive=lambda op: op.K + streams * (op.dim // n), repr=False)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)

        W = In(blocks, block_bytes, dtype=np.uint8, obj_shape=(1, block_bytes), per=(columns,))
        a = In(rows, arow, obj_shape=(xw,), per=(columns,))
        hn = In(rows, wide, obj_shape=(xw,), per=(columns,))  # on a's channel, after it (a row's object)
        out = Out(rows, dim, obj_shape=(part,), per=(columns,))

        def validate(self):
            if self.K != iron_q4.K_TILE or self.dim % (n * iron_q4.CB):
                raise ValueError(f"HcUpMix: K {self.K} (one tile of {iron_q4.K_TILE}), {self.dim} channels "
                                 f"over {n} columns of whole column blocks")

        def build(self) -> Built:
            K, S = self.K, self.part
            cbs = streams * S // iron_q4.CB
            begin, block, end = iron_q4._kernels("q8", K, iron_q4.CB)
            x_t = np.ndarray[(self.xw,), np.dtype[bfloat16]]
            xs_t = np.ndarray[(K,), np.dtype[bfloat16]]
            y_t = np.ndarray[(iron_q4.CB,), np.dtype[bfloat16]]
            m_t = np.ndarray[(S,), np.dtype[np.float32]]
            o_t = np.ndarray[(S,), np.dtype[bfloat16]]
            common = _common("upmix", [f"-DHC_S={S}", f"-DHC_N={streams}", f"-DHC_KIN={K}"])
            silu = ExternalFunction("hc_upmix_silu", arg_types=[x_t, xs_t, m_t], **common)
            mixb = ExternalFunction("hc_upmix_block", arg_types=[y_t, x_t, m_t, np.int32], **common)
            mixe = ExternalFunction("hc_upmix_end", arg_types=[m_t, o_t], **common)
            blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
            R = self.rows
            wf = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(n)]
            xf = [ObjectFifo(x_t, depth=R) for _ in range(n)]
            of = [ObjectFifo(o_t, depth=1) for _ in range(n)]
            names = ("xs", "sums", "acc", "y", "m")
            types = (xs_t, np.ndarray[(K // iron_q4.GROUP,), np.dtype[bfloat16]],
                     np.ndarray[(iron_q4.CB,), np.dtype[np.float32]], y_t, m_t)
            bufs = [[Buffer(t) for _ in range(R) for t in types] for _ in range(n)]  # a row's five in turn

            def core(w_f, x_f, o_f, *rest):
                bs, (begin, block, end, silu, mixb, mixe) = rest[: 5 * R], rest[5 * R :]
                row = [dict(zip(names, bs[5 * r : 5 * r + 5])) for r in range(R)]
                xa = x_f.acquire(R)
                xs_ = [xa] if R == 1 else [xa[r] for r in range(R)]
                for r, b in enumerate(row):
                    silu(xs_[r], b["xs"], b["m"])
                    begin(b["xs"], b["sums"], b["acc"])
                for cb in range_(cbs):
                    for h in range(2):
                        w = w_f.acquire(1)
                        for b in row:
                            block(w, b["xs"], b["sums"], b["acc"], 0, h)
                        w_f.release(1)
                    for r, b in enumerate(row):
                        end(b["acc"], b["y"])
                        mixb(b["y"], xs_[r], b["m"], index.casts(T.i32(), cb))
                for b in row:
                    o = o_f.acquire(1)
                    mixe(b["m"], o)
                    o_f.release(1)
                x_f.release(R)

            workers = [Worker(core, [wf[c].cons(), xf[c].cons(), of[c].prod(), *bufs[c],
                                     begin, block, end, silu, mixb, mixe])
                       for c in range(n)]
            self.W.bind([f.prod() for f in wf])
            self.a.bind([f.prod() for f in xf])
            self.hn.bind([f.prod() for f in xf])
            self.out.bind([f.cons() for f in of])
            return Built(workers, [])

        def sequence(self, rt):
            K, D, S, R = self.K, self.dim, self.part, self.rows
            W = streams * D
            for lane, tap, _, _ in self.W.transfers():
                self.W.fill(tap, lane=lane, managed=False)
            for c in range(n):
                for r in range(R):  # a row's object: its a, then its streams' parts of hn
                    self.a.fill(TAP((R, self.arow), r * self.arow, [K], [1]), lane=c, managed=False)
                    self.hn.fill(TAP((R, W), r * W + c * S, [streams, S], [D, 1]), lane=c, managed=False)
            drains = [self.out.drain(TAP((R, D), c * S, [R, S], [D, 1]), lane=c, wait=True, managed=False)
                      for c in range(n)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * self.rows * streams * self.dim * self.K

        def reference(self, W, a, hn):
            w = iron_q4.dequantize_fmt(W, streams * self.dim, self.K, "q8").astype(np.float64)
            out = []
            for r in range(self.rows):
                x = np.asarray(silu_ref(np.asarray(a).reshape(self.rows, -1)[r, : self.K]), np.float64)
                u = bf16(w @ x)[up_order(self.dim, streams, n).argsort()]
                out.append(mix_reference(u.reshape(1, -1), np.asarray(hn)[r : r + 1], streams))
            return np.concatenate(out)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.05, 1e-2, note="the q8 GEMV's partial sums narrowed to bf16, then the mix")

    return HcUpMix


def silu_ref(x):
    """silu in float64, rounded to bf16 (SiLUF32's)."""
    x = np.asarray(x, np.float64)
    return bf16(x * _sigmoid(x))


def upmix(a, W, hn, streams: int = STREAMS):
    """A decode step's mix: mean_k sigmoid(up(silu(a))_k) hn_k, W the up projection's q8 blocks in
    up_order's rows (iron_q4.q_param of the permuted weight), a (1, K), hn (1, streams D): (1, D)."""
    D = hn.shape[-1] // streams
    R = hn.shape[0] if len(hn.shape) == 2 else 1
    shaped = lambda x, shape: x if tuple(x.shape) == shape else x.reshape(*shape)  # noqa: E731
    extra = {}
    if isinstance(a, Within):  # the first K of wider rows
        if a.offset:
            raise ValueError("upmix: a at the start of its rows")
        extra = dict(aw=a.rows.shape[-1])
        K, a = a.width, a.rows
    else:
        K, a = a.shape[-1], shaped(a, (R, a.shape[-1]))
    return upmix_operator(COLUMNS, streams).step(W.reshape(-1, upmix_block_bytes()), a,
                                                 shaped(hn, (R, streams * D)), K=K, dim=D, rows=R, **extra)


def upmix_block_bytes() -> int:
    import iron_q4

    return iron_q4.FORMATS["q8"]


@functools.cache
def scale_operator(n: int = COLUMNS, streams: int = STREAMS, raw: bool = False):
    """``out = HcScale(o, g)``: (rows, D) and (rows, G) to (rows, streams D), over ``n`` columns."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class HcScale(Operator):
        """``out = HcScale(o, g)``: w_k o for each stream (module docstring)."""

        rows: int = param(array=True)
        dim: int = param(array=True)
        gates: int = param(array=True)
        columns: int = param(default=n, init=False, array=True)
        part: int = param(derive=lambda op: op.dim // n, array=True)
        parts: int = param(derive=lambda op: streams * (op.dim // n), repr=False)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)
        form: str = param(default="raw" if raw else "inject", init=False, array=True)

        o = In(rows, dim, obj_shape=(part,), per=(columns,))
        g = In(rows, gates, obj_shape=(gates,), per=(columns,))
        out = Out(rows, wide, obj_shape=(parts,), per=(columns,))
        # a prompt chunk's rows past the call's come through too (the cores run every row)
        valid = per_call(bounds=rows)

        def validate(self):
            if self.dim % (16 * n) or self.gates % 16 or self.gates < streams:
                raise ValueError(f"HcScale: {self.dim} channels over {n} columns, {self.gates} gates")

        def build(self) -> Built:
            S, G = self.part, self.gates
            t1 = np.ndarray[(S,), np.dtype[bfloat16]]
            tg = np.ndarray[(G,), np.dtype[bfloat16]]
            t4 = np.ndarray[(streams * S,), np.dtype[bfloat16]]
            flags = [f"-DHC_S={S}", f"-DHC_N={streams}", f"-DHC_G={G}"] + (["-DHC_RAW"] if raw else [])
            kern = ExternalFunction("hc_scale", arg_types=[t1, tg, t4], **_common("scale", flags))
            of = [ObjectFifo(t1, depth=2) for _ in range(n)]
            gf = [ObjectFifo(tg, depth=2) for _ in range(n)]
            yf = [ObjectFifo(t4, depth=2) for _ in range(n)]
            rows = self.rows

            def core(a, b, c, k):
                for _ in range_(rows):
                    x, y, z = a.acquire(1), b.acquire(1), c.acquire(1)
                    k(x, y, z)
                    a.release(1)
                    b.release(1)
                    c.release(1)

            workers = [Worker(core, [of[c].cons(), gf[c].cons(), yf[c].prod(), kern]) for c in range(n)]
            self.o.bind([f.prod() for f in of])
            self.g.bind([f.prod() for f in gf])
            self.out.bind([f.cons() for f in yf])
            return Built(workers, [])

        def sequence(self, rt):
            R, D, S, G = self.rows, self.dim, self.part, self.gates
            W = streams * D
            for c in range(n):
                self.o.fill(TAP((R, D), c * S, [R, S], [D, 1]), lane=c, managed=False)
                self.g.fill(TAP((R, G), 0, [R, G], [G, 1]), lane=c, managed=False)
            drains = [self.out.drain(TAP((R, W), c * S, [R, streams, S], [W, D, 1]), lane=c, wait=True,
                                     managed=False) for c in range(n)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * self.rows * streams * self.dim

        def reference(self, o, g):
            return scale_reference(o, g, streams, raw)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="the weight in float32, the product rounded once")

    return HcScale


@functools.cache
def norm_operator(streams: int = STREAMS):
    """``y = HcNorm(x, weight)``: (rows, streams D), each stream RMS-normed on a core of its own,
    times its part of ``weight`` (streams D, 1 + the checkpoint's), which the core holds."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class HcNorm(Operator):
        """``y = HcNorm(x, weight)``: Qwen4MoeTextRMSNorm of group_size D, its 1 + w given."""

        rows: int = param(array=True)
        dim: int = param(array=True)
        eps: float = param(array=True)
        lanes: int = param(default=streams, init=False, array=True)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)

        cores: int = param(derive=lambda op: NORM_CORES if op.rows % NORM_CORES == 0 else 1, array=True)

        x = In(rows, wide, obj_shape=(dim,), per=(lanes,))
        weight = In(wide, obj_shape=(dim,), per=(lanes,))
        y = Out(rows, wide, obj_shape=(dim,), per=(lanes,))
        # a prompt chunk's rows past the call's come through too (the cores run every row)
        valid = per_call(bounds=rows)

        def validate(self):
            if self.dim % 32:
                raise ValueError(f"HcNorm: streams of {self.dim}, whole vectors")

        def build(self) -> Built:
            D = self.dim
            t = np.ndarray[(D,), np.dtype[bfloat16]]
            kern = ExternalFunction("hc_norm", arg_types=[t, t, t],
                                    **_common("norm", [f"-DHC_D={D}", f"-DHC_EPS={self.eps!r}f"]))
            # NORM_CORES consecutive rows an object, split at the memory tile a row a core, each core
            # holding the stream's weight (one object to all of them)
            q = NORM_CORES if self.rows % NORM_CORES == 0 else 1
            tq = np.ndarray[(q * D,), np.dtype[bfloat16]]
            xf = [ObjectFifo(tq, depth=2) for _ in range(streams)]
            wf = [ObjectFifo(t, depth=1) for _ in range(streams)]
            yf = [ObjectFifo(tq, depth=2) for _ in range(streams)]
            if q > 1:
                cuts = [j * D for j in range(q)]
                xl = [f.cons().split(cuts, obj_types=[t] * q, depths=[2] * q, tile=AnyMemTile) for f in xf]
                yl = [f.prod().join(cuts, obj_types=[t] * q, depths=[2] * q, tile=AnyMemTile) for f in yf]
            else:
                xl, yl = [[f] for f in xf], [[f] for f in yf]
            rows = self.rows // q

            def core(a, b, c, k):
                w = b.acquire(1)  # the stream's weight, for every row
                for _ in range_(rows):
                    x, y = a.acquire(1), c.acquire(1)
                    k(x, w, y)
                    a.release(1)
                    c.release(1)
                b.release(1)

            workers = [Worker(core, [xl[s][j].cons(), wf[s].cons(), yl[s][j].prod(), kern])
                       for s in range(streams) for j in range(q)]
            self.x.bind([f.prod() for f in xf])
            self.weight.bind([f.prod() for f in wf])
            self.y.bind([f.cons() for f in yf])
            return Built(workers, [])

        def sequence(self, rt):
            R, D = self.rows, self.dim
            W = streams * D
            for s in range(streams):
                self.weight.fill(TAP((W,), s * D, [D], [1]), lane=s, managed=False)
                self.x.fill(TAP((R, W), s * D, [R, D], [W, 1]), lane=s, managed=False)
            drains = [self.y.drain(TAP((R, W), s * D, [R, D], [W, 1]), lane=s, wait=True, managed=False)
                      for s in range(streams)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 4 * self.rows * streams * self.dim

        def reference(self, x, weight):
            return norm_reference(x, weight, self.eps, streams)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="float32 sums, rounded once to bf16")

    return HcNorm


def norm_reference(x, weight, eps: float, streams: int = STREAMS):
    """HcNorm in numpy (float64 inside): each stream of x (rows, N D) normed, times weight."""
    x = np.asarray(x, np.float64)
    r, w = x.shape
    v = x.reshape(r, streams, w // streams)
    y = v / np.sqrt((v * v).mean(-1, keepdims=True) + eps)
    return bf16(y.reshape(r, w) * np.asarray(weight, np.float64))


@functools.cache
def gate_operator(streams: int = STREAMS):
    """``out = PleGate(key, q)``: (rows, streams D) twice to (rows, G), on one core."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class PleGate(Operator):
        """``out = PleGate(key, q)``: each stream's n-gram gate (module docstring)."""

        rows: int = param(array=True)
        dim: int = param(array=True)
        gates: int = param(array=True)
        lanes: int = param(default=1, init=False, array=True)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)

        key = In(rows, wide, obj_shape=(wide,), per=(lanes,))
        q = In(rows, wide, obj_shape=(wide,), per=(lanes,))
        out = Out(rows, gates, obj_shape=(gates,), per=(lanes,))
        # a prompt chunk's rows past the call's come through too (the cores run every row)
        valid = per_call(bounds=rows)

        def validate(self):
            if self.dim % 32 or self.gates % 16 or self.gates < streams:
                raise ValueError(f"PleGate: streams of {self.dim}, {self.gates} gates")

        def build(self) -> Built:
            D, G = self.dim, self.gates
            tw = np.ndarray[(streams * D,), np.dtype[bfloat16]]
            tg = np.ndarray[(G,), np.dtype[bfloat16]]
            flags = [f"-DHC_N={streams}", f"-DHC_G={G}", f"-DHC_D={D}",
                     f"-DHC_RSQRT_D={1 / math.sqrt(D)!r}f"]
            kern = ExternalFunction("ple_gate", arg_types=[tw, tw, tg], **_common("gate", flags))
            kf, qf, of = ObjectFifo(tw, depth=1), ObjectFifo(tw, depth=1), ObjectFifo(tg, depth=2)
            rows = self.rows

            def core(a, b, c, k):
                for _ in range_(rows):
                    x, y, z = a.acquire(1), b.acquire(1), c.acquire(1)
                    k(x, y, z)
                    a.release(1)
                    b.release(1)
                    c.release(1)

            workers = [Worker(core, [kf.cons(), qf.cons(), of.prod(), kern])]
            self.key.bind([kf.prod()])
            self.q.bind([qf.prod()])
            self.out.bind([of.cons()])
            return Built(workers, [])

        def sequence(self, rt):
            R, W, G = self.rows, streams * self.dim, self.gates
            self.key.fill(TAP((R, W), 0, [R, W], [W, 1]), lane=0, managed=False)
            self.q.fill(TAP((R, W), 0, [R, W], [W, 1]), lane=0, managed=False)
            self.out.drain(TAP((R, G), 0, [R, G], [G, 1]), lane=0, wait=True, managed=False).await_()

        def ops(self) -> int:
            return 2 * self.rows * streams * self.dim

        def reference(self, key, q):
            return gate_reference(key, q, streams, self.gates)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="float32 dot products, exp_f32")

    return PleGate


def inject_norm_reference(res, o, g, weight, eps: float, streams: int = STREAMS):
    """HcInjectNorm in numpy: h = res + 2 sigmoid(g_k) o (bf16), hn = h's streams normed times weight."""
    h = bf16(np.asarray(res, np.float64) + np.asarray(scale_reference(o, g, streams), np.float64))
    return h, norm_reference(h, weight, eps, streams)


@functools.cache
def inject_norm_operator(streams: int = STREAMS, split: int = 0):
    """``h, hn = HcInjectNorm(res, weight, o, g)``: a decode step's row, a core a stream (module
    docstring): the injection's add and the next norm, which as HcScale, an add and HcNorm are three
    operators (each a configuration of the array, about 0.1 ms of a decode step). ``split`` 2: o's
    two rows are each in an operand of its own at ``ooff`` (o and o1: a check's experts' outputs, Rows),
    read there in place of a copy of them into one."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class HcInjectNorm(Operator):
        """``h, hn = HcInjectNorm(res, weight, o, g)``: h = res + 2 sigmoid(g_k) o each stream k, hn
        each stream of h RMS-normed times weight (1 + the checkpoint's)."""

        dim: int = param(array=True)
        gates: int = param(array=True)
        eps: float = param(array=True)
        rows: int = param(default=1, array=True)  # a few rows (a check of drafts): each in turn
        gw: int = param(default=0, array=True)  # g's rows' width (0: gates), g at goff of each
        goff: int = param(default=0, array=True)
        lanes: int = param(default=streams, init=False, array=True)
        wide: int = param(derive=lambda op: streams * op.dim, repr=False)
        grow: int = param(derive=lambda op: op.gw or op.gates, repr=False)
        rgw: int = param(derive=lambda op: 2 * op.dim, repr=False)
        ogw: int = param(derive=lambda op: op.dim + op.gates, repr=False)

        res = In(rows, wide, obj_shape=(rgw,), per=(lanes,))
        weight = In(wide, obj_shape=(rgw,), per=(lanes,))  # on res's channel, after it (each row's)
        if split:
            ow: int = param(array=True)  # each operand's length, a row at ooff of it
            ooff: int = param(default=0, array=True)
            o = In(ow, obj_shape=(ogw,), per=(lanes,))
            o1 = In(ow, obj_shape=(ogw,), per=(lanes,))
        else:
            o = In(rows, dim, obj_shape=(ogw,), per=(lanes,))
        g = In(rows, grow, obj_shape=(ogw,), per=(lanes,))  # on o's channel, after it
        h = Out(rows, wide, obj_shape=(dim,), per=(lanes,))
        hn = Out(rows, wide, obj_shape=(dim,), per=(lanes,))

        def validate(self):
            if self.dim % 32 or self.gates % 16 or self.gates < streams:
                raise ValueError(f"HcInjectNorm: streams of {self.dim}, {self.gates} gates")

        def build(self) -> Built:
            D, G = self.dim, self.gates
            rg_t = np.ndarray[(2 * D,), np.dtype[bfloat16]]
            og_t = np.ndarray[(D + G,), np.dtype[bfloat16]]
            t = np.ndarray[(D,), np.dtype[bfloat16]]
            workers, fs = [], []
            for k in range(streams):
                kern = ExternalFunction(f"hc_inject_norm{k}", arg_types=[rg_t, og_t, t, t], **_common(
                    "inject_norm", [f"-DHC_D={D}", f"-DHC_EPS={self.eps!r}f", f"-DHC_K={k}", f"-DHC_G={G}",
                                    f"-DHC_N={streams}", f"-DHC_FN=hc_inject_norm{k}"]))
                rf, of = ObjectFifo(rg_t, depth=1), ObjectFifo(og_t, depth=1)
                hf, nf = ObjectFifo(t, depth=1), ObjectFifo(t, depth=1)

                def core(a, b, c, d, kk, R=self.rows):
                    for _ in range(R):
                        x, y, z, w = a.acquire(1), b.acquire(1), c.acquire(1), d.acquire(1)
                        kk(x, y, z, w)
                        a.release(1)
                        b.release(1)
                        c.release(1)
                        d.release(1)

                workers.append(Worker(core, [rf.cons(), of.cons(), hf.prod(), nf.prod(), kern]))
                fs.append((rf, of, hf, nf))
            self.res.bind([f[0].prod() for f in fs])
            self.weight.bind([f[0].prod() for f in fs])
            self.o.bind([f[1].prod() for f in fs])
            if split:
                self.o1.bind([f[1].prod() for f in fs])
            self.g.bind([f[1].prod() for f in fs])
            self.h.bind([f[2].cons() for f in fs])
            self.hn.bind([f[3].cons() for f in fs])
            return Built(workers, [])

        def sequence(self, rt):
            D, G, R = self.dim, self.gates, self.rows
            W = streams * D
            for k in range(streams):
                for r in range(R):  # a row's object: its stream, then the weight
                    self.res.fill(TAP((R, W), r * W + k * D, [D], [1]), lane=k, managed=False)
                    self.weight.fill(TAP((W,), k * D, [D], [1]), lane=k, managed=False)
                    if split:
                        (self.o, self.o1)[r].fill(TAP((self.ow,), self.ooff, [D], [1]), lane=k, managed=False)
                    else:
                        self.o.fill(TAP((R, D), r * D, [D], [1]), lane=k, managed=False)
                    self.g.fill(TAP((R, self.grow), r * self.grow + self.goff, [G], [1]), lane=k, managed=False)
            drains = []
            for k in range(streams):
                drains.append(self.h.drain(TAP((R, W), k * D, [R, D], [W, 1]), lane=k, wait=True, managed=False))
                drains.append(self.hn.drain(TAP((R, W), k * D, [R, D], [W, 1]), lane=k, wait=True, managed=False))
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 8 * streams * self.dim

        def reference(self, res, weight, o, *rest):
            if split:
                o1, g = rest
                o = np.stack([np.asarray(x).reshape(-1)[self.ooff : self.ooff + self.dim] for x in (o, o1)])
            else:
                (g,) = rest
            gs = np.asarray(g).reshape(self.rows, -1)[:, self.goff : self.goff + self.gates]
            hs = [inject_norm_reference(np.asarray(res)[r : r + 1], np.asarray(o)[r : r + 1],
                                        gs[r : r + 1], weight, self.eps, streams) for r in range(self.rows)]
            return np.concatenate([a for a, _ in hs]), np.concatenate([b for _, b in hs])

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="the weight in float32, h rounded once, its norm in float32")

    return HcInjectNorm


@functools.cache
def inject_gemv_operator(streams: int = STREAMS):
    """``h, hn, y = HcInjectGEMV(W, res, weight, o, g)``: a decode step's HcInjectNorm and the q8
    GEMV after it (the next gated residual's down projection, y = W hn) as one operator: the GEMV's
    columns each make the whole hn row themselves, a stream at a time (kernels/hc.cc's
    hc_inject_norm_at: a few microseconds a stream), into their x, and column 0 sends out h, column 1
    hn. HcInjectNorm's own configuration of the array (about 0.1 ms, 80 a decode step) goes."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils.compile.jit.params import param, tunable, widths
    from aie.utils.verify import Tolerance

    import iron_q4
    from iron.common import Built, Operator

    B = iron_q4.FORMATS["q8"]
    CB, KT = iron_q4.CB, iron_q4.K_TILE

    class HcInjectGEMV(Operator):
        """``h, hn, y = HcInjectGEMV(W, res, weight, o, g)``: HcInjectNorm's h and hn of one row,
        and y = W hn, W q8 blocks of N out-features (inject_gemv_operator)."""

        # column 0's shim: W, the four streams' four parts each, y, h: more than its 16 BDs at once
        aiecc_flags: ClassVar[tuple[str, ...]] = ("--reclaim-runtime-bds",)

        dim: int = param(array=True)
        gates: int = param(array=True)
        eps: float = param(array=True)
        blocks: int = param(array=True)  # N / 64 * K / 256 * 2
        one: int = param(default=1, init=False, array=True)
        K: int = param(derive=lambda op: streams * op.dim, array=True)
        N: int = param(derive=lambda op: op.blocks * CB // (2 * op.K // KT), array=True)
        block_bytes: int = param(derive=lambda op: B, array=True)
        aw: int = param(derive=lambda op: 3 * op.dim + op.gates, repr=False)
        num_aie_columns: int = tunable(domain=widths)

        W = In(blocks, block_bytes, dtype=np.uint8, obj_shape=(1, block_bytes), per=(num_aie_columns,))
        res = In(K, obj_shape=(aw,), per=(num_aie_columns,))
        weight = In(K, obj_shape=(aw,), per=(num_aie_columns,))  # on res's channel, after it
        o = In(dim, obj_shape=(aw,), per=(num_aie_columns,))
        g = In(gates, obj_shape=(aw,), per=(num_aie_columns,))
        h = Out(K, obj_shape=(dim,), per=(one,))
        hn = Out(K, obj_shape=(dim,), per=(one,))
        y = Out(N, obj_shape=(CB,), per=(num_aie_columns,))

        def validate(self):
            if self.dim % 32 or self.gates % 16 or self.gates < streams:
                raise ValueError(f"HcInjectGEMV: streams of {self.dim}, {self.gates} gates")

        def resolve(self, dev):
            # IRON's budget counts res, weight, o and g a channel each; they share one
            cbs = self.N // CB
            cols = self.num_aie_columns or next(c for c in range(COLUMNS, 1, -1) if cbs % c == 0)
            return self.replace(num_aie_columns=cols)

        def build(self) -> Built:
            D, K, n = self.dim, self.K, self.num_aie_columns
            cbs, kbs = self.N // CB // n, K // KT
            begin, block, end = iron_q4._kernels("q8", K, CB)
            a_t = np.ndarray[(self.aw,), np.dtype[bfloat16]]
            x_t = np.ndarray[(K,), np.dtype[bfloat16]]
            t = np.ndarray[(D,), np.dtype[bfloat16]]
            common = _common("inject_at", [f"-DHC_D={D}", f"-DHC_EPS={self.eps!r}f", f"-DHC_G={self.gates}",
                                           f"-DHC_N={streams}", "-DHC_XN=1"])
            inject = ExternalFunction("hc_inject_norm_at", arg_types=[a_t, t, x_t, np.int32], **common)
            copy = ExternalFunction("hc_copy_at", arg_types=[x_t, t, np.int32], **common)
            wf = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(n)]
            af = [ObjectFifo(a_t, depth=1) for _ in range(n)]
            yf = [ObjectFifo(self.y.obj_type, depth=2) for _ in range(n)]
            hf, nf = ObjectFifo(t, depth=1), ObjectFifo(t, depth=1)

            def core(w_f, a_f, y_f, out_f, x, hs, sums, acc, begin, block, end, inject, copy, col):
                for k in range(streams):
                    a = a_f.acquire(1)
                    if col == 0:  # h straight into its object
                        ho = out_f.acquire(1)
                        inject(a, ho, x, k)
                        out_f.release(1)
                    else:
                        inject(a, hs, x, k)
                    a_f.release(1)
                    if col == 1:
                        no = out_f.acquire(1)
                        copy(x, no, k)
                        out_f.release(1)
                begin(x, sums, acc)
                for _ in range_(cbs):
                    for kb in range_(kbs):
                        kb32 = index.casts(T.i32(), kb)
                        for hh in range(2):
                            w = w_f.acquire(1)
                            block(w, x, sums, acc, kb32, hh)
                            w_f.release(1)
                    y = y_f.acquire(1)
                    end(acc, y)
                    y_f.release(1)

            workers = []
            for c in range(n):
                out = (hf.prod() if c == 0 else nf.prod() if c == 1 else None)
                bufs = [Buffer(x_t), Buffer(t), Buffer(np.ndarray[(K // iron_q4.GROUP,), np.dtype[bfloat16]]),
                        Buffer(np.ndarray[(CB,), np.dtype[np.float32]])]
                if out is None:
                    workers.append(Worker(
                        lambda w_f, a_f, y_f, x, hs, sums, acc, b1, b2, b3, b4, b5, col=c: core(
                            w_f, a_f, y_f, None, x, hs, sums, acc, b1, b2, b3, b4, b5, col),
                        [wf[c].cons(), af[c].cons(), yf[c].prod(), *bufs, begin, block, end, inject, copy]))
                else:
                    workers.append(Worker(
                        lambda w_f, a_f, y_f, out_f, x, hs, sums, acc, b1, b2, b3, b4, b5, col=c: core(
                            w_f, a_f, y_f, out_f, x, hs, sums, acc, b1, b2, b3, b4, b5, col),
                        [wf[c].cons(), af[c].cons(), yf[c].prod(), out, *bufs, begin, block, end, inject, copy]))
            self.W.bind([f.prod() for f in wf])
            for name in ("res", "weight", "o", "g"):
                getattr(self, name).bind([f.prod() for f in af])
            self.y.bind([f.cons() for f in yf])
            self.h.bind([hf.cons()])
            self.hn.bind([nf.cons()])
            return Built(workers, [])

        def sequence(self, rt):
            D, G, K, N, n = self.dim, self.gates, self.K, self.N, self.num_aie_columns
            rows = N // n
            for lane in range(n):  # the lane's column blocks, 256 in-features at a time (QGEMV's order)
                self.W.fill(TAP((self.blocks * B,), lane * (self.blocks // n) * B, [self.blocks // n * B], [1]),
                            lane=lane, managed=False)
            for lane in range(n):
                for k in range(streams):  # a stream's object: its residual, its weight, o, the gates
                    self.res.fill(TAP((K,), k * D, [D], [1]), lane=lane, managed=False)
                    self.weight.fill(TAP((K,), k * D, [D], [1]), lane=lane, managed=False)
                    self.o.fill(TAP((D,), 0, [D], [1]), lane=lane, managed=False)
                    self.g.fill(TAP((G,), 0, [G], [1]), lane=lane, managed=False)
            drains = [self.y.drain(TAP((N,), l * rows, [rows], [1]), lane=l, wait=True, managed=False)
                      for l in range(n)]
            drains.append(self.h.drain(TAP((K,), 0, [K], [1]), lane=0, wait=True, managed=False))
            drains.append(self.hn.drain(TAP((K,), 0, [K], [1]), lane=0, wait=True, managed=False))
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * self.N * self.K + 8 * self.K

        def reference(self, W, res, weight, o, g):
            h, hn = inject_norm_reference(np.asarray(res).reshape(1, -1), np.asarray(o).reshape(1, -1),
                                          np.asarray(g).reshape(1, -1)[:, : self.gates], weight, self.eps, streams)
            w = iron_q4.dequantize_fmt(W, self.N, self.K, "q8").astype(np.float64)
            y = (w @ np.asarray(hn, np.float64).reshape(-1)).astype(bfloat16)
            return h.reshape(-1), hn.reshape(-1), y

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.05, 1e-2, note="HcInjectNorm's, then the q8 GEMV's partial sums in bf16")

    return HcInjectGEMV


def inject_gemv(res, o, g, weight, eps: float, q, n: int, streams: int = STREAMS):
    """inject_norm of a decode step's row and q (the next down projection's q8 blocks, n
    out-features) times its hn in one operator: (h, hn, y), h and hn (1, streams D), y (n,)."""
    D = o.shape[-1]
    W = q.reshape(-1, iron_q4_formats()["q8"])
    return inject_gemv_operator(streams).step(W, res.reshape(streams * D), weight, o.reshape(D),
                                              g.reshape(g.shape[-1]), dim=D, gates=g.shape[-1], eps=float(eps),
                                              blocks=W.shape[0])


def iron_q4_formats():
    import iron_q4

    return iron_q4.FORMATS


class Rows:
    """Rows each at ``offset`` of a handle of its own (a check's experts' outputs, MoEExperts' y a row):
    HcInjectNorm reads them in place (inject_norm_operator's split); anything else takes them copied
    into ``into`` (a state of (rows, width))."""

    def __init__(self, handles, offset: int, width: int, into):
        self.handles, self.offset, self.width, self.into = list(handles), offset, width, into
        self.shape = (len(self.handles), width)

    def joined(self):
        for r, h in enumerate(self.handles):
            self.into[r : r + 1] = h[self.offset : self.offset + self.width].reshape(1, self.width)
        return self.into


class Within:
    """Columns ``offset`` .. ``offset + width`` of each row of ``rows`` (a contiguous handle): an
    operand an operator reads in place (HcUpMix's a, HcInjectNorm's g out of the gated residual's
    one down GEMV of a check's rows), where a view would need a Copy."""

    def __init__(self, rows, offset: int, width: int):
        self.rows, self.offset, self.width = rows, offset, width
        self.shape = (rows.shape[0], width)


def inject_norm(res, o, g, weight, eps: float, streams: int = STREAMS):
    """A decode step's (1, streams D) streams res plus 2 sigmoid(g_k) o into each, and those streams
    normed times weight: (h, hn)."""
    D = o.shape[-1]
    R = o.shape[0] if len(o.shape) == 2 else 1
    shaped = lambda x, shape: x if tuple(x.shape) == shape else x.reshape(*shape)  # noqa: E731
    if isinstance(o, Rows) and len(o.handles) != 2:
        o = o.joined()
    extra = {}
    if isinstance(g, Within):
        extra = dict(gw=g.rows.shape[-1], goff=g.offset)
        G, g = g.width, g.rows
    else:
        G, g = g.shape[-1], shaped(g, (R, g.shape[-1]))
    if isinstance(o, Rows):  # two rows read in place from their operands
        o0, o1 = o.handles
        return inject_norm_operator(streams, split=2).step(
            shaped(res, (R, streams * D)), weight, o0, o1, g, dim=D, gates=G, eps=float(eps), rows=R,
            ow=o0.shape[-1], ooff=o.offset, **extra)
    return inject_norm_operator(streams).step(shaped(res, (R, streams * D)), weight, shaped(o, (R, D)),
                                              g, dim=D, gates=G, eps=float(eps), rows=R, **extra)


def sigmoid_silu_reference(z):
    """SigmoidAsSilu in numpy: w with silu(w) = sigmoid(z) (float64 bisection), bf16."""
    s = _sigmoid(np.asarray(z, np.float64))
    lo, hi = np.zeros_like(s), np.full_like(s, 1.3)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = mid * _sigmoid(mid) < s
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return bf16((lo + hi) / 2)


@functools.cache
def sigmoid_silu_operator():
    """``SigmoidAsSilu``: IRON's SiLU with kernels/sigmoid_silu.cc, w whose silu is sigmoid(z)."""
    from iron.operators.silu import SiLU

    class SigmoidAsSilu(SiLU):
        """w = SigmoidAsSilu(z): silu(w) = sigmoid(z) (kernels/sigmoid_silu.cc)."""

        def kernel(self):
            from aie.iron.kernels._common import KernelContract, Param, Trace, _make_extern
            from aie.utils import config
            from aie.utils.compile.jit.markers import In, Out
            from aie.utils.verify import Tolerance

            n = self.tile_size
            t = np.ndarray[(n,), np.dtype[bfloat16]]
            kdir = Path(config.aie_kernels_dir())
            here = Path(__file__).resolve().parent / "kernels"
            return _make_extern(
                "sigmoid_as_silu_bf16_size", here / "sigmoid_silu.cc", [t, t, np.int32],
                contract=KernelContract(
                    trace=Trace.whole_call(), roles=(In, Out, Param), parameter_bindings=((2, n),),
                    reference=sigmoid_silu_reference, tolerance=Tolerance.bf16_ulps(2, atol=1e-6),
                    acc_dtype=np.float32),
                include_dirs=[str(kdir), config.cxx_header_path(), str(here)])

    return SigmoidAsSilu


def sigmoid_as_silu(z):
    """w with silu(w) = sigmoid(z), of a handle: what an operator that gates by silu takes to gate
    by sigmoid (Qwen4's Gated DeltaNet in Qwen3.5's GatedDeltaRule). A (rows, W) handle runs on
    gate_silu_operator's fixed layout (IRON's SiLU chose one of 12.7 ms for a prompt chunk's 256 x
    4096 in the model, 2.5 ms in a smaller one); one of another shape on SigmoidAsSilu."""
    shape = tuple(z.shape)
    if len(shape) == 2 and shape[1] % (COLUMNS * 16) == 0:
        return gate_silu_operator(COLUMNS).step(z)
    return sigmoid_silu_operator().step(z)


@functools.cache
def gate_silu_operator(n: int = COLUMNS):
    """``w = GateSilu(z)``: SigmoidAsSilu's kernel (sigmoid_as_silu_bf16_size) on (rows, W): each of
    ``n`` columns W / n channels, GATE_CORES consecutive rows an object split at the memory tile a
    row a core."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class GateSilu(Operator):
        """``w = GateSilu(z)``: silu(w) = sigmoid(z) (kernels/sigmoid_silu.cc), rows of W."""

        rows: int = param(array=True)
        width: int = param(array=True)
        columns: int = param(default=n, init=False, array=True)
        part: int = param(derive=lambda op: op.width // n, array=True)
        cores: int = param(derive=lambda op: GATE_CORES if op.rows % GATE_CORES == 0 else 1, array=True)

        z = In(rows, width, obj_shape=(part,), per=(columns,))
        w = Out(rows, width, obj_shape=(part,), per=(columns,))
        valid = per_call(bounds=rows)  # the cores run every row

        def validate(self):
            if self.width % (16 * n):
                raise ValueError(f"GateSilu: {self.width} channels over {n} columns, whole vectors")

        def build(self) -> Built:
            S, q = self.part, self.cores
            t = np.ndarray[(S,), np.dtype[bfloat16]]
            tq = np.ndarray[(q * S,), np.dtype[bfloat16]]
            here = Path(__file__).resolve().parent / "kernels"
            kern = ExternalFunction(
                "sigmoid_as_silu_bf16_size", arg_types=[t, t, np.int32], source_file=str(here / "sigmoid_silu.cc"),
                include_dirs=[str(Path(config.aie_kernels_dir())), config.cxx_header_path(), str(here)],
                object_file_name="sigmoid_silu.o")
            zf = [ObjectFifo(tq, depth=2) for _ in range(n)]
            wf = [ObjectFifo(tq, depth=2) for _ in range(n)]
            if q > 1:
                cuts = [j * S for j in range(q)]
                zl = [f.cons().split(cuts, obj_types=[t] * q, depths=[2] * q, tile=AnyMemTile) for f in zf]
                wl = [f.prod().join(cuts, obj_types=[t] * q, depths=[2] * q, tile=AnyMemTile) for f in wf]
            else:
                zl, wl = [[f] for f in zf], [[f] for f in wf]
            rows = self.rows // q

            def core(a, b, k):
                for _ in range_(rows):
                    x, y = a.acquire(1), b.acquire(1)
                    k(x, y, S)
                    a.release(1)
                    b.release(1)

            workers = [Worker(core, [zl[c][j].cons(), wl[c][j].prod(), kern]) for c in range(n) for j in range(q)]
            self.z.bind([f.prod() for f in zf])
            self.w.bind([f.cons() for f in wf])
            return Built(workers, [])

        def sequence(self, rt):
            R, W, S = self.rows, self.width, self.part
            for c in range(n):
                self.z.fill(TAP((R, W), c * S, [R, S], [W, 1]), lane=c, managed=False)
            drains = [self.w.drain(TAP((R, W), c * S, [R, S], [W, 1]), lane=c, wait=True, managed=False)
                      for c in range(n)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 40 * self.rows * self.width

        def reference(self, z):
            return sigmoid_silu_reference(z)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="exp_f32 and float inverses, w rounded once")

    return GateSilu


def mix(u, hn, streams: int = STREAMS, permuted: bool = False):
    """``sum_k sigmoid(u_k) hn_k / streams`` of (rows, streams D) handles: (rows, D); with
    ``permuted`` u's channels in up_order's."""
    R, W = u.shape
    return mix_operator(COLUMNS, streams, permuted).step(u, hn, dim=W // streams)


def scale(o, g, streams: int = STREAMS, raw: bool = False):
    """``w_k o`` of each stream, (rows, D) and (rows, G) handles: (rows, streams D)."""
    if isinstance(o, Rows):
        o = o.joined()
    R, D = o.shape
    if isinstance(g, Within):  # a check's gates out of wider rows: copied (once or twice a model)
        from iron.operators.copy import Copy

        g = Copy.step(g.rows[:, g.offset : g.offset + g.width])
    return scale_operator(COLUMNS, streams, raw).step(o, g, dim=D, gates=g.shape[1])


def norm(x, weight, eps: float, streams: int = STREAMS):
    """Each stream of a (rows, streams D) handle RMS-normed, times ``weight`` (a param of streams D)."""
    R, W = x.shape
    return norm_operator(streams).step(x, weight, dim=W // streams, eps=float(eps))


def gate(key, q, streams: int = STREAMS, gates: int = GATES):
    """The n-gram gates of (rows, streams D) handles: (rows, gates)."""
    R, W = key.shape
    return gate_operator(streams).step(key, q, dim=W // streams, gates=gates)


def _check(args) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    R, D, N, G = args.rows, args.dim, STREAMS, GATES
    rng = np.random.default_rng(7)

    weight = iron.param(bf16(rng.uniform(0.5, 1.5, N * D)))

    class Graph(iron.Graph):
        def body(self, u, hn, o, g, key, q):
            outs = (mix(u, hn), scale(o, g), scale(o, g, raw=True), gate(key, q),
                    norm(u, weight, 1e-6), sigmoid_as_silu(o))
            if R == 1:
                outs += inject_norm(hn, o, g, weight, 1e-6)
            return outs

        def reference(self, u, hn, o, g, key, q):
            outs = (mix_reference(u, hn), scale_reference(o, g), scale_reference(o, g, raw=True),
                    gate_reference(key, q), norm_reference(u, np.asarray(weight), 1e-6),
                    sigmoid_silu_reference(o))
            if R == 1:
                outs += inject_norm_reference(hn, o, g, np.asarray(weight), 1e-6)
            return outs

    g = Graph()
    cg = g.compile(u=(R, N * D), hn=(R, N * D), o=(R, D), g=(R, G), key=(R, N * D), q=(R, N * D))
    m = export_graph(cg, args.out, "hc", dict(rows=R, dim=D))
    print(cg.plan.report("hc"))
    inputs = dict(u=bf16(rng.standard_normal((R, N * D)) * 3), hn=bf16(rng.standard_normal((R, N * D)) * 2),
                  o=bf16(rng.standard_normal((R, D)) * 5), g=bf16(rng.standard_normal((R, G)) * 2),
                  key=bf16(rng.standard_normal((R, N * D))), q=bf16(rng.standard_normal((R, N * D))))
    write_check(g, m, args.out, inputs, None)
    print(f"{args.out}: HcMix, HcScale, PleGate and HcNorm of {R} rows of {N} x {D}")
    return 0


def _check_upmix(args) -> int:
    """HcUpMix on random weights (q8, rows in up_order's) against HcMix of SiLU and the GEMV in numpy."""
    import iron
    import iron_q4
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    D, N, K = args.dim, STREAMS, 256
    rng = np.random.default_rng(5)
    w = (rng.standard_normal((N * D, K)) * (2 / np.sqrt(K))).astype(np.float32)
    q = iron.param(iron_q4.quantize8(w[up_order(D)]).reshape(-1))

    class Graph(iron.Graph):
        def body(self, a, hn):
            return upmix(a, q, hn)

        def reference(self, a, hn):
            return upmix_operator(COLUMNS, N)(K=K, dim=D, rows=R).reference(np.asarray(q), a, hn)

    R = args.rows
    g = Graph()
    cg = g.compile(a=(R, K), hn=(R, N * D))
    m = export_graph(cg, args.out, "upmix", dict(dim=D))
    print(cg.plan.report("upmix"))
    write_check(g, m, args.out, dict(a=bf16(rng.standard_normal((R, K)) * 3),
                                     hn=bf16(rng.standard_normal((R, N * D)) * 2)), None)
    print(f"{args.out}: HcUpMix of {N} x {D}")
    return 0


def _check_inject_gemv(args) -> int:
    """HcInjectGEMV on random weights (q8, N out-features) against HcInjectNorm and the GEMV in numpy."""
    import iron
    import iron_q4
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    D, S, G, N = args.dim, STREAMS, GATES, args.n
    rng = np.random.default_rng(9)
    w = (rng.standard_normal((N, S * D)) * (2 / np.sqrt(S * D))).astype(np.float32)
    q = iron.param(iron_q4.quantize8(w).reshape(-1))
    weight = iron.param(bf16(rng.uniform(0.5, 1.5, S * D)))

    class Graph(iron.Graph):
        def body(self, res, o, g):
            if args.apart:  # HcInjectNorm then QGEMV, to compare
                h, hn = inject_norm(res, o, g, weight, 1e-6)
                return h, hn, iron_q4.q_linear(hn.reshape(S * D), q, N, S * D, "q8")
            return inject_gemv(res, o, g, weight, 1e-6, q, N)

        def reference(self, res, o, g):
            op = inject_gemv_operator(S)(dim=D, gates=G, eps=1e-6, blocks=N // iron_q4.CB * 2 * (S * D // iron_q4.K_TILE))
            h, hn, y = op.reference(np.asarray(q).reshape(-1, iron_q4.FORMATS["q8"]), res, np.asarray(weight), o, g)
            return h.reshape(1, -1), hn.reshape(1, -1), y

    g = Graph()
    cg = g.compile(res=(1, S * D), o=(1, D), g=(1, G))
    m = export_graph(cg, args.out, "injectgemv", dict(dim=D))
    print(cg.plan.report("injectgemv"))
    write_check(g, m, args.out, dict(res=bf16(rng.standard_normal((1, S * D)) * 3),
                                     o=bf16(rng.standard_normal((1, D)) * 5),
                                     g=bf16(rng.standard_normal((1, G)) * 2)), None)
    print(f"{args.out}: HcInjectGEMV of {S} x {D} into {N}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="export a graph of the four operators and its check")
    c.add_argument("out", type=Path)
    c.add_argument("--rows", type=int, default=1)
    c.add_argument("--dim", type=int, default=2048)
    u = sub.add_parser("upmix", help="export a graph of one HcUpMix and its check")
    u.add_argument("out", type=Path)
    u.add_argument("--dim", type=int, default=2048)
    u.add_argument("--rows", type=int, default=1)
    j = sub.add_parser("injectgemv", help="export a graph of one HcInjectGEMV and its check")
    j.add_argument("out", type=Path)
    j.add_argument("--dim", type=int, default=2048)
    j.add_argument("--n", type=int, default=320)
    j.add_argument("--apart", action="store_true", help="HcInjectNorm and QGEMV apart, to compare")
    a = ap.parse_args(argv)
    if a.cmd == "injectgemv":
        return _check_inject_gemv(a)
    return _check_upmix(a) if a.cmd == "upmix" else _check(a)


if __name__ == "__main__":
    sys.exit(main())
