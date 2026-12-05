"""Inkling 2's own operators for IRON graphs (iron_inkling2.py).

PackedOp is a family of small operators: on each of ``columns`` cores, the operands' parts are
filled one after another into one object, one kernel call (kernels/inkling2_rows.cc) makes the
outputs side by side in another object, and the outputs' parts are drained from it. An operand
is 2-D (rows, cols), and a column takes all of it (``whole``), its share of the rows (``rows``)
or its share of the columns of every row (``cols``). An operand both filled and drained (a
convolution's window) is an InOut: the graph's state, read and written by the step.

The references are inkling2_ref.py's.

    python tools/amd/iron_inkling2_ops.py check OUT [--d 2304]   # a graph of every PackedOp, random inputs
    go run ./tools/amd/irongraph OUT
"""

import argparse
import dataclasses
import functools
import math
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inkling2_ref as ref  # noqa: E402

KERNELS = Path(__file__).resolve().parent / "kernels"


def bf(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(bfloat16)


def f32(x) -> np.ndarray:
    return np.asarray(x, np.float32)


@dataclasses.dataclass(frozen=True)
class Operand:
    name: str
    rows: int
    cols: int
    split: str = "whole"  # "whole", "rows" or "cols"

    def part(self, n: int) -> tuple:
        """A column's part: (rows, cols)."""
        if self.split == "rows":
            return self.rows // n, self.cols
        if self.split == "cols":
            return self.rows, self.cols // n
        return self.rows, self.cols

    def size(self, n: int) -> int:
        r, c = self.part(n)
        return r * c


@dataclasses.dataclass(frozen=True)
class Spec:
    """A PackedOp: its kernel (symbol and flags), its columns, its inputs and outputs in their
    objects' order (an operand in both is an InOut), and its reference (numpy arrays by name in,
    a dict of outputs by name out, float32)."""

    kind: str
    symbol: str
    flags: tuple
    columns: int
    ins: tuple
    outs: tuple
    note: str = ""


_REFS: dict = {}  # by kind: the reference


@functools.cache
def packed_operator(spec: Spec):
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, InOut, ObjectFifo, Out, Worker
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    n = spec.columns
    by_name = {o.name: o for o in (*spec.ins, *spec.outs)}
    in_names = [o.name for o in spec.ins]
    out_names = [o.name for o in spec.outs]
    inout = [nm for nm in in_names if nm in out_names]
    xo = sum(o.size(n) for o in spec.ins)
    yo = sum(o.size(n) for o in spec.outs)
    first = next(nm for nm in in_names if nm not in out_names)  # the lane an InOut's fill goes down
    order = in_names + [nm for nm in out_names if nm not in in_names]  # the step's operands

    ns = {"__module__": __name__, "kind": spec.kind}
    cols = ns["columns"] = param(default=n, init=False, array=True)
    ns["__annotations__"] = {"columns": int}
    for nm in order:
        o = by_name[nm]
        if nm in inout:
            ns[nm] = InOut(o.rows, o.cols, obj_shape=(xo,), per=(cols,), depth=1)
        elif nm in in_names:
            ns[nm] = In(o.rows, o.cols, obj_shape=(xo,), per=(cols,), depth=1)
        else:
            ns[nm] = Out(o.rows, o.cols, obj_shape=(yo,), per=(cols,), depth=1)

    def tap(o: Operand, c: int):
        r, w = o.part(n)
        if o.split == "rows":
            return TAP((o.rows, o.cols), c * r * o.cols, [r * o.cols], [1])
        if o.split == "cols":
            return TAP((o.rows, o.cols), c * w, [r, w], [o.cols, 1])
        return TAP((o.rows, o.cols), 0, [r * w], [1])

    def build(self) -> Built:
        kdir = Path(config.aie_kernels_dir())
        x_t = np.ndarray[(xo,), np.dtype[bfloat16]]
        y_t = np.ndarray[(yo,), np.dtype[bfloat16]]
        tag = abs(hash((spec.symbol, spec.flags))) % 10**10
        kern = ExternalFunction(spec.symbol, arg_types=[x_t, y_t], source_file=str(KERNELS / "inkling2_rows.cc"),
                                include_dirs=[str(kdir), config.cxx_header_path()], compile_flags=list(spec.flags),
                                object_file_name=f"ink_{spec.symbol}_{tag}.o")
        x_f = [ObjectFifo(x_t, depth=1) for _ in range(n)]
        y_f = [ObjectFifo(y_t, depth=1) for _ in range(n)]

        def core(xf, yf, k):
            x, y = xf.acquire(1), yf.acquire(1)
            k(x, y)
            xf.release(1)
            yf.release(1)

        workers = [Worker(core, [x_f[c].cons(), y_f[c].prod(), kern]) for c in range(n)]
        for nm in order:
            op = getattr(self, nm)
            if nm in inout:
                # an InOut is drained alone; its fill is the first input's lane reading it (source=)
                op.bind([f.cons() for f in y_f])
            elif nm in in_names:
                op.bind([f.prod() for f in x_f])
            else:
                op.bind([f.cons() for f in y_f])
        return Built(workers, [])

    def sequence(self, rt):
        for c in range(n):
            for nm in in_names:
                if nm in inout:
                    getattr(self, first).fill(tap(by_name[nm], c), lane=c, source=getattr(self, nm), managed=False)
                else:
                    getattr(self, nm).fill(tap(by_name[nm], c), lane=c, managed=False)
        drains = []
        for c in range(n):
            for nm in out_names:
                drains.append(getattr(self, nm).drain(tap(by_name[nm], c), lane=c, wait=True, managed=False))
        for d in drains:
            d.await_()

    def reference(self, *args):
        given = {nm: f32(a).reshape(by_name[nm].rows, by_name[nm].cols) for nm, a in zip(order, args)}
        got = _REFS[spec.kind](spec, given)
        # the step's outputs: the InOuts (operands' order), then the Outs
        names = inout + [nm for nm in out_names if nm not in inout]
        return tuple(bf(got[nm]).reshape(by_name[nm].rows, by_name[nm].cols) for nm in names)

    def tolerance(self):
        return Tolerance.relative(0.02, 1e-2, note=spec.note or "float32 inside, rounded once to bf16")

    def ops(self) -> int:
        return xo * n

    ns.update(build=build, sequence=sequence, reference=reference, tolerance=tolerance, ops=ops)
    # a class a spec: designs of one name would collide in an image
    import hashlib

    tag = hashlib.sha256(repr(spec).encode()).hexdigest()[:8]
    return type(f"Ink_{spec.kind}_{tag}", (Operator,), ns)


def run(spec: Spec, **tensors):
    """Record the step of spec on the named tensors (its inputs, InOuts included); its outputs
    by name (an InOut's the state it wrote)."""
    Op = packed_operator(spec)
    outs = Op.step(*(tensors[o.name] for o in spec.ins))
    outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
    ins = {o.name for o in spec.ins}
    # the step returns the InOuts (in the operands' order) and then the Outs
    names = [o.name for o in spec.ins if o.name in {x.name for x in spec.outs}] + \
        [o.name for o in spec.outs if o.name not in ins]
    if len(outs) != len(names):
        raise RuntimeError(f"{spec.kind}: {len(outs)} outputs for {names}")
    return dict(zip(names, outs))


# --- the specs ------------------------------------------------------------------------------


def attnres_spec(d: int, k: int, nq: int, split: bool = False, norm_eps: float | None = None) -> Spec:
    """attention residual over k states (rows of d) with nq queries: with split, the last state its
    own operand x (the partial state, not copied into the blocks' buffer first); with norm_eps,
    each output RMS normed times its row of the operand w (nq, d)."""
    flags = [f"-DIR_D={d}", f"-DIR_K={k}", f"-DIR_N={nq}"]
    ins = [Operand("S", k - 1, d), Operand("x", 1, d)] if split and k > 1 else [Operand("S", k, d)]
    if split and k == 1:
        ins = [Operand("x", 1, d)]
    ins.append(Operand("Q", nq, d))
    if norm_eps is not None:
        flags += ["-DIR_NORMW=1", f"-DIR_EPS={float(norm_eps)!r}f"]
        ins.append(Operand("w", nq, d))
    return Spec("attnres", "ink_attnres", tuple(flags), 1, tuple(ins), (Operand("y", nq, d),))


def _attnres_ref(spec, t):
    S = np.concatenate([t[n] for n in ("S", "x") if n in t])
    y = ref.attn_res(bf(S).astype(np.float32), t["Q"])
    if "w" in t:
        eps = float(dict(f[2:].split("=") for f in spec.flags)["IR_EPS"].rstrip("f"))
        y = ref.unit_norm(y, eps) * t["w"]
    return dict(y=y)


_REFS["attnres"] = _attnres_ref


def heads_spec(rows: int, d: int, mode: str, scale: bool, thr: float = 0.0, eps: float = 1e-6, columns: int = 1) -> Spec:
    """rows heads of d (times a scale of the same shape): L2 clipped to thr ("clip") or RMS normed ("rms")."""
    flags = [f"-DIR_D={d}", f"-DIR_R={rows // columns}", f"-DIR_MODE={0 if mode == 'clip' else 1}",
             f"-DIR_THR={float(thr)!r}f", f"-DIR_EPS={float(eps)!r}f"]
    ins = [Operand("x", rows, d, "rows")]
    if scale:
        flags.append("-DIR_SCALE=1")
        ins.append(Operand("scale", rows, d, "rows"))
    return Spec(f"heads_{mode}", "ink_heads", tuple(flags), columns, tuple(ins), (Operand("y", rows, d, "rows"),))


def _heads_ref(spec, t):
    flags = dict(f[2:].split("=") for f in spec.flags)
    x = t["x"] * t["scale"] if "scale" in t else t["x"]
    if flags["IR_MODE"] == "0":
        return dict(y=ref.l2_clip(x, float(flags["IR_THR"].rstrip("f"))))
    return dict(y=ref.unit_norm(x, float(flags["IR_EPS"].rstrip("f"))))


_REFS["heads_clip"] = _REFS["heads_rms"] = _heads_ref


def norm2_spec(d: int, eps: float) -> Spec:
    """h and m each RMS normed without a weight, side by side (a message gate's input)."""
    return Spec("norm2", "ink_norm2", (f"-DIR_D={d}", "-DIR_NORM2=1", f"-DIR_EPS={float(eps)!r}f"), 1,
                (Operand("h", 1, d), Operand("m", 1, d)), (Operand("y", 2, d),))


def _norm2_ref(spec, t):
    eps = float(dict(f[2:].split("=") for f in spec.flags)["IR_EPS"].rstrip("f"))
    return dict(y=ref.unit_norm(np.concatenate([t["h"], t["m"]]), eps))


_REFS["norm2"] = _norm2_ref


def mgate_spec(d: int, columns: int = 8) -> Spec:
    """(1 - tanh f) h + tanh g m: fg the forget and gain projections' rows, F then G."""
    return Spec("mgate", "ink_mgate", (f"-DIR_D={d // columns}", "-DIR_MGATE=1"), columns,
                (Operand("h", 1, d, "cols"), Operand("m", 1, d, "cols"), Operand("fg", 2, d, "cols")),
                (Operand("y", 1, d, "cols"),), note="tanh through exp_f32")


def _mgate_ref(spec, t):
    f, g = t["fg"]
    return dict(y=(1 - np.tanh(f)) * t["h"] + np.tanh(g) * t["m"])


_REFS["mgate"] = _mgate_ref


def ogate_spec(d: int, columns: int = 8) -> Spec:
    """o sigmoid(g)."""
    return Spec("ogate", "ink_ogate", (f"-DIR_D={d // columns}", "-DIR_OGATE=1"), columns,
                (Operand("o", 1, d, "cols"), Operand("g", 1, d, "cols")), (Operand("y", 1, d, "cols"),))


def _ogate_ref(spec, t):
    return dict(y=t["o"] / (1 + np.exp(-t["g"])))


_REFS["ogate"] = _ogate_ref


def conv_spec(d: int, taps: int, heads: int = 0, columns: int = 8) -> Spec:
    """A short convolution of one token: x, its window (InOut) and taps by lag (conv_taps); with
    heads, the dynamic one's per-token taps (heads x taps)."""
    flags = [f"-DIR_D={d // columns}", f"-DIR_T={taps}"]
    ins = [Operand("x", 1, d, "cols"), Operand("win", taps - 1, d, "cols"), Operand("taps", taps, d, "cols")]
    if heads:
        if heads % columns:
            raise ValueError(f"conv_spec: {heads} heads over {columns} columns")
        flags += ["-DIR_DYN=1", f"-DIR_G={heads // columns}"]
        ins.append(Operand("dyn", heads, taps, "rows"))
    return Spec("dynconv" if heads else "conv", "ink_conv", tuple(flags), columns, tuple(ins),
                (Operand("y", 1, d, "cols"), Operand("win", taps - 1, d, "cols")))


def conv_taps(weight, dynamic: bool = False):
    """The taps by lag (taps, channels) a conv_spec reads: a ShortConvolution's weight (channels,
    1, taps) or a dynamic one's static_w (taps, channels), over sqrt(taps + 1) (sqrt(2 taps + 1)),
    the residual's 1 added to lag 0."""
    w = f32(weight)
    if dynamic:
        T = w.shape[0]
        lag = w.copy()
        s = math.sqrt(2 * T + 1)
    else:
        w = w.reshape(w.shape[0], -1)
        T = w.shape[1]
        lag = w[:, ::-1].T.copy()
        s = math.sqrt(T + 1)
    lag[0] += 1
    return (lag / s).astype(np.float32)


def _conv_ref(spec, t):
    T = t["taps"].shape[0]
    x, win, taps = t["x"][0], t["win"], t["taps"]
    ext = np.concatenate([win, x[None]], 0)
    y = sum(ext[T - 1 - k] * taps[k] for k in range(T))
    if "dyn" in t:
        dyn = t["dyn"] / math.sqrt(2 * T + 1)
        G = dyn.shape[0]
        w = np.repeat(dyn, x.shape[0] // G, 0).T  # (T, C)
        y = y + sum(ext[T - 1 - k] * w[k] for k in range(T))
    return dict(y=y[None], win=ext[1:])


_REFS["conv"] = _REFS["dynconv"] = _conv_ref


# --- a short convolution whose inputs are kept by position ----------------------------------------


@functools.cache
def conv_operator(C: int, T: int, rows: int, heads: int = 0, columns: int = 8, xrows: int = 1,
                  parts: bool = False, res: bool = False):
    """ConvStep: ``cache, y = ConvStep(x, taps, [dyn,] cache, [res])``: a short convolution of the
    token at position P (per call ``at`` = P C, ``first`` = max(P - T + 1, 0) C and ``nprev`` =
    min(P, T - 1)) over the T - 1 positions before it, which the cache (rows, C) holds by position
    (a sequence goes back by its position alone): the column's channels of them read into the
    core's object after x and the taps, and x written to the cache's row P.

    xrows > 1: x is that many rows, summed (the experts' parts). parts: x and dyn are two operands
    each, the first half of the channels (and heads) and the second (a layer's keys and values,
    from projections of their own). res: y plus the operand res (a residual)."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, InOut, ObjectFifo, Out, Worker
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp

    W = C // columns
    if heads and heads % columns:
        raise ValueError(f"ConvStep: {heads} heads over {columns} columns")
    G = heads // columns if heads else 0
    XO = xrows * W + T * W + (16 if heads else 0) + (T - 1) * W + (W if res else 0)
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    y_t = np.ndarray[(2 * W,), np.dtype[bfloat16]]
    half = columns // 2

    ns = {"__module__": __name__}
    cols = ns["cols"] = param(default=columns, init=False, array=True)
    ns["__annotations__"] = {"cols": int}
    xs = ["xa", "xb"] if parts else ["x"]
    for nm in xs:
        ns[nm] = In(xrows, C // len(xs), obj_shape=(XO,), per=(cols,), depth=1)
    ns["taps"] = In(T, C, obj_shape=(XO,), per=(cols,), depth=1)
    ds = (["da", "db"] if parts else ["dyn"]) if heads else []
    for nm in ds:
        ns[nm] = In(heads // len(ds), T, obj_shape=(XO,), per=(cols,), depth=1)
    ns["cache"] = InOut(rows, C, obj_shape=(2 * W,), per=(cols,), depth=1)
    if res:
        ns["res"] = In(1, C, obj_shape=(XO,), per=(cols,), depth=1)
    ns["y"] = Out(1, C, obj_shape=(2 * W,), per=(cols,), depth=1)
    ns["at"] = per_call(derive=lambda op: 0)
    ns["first"] = per_call(derive=lambda op: 0)
    ns["nprev"] = per_call(derive=lambda op: 0)
    ins = xs + ["taps"] + ds

    def build(self) -> Built:
        kdir = Path(config.aie_kernels_dir())
        flags = [f"-DIR_D={W}", f"-DIR_T={T}", "-DIR_CONV2=1"] + ([f"-DIR_XR={xrows}"] if xrows > 1 else [])
        if heads:
            flags += ["-DIR_DYN=1", f"-DIR_G={G}"]
        if res:
            flags.append("-DIR_RES=1")
        kern = ExternalFunction("ink_conv2", arg_types=[x_t, y_t, np.int32], source_file=str(KERNELS / "inkling2_rows.cc"),
                                include_dirs=[str(kdir), config.cxx_header_path()], compile_flags=flags,
                                object_file_name=f"ink_conv2_{W}_{T}_{G}_{xrows}_{int(res)}.o")
        xf = [ObjectFifo(x_t, depth=1) for _ in range(columns)]
        yf = [ObjectFifo(y_t, depth=1) for _ in range(columns)]

        def core(xf, yf, rtp, k):
            words = rtp.read()
            xo, yo = xf.acquire(1), yf.acquire(1)
            k(xo, yo, words[self.nprev])
            xf.release(1)
            yf.release(1)

        workers, rtps = [], []
        for c in range(columns):
            rtp = Rtp([self.nprev])
            rtps.append(rtp)
            workers.append(Worker(core, [xf[c].cons(), yf[c].prod(), rtp, kern]))
        for nm in ins + (["res"] if res else []):
            getattr(self, nm).bind([f.prod() for f in xf])
        self.cache.bind([f.cons() for f in yf])
        self.y.bind([f.cons() for f in yf])
        return Built(workers, rtps)

    def sequence(self, rt):
        at = self.at if self.at.per_call else None
        first = self.first if self.first.per_call else None
        for c in range(columns):
            if parts:
                op, cc, width = (self.xa, c, C // 2) if c < half else (self.xb, c - half, C // 2)
            else:
                op, cc, width = self.x, c, C
            op.fill(TAP((xrows, width), cc * W, [xrows, W], [width, 1]), lane=c, managed=False)
            self.taps.fill(TAP((T, C), c * W, [T, W], [C, 1]), lane=c, managed=False)
            if heads:
                if parts:
                    dop, dc = (self.da, c) if c < half else (self.db, c - half)
                    n = heads // 2
                else:
                    dop, dc, n = self.dyn, c, heads
                dop.fill(TAP((n, T), dc * G * T, [G * T], [1]), lane=c, managed=False)
                # the object's 16 for the dyn taps: its rest from the taps again (unread)
                self.taps.fill(TAP((T, C), 0, [16 - G * T], [1]), lane=c, managed=False)
            getattr(self, ins[0]).fill(TAP((rows, C), c * W, [T - 1, W], [C, 1]), lane=c, source=self.cache,
                                       offset_parameter=first, managed=False)
            if res:
                self.res.fill(TAP((1, C), c * W, [W], [1]), lane=c, managed=False)
        drains = []
        for c in range(columns):
            drains.append(self.y.drain(TAP((1, C), c * W, [W], [1]), lane=c, wait=True, managed=False))
            drains.append(self.cache.drain(TAP((rows, C), c * W, [W], [1]), lane=c, offset_parameter=at,
                                           wait=True, managed=False))
        for d in drains:
            d.await_()

    def ops(self) -> int:
        return 2 * T * C

    def reference(self, *args, at=0, first=0, nprev=0):
        given = dict(zip(ins + ["cache"] + (["res"] if res else []), args))
        if parts:
            x = np.concatenate([f32(given["xa"]).reshape(xrows, -1), f32(given["xb"]).reshape(xrows, -1)], 1)
        else:
            x = f32(given["x"]).reshape(xrows, C)
        cache = np.array(given["cache"], copy=True).reshape(rows, C)
        P = int(at) // C
        win = np.zeros((T - 1, C), np.float32)
        n = int(nprev)
        if n:
            win[T - 1 - n :] = f32(cache[P - n : P])
        xs_ = x.sum(0, keepdims=True)
        if xrows > 1:
            xs_ = f32(bf(xs_))
        t = dict(x=xs_, win=win, taps=f32(given["taps"]))
        if heads:
            t["dyn"] = (np.concatenate([f32(given["da"]), f32(given["db"])]) if parts else f32(given["dyn"])).reshape(heads, T)
        y = _conv_ref(None, t)["y"]
        if res:
            y = y + f32(given["res"]).reshape(1, C)
        cache[P] = bf(xs_).reshape(C)
        return bf(cache), bf(y)

    def tolerance(self):
        return Tolerance.relative(0.01, 1e-3, note="float32 sums, rounded once to bf16")

    ns.update(build=build, sequence=sequence, ops=ops, reference=reference, tolerance=tolerance)
    return type(f"ConvStep_{C}_{T}_{heads}_{xrows}_{int(parts)}_{int(res)}", (Operator,), ns)


def conv_values(pos, C: int, T: int) -> dict:
    """ConvStep's per-call values at position pos (a per-call value)."""
    import iron

    return dict(at=pos * C, first=iron.clamp(pos * C - (T - 1) * C, lo=0), nprev=iron.clamp(pos, hi=T - 1))


@functools.cache
def prep_operator(H: int, G: int, D: int, DR: int, rows: int, qthr: float, rthr: float, eps: float):
    """PrepStep: ``cache, q', r' = PrepStep(q, qscale, r, rscale, kv, cache)`` at position P (per
    call ``at`` = P G 2 D): a column a key-value group, its heads' queries and relative states
    clipped after their scales, its key clipped and its value RMS normed, both written to the
    cache's row P (rows, G 2 D: a row the groups' key and value side by side). kv (1, 2 G D) the
    keys, then the values."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, InOut, ObjectFifo, Out, Worker
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    R = H // G
    XO = 2 * R * D + 2 * R * DR + 2 * D
    YO = R * D + R * DR + 2 * D
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    y_t = np.ndarray[(YO,), np.dtype[bfloat16]]

    class PrepStep(Operator):
        cols: int = param(default=G, init=False, array=True)
        q = In(H, D, obj_shape=(XO,), per=(cols,), depth=1)
        qscale = In(H, D, obj_shape=(XO,), per=(cols,), depth=1)
        r = In(H, DR, obj_shape=(XO,), per=(cols,), depth=1)
        rscale = In(H, DR, obj_shape=(XO,), per=(cols,), depth=1)
        kv = In(1, 2 * G * D, obj_shape=(XO,), per=(cols,), depth=1)
        cache = InOut(rows, G * 2 * D, obj_shape=(YO,), per=(cols,), depth=1)
        yq = Out(H, D, obj_shape=(YO,), per=(cols,), depth=1)
        yr = Out(H, DR, obj_shape=(YO,), per=(cols,), depth=1)
        at = per_call(derive=lambda op: 0)

        def build(self) -> Built:
            kdir = Path(config.aie_kernels_dir())
            flags = [f"-DIR_D={D}", "-DIR_PREP=1", f"-DIR_PR={R}", f"-DIR_DR={DR}", f"-DIR_QT={float(qthr)!r}f",
                     f"-DIR_RT={float(rthr)!r}f", f"-DIR_EPS={float(eps)!r}f"]
            kern = ExternalFunction("ink_prep", arg_types=[x_t, y_t], source_file=str(KERNELS / "inkling2_rows.cc"),
                                    include_dirs=[str(kdir), config.cxx_header_path()], compile_flags=flags,
                                    object_file_name=f"ink_prep_{R}_{D}_{DR}.o")
            xf = [ObjectFifo(x_t, depth=1) for _ in range(G)]
            yf = [ObjectFifo(y_t, depth=1) for _ in range(G)]

            def core(xf, yf, k):
                xo, yo = xf.acquire(1), yf.acquire(1)
                k(xo, yo)
                xf.release(1)
                yf.release(1)

            workers = [Worker(core, [xf[g].cons(), yf[g].prod(), kern]) for g in range(G)]
            for nm in ("q", "qscale", "r", "rscale", "kv"):
                getattr(self, nm).bind([f.prod() for f in xf])
            for nm in ("cache", "yq", "yr"):
                getattr(self, nm).bind([f.cons() for f in yf])
            return Built(workers, [])

        def sequence(self, rt):
            at = self.at if self.at.per_call else None
            for g in range(G):
                self.q.fill(TAP((H, D), g * R * D, [R * D], [1]), lane=g, managed=False)
                self.qscale.fill(TAP((H, D), g * R * D, [R * D], [1]), lane=g, managed=False)
                self.r.fill(TAP((H, DR), g * R * DR, [R * DR], [1]), lane=g, managed=False)
                self.rscale.fill(TAP((H, DR), g * R * DR, [R * DR], [1]), lane=g, managed=False)
                self.kv.fill(TAP((1, 2 * G * D), g * D, [2, D], [G * D, 1]), lane=g, managed=False)
            drains = []
            for g in range(G):
                drains.append(self.yq.drain(TAP((H, D), g * R * D, [R * D], [1]), lane=g, wait=True, managed=False))
                drains.append(self.yr.drain(TAP((H, DR), g * R * DR, [R * DR], [1]), lane=g, wait=True, managed=False))
                drains.append(self.cache.drain(TAP((rows, G * 2 * D), g * 2 * D, [2 * D], [1]), lane=g,
                                               offset_parameter=at, wait=True, managed=False))
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return XO * G

        def reference(self, q, qscale, r, rscale, kv, cache, *, at=0):
            out = np.array(cache, copy=True).reshape(rows, G, 2, D)
            kvv = f32(kv).reshape(2, G, D)
            out[int(at) // (G * 2 * D), :, 0] = bf(ref.l2_clip(kvv[0], qthr))
            out[int(at) // (G * 2 * D), :, 1] = bf(ref.unit_norm(kvv[1], eps))
            return (out.reshape(rows, G * 2 * D), bf(ref.l2_clip(f32(q), qthr, f32(qscale))),
                    bf(ref.l2_clip(f32(r), rthr, f32(rscale))))

        def tolerance(self):
            return Tolerance.relative(0.02, 1e-2, note="float32 inside, rounded once to bf16")

    PrepStep.__name__ = PrepStep.__qualname__ = f"PrepStep_{H}_{G}_{D}_{DR}_{rows}"
    return PrepStep


# --- the attention of one token ----------------------------------------------------------------

TOK = 64  # keys an object of InkAttention (a descriptor repeats 64 times at most: 4096 keys)


def attention_reference(q, kv, rel, sinks, nvalid: int, first: int = 0):
    """InkAttention in numpy: q (H, D); kv the cache (rows, G, 2, D): a row's keys and values by
    group, the call's keys the nvalid rows from first; rel (H, E) the relative logits; sinks (G, 8), group g's heads'
    sinks first. Key j of the call is at distance nvalid - 1 - j."""
    q = f32(q)
    H, D = q.shape
    kv = f32(kv).reshape(-1, sinks.shape[0], 2, D)[first : first + nvalid]
    k, v = kv[:, :, 0], kv[:, :, 1]
    G = k.shape[1]
    rel = f32(rel)
    E = rel.shape[1]
    dist = nvalid - 1 - np.arange(nvalid)
    bias = np.where(dist[None] < E, rel[:, np.clip(dist, 0, E - 1)], 0.0)
    sk = f32(sinks).reshape(G, -1)[:, : H // G].reshape(H)
    return ref.attention(q, k, v, bias, sk, 1 / math.sqrt(D))


@functools.cache
def attention_operator(H: int, G: int, D: int, E: int, rows: int):
    """InkAttention: ``y = attention(q, K, V, rel, sinks)`` of one token, a column a key-value
    group (kernels/inkling2_attn.cc). The cache is (rows, G, 2, D), a row's key and value of each
    group side by side (one stream a core: a core has two input channels), read from
    the per-call element ``kfirst`` in ``nkv`` objects of TOK rows (``nkv1`` = nkv - 1, the
    descriptor's repeats); ``nvalid`` of their rows are the call's keys."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp

    R = H // G
    QO = R * D + R * E + 8  # a core's query object
    q_t = np.ndarray[(QO,), np.dtype[bfloat16]]
    k_t = np.ndarray[(TOK * 2 * D,), np.dtype[bfloat16]]
    y_t = np.ndarray[(R * D,), np.dtype[bfloat16]]
    st_t = np.ndarray[(1024,), np.dtype[np.float32]]
    if rows % TOK:
        raise ValueError(f"InkAttention: a cache of {rows} rows is no whole objects of {TOK}")

    class InkAttention(Operator):
        columns: int = param(default=G, init=False, array=True)
        q = In(H, D, obj_shape=(QO,), per=(columns,), depth=1)
        rel = In(H, E, obj_shape=(QO,), per=(columns,), depth=1)
        sinks = In(G, 8, obj_shape=(QO,), per=(columns,), depth=1)
        KV = In(rows, G * 2 * D, obj_shape=(TOK * 2 * D,), per=(columns,), depth=1)
        y = Out(H, D, obj_shape=(R * D,), per=(columns,), depth=1)
        nvalid = per_call(derive=lambda op: 1)
        nkv = per_call(derive=lambda op: 1)
        nkv1 = per_call(derive=lambda op: 0)
        kfirst = per_call(derive=lambda op: 0)

        def build(self) -> Built:
            kdir = Path(config.aie_kernels_dir())
            common = dict(source_file=str(KERNELS / "inkling2_attn.cc"),
                          include_dirs=[str(kdir), config.cxx_header_path()],
                          compile_flags=[f"-DAT_D={D}", f"-DAT_R={R}", f"-DAT_TOK={TOK}", f"-DAT_E={E}"],
                          object_file_name=f"ink_attn_{D}_{R}_{TOK}_{E}.o")
            init = ExternalFunction("ink_attn_init", arg_types=[q_t, st_t, np.int32], **common)
            keys = ExternalFunction("ink_attn_keys", arg_types=[k_t, q_t, st_t, np.int32], **common)
            vals = ExternalFunction("ink_attn_values", arg_types=[k_t, st_t], **common)  # the same object
            end = ExternalFunction("ink_attn_end", arg_types=[q_t, st_t, y_t], **common)
            qf = [ObjectFifo(q_t, depth=1) for _ in range(G)]
            kf = [ObjectFifo(k_t, depth=1) for _ in range(G)]
            yf = [ObjectFifo(y_t, depth=1) for _ in range(G)]

            def core(qf, kf, yf, rtp, st, init, keys, vals, end):
                words = rtp.read()
                q = qf.acquire(1)
                init(q, st, words[self.nvalid])
                for c in range_(words[self.nkv]):
                    k = kf.acquire(1)
                    keys(k, q, st, index.casts(T.i32(), c))
                    vals(k, st)
                    kf.release(1)
                y = yf.acquire(1)
                end(q, st, y)
                yf.release(1)
                qf.release(1)

            workers, rtps = [], []
            for g in range(G):
                rtp = Rtp([self.nvalid, self.nkv])
                rtps.append(rtp)
                workers.append(Worker(core, [qf[g].cons(), kf[g].cons(), yf[g].prod(), rtp,
                                             Buffer(st_t), init, keys, vals, end]))
            for nm in ("q", "rel", "sinks"):
                getattr(self, nm).bind([f.prod() for f in qf])
            self.KV.bind([f.prod() for f in kf])
            self.y.bind([f.cons() for f in yf])
            return Built(workers, rtps)

        def sequence(self, rt):
            first = self.kfirst if self.kfirst.per_call else None
            rep = self.nkv1 if self.nkv1.per_call else None
            n = min(rows // TOK, 64)
            for g in range(G):
                self.q.fill(TAP((H, D), g * R * D, [R * D], [1]), lane=g, managed=False)
                self.rel.fill(TAP((H, E), g * R * E, [R * E], [1]), lane=g, managed=False)
                self.sinks.fill(TAP((G, 8), g * 8, [8], [1]), lane=g, managed=False)
            for g in range(G):
                self.KV.fill(TAP((rows, G * 2 * D), g * 2 * D, [n, TOK, 2 * D], [TOK * G * 2 * D, G * 2 * D, 1]),
                             lane=g, offset_parameter=first, repeat_parameter=rep, managed=False)
            drains = [self.y.drain(TAP((H, D), g * R * D, [R * D], [1]), lane=g, wait=True, managed=False)
                      for g in range(G)]
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 4 * H * D * TOK

        def reference(self, q, rel, sinks, KV, *, nvalid=1, nkv=1, nkv1=0, kfirst=0):
            y = attention_reference(q, KV, rel, sinks, int(nvalid), int(kfirst) // (G * 2 * D))
            return bf(y)

        def tolerance(self):
            return Tolerance.relative(0.03, 1e-2, note="bf16 scores' inputs, exp_f32, float32 sums")

    InkAttention.__name__ = InkAttention.__qualname__ = f"InkAttention_{H}_{G}_{D}_{E}_{rows}"
    return InkAttention


def rel_spec(H: int, E: int, drel: int = 16, columns: int = 8) -> Spec:
    """The relative logits (H, E) = r (H, drel) @ proj (drel, E), a column its heads."""
    return Spec("rel", "ink_rel", (f"-DIR_D={E}", f"-DIR_REL={H // columns}", f"-DIR_DREL={drel}"), columns,
                (Operand("r", H, drel, "rows"), Operand("proj", drel, E)), (Operand("y", H, E, "rows"),))


def _rel_ref(spec, t):
    return dict(y=t["r"] @ t["proj"])


_REFS["rel"] = _rel_ref


# --- the experts of one token -------------------------------------------------------------------

EXT = 384  # an expert block's in-features (2304 and 1152 are whole blocks)
EXM = 32  # and its out-features
TOP = 8  # experts a token
# The experts' weight streams' depths: the memtile's objects (a block a core each) and a core's
# blocks (measurements: BONSAIAI_INKLING_EX_DEPTH=L2,L1)
EX_DEPTH_L2, EX_DEPTH_L1 = (int(v) for v in os.environ.get("BONSAIAI_INKLING_EX_DEPTH", "2,2").split(","))
WV = 16  # routing weights after x: the 8 chosen's, then zeros


def ex_block_bytes(q8: bool, kt: int = EXT) -> int:
    return EXM * kt + kt // 32 * EXM * 2 if q8 else EXM * kt // 2 + kt // 16 * EXM * 2


def ex_pieces(q8: bool) -> int:
    """A block's DMA pieces: a dimension of a descriptor takes at most 1023 words."""
    return 4 if q8 else 2


def _nibbles(v) -> np.ndarray:
    """NVFP4 bytes (..., n/2) to their nibbles (..., n), element 2 i in byte i's low half."""
    v = np.asarray(v, np.uint8)
    return np.stack([v & 15, v >> 4], -1).reshape(*v.shape[:-1], -1)


def pack_nv(values, scales, factor) -> np.ndarray:
    """One expert tensor's NVFP4 (rows, cols / 2 codes; rows, cols / 16 FP8 scales; its factor)
    as blocks (rows / 32, cols / kt, block bytes): kernels/inkling2_moe.cc's NV form."""
    return pack_nv_codes(_nibbles(values), ref.fp8_e4m3(scales) * np.float32(factor))


def pack_nv_codes(nib, scale, kt: int = EXT) -> np.ndarray:
    """e2m1 codes (rows, cols) and each 16's scale (rows, cols / 16) float32 as NV blocks."""
    nib = np.asarray(nib, np.uint8)
    rows, cols = nib.shape
    ob, kb = rows // EXM, cols // kt
    c = nib.reshape(ob, 2, PRS, kb, kt).transpose(0, 3, 1, 4, 2)  # (ob, kb, strip, k, 16 outs)
    c = (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)  # out 2 i low, 2 i + 1 high
    sc = np.asarray(scale, np.float32) / 2  # the kernel's codes are doubled
    sc = sc.reshape(ob, EXM, kb, kt // 16).transpose(0, 2, 3, 1).astype(bfloat16)  # (ob, kb, g, 32)
    out = np.zeros((ob, kb, ex_block_bytes(False, kt)), np.uint8)
    out[..., : EXM * kt // 2] = c.reshape(ob, kb, -1)
    out[..., EXM * kt // 2 :] = np.ascontiguousarray(sc).reshape(ob, kb, -1).view(np.uint8)
    return out


def pack_q8(values, scales, kt: int = EXT) -> np.ndarray:
    """One expert tensor's Q8 (rows, cols int8 by 32 in the derived order; rows, cols / 32 fp16
    scales as bytes) as blocks: the Q8 form (the scales rounded to bf16)."""
    rows = values.shape[0]
    v = np.asarray(values).view(np.int8).reshape(rows, -1, 2, 16).transpose(0, 1, 3, 2).reshape(rows, -1)
    cols = v.shape[1]
    ob, kb = rows // EXM, cols // kt
    c = v.reshape(ob, 2, PRS, kb, kt).transpose(0, 3, 1, 4, 2)
    sc = np.asarray(scales, np.uint8).reshape(rows, cols // 32, 2).copy().view(np.float16)[..., 0]
    sc = sc.astype(np.float32).reshape(ob, EXM, kb, kt // 32).transpose(0, 2, 3, 1).astype(bfloat16)
    out = np.zeros((ob, kb, ex_block_bytes(True, kt)), np.uint8)
    out[..., : EXM * kt] = np.ascontiguousarray(c).reshape(ob, kb, -1).view(np.uint8)
    out[..., EXM * kt :] = np.ascontiguousarray(sc).reshape(ob, kb, -1).view(np.uint8)
    return out


E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)


def quant_nv(w, tries=(1.0, 0.95, 0.9, 1.05, 0.85), kt: int = EXT) -> np.ndarray:
    """A weight (rows, cols) float32 rounded to NV blocks: each 16 values' scale (bf16) the one of
    a few around amax / 6 with the least squared error, the codes the nearest e2m1 values."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    g = w.reshape(rows, cols // 16, 16)
    amax = np.abs(g).max(-1)
    best_err = np.full(amax.shape, np.inf, np.float32)
    best_s = np.zeros_like(amax)
    best_c = np.zeros(g.shape, np.uint8)
    mid = (E2M1_MAG[1:] + E2M1_MAG[:-1]) / 2
    for t in tries:
        sc = (amax / 6 * t).astype(bfloat16).astype(np.float32) / 2 * 2  # as the kernel holds it
        safe = np.where(sc > 0, sc, 1)
        a = np.abs(g) / safe[..., None]
        m = np.searchsorted(mid, a).astype(np.uint8)  # magnitude code 0..7
        q = E2M1_MAG[m] * np.sign(g) * sc[..., None]
        err = ((q - g) ** 2).sum(-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, sc, best_s)
        code = m | np.where(g < 0, 8, 0).astype(np.uint8)
        best_c = np.where(better[..., None], code, best_c)
    return pack_nv_codes(best_c.reshape(rows, cols), best_s, kt)


def quant_q8b(w, kt: int = EXT) -> np.ndarray:
    """A weight (rows, cols) float32 as Q8 blocks: int8 by 32 over amax / 127 (a bf16 scale)."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    g = w.reshape(rows, cols // 32, 32)
    sc = (np.abs(g).max(-1) / 127).astype(bfloat16).astype(np.float32)
    safe = np.where(sc > 0, sc, 1)
    q = np.clip(np.rint(g / safe[..., None]), -127, 127).astype(np.int8)
    # the derived checkpoint's order: a block's even values, then its odd ones (pack_q8)
    v = q.reshape(rows, cols // 32, 16, 2).transpose(0, 1, 3, 2).reshape(rows, cols)
    s16 = sc.astype(np.float16).view(np.uint8).reshape(rows, -1)
    return pack_q8(v, s16, kt)


def i4_block_bytes(kt: int = EXT) -> int:
    return EXM * kt // 2 + kt // 16 * EXM * 2


def quant_i4(w, kt: int = EXT, tries=(1.0, 0.95, 0.9, 0.85, 1.05)) -> np.ndarray:
    """A weight (rows, cols) float32 as I4 blocks (kernels/inkling2_i4.cc): each 16 in-features of
    an out-feature int4 -7..7 over a bf16 scale, the one of a few around amax / 7 with the least
    squared error; tiles of 16 in-features by 16 out-features, row-major by in-feature."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    g = w.reshape(rows, cols // 16, 16)
    amax = np.abs(g).max(-1)
    best_err = np.full(amax.shape, np.inf, np.float32)
    best_s = np.zeros_like(amax)
    best_q = np.zeros(g.shape, np.int8)
    for t in tries:
        sc = (amax / 7 * t).astype(bfloat16).astype(np.float32)
        safe = np.where(sc > 0, sc, 1)
        q = np.clip(np.rint(g / safe[..., None]), -7, 7)
        err = ((q * sc[..., None] - g) ** 2).sum(-1)
        better = err < best_err
        best_err, best_s = np.where(better, err, best_err), np.where(better, sc, best_s)
        best_q = np.where(better[..., None], q.astype(np.int8), best_q)
    ob, kb = rows // EXM, cols // kt
    q = best_q.reshape(ob, 2, PRS, kb, kt // 16, 16)  # (ob, strip, n, kb, g, k)
    q = q.transpose(0, 3, 4, 1, 5, 2)  # (ob, kb, g, strip, k, n)
    u = (q.astype(np.int16) & 15).astype(np.uint8).reshape(ob, kb, -1)
    codes = (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8)
    sc = best_s.reshape(ob, EXM, kb, kt // 16).transpose(0, 2, 3, 1).astype(bfloat16)  # (ob, kb, g, 32)
    out = np.zeros((ob, kb, i4_block_bytes(kt)), np.uint8)
    out[..., : EXM * kt // 2] = codes
    out[..., EXM * kt // 2 :] = np.ascontiguousarray(sc).reshape(ob, kb, -1).view(np.uint8)
    return out


def unpack_i4(blocks, kt: int = EXT) -> np.ndarray:
    blocks = np.asarray(blocks, np.uint8)
    ob, kb, _ = blocks.shape
    b = blocks[..., : EXM * kt // 2]
    nib = np.stack([b & 15, b >> 4], -1).reshape(ob, kb, kt // 16, 2, 16, PRS).astype(np.int16)
    q = np.where(nib >= 8, nib - 16, nib).astype(np.float32)  # (ob, kb, g, strip, k, n)
    sc = blocks[..., EXM * kt // 2 :].copy().view(bfloat16).astype(np.float32).reshape(ob, kb, kt // 16, 2, PRS)
    w = q * sc[:, :, :, :, None, :]
    return w.transpose(0, 3, 5, 1, 2, 4).reshape(ob * EXM, kb * kt)


PRS = 16  # a strip's out-features


def unpack(blocks, q8: bool, kt: int = EXT) -> np.ndarray:
    """Blocks (ob, kb, bytes) back to the weight (rows, cols) float32, as the kernel reads them."""
    blocks = np.asarray(blocks, np.uint8)
    ob, kb, _ = blocks.shape
    if q8:
        c = blocks[..., : EXM * kt].view(np.int8).reshape(ob, kb, 2, kt, PRS).astype(np.float32)
        g = 32
        sc = blocks[..., EXM * kt :].copy().view(bfloat16).astype(np.float32).reshape(ob, kb, kt // g, EXM)
    else:
        b = blocks[..., : EXM * kt // 2].reshape(ob, kb, 2, kt, PRS // 2)
        nib = np.stack([b & 15, b >> 4], -1).reshape(ob, kb, 2, kt, PRS)
        c = 2 * ref.E2M1[nib]  # doubled
        g = 16
        sc = blocks[..., EXM * kt // 2 :].copy().view(bfloat16).astype(np.float32).reshape(ob, kb, kt // g, EXM)
    w = c.transpose(0, 2, 4, 1, 3).reshape(ob * EXM, kb * kt)  # (rows, cols)
    scale = sc.transpose(0, 3, 1, 2).reshape(ob * EXM, kb * kt // g)
    return w * np.repeat(scale, g, 1)


GU_CORES = 4  # InkExpertsGU's cores a column: an out-block each in turn
DN_CORES = 4  # InkExpertsDown's: an expert a column, its out-blocks over the cores in turn
COLS = 8


def gu_blocks(gate_blocks, up_blocks) -> np.ndarray:
    """An expert's gate and up blocks (ob, kb, bytes) each, as the gate-up table the 4 cores of
    a column read in turn: by group of 4 out-blocks, its slots (the gate's k-blocks, then the
    up's), its cores (out-block 4 g + core)."""
    t = np.concatenate([gate_blocks, up_blocks], 1)  # (ob, 2 kb, B)
    ob, slots, B = t.shape
    t = t.reshape(ob // GU_CORES, GU_CORES, slots, B).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(t).reshape(-1, B)


def gu_unblocks(table, kb: int):
    """gu_blocks' inverse: (gate, up) blocks (ob, kb, B)."""
    B = table.shape[-1]
    t = np.asarray(table).reshape(-1, 2 * kb, GU_CORES, B).transpose(0, 2, 1, 3).reshape(-1, 2 * kb, B)
    return t[:, :kb], t[:, kb:]


def dn_blocks(blocks) -> np.ndarray:
    """An expert's down blocks (ob, kb, B) as its table, which one column's DN_CORES cores read in
    turn: by group of DN_CORES out-blocks, its k-blocks, its cores (out-block DN_CORES g + core)."""
    ob, kb, B = blocks.shape
    t = blocks.reshape(ob // DN_CORES, DN_CORES, kb, B).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(t).reshape(-1, B)


def dn_unblocks(table, kb: int):
    B = table.shape[-1]
    t = np.asarray(table).reshape(-1, kb, DN_CORES, B).transpose(0, 2, 1, 3)
    return t.reshape(-1, kb, B)


def layer_tables(ck, l: int, inter: int, hidden: int):
    """Weight layer l's experts' tables for InkExpertsGU and InkExpertsDown: (gu, down, q8),
    gu (experts x blocks, bytes), down the same."""
    p = ref.layer_prefix(l) + "mlp.experts."
    q8 = ck.dtype(p + "w13_values") == "I8"
    gus, dns = [], []
    v13, s13 = ck.raw(p + "w13_values"), ck.raw(p + "w13_scales")
    v2, s2 = ck.raw(p + "w2_values"), ck.raw(p + "w2_scales")
    f13 = None if q8 else ck.get(p + "w13_factor")
    f2 = None if q8 else ck.get(p + "w2_factor")
    E = v13.shape[0]
    for e in range(E):
        if q8:
            a = np.asarray(v13[e]).reshape(2 * inter, hidden)
            sa = np.asarray(s13[e]).reshape(2 * inter, -1)
            gate, up = pack_q8(a[0::2], sa[0::2]), pack_q8(a[1::2], sa[1::2])
            dn = pack_q8(np.asarray(v2[e]).reshape(hidden, inter), np.asarray(s2[e]).reshape(hidden, -1))
        else:
            a = np.asarray(v13[e]).reshape(2 * inter, hidden // 2)
            sa = np.asarray(s13[e]).reshape(2 * inter, hidden // 16)
            gate, up = pack_nv(a[0::2], sa[0::2], f13[e]), pack_nv(a[1::2], sa[1::2], f13[e])
            dn = pack_nv(np.asarray(v2[e]).reshape(hidden, inter // 2), np.asarray(s2[e]).reshape(hidden, inter // 16), f2[e])
        gus.append(gu_blocks(gate, up))
        dns.append(dn_blocks(dn))
    return np.concatenate(gus), np.concatenate(dns), q8


@functools.cache
def expert_operators(K: int, I: int, q8: bool, gcap: float, ucap: float):
    """InkExpertsGU and InkExpertsDown: the 8 experts a call picks (their tables' byte offsets
    e0..e7 and d0..d7 per call, as the routing writes them), an expert a column."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator
    import iron_moeprobe

    B = ex_block_bytes(q8)
    parts = ex_pieces(q8)
    blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
    y_t = np.ndarray[(EXM,), np.dtype[bfloat16]]
    acc_t = np.ndarray[(EXM,), np.dtype[np.float32]]
    kbs_gu, kbs_dn = K // EXT, I // EXT
    gu_bytes = (I // EXM) * 2 * kbs_gu * B
    dn_bytes = (K // EXM) * kbs_dn * B

    def kernels(xe: int, x_len: int):
        kdir = Path(config.aie_kernels_dir())
        flags = [f"-DEX_KT={EXT}", f"-DEX_XE={xe}", f"-DEX_GCAP={float(gcap)!r}f", f"-DEX_UCAP={float(ucap)!r}f"]
        if q8:
            flags.append("-DEX_Q8=1")
        if os.environ.get("BONSAIAI_INKLING_EX_NOCOMPUTE") == "1":  # a measurement: the transfers alone
            flags.append("-DEX_NOCOMPUTE=1")
        x_t = np.ndarray[(x_len,), np.dtype[bfloat16]]
        common = dict(source_file=str(KERNELS / "inkling2_moe.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                      compile_flags=flags, object_file_name=f"ink_moe_{int(q8)}_{xe}_{x_len}_{abs(hash((gcap, ucap))) % 10**8}.o")
        f = lambda name, args: ExternalFunction(name, arg_types=args, **common)  # noqa: E731
        return x_t, dict(zero=f("ink_ex_zero", [acc_t]), block=f("ink_ex_block", [blk_t, x_t, acc_t, np.int32]),
                         block_e=f("ink_ex_block_e", [blk_t, x_t, acc_t, np.int32, np.int32]),
                         glu=f("ink_ex_glu", [acc_t, acc_t, x_t, np.int32, y_t]), end=f("ink_ex_end", [acc_t, y_t]))

    def offsets(op, prefix, eb):
        given = [op.value(f"{prefix}{i}") for i in range(TOP)]
        return [v if v.per_call else None for v in given]

    def blocks_tap(total, at, n):
        if os.environ.get("BONSAIAI_INKLING_EX_TAP1") == "1":  # one run, the compiler's descriptors
            return TAP((total,), at, [n * B], [1])
        return TAP((total,), at, [n, parts, B // parts], [B, B // parts, 1])

    class InkExpertsGU(Operator):
        """y[e] = softcap_swiglu(G_e x, U_e x) w[e] for the 8 chosen (y: 8 x I side by side): an
        expert a column, its out-blocks over the column's GU_CORES cores in turn (gu_blocks)."""

        rows: int = param(array=True)  # blocks in the table
        columns: int = param(default=COLS, init=False, array=True)
        picked: int = param(default=-1, repr=False)
        W = In(rows, B, dtype=np.uint8, obj_shape=(GU_CORES, B), per=(columns,))
        x = In(K, obj_shape=(K + WV,), per=(columns,), depth=1)
        w = In(WV, obj_shape=(K + WV,), per=(columns,), depth=1)
        y = Out(TOP * I, obj_shape=(GU_CORES * EXM,), per=(columns,))
        e0 = per_call(derive=lambda op: 0)
        e1 = per_call(derive=lambda op: 0)
        e2 = per_call(derive=lambda op: 0)
        e3 = per_call(derive=lambda op: 0)
        e4 = per_call(derive=lambda op: 0)
        e5 = per_call(derive=lambda op: 0)
        e6 = per_call(derive=lambda op: 0)
        e7 = per_call(derive=lambda op: 0)

        def build(self) -> Built:
            x_t, k = kernels(K, K + WV)
            n = GU_CORES
            w3 = [ObjectFifo(self.W.obj_type, depth=EX_DEPTH_L2) for _ in range(COLS)]
            w1 = [f.cons().split([B * c for c in range(n)], obj_types=[blk_t] * n, depths=[EX_DEPTH_L1] * n, tile=AnyMemTile)
                  for f in w3]
            x3 = [ObjectFifo(x_t, depth=1) for _ in range(COLS)]
            x1 = [f.cons().forward(obj_type=x_t, tile=AnyMemTile) for f in x3]
            y3 = [ObjectFifo(self.y.obj_type, depth=2) for _ in range(COLS)]
            y1 = [f.prod().join([EXM * c for c in range(n)], obj_types=[y_t] * n, depths=[1] * n, tile=AnyMemTile)
                  for f in y3]

            def core(wf, xf, yf, g, u, e, zero, block, glu):
                x = xf.acquire(1)
                for _ in range_(I // EXM // n):
                    zero(g)
                    zero(u)
                    for acc in (g, u):
                        for kb in range_(kbs_gu):
                            b = wf.acquire(1)
                            block(b, x, acc, index.casts(T.i32(), kb))
                            wf.release(1)
                    y = yf.acquire(1)
                    glu(g, u, x, e, y)
                    yf.release(1)
                xf.release(1)

            workers = [Worker(lambda wf, xf, yf, g, u, z, b, gl, e=col: core(wf, xf, yf, g, u, e, z, b, gl),
                              [w1[col][c].cons(), x1[col].cons(), y1[col][c].prod(), Buffer(acc_t), Buffer(acc_t),
                               k["zero"], k["block"], k["glu"]]) for col in range(COLS) for c in range(n)]
            self.W.bind([f.prod() for f in w3])
            self.x.bind([f.prod() for f in x3])
            self.w.bind([f.prod() for f in x3])
            self.y.bind([f.cons() for f in y3])
            return Built(workers, [])

        def sequence(self, rt):
            total = self.rows * B
            offs = offsets(self, "e", gu_bytes)
            drains = [self.y.drain(TAP((TOP * I,), c * I, [I], [1]), lane=c, wait=True, managed=False)
                      for c in range(COLS)]
            for c in range(COLS):
                self.x.fill(TAP((K,), 0, [K], [1]), lane=c, managed=False)
                self.w.fill(TAP((WV,), 0, [WV], [1]), lane=c, managed=False)
            for c in range(COLS):
                self.W.fill(blocks_tap(total, 0, gu_bytes // B), lane=c, offset_parameter=offs[c], managed=False)
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * TOP * 2 * I * K

        def reference(self, W, x, w, **given):
            flat = np.asarray(W, np.uint8).reshape(-1)
            x = f32(x).reshape(-1)
            w = f32(w).reshape(-1)
            ys = []
            for i, off in enumerate(iron_moeprobe.picked_offsets(self, [given.get(f"e{j}", 0) for j in range(TOP)], gu_bytes)):
                g, u = gu_unblocks(flat[int(off) : int(off) + gu_bytes].reshape(-1, B), kbs_gu)
                ys.append(ref.softcap_swiglu(unpack(g, q8) @ x, unpack(u, q8) @ x, gcap, ucap) * w[i])
            return bf(np.concatenate(ys))

        def tolerance(self):
            return Tolerance.relative(0.03, 1e-2, note="partial sums in bf16 parts, exp_f32")

    class InkExpertsDown(Operator):
        """y[e] = D_e a_e w-weighted already (InkExpertsGU), for the 8 chosen: an expert a column,
        its out-blocks over DN_CORES cores in turn (dn_blocks); y (8, K) the experts' parts, which
        the next step sums (ConvStep's rows)."""

        rows: int = param(array=True)
        columns: int = param(default=COLS, init=False, array=True)
        picked: int = param(default=-1, repr=False)
        W = In(rows, B, dtype=np.uint8, obj_shape=(DN_CORES, B), per=(columns,))
        x = In(TOP * I, obj_shape=(I,), per=(columns,), depth=1)
        y = Out(TOP * K, obj_shape=(DN_CORES * EXM,), per=(columns,))
        d0 = per_call(derive=lambda op: 0)
        d1 = per_call(derive=lambda op: 0)
        d2 = per_call(derive=lambda op: 0)
        d3 = per_call(derive=lambda op: 0)
        d4 = per_call(derive=lambda op: 0)
        d5 = per_call(derive=lambda op: 0)
        d6 = per_call(derive=lambda op: 0)
        d7 = per_call(derive=lambda op: 0)

        def build(self) -> Built:
            x_t, k = kernels(I, I)
            n = DN_CORES
            w3 = [ObjectFifo(self.W.obj_type, depth=EX_DEPTH_L2) for _ in range(COLS)]
            w1 = [f.cons().split([B * c for c in range(n)], obj_types=[blk_t] * n, depths=[EX_DEPTH_L1] * n, tile=AnyMemTile)
                  for f in w3]
            x3 = [ObjectFifo(x_t, depth=1) for _ in range(COLS)]
            x1 = [f.cons().forward(obj_type=x_t, tile=AnyMemTile) for f in x3]
            y3 = [ObjectFifo(self.y.obj_type, depth=2) for _ in range(COLS)]
            y1 = [f.prod().join([EXM * c for c in range(n)], obj_types=[y_t] * n, depths=[1] * n, tile=AnyMemTile)
                  for f in y3]

            def core(wf, xf, yf, acc, zero, block, end):
                x = xf.acquire(1)
                zero(acc)
                for _ in range_(K // EXM // n):
                    for kb in range_(kbs_dn):
                        b = wf.acquire(1)
                        block(b, x, acc, index.casts(T.i32(), kb))
                        wf.release(1)
                    y = yf.acquire(1)
                    end(acc, y)
                    yf.release(1)
                xf.release(1)

            workers = [Worker(core, [w1[col][c].cons(), x1[col].cons(), y1[col][c].prod(), Buffer(acc_t),
                                     k["zero"], k["block"], k["end"]])
                       for col in range(COLS) for c in range(n)]
            self.W.bind([f.prod() for f in w3])
            self.x.bind([f.prod() for f in x3])
            self.y.bind([f.cons() for f in y3])
            return Built(workers, [])

        def sequence(self, rt):
            total = self.rows * B
            offs = offsets(self, "d", dn_bytes)
            drains = [self.y.drain(TAP((TOP * K,), c * K, [K], [1]), lane=c, wait=True, managed=False)
                      for c in range(COLS)]
            for c in range(COLS):
                self.x.fill(TAP((TOP * I,), c * I, [I], [1]), lane=c, managed=False)
            for c in range(COLS):
                self.W.fill(blocks_tap(total, 0, dn_bytes // B), lane=c, offset_parameter=offs[c], managed=False)
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * TOP * I * K

        def reference(self, W, x, **given):
            flat = np.asarray(W, np.uint8).reshape(-1)
            x = f32(x).reshape(TOP, I)
            out = []
            for i, off in enumerate(iron_moeprobe.picked_offsets(self, [given.get(f"d{j}", 0) for j in range(TOP)], dn_bytes)):
                d = unpack(dn_unblocks(flat[int(off) : int(off) + dn_bytes].reshape(-1, B), kbs_dn), q8)
                out.append(d @ x[i])
            return bf(np.stack(out))

        def tolerance(self):
            return Tolerance.relative(0.03, 1e-2, note="partial sums in bf16 parts")

    for cls in (InkExpertsGU, InkExpertsDown):
        cls.__name__ = cls.__qualname__ = f"{cls.__name__}_{'q8' if q8 else 'nv'}_{K}_{I}"
    return InkExpertsGU, InkExpertsDown, gu_bytes, dn_bytes


# --- a projection of one token on the experts' blocks ------------------------------------------


def gemv_cores(N: int) -> int:
    """InkGemv's cores a column for N out-features: 4 where the rows padded to them waste little."""
    best = None
    for cores in (4, 2, 1):
        n = -(-N // (COLS * cores * EXM)) * (COLS * cores * EXM)
        if (n - N) / N <= 0.12:
            return cores
        if best is None or n < best[1]:
            best = (cores, n)
    return best[0]


def gemv_rows(N: int, cores: int) -> int:
    return -(-N // (COLS * cores * EXM)) * (COLS * cores * EXM)


def gemv_table(w, q8, kt: int, cores: int) -> np.ndarray:
    """A weight (N, K) float32 as InkGemv's table: rounded to blocks (quant_nv, quant_q8b), its
    rows padded to gemv_rows, by column (its N / 8 rows, one run), by group of out-blocks, by
    k-block, by core (out-block cores g + core of the column's)."""
    w = np.asarray(w, np.float32)
    N, K = w.shape
    n = gemv_rows(N, cores)
    if n > N:
        w = np.concatenate([w, np.zeros((n - N, K), np.float32)])
    b = quant_i4(w, kt=kt) if q8 == "i4" else (quant_q8b if q8 else quant_nv)(w, kt=kt)  # (ob, kb, B)
    ob, kb, B = b.shape
    t = b.reshape(COLS, ob // COLS // cores, cores, kb, B).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(t).reshape(-1, B)


def gemv_untable(t, N: int, K: int, q8: bool, kt: int, cores: int) -> np.ndarray:
    B = t.shape[-1]
    kb = K // kt
    b = np.asarray(t).reshape(COLS, -1, kb, cores, B).transpose(0, 1, 3, 2, 4).reshape(-1, kb, B)
    return unpack_i4(b, kt) if q8 == "i4" else unpack(b, q8, kt)


@functools.cache
def gemv_operator(N: int, K: int, q8, kt: int, cores: int, gated: bool = False):
    """InkGemv: ``y = W x`` for one row, W a table of gemv_table (N rows padded to gemv_rows): a
    column N / 8 of them, its out-blocks over ``cores`` cores in turn, the kernels the experts'
    (kernels/inkling2_moe.cc). gated: x is o sigmoid(g), o and g (K each) its operands (the
    attention's output gate before o_proj)."""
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

    if K % kt or kt % 32:
        raise ValueError(f"InkGemv: {K} in-features of blocks of {kt}")
    NP = gemv_rows(N, cores)
    i4 = q8 == "i4"  # q8: True (Q8), False (NV) or "i4" (I4: kernels/inkling2_i4.cc)
    B = i4_block_bytes(kt) if i4 else ex_block_bytes(q8, kt)
    parts = max(1, -(-B // 4000))
    while B % parts:
        parts += 1
    kbs = K // kt
    per_col = NP // COLS // EXM  # out-blocks a column
    groups = per_col // cores
    run = per_col * kbs  # a column's blocks
    XL = 2 * K if gated else K
    blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
    x_t = np.ndarray[(XL,), np.dtype[bfloat16]]
    y_t = np.ndarray[(EXM,), np.dtype[bfloat16]]
    acc_t = np.ndarray[(EXM,), np.dtype[np.float32]]

    class InkGemv(Operator):
        rows: int = param(array=True)  # blocks in the table
        columns: int = param(default=COLS, init=False, array=True)
        W = In(rows, B, dtype=np.uint8, obj_shape=(cores, B), per=(columns,))
        x = In(K, obj_shape=(XL,), per=(columns,), depth=1)
        if gated:
            g = In(K, obj_shape=(XL,), per=(columns,), depth=1)
        y = Out(NP, obj_shape=(cores * EXM,), per=(columns,))

        def build(self) -> Built:
            kdir = Path(config.aie_kernels_dir())
            flags = [f"-DEX_KT={kt}", f"-DEX_XE={K}", "-DEX_GCAP=1.0f", "-DEX_UCAP=1.0f"] + (["-DEX_Q8=1"] if q8 is True else [])
            if gated:
                flags.append("-DEX_OGATE=1")
            common = dict(source_file=str(KERNELS / "inkling2_moe.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                          compile_flags=flags, object_file_name=f"ink_gemv_{q8}_{kt}_{K}_{int(gated)}.o")
            f = lambda name, args: ExternalFunction(name, arg_types=args, **common)  # noqa: E731
            og = f("ink_ex_ogate", [x_t]) if gated else None
            if i4:
                c4 = dict(source_file=str(KERNELS / "inkling2_i4.cc"), include_dirs=[str(kdir), config.cxx_header_path()],
                          compile_flags=[f"-DI4_KT={kt}", f"-DI4_K={K}"], object_file_name=f"ink_i4_{kt}_{K}.o")
                f4 = lambda name, args: ExternalFunction(name, arg_types=args, **c4)  # noqa: E731
                xq_t = np.ndarray[(K + K // 4,), np.dtype[np.int8]]
                zero, block = f4("ink_i4_zero", [acc_t]), f4("ink_i4_block", [blk_t, xq_t, acc_t, np.int32])
                end, quantx = f4("ink_i4_end", [acc_t, y_t]), f4("ink_i4_x", [x_t, xq_t])
            else:
                zero, block = f("ink_ex_zero", [acc_t]), f("ink_ex_block", [blk_t, x_t, acc_t, np.int32])
                end = f("ink_ex_end", [acc_t, y_t])
            w3 = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(COLS)]
            w1 = [fo.cons().split([B * c for c in range(cores)], obj_types=[blk_t] * cores, depths=[2] * cores,
                                  tile=AnyMemTile) for fo in w3]
            x3 = [ObjectFifo(x_t, depth=1) for _ in range(COLS)]
            x1 = [fo.cons().forward(obj_type=x_t, tile=AnyMemTile) for fo in x3]
            y3 = [ObjectFifo(self.y.obj_type, depth=2) for _ in range(COLS)]
            y1 = [fo.prod().join([EXM * c for c in range(cores)], obj_types=[y_t] * cores, depths=[1] * cores,
                                 tile=AnyMemTile) for fo in y3]

            def core(wf, xf, yf, acc, xq, zero, block, end, *more):
                x = xf.acquire(1)
                if gated:
                    more[0](x)
                if i4:
                    more[-1](x, xq)
                    xf.release(1)
                for _ in range_(groups):
                    zero(acc)
                    for kb in range_(kbs):
                        b = wf.acquire(1)
                        block(b, xq if i4 else x, acc, index.casts(T.i32(), kb))
                        wf.release(1)
                    y = yf.acquire(1)
                    end(acc, y)
                    yf.release(1)
                if not i4:
                    xf.release(1)

            workers = [Worker(core, [w1[col][c].cons(), x1[col].cons(), y1[col][c].prod(), Buffer(acc_t),
                                     Buffer(xq_t) if i4 else Buffer(acc_t), zero, block, end]
                              + ([og] if gated else []) + ([quantx] if i4 else []))
                       for col in range(COLS) for c in range(cores)]
            self.W.bind([fo.prod() for fo in w3])
            self.x.bind([fo.prod() for fo in x3])
            if gated:
                self.g.bind([fo.prod() for fo in x3])
            self.y.bind([fo.cons() for fo in y3])
            return Built(workers, [])

        def sequence(self, rt):
            total = self.rows * B
            drains = [self.y.drain(TAP((NP,), c * NP // COLS, [NP // COLS], [1]), lane=c, wait=True, managed=False)
                      for c in range(COLS)]
            for c in range(COLS):
                self.x.fill(TAP((K,), 0, [K], [1]), lane=c, managed=False)
                if gated:
                    self.g.fill(TAP((K,), 0, [K], [1]), lane=c, managed=False)
            for c in range(COLS):
                self.W.fill(TAP((total,), c * run * B, [run, parts, B // parts], [B, B // parts, 1]), lane=c, managed=False)
            for d in drains:
                d.await_()

        def ops(self) -> int:
            return 2 * NP * K

        def reference(self, W, x, *g):
            w = gemv_untable(W, NP, K, q8, kt, cores)
            xv = f32(x).reshape(K)
            if gated:
                xv = f32(bf(xv / (1 + np.exp(-f32(g[0]).reshape(K)))))
            return bf(w @ xv)

        def tolerance(self):
            return Tolerance.relative(0.03, 1e-2, note="partial sums in bf16 parts")

    InkGemv.__name__ = InkGemv.__qualname__ = f"InkGemv_{N}_{K}_{q8}_{kt}_{cores}_{int(gated)}"
    return InkGemv


def _check_gemv(a) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    rng = np.random.default_rng(7)
    N, K, kt = a.n, a.k, a.kt
    q8 = "i4" if a.i4 else a.q8
    cores = gemv_cores(N)
    w = rng.standard_normal((N, K)).astype(np.float32) / np.sqrt(K)
    W = iron.param(gemv_table(w, q8, kt, cores))
    Op = gemv_operator(N, K, q8, kt, cores, a.gated)

    def want(x, g=None):
        ww = gemv_untable(np.asarray(W), gemv_rows(N, cores), K, q8, kt, cores)
        xv = f32(x)
        if g is not None:
            xv = f32(bf(xv / (1 + np.exp(-f32(g)))))
        return bf(ww @ xv)

    if a.gated:
        class Graph(iron.Graph):
            def body(self, x, g):
                return Op.step(W, x, g, rows=W.shape[0])

            def reference(self, x, g):
                return want(x, g)
        shapes, ins = dict(x=(K,), g=(K,)), dict(x=bf(rng.standard_normal(K)), g=bf(rng.standard_normal(K)))
    else:
        reps = int(os.environ.get("BONSAIAI_INKLING_GEMV_REPS", "1"))  # a measurement: the step again

        class Graph(iron.Graph):
            def body(self, x):
                y = Op.step(W, x, rows=W.shape[0])
                for _ in range(reps - 1):
                    y = Op.step(W, x, rows=W.shape[0])
                return y

            def reference(self, x):
                return want(x)
        shapes, ins = dict(x=(K,)), dict(x=bf(rng.standard_normal(K)))
    gr = Graph()
    cg = gr.compile(**shapes)
    m = export_graph(cg, a.out, "inkgemv", dict(n=N, k=K))
    write_check(gr, m, a.out, ins, None)
    print(f"{a.out}: InkGemv {N} x {K} ({'q8' if q8 else 'nv4'}, blocks of {kt}, {cores} cores, rows {gemv_rows(N, cores)})")
    return 0


# --- a check of every PackedOp ------------------------------------------------------------------


def _check(a) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    d, H, G, D, T = a.d, a.heads, a.kv_heads, a.head_dim, 4
    rng = np.random.default_rng(3)
    specs = dict(
        ar=attnres_spec(d, 5, 3), qclip=heads_spec(H, D, "clip", True, 22.6, columns=a.columns),
        vnorm=heads_spec(G, D, "rms", False, eps=1e-6, columns=a.columns), n2=norm2_spec(d, 1e-6),
        mg=mgate_spec(d, a.columns), og=ogate_spec(H * D, a.columns), conv=conv_spec(d, T, columns=a.columns),
        dconv=conv_spec(G * D, T, heads=G, columns=a.columns))
    taps = iron.param(bf(conv_taps(rng.standard_normal((d, 1, T)) * 0.3)))
    staps = iron.param(bf(conv_taps(rng.standard_normal((T, G * D)) * 0.3, dynamic=True)))
    qscale = iron.param(bf(rng.standard_normal((H, D)) + 4))

    class Graph(iron.Graph):
        def __init__(self):
            self.win = iron.state((T - 1, d))
            self.kwin = iron.state((T - 1, G * D))

        def body(self, S, Q, q, v, hm, fg, o, g, x, k, dyn):
            out = [run(specs["ar"], S=S, Q=Q)["y"], run(specs["qclip"], x=q, scale=qscale)["y"],
                   run(specs["vnorm"], x=v)["y"], run(specs["n2"], h=hm[0:1], m=hm[1:2])["y"]]
            out.append(run(specs["mg"], h=hm[0:1], m=hm[1:2], fg=fg)["y"])
            out.append(run(specs["og"], o=o, g=g)["y"])
            r = run(specs["conv"], x=x, win=self.win, taps=taps)
            out.append(r["y"])
            r = run(specs["dconv"], x=k, win=self.kwin, taps=staps, dyn=dyn)
            out.append(r["y"])
            return tuple(out)

    g = Graph()
    shapes = dict(S=(5, d), Q=(3, d), q=(H, D), v=(G, D), hm=(2, d), fg=(2, d), o=(1, H * D), g=(1, H * D), x=(1, d),
                  k=(1, G * D), dyn=(G, T))
    cg = g.compile(**shapes)
    m = export_graph(cg, a.out, "inkling2ops", dict(d=d))
    print(cg.plan.report("inkling2ops"))
    inputs = {k: bf(rng.standard_normal(s) * (30 if k == "q" else 3 if k in ("S", "hm") else 1)) for k, s in shapes.items()}
    write_check(g, m, a.out, inputs, None)
    print(f"{a.out}: every PackedOp at d {d}")
    return 0


def attention_values(pos, G: int, D: int, window: int = 0) -> dict:
    """InkAttention's per-call values at position pos (a per-call value): every key up to pos,
    or with a window, the window's keys ending at pos."""
    import iron

    if not window:
        n = (pos + TOK) // TOK
        return dict(nvalid=pos + 1, nkv=n, nkv1=n - 1)
    n = iron.clamp((pos + TOK) // TOK, hi=window // TOK)
    return dict(nvalid=iron.clamp(pos + 1, hi=window), nkv=n, nkv1=n - 1,
                kfirst=iron.clamp(pos * (G * 2 * D) - (window - 1) * (G * 2 * D), lo=0))


def _check_attn(a) -> int:
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    H, G, D, E, rows, W = a.heads, a.kv_heads, a.head_dim, a.extent, a.rows, a.window
    Att = attention_operator(H, G, D, E, rows + TOK)
    rs = rel_spec(H, E)

    class Graph(iron.Graph):
        def body(self, q, r, proj, sinks, KV, *, pos: Scratchpad[np.int32]):
            rel = run(rs, r=r, proj=proj)["y"]
            full = Att.step(q, rel, sinks, KV, **attention_values(pos, G, D))
            slide = Att.step(q, rel, sinks, KV, **attention_values(pos, G, D, W))
            return rel, full, slide

        def reference(self, q, r, proj, sinks, KV, *, pos):
            rel = bf(f32(r) @ f32(proj))
            first = max(0, pos - W + 1)
            return (rel, bf(attention_reference(q, KV, rel, sinks, pos + 1)),
                    bf(attention_reference(q, KV, rel, sinks, pos - first + 1, first)))

    g = Graph()
    shapes = dict(q=(H, D), r=(H, 16), proj=(16, E), sinks=(G, 8), KV=(rows + TOK, G * 2 * D))
    cg = g.compile(**shapes)
    m = export_graph(cg, a.out, "inkattn", dict(rows=rows))
    print(cg.plan.report("inkattn"))
    rng = np.random.default_rng(4)
    ins = dict(q=bf(rng.standard_normal((H, D)) * 2), r=bf(rng.standard_normal((H, 16)) * 2),
               proj=bf(rng.standard_normal((16, E))), sinks=bf(rng.standard_normal((G, 8)) * 2),
               KV=bf(rng.standard_normal((rows + TOK, G * 2 * D))))
    write_check(g, m, a.out, ins, dict(pos=a.pos))
    print(f"{a.out}: InkAttention at position {a.pos} of {rows}, window {W}")
    return 0


def _check_experts(a) -> int:
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    ck = ref.Checkpoint(a.checkpoint)
    gu, dn, q8 = layer_tables(ck, a.layer, 1152, 2304)
    n = a.experts
    per_gu, per_dn = gu.shape[0] // 128, dn.shape[0] // 128
    gu, dn = gu[: n * per_gu], dn[: n * per_dn]
    GU, DN, gb, db = expert_operators(2304, 1152, q8, 4.0, 25.0)
    W1, W2 = iron.param(gu), iron.param(dn)
    names = [f"x{i}" for i in range(TOP)]

    class Graph(iron.Graph):
        def body(self, x, w, *, x0: Scratchpad[np.int32], x1: Scratchpad[np.int32], x2: Scratchpad[np.int32],
                 x3: Scratchpad[np.int32], x4: Scratchpad[np.int32], x5: Scratchpad[np.int32],
                 x6: Scratchpad[np.int32], x7: Scratchpad[np.int32]):
            ids = [x0, x1, x2, x3, x4, x5, x6, x7]
            act = GU.step(W1, x, w, rows=W1.shape[0], **{f"e{i}": ids[i] * gb for i in range(TOP)})
            y = DN.step(W2, act, rows=W2.shape[0], **{f"d{i}": ids[i] * db for i in range(TOP)})
            return act, y

        def reference(self, x, w, **ids):
            xs = f32(x)
            gt, ut, dt = (ref.expert_tables(ck, a.layer, 1152, 2304))
            acts = []
            for i in range(TOP):
                e = ids[f"x{i}"]
                acts.append(ref.softcap_swiglu(gt[e] @ xs, ut[e] @ xs, 4.0, 25.0) * f32(w)[i])
            act = bf(np.concatenate(acts))
            y = np.stack([dt[ids[f"x{i}"]] @ f32(act).reshape(TOP, -1)[i] for i in range(TOP)])
            return act, bf(y)

    g = Graph()
    cg = g.compile(x=(2304,), w=(WV,))
    m = export_graph(cg, a.out, "inkexperts", dict(layer=a.layer))
    print(cg.plan.report("inkexperts"))
    rng = np.random.default_rng(6)
    x = bf(rng.standard_normal(2304))
    w = np.zeros(WV, np.float32)
    w[:TOP] = rng.uniform(0.2, 2, TOP)
    picks = [int(v) for v in rng.choice(n, TOP, replace=False)]
    write_check(g, m, a.out, dict(x=x, w=bf(w)), {nm: v for nm, v in zip(names, picks)})
    print(f"{a.out}: experts {picks} of layer {a.layer} ({'q8' if q8 else 'nvfp4'})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out", type=Path)
    c.add_argument("--d", type=int, default=2304)
    c.add_argument("--heads", type=int, default=24)
    c.add_argument("--kv-heads", type=int, default=8)
    c.add_argument("--head-dim", type=int, default=128)
    c.add_argument("--columns", type=int, default=8)
    c = sub.add_parser("attn")
    c.add_argument("out", type=Path)
    c.add_argument("--heads", type=int, default=24)
    c.add_argument("--kv-heads", type=int, default=8)
    c.add_argument("--head-dim", type=int, default=128)
    c.add_argument("--extent", type=int, default=1024)
    c.add_argument("--rows", type=int, default=4096)
    c.add_argument("--window", type=int, default=1024)
    c.add_argument("--pos", type=int, default=1500)
    c = sub.add_parser("experts")
    c.add_argument("checkpoint")
    c.add_argument("out", type=Path)
    c.add_argument("--layer", type=int, default=0)
    c.add_argument("--experts", type=int, default=16, help="the table's first experts")
    c = sub.add_parser("gemv")
    c.add_argument("out", type=Path)
    c.add_argument("--n", type=int, default=6592)
    c.add_argument("--k", type=int, default=2304)
    c.add_argument("--kt", type=int, default=EXT)
    c.add_argument("--q8", action="store_true")
    c.add_argument("--gated", action="store_true")
    c.add_argument("--i4", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gemv":
        return _check_gemv(a)
    if a.cmd == "experts":
        return _check_experts(a)
    return _check_attn(a) if a.cmd == "attn" else _check(a)


if __name__ == "__main__":
    sys.exit(main())
