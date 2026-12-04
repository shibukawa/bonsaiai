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
    return type(f"Ink_{spec.kind}", (Operator,), ns)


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


def attnres_spec(d: int, k: int, nq: int) -> Spec:
    """attention residual over k states (rows of d) with nq queries."""
    return Spec("attnres", "ink_attnres", (f"-DIR_D={d}", f"-DIR_K={k}", f"-DIR_N={nq}"), 1,
                (Operand("S", k, d), Operand("Q", nq, d)), (Operand("y", nq, d),))


def _attnres_ref(spec, t):
    return dict(y=ref.attn_res(bf(t["S"]).astype(np.float32), t["Q"]))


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
    return Spec("norm2", "ink_norm2", (f"-DIR_D={d}", "-DIR_NORM2=1", f"-DIR_EPS={float(eps)!r}f"), 1,
                (Operand("x", 2, d),), (Operand("y", 2, d),))


def _norm2_ref(spec, t):
    eps = float(dict(f[2:].split("=") for f in spec.flags)["IR_EPS"].rstrip("f"))
    return dict(y=ref.unit_norm(t["x"], eps))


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
                   run(specs["vnorm"], x=v)["y"], run(specs["n2"], x=hm)["y"]]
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
    a = ap.parse_args(argv)
    return _check(a)


if __name__ == "__main__":
    sys.exit(main())
