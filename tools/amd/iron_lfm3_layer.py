"""LFM3 resident decode layer (Lfm3Step) and prefill helper kernels.

Decode runs every operator of an LFM3 layer (+ lm_head) as phases of one core program on
8 columns x 4 core rows, so the array is configured once per token (`unexpanded_loads`,
`bonsaiai_no_step_barrier = True`):

  PH_IN   (1): SandwichAdd/embed_norm + conv.in_proj (q8x, 6144x2048) + emit residual
  PH_CONV (2): ShortConv step (taps + checkpointed state read/write)
  PH_OUT  (4): conv.out_proj or attn.o_proj (q8x, 2048x2048)
  PH_QKV  (8): SandwichAdd + attn.qkv_proj (q8x, 3072x2048) + emit residual & hn
  PH_ATT (16): q/k head RMSNorm + RoPE + gate_proj sigmoid + cache.kv write + MHA (cols 0,2,4,6)
  PH_GLU (32): SandwichAdd + mlp.gu paired [gate_16, up_16] (q4nx, 15360x2048) + emit residual
  PH_DN  (64): mlp.down_proj (q4nx, 2048x7680)
  PH_H  (128): final SandwichAdd + lm_head (q4nx, 128000x2048, 2 partial sums)

Shared weight tables (one copy per tensor, no prompt/decode duplication):
  - q8x_table: 32x160 int8 + bf16 scales + 64B zero bias (5504 B), dequantized in prompt via Q8XDequant
  - q4nx: 32x256 (5120 B) from iron_q4.quantize; mlp.gu interleaves [gate_16, up_16] strips so prompt
    uses DequantBFP + ProjectionGEMM(bfp16_b=True) + SwiGLUPairs and decode uses K_GLU on the same weights.

Unit check:
  python tools/amd/iron_lfm3_layer.py check /tmp/lfm3step-chk --position 300
  go run ./tools/amd/elfconfigs /tmp/lfm3step-chk/*.elf
  go run ./tools/amd/irongraph -runs 5 /tmp/lfm3step-chk
"""

import argparse
import functools
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

CORES, COLS = 4, 8
H, INTER = 2048, 7680
D, G, AH = 128, 4, 16  # head_dim, kv_heads, q_heads
MT, Y_MT = 32, 16
CB_Y = CORES * Y_MT  # 64 bf16 per column emit
KT, QKT = 256, 160
HB, BLOCK = 5120, 5504  # q4nx block, q8x block
Q8_KP = -(-H // QKT) * QKT  # 2080 (13 * 160)
Q8_KB = Q8_KP // QKT  # 13
CONV_K, WIN = 7, 255
TOK = 32  # KV tokens per x object (32 * 2 * 128 = 8192 bf16)
ROW = 2 * G * D  # 1024 bf16 per KV row
XO = TOK * 2 * D  # 8192 bf16 (16384 bytes)
HKB = H // KT  # 8 q4nx k-blocks for lm_head
VOCAB = 128000
HOUTS = VOCAB // (2 * MT) // COLS  # 250 col blocks of 64 per col

PH_IN, PH_CONV, PH_OUT, PH_QKV, PH_ATT, PH_GLU, PH_DN, PH_H = 1, 2, 4, 8, 16, 32, 64, 128
KINDS = {
    PH_IN: 1,
    PH_CONV: 2,
    PH_OUT: 3,
    PH_QKV: 4,
    PH_ATT: 5,
    PH_GLU: 6,
    PH_DN: 7,
    PH_H: 8,
}


def q8x_table(w) -> np.ndarray:
    """Pack (N, K) weights as q8x blocks (uint8 (blocks, 5504)), [col][out_blk][k_blk][core]."""
    w = np.asarray(w, np.float32)
    N, K = w.shape
    KP = -(-K // QKT) * QKT
    wp = np.zeros((N, KP), np.float32)
    wp[:, :K] = w
    g = wp.reshape(N, KP // 32, 32)
    scale = (np.abs(g).max(-1) / 127).astype(bfloat16).astype(np.float32)
    safe = np.where(scale > 0, scale, 1)
    codes = np.clip(np.rint(g / safe[..., None]), -127, 127).astype(np.int8).reshape(N, KP)
    nb, kb = N // MT, KP // QKT
    sc = scale.reshape(nb, MT, kb, QKT // 32).transpose(0, 2, 3, 1).astype(bfloat16)
    c = codes.reshape(nb, MT // 16, 16, kb, QKT).transpose(0, 3, 1, 4, 2)
    blk = np.zeros((nb, kb, BLOCK), np.uint8)
    blk[..., :320] = np.ascontiguousarray(sc).reshape(nb, kb, -1).view(np.uint8)
    blk[..., 320:5440] = np.ascontiguousarray(c).reshape(nb, kb, -1).view(np.uint8)
    per = nb // COLS // CORES
    blk = blk.reshape(COLS, per, CORES, kb, BLOCK).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(blk.reshape(-1, BLOCK))


def q8x_dequant(t, N: int, K: int) -> np.ndarray:
    """Decode q8x_table back to (N, K) float32 weights."""
    KP = -(-K // QKT) * QKT
    nb, kb = N // MT, KP // QKT
    per = nb // COLS // CORES
    blk = np.asarray(t, np.uint8).reshape(COLS, per, kb, CORES, BLOCK).transpose(0, 1, 3, 2, 4).reshape(nb, kb, BLOCK)
    sc = blk[..., :320].copy().view(bfloat16).astype(np.float32).reshape(nb, kb, QKT // 32, MT)
    c = blk[..., 320:5440].copy().view(np.int8).reshape(nb, kb, MT // 16, QKT, 16)
    codes = c.transpose(0, 2, 4, 1, 3).reshape(N, KP).astype(np.float32)
    scale = sc.transpose(0, 3, 1, 2).reshape(N, KP // 32)
    return (codes * np.repeat(scale, 32, 1))[:, :K]


def pack_gu_paired(gate, up) -> np.ndarray:
    """Interleave gate and up (INTER, H) in 16-row bands for paired q4nx decode & SwiGLUPairs."""
    g = np.asarray(gate, np.float32).reshape(INTER // 16, 16, H)
    u = np.asarray(up, np.float32).reshape(INTER // 16, 16, H)
    return np.ascontiguousarray(np.stack([g, u], axis=1).reshape(2 * INTER, H))


def unpack_gu_paired(paired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = paired.reshape(INTER // 16, 2, 16, H)
    return np.ascontiguousarray(p[:, 0].reshape(INTER, H)), np.ascontiguousarray(p[:, 1].reshape(INTER, H))


def pack_gate_w(gate_w) -> np.ndarray:
    """Pack (16, 2048) attention gate_proj bf16 into (8 * 4, 5504) uint8 (cols 0,2,4,6 active)."""
    gw = np.asarray(gate_w, bfloat16).reshape(G, CORES, H)
    buf = np.zeros((COLS, CORES, BLOCK // 2), dtype=bfloat16)
    for g in range(G):
        buf[2 * g, :, :H] = gw[g]
    return np.ascontiguousarray(buf.reshape(-1, BLOCK // 2).view(np.uint8))


def unpack_gate_w(packed) -> np.ndarray:
    buf = np.asarray(packed, np.uint8).reshape(COLS, CORES, BLOCK).view(bfloat16)
    return np.stack([buf[2 * g, :, :H] for g in range(G)]).reshape(AH, H)


def rms_norm(x, g, eps: float) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return (x * np.asarray(g, np.float64) / np.sqrt(np.mean(x * x) + eps)).astype(bfloat16).astype(np.float64)


def two_halves_rope(y: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate last axis of `y` (..., 128) using two_halves & interleaved ang [cos0, sin0, ...]."""
    t = np.asarray(ang, np.float64).reshape(-1)
    c, s = t[0::2], t[1::2]
    h = y.shape[-1] // 2
    x1, x2 = y[..., :h], y[..., h:]
    out = np.empty_like(y)
    out[..., :h] = x1 * c - x2 * s
    out[..., h:] = x1 * s + x2 * c
    return out


def unexpanded_loads() -> None:
    """Keep IRON's full ELFs unexpanded when Lfm3Step designs are present."""
    from iron.common.image import compose

    if getattr(compose.Composition, "_bonsaiai_lfm3_unexpanded", False):
        return
    init = compose.Composition.__init__

    def unexpanded(self, seq):
        init(self, seq)
        if any(type(d.op).__name__ == "Lfm3Step" for d in self.designs.values()):
            self.expands = False

    compose.Composition.__init__ = unexpanded
    compose.Composition._bonsaiai_lfm3_unexpanded = True


_DEQUANT: list = []


@functools.cache
def q8x_dequant_operator():
    """Q8XDequant (4 cores/col) converting q8x_table -> (N, K) bf16 for prompt GEMM."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, tunable, widths
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator
    import aie.dialects.index as index
    from aie.dialects.aie import T

    blk_t = np.ndarray[(BLOCK,), np.dtype[np.uint8]]
    tile_t = np.ndarray[(MT * QKT,), np.dtype[bfloat16]]

    class Q8XDequant(Operator):
        blocks: int = param(array=True)
        K: int = param(array=True)
        N: int = param(derive=lambda op: op.blocks // (-(-op.K // QKT)) * MT, array=True)
        form: int = param(default=1, array=True)
        num_aie_columns: int = tunable(domain=widths)

        W = In(blocks, BLOCK, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        w = Out(N, K, obj_shape=(CORES * MT * QKT,), per=(num_aie_columns,))
        junk = Out(MT * QKT, obj_shape=(CORES * MT * QKT,), per=(num_aie_columns,))

        def validate(self):
            if self.K % 32 or self.N % (COLS * CORES * MT):
                raise ValueError(f"Q8XDequant: ({self.N}, {self.K}) invalid")

        def resolve(self, dev):
            return self.replace(num_aie_columns=COLS)

        def build(self) -> Built:
            n = self.num_aie_columns
            kb = -(-self.K // QKT)
            last = self.K - (kb - 1) * QKT
            per = self.N // MT // n // CORES
            kdir = Path(config.aie_kernels_dir())
            here = Path(__file__).resolve().parent / "kernels"
            deq = ExternalFunction(
                "q8x_dequant",
                source_file=str(here / "q8x_dequant.cc"),
                arg_types=[blk_t, tile_t, np.int32],
                include_dirs=[str(kdir / "flm_gemma4"), str(kdir), config.cxx_header_path()],
                object_file_name="lfm3_q8x_dequant.o",
            )
            w_l3 = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(n)]
            w_l1 = [f.cons().split([BLOCK * c for c in range(CORES)], obj_types=[blk_t] * CORES, depths=[2] * CORES, tile=AnyMemTile) for f in w_l3]
            y_l3 = [ObjectFifo(self.w.obj_type, depth=2) for _ in range(n)]
            y_l1 = [f.prod().join([MT * QKT * c for c in range(CORES)], obj_types=[tile_t] * CORES, depths=[1] * CORES, tile=AnyMemTile) for f in y_l3]

            def core(w_f, y_f, fn):
                def one(width):
                    blk = w_f.acquire(1)
                    y = y_f.acquire(1)
                    fn(blk, y, width)
                    w_f.release(1)
                    y_f.release(1)

                for _ in range_(per):
                    for _ in range_(kb - 1):
                        one(QKT)
                    one(last)

            workers = [Worker(core, [w_l1[i][j].cons(), y_l1[i][j].prod(), deq]) for i in range(n) for j in range(CORES)]
            self.W.bind([f.prod() for f in w_l3])
            for name in ("w", "junk"):
                getattr(self, name).bind([f.cons() for f in y_l3])
            return Built(workers, [])

        def sequence(self, rt):
            n, N, K = self.num_aie_columns, self.N, self.K
            kb = -(-K // QKT)
            last = K - (kb - 1) * QKT
            per = N // MT // n // CORES
            rows = CORES * MT
            taps = []
            for l in range(n):
                mine = []
                for o in range(per):
                    base = (l * per + o) * rows
                    if kb > 1:
                        mine.append((self.w, TAP((N * K,), base * K, [kb - 1, rows, QKT], [QKT, K, 1])))
                    for c in range(CORES):
                        mine.append((self.w, TAP((N * K,), (base + c * MT) * K + (kb - 1) * QKT, [MT, last], [K, 1])))
                        if last < QKT:
                            mine.append((self.junk, TAP((MT * QKT,), 0, [MT * (QKT - last)], [1])))
                taps.append(mine)
            run = self.blocks * BLOCK // n
            wfs = [self.W.fill(TAP((self.blocks * BLOCK,), l * run, [run], [1]), lane=l, wait=True, managed=False) for l in range(n)]
            waves = []
            for k in range(len(taps[0])):
                if k >= 2:
                    for d in waves[k - 2]:
                        d.await_()
                waves.append([t[k][0].drain(t[k][1], lane=l, wait=True, managed=False) for l, t in enumerate(taps)])
            for wv in waves[-2:]:
                for d in wv:
                    d.await_()
            for wf in wfs:
                wf.await_()

        def ops(self) -> int:
            return self.N * self.K

        def reference(self, W):
            return q8x_dequant(W, self.N, self.K).astype(bfloat16), np.zeros(MT * QKT, bfloat16)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="q8x product rounded to bf16")

    return Q8XDequant


@functools.cache
def head_gate_operator():
    """Per-head sigmoid gate on (rows, 2048) output and (rows, 16) gate logits."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker, ceildiv
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, tunable, widths
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    row_o = np.ndarray[(AH * D,), np.dtype[bfloat16]]
    row_g = np.ndarray[(AH,), np.dtype[bfloat16]]

    class HeadGate(Operator):
        rows: int = param()
        form: int = param(default=2, array=True)
        num_aie_columns: int = tunable(domain=widths)

        o = In(rows, AH * D, obj_shape=(1, AH * D), per=(num_aie_columns,))
        g = In(rows, AH, obj_shape=(1, AH), per=(num_aie_columns,))
        y = Out(rows, AH * D, obj_shape=(1, AH * D), per=(num_aie_columns,))
        valid = per_call(bounds=rows)
        per_rows = per_call(derive=lambda op: ceildiv(op.valid, op.num_aie_columns))

        def validate(self):
            if self.rows % 8:
                raise ValueError(f"HeadGate: rows ({self.rows}) must be multiple of 8")

        def resolve(self, dev):
            cols = self.resolve_columns(dev, self.num_aie_columns, fits=lambda c: self.rows % c == 0)
            return self.replace(num_aie_columns=cols)

        def build(self) -> Built:
            n = self.num_aie_columns
            kdir = Path(config.aie_kernels_dir())
            here = Path(__file__).resolve().parent / "kernels"
            fn = ExternalFunction(
                "head_gate_bf16",
                source_file=str(here / "head_gate.cc"),
                arg_types=[row_o, row_g, row_o],
                include_dirs=[str(kdir), config.cxx_header_path()],
                object_file_name="lfm3_head_gate.o",
            )
            o_l3 = [ObjectFifo(row_o, depth=2) for _ in range(n)]
            g_l3 = [ObjectFifo(row_g, depth=2) for _ in range(n)]
            y_l3 = [ObjectFifo(row_o, depth=2) for _ in range(n)]

            def core(o_f, g_f, y_f, rtp, f):
                words = rtp.read()
                for _ in range_(words[self.per_rows]):
                    oo = o_f.acquire(1)
                    gg = g_f.acquire(1)
                    yy = y_f.acquire(1)
                    f(oo, gg, yy)
                    o_f.release(1)
                    g_f.release(1)
                    y_f.release(1)

            from iron.common import Rtp

            rtps = [Rtp([self.per_rows]) for _ in range(n)]
            workers = [Worker(core, [o_l3[i].cons(), g_l3[i].cons(), y_l3[i].prod(), rtps[i], fn]) for i in range(n)]
            self.o.bind([f.prod() for f in o_l3])
            self.g.bind([f.prod() for f in g_l3])
            self.y.bind([f.cons() for f in y_l3])
            return Built(workers, rtps)

        def sequence(self, rt):
            n = self.num_aie_columns
            for lane, tap, lp, lu in self.o.transfers():
                self.o.fill(tap, lane=lane, length_parameter=lp, length_unit=lu)
            for lane, tap, lp, lu in self.g.transfers():
                self.g.fill(tap, lane=lane, length_parameter=lp, length_unit=lu)
            for lane, tap, lp, lu in self.y.transfers():
                self.y.drain(tap, lane=lane, length_parameter=lp, length_unit=lu, wait=True)

        def ops(self) -> int:
            return self.rows * AH * D

        def reference(self, o, g):
            gf = np.asarray(g, np.float32)
            sg = (1.0 / (1.0 + np.exp(-gf))).astype(bfloat16).astype(np.float32)
            ov = np.asarray(o, np.float32).reshape(-1, AH, D)
            return (ov * sg[..., None]).reshape(-1, AH * D).astype(bfloat16)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="bf16 sigmoid head gate")

    return HeadGate


@functools.cache
def sum_logits_operator():
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, tunable
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class SumLogits(Operator):
        rows: int = param()
        per_col: int = param(derive=lambda op: HOUTS * op.rows, array=True)
        yh_sz: int = param(derive=lambda op: COLS * HOUTS * op.rows * 2 * 64)
        num_aie_columns: int = tunable(domain=(COLS,))

        yh = In(yh_sz, obj_shape=(2 * 64,), per=(num_aie_columns,))
        y = Out(rows, VOCAB, obj_shape=(64,), per=(num_aie_columns,))

        def resolve(self, dev):
            return self.replace(num_aie_columns=COLS)

        def build(self) -> Built:
            n = self.num_aie_columns
            here = Path(__file__).resolve().parent / "kernels"
            fn = ExternalFunction(
                "sum_logit_parts_bf16",
                source_file=str(here / "head_gate.cc"),
                arg_types=[np.ndarray[(2 * 64,), np.dtype[bfloat16]], np.ndarray[(64,), np.dtype[bfloat16]]],
                include_dirs=[str(here), str(Path(config.aie_kernels_dir())), config.cxx_header_path()],
                object_file_name="lfm3_head_gate.o",
            )
            in_l3 = [ObjectFifo(self.yh.obj_type, depth=4) for _ in range(n)]
            out_l3 = [ObjectFifo(self.y.obj_type, depth=4) for _ in range(n)]

            def core(in_f, out_f, f):
                for _ in range_(self.per_col):
                    ii = in_f.acquire(1)
                    oo = out_f.acquire(1)
                    f(ii, oo)
                    in_f.release(1)
                    out_f.release(1)

            workers = [Worker(core, [in_l3[i].cons(), out_l3[i].prod(), fn]) for i in range(n)]
            self.yh.bind([f.prod() for f in in_l3])
            self.y.bind([f.cons() for f in out_l3])
            return Built(workers, [])

        def sequence(self, rt):
            n = self.num_aie_columns
            per = self.per_col
            ds = [
                self.y.drain(TAP((self.rows, VOCAB), l * HOUTS * 64, [HOUTS, self.rows, 64], [64, VOCAB, 1]), lane=l, wait=True, managed=False)
                for l in range(n)
            ]
            fs = [
                self.yh.fill(TAP((COLS * HOUTS * self.rows * 128,), l * per * 128, [per * 128], [1]), lane=l, wait=True, managed=False)
                for l in range(n)
            ]
            for t in (*fs, *ds):
                t.await_()

        def ops(self) -> int:
            return self.rows * VOCAB

        def reference(self, yh):
            b = np.asarray(yh, np.float32).reshape(COLS * HOUTS, self.rows, 2, 64)
            return b.sum(axis=2).transpose(1, 0, 2).reshape(self.rows, VOCAB).astype(bfloat16)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="bf16 sum logit parts")

    return SumLogits


@functools.cache
def swiglu_pairs_operator():
    """SwiGLU on interleaved (rows, 15360) -> (rows, 7680)."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Out, Worker, ceildiv
    from aie.iron.controlflow import range_
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, tunable, widths
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp

    row_in = np.ndarray[(2 * INTER // COLS,), np.dtype[bfloat16]]  # 1920
    row_out = np.ndarray[(INTER // COLS,), np.dtype[bfloat16]]  # 960

    class SwiGLUPairs(Operator):
        rows: int = param()
        form: int = param(default=2, array=True)
        num_aie_columns: int = tunable(domain=widths)

        x = In(rows, 2 * INTER, obj_shape=(1, 2 * INTER // COLS), per=(num_aie_columns,))
        y = Out(rows, INTER, obj_shape=(1, INTER // COLS), per=(num_aie_columns,))
        valid = per_call(bounds=rows)
        per_rows = per_call(derive=lambda op: ceildiv(op.valid, op.num_aie_columns))

        def validate(self):
            if self.rows % COLS or (2 * INTER) % COLS:
                raise ValueError("SwiGLUPairs: rows and width must divide COLS")

        def resolve(self, dev):
            return self.replace(num_aie_columns=COLS)

        def build(self) -> Built:
            n = self.num_aie_columns
            kdir = Path(config.aie_kernels_dir())
            here = Path(__file__).resolve().parent / "kernels"
            fn = ExternalFunction(
                "swiglu_pairs_bf16",
                source_file=str(here / "swiglu_pairs.cc"),
                arg_types=[row_in, row_out, np.int32],
                include_dirs=[str(kdir), config.cxx_header_path()],
                object_file_name="lfm3_swiglu_pairs.o",
            )
            x_l3 = [ObjectFifo(row_in, depth=2) for _ in range(n)]
            y_l3 = [ObjectFifo(row_out, depth=2) for _ in range(n)]
            pairs = INTER // n // 16  # 60

            def core(x_f, y_f, rtp, f):
                words = rtp.read()
                for _ in range_(words[self.per_rows]):
                    for _ in range_(n):
                        xx = x_f.acquire(1)
                        yy = y_f.acquire(1)
                        f(xx, yy, pairs)
                        x_f.release(1)
                        y_f.release(1)

            pr = self.value("per_rows")
            rtps = [Rtp([pr]) for _ in range(n)]
            workers = [Worker(core, [x_l3[i].cons(), y_l3[i].prod(), rtps[i], fn]) for i in range(n)]
            self.x.bind([f.prod() for f in x_l3])
            self.y.bind([f.cons() for f in y_l3])
            return Built(workers, rtps)

        def sequence(self, rt):
            n = self.num_aie_columns
            sw_in = 2 * INTER // n
            sw_out = INTER // n
            pr = self.value("per_rows")
            lp = pr if pr.per_call else None
            per_max = self.rows // n
            for lane in range(n):
                self.x.fill(TAP((self.rows * 2 * INTER,), lane * 2 * INTER, [per_max, n, sw_in], [n * 2 * INTER, sw_in, 1]), lane=lane, length_parameter=lp, length_unit=2 * INTER)
            for lane in range(n):
                self.y.drain(TAP((self.rows * INTER,), lane * INTER, [per_max, n, sw_out], [n * INTER, sw_out, 1]), lane=lane, length_parameter=lp, length_unit=INTER, wait=True)

        def ops(self) -> int:
            return self.rows * INTER * 4

        def reference(self, x):
            v = np.asarray(x, np.float32).reshape(-1, INTER // 16, 2, 16)
            g, u = v[:, :, 0], v[:, :, 1]
            s = (g / (1.0 + np.exp(-g))).astype(bfloat16).astype(np.float32)
            return (s * u).reshape(-1, INTER).astype(bfloat16)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.01, 1e-3, note="paired SwiGLU in float32 rounded to bf16")

    return SwiGLUPairs


def kinds_of(phases: int) -> list[int]:
    return [KINDS[bit] for bit in (PH_IN, PH_CONV, PH_QKV, PH_ATT, PH_OUT, PH_GLU, PH_DN, PH_H) if phases & bit]


@functools.cache
def step_operator():
    """One turn of LFM3's resident decode array (`Lfm3Step`)."""
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, InOut, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile, Tile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, tunable, widths
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator, Rtp
    import iron_q4

    blk_t = np.ndarray[(BLOCK,), np.dtype[np.uint8]]
    half_t = np.ndarray[(Y_MT,), np.dtype[bfloat16]]
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    st_t = np.ndarray[(2048,), np.dtype[np.float32]]
    cnt_t = np.ndarray[(12,), np.dtype[np.int32]]
    peer_t = np.ndarray[(MT,), np.dtype[np.float32]]

    def kernels(eps: float, lane: int, core: int, rows: int = 1, has_att: bool = True, has_conv: bool = True, only_att: bool = False):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        att = (has_att or only_att) and (lane % 2 == 0)
        tag = "onlyatt" if (only_att and att) else ("att" if att else ("base" if has_conv else "attbase"))
        flags = [f"-DLFM3_EPS={float(eps)!r}f", f"-DLFM3_TAG={tag}", f"-DLFM3_ROWS={rows}", f"-DLFM3_CONV={1 if (has_conv and not only_att) else 0}"]
        if att:
            flags.append("-DLFM3_ATT=1")
            if only_att:
                flags.append("-DLFM3_ONLY_ATT=1")
        obj = (
            f"lfm3_layer_{tag}_{abs(hash(float(eps))) % 10**8}.o"
            if (rows == 1 and has_conv and has_att and not only_att)
            else f"lfm3_layer_r{rows}_{tag}_c{int(has_conv)}_{abs(hash(float(eps))) % 10**8}.o"
        )
        common = dict(
            source_file=str(here / "lfm3_layer.cc"),
            include_dirs=[str(here), str(kdir / "flm_gemma4"), str(kdir), config.cxx_header_path()],
            compile_flags=flags,
            object_file_name=obj,
        )
        f = lambda name, args: ExternalFunction(f"{tag}_{name}", arg_types=args, **common)  # noqa: E731
        i32 = np.int32
        st_cur = st_t if rows == 1 else np.ndarray[(5632,), np.dtype[np.float32]]
        cnt_cur = cnt_t if rows == 1 else np.ndarray[(14,), np.dtype[np.int32]]
        peer_cur = peer_t if rows == 1 else np.ndarray[(rows * MT,), np.dtype[np.float32]]
        out = [
            f("lfm3_plan", [cnt_cur, i32, i32, i32, i32, i32]),
            f("lfm3_begin", [x_t, st_cur, cnt_cur]),
            f("lfm3_block", [blk_t, x_t, st_cur, cnt_cur, i32, i32]),
            f("lfm3_emit", [st_cur, x_t, cnt_cur, i32, i32, half_t]),
            f("lfm3_xblock", [x_t, st_cur, cnt_cur, i32]),
            f("lfm3_tail", [st_cur, cnt_cur, i32, half_t]),
            f("lfm3_peer_tx", [st_cur, cnt_cur, i32, peer_cur]),
            f("lfm3_peer_rx", [st_cur, cnt_cur, i32, peer_cur]),
        ]
        if rows > 1:
            out.append(f("lfm3_pre_x", [x_t, st_cur, cnt_cur, i32]))
        return out

    def bound(op, name):
        v = op.value(name)
        return v if v.per_call else None

    IN_BLOCKS = (3 * H // MT) * Q8_KB  # 192 * 13 = 2496
    OUT_BLOCKS = (H // MT) * Q8_KB  # 64 * 13 = 832
    QKV_BLOCKS = ((H + 2 * G * D) // MT) * Q8_KB  # 96 * 13 = 1248
    GU_BLOCKS = (2 * INTER // MT) * (H // KT)  # 480 * 8 = 3840
    DN_BLOCKS = (H // MT) * (INTER // KT)  # 64 * 30 = 1920
    H_BLOCKS = (VOCAB // MT) * HKB  # 32000

    class Lfm3Step(Operator):
        aiecc_flags: ClassVar[tuple[str, ...]] = ("--reclaim-runtime-bds",)

        kvn: int = param()
        slots: int = param()
        rows: int = param(default=1, array=True)
        has_att: bool = param(default=True, array=True)
        has_conv: bool = param(default=True, array=True)
        only_att: bool = param(default=False, array=True)
        csn: int = param(derive=lambda op: op.slots * (CONV_K - 1) * H)
        crsn: int = param(derive=lambda op: max(1, op.rows - 1) * (CONV_K - 1) * H)
        hn_sz: int = param(derive=lambda op: op.rows * H)
        yin_sz: int = param(derive=lambda op: op.rows * 3 * H)
        yqkv_sz: int = param(derive=lambda op: op.rows * (H + 2 * G * D))
        yact_sz: int = param(derive=lambda op: op.rows * INTER)
        yh_sz: int = param(derive=lambda op: op.rows * VOCAB * 2)
        angn: int = param(default=D, array=True)
        eps: float = param(default=1e-5, array=True)
        form: int = param(default=6, array=True)
        phases: int = param(default=PH_IN | PH_CONV | PH_OUT | PH_GLU | PH_DN)
        embed_only: bool = param(default=False)
        sliding: bool = param(default=False)
        use_o_in: bool = param(default=False)  # True when PH_OUT reads ya (attn); False when reads yconv
        num_aie_columns: int = tunable(domain=widths)

        # Weights (shared w FIFO)
        Win = In(IN_BLOCKS, BLOCK, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wout = In(OUT_BLOCKS, BLOCK, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wqkv = In(QKV_BLOCKS, BLOCK, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wgate = In(COLS * CORES, BLOCK, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wgu = In(GU_BLOCKS, HB, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wdn = In(DN_BLOCKS, HB, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))
        Wh = In(H_BLOCKS, HB, dtype=np.uint8, obj_shape=(CORES, BLOCK), per=(num_aie_columns,))

        # Inputs / Norms / Tables (shared x FIFO, replicate=True)
        h = In(hn_sz, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        r_in = In(hn_sz, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        qkv_in = In(yqkv_sz, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpost_mix = In(H, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpre_mix = In(H, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpost_mlp = In(H, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpre_mlp = In(H, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        taps = In(CONV_K, H, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wqn = In(D, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wkn = In(D, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        ang = In(angn, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)

        # Persistent States (written via y FIFO, read via x FIFO with source=)
        conv_state = InOut(csn, obj_shape=(CB_Y,), per=(num_aie_columns,))
        conv_rows_state = InOut(crsn, obj_shape=(CB_Y,), per=(num_aie_columns,))
        KV = InOut(kvn, obj_shape=(CB_Y,), per=(num_aie_columns,))

        # Outputs (y FIFO)
        y_in = Out(yin_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_conv = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_qkv = Out(yqkv_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_hn = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_att = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_mix = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_r1 = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_r2 = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_act = Out(yact_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_out = Out(hn_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))
        yh = Out(yh_sz, obj_shape=(CB_Y,), per=(num_aie_columns,))

        # Per-call values
        conv_read = per_call(derive=lambda op: 0)
        conv_write = per_call(derive=lambda op: 0)
        kw = per_call(derive=lambda op: 0)
        apos = per_call(derive=lambda op: 0)
        kfirst_slide = per_call(derive=lambda op: 0)
        nkv_full_1 = per_call(derive=lambda op: 0)
        nkv_slide_1 = per_call(derive=lambda op: 0)
        ntok = per_call(derive=lambda op: 0)
        nslide = per_call(derive=lambda op: 0)
        n_ph = per_call(derive=lambda op: len(kinds_of(op.phases)))
        kinds = per_call(derive=lambda op: sum(k << (4 * i) for i, k in enumerate(kinds_of(op.phases))))
        ph_flags = per_call(derive=lambda op: (1 if op.embed_only else 0) | (2 if op.sliding else 0))

        def resolve(self, dev):
            return self.replace(num_aie_columns=COLS)

        def build(self) -> Built:
            n = self.num_aie_columns
            rows = self.rows
            w_l3 = [ObjectFifo(self.Win.obj_type, depth=2) for _ in range(n)]
            w_l1 = [f.cons().split([BLOCK * c for c in range(CORES)], obj_types=[blk_t] * CORES, depths=[2] * CORES, tile=Tile(i, 1)) for i, f in enumerate(w_l3)]
            x_l3 = [ObjectFifo(x_t, depth=1) for _ in range(n)]
            x_l1 = [f.cons().forward(obj_type=x_t, tile=Tile(i, 1)) for i, f in enumerate(x_l3)]
            y_l3 = [ObjectFifo(self.y_out.obj_type, depth=2) for _ in range(n)]
            y_l1 = [f.prod().join([Y_MT * c for c in range(CORES)], obj_types=[half_t] * CORES, depths=[1] * CORES, tile=Tile(i, 1)) for i, f in enumerate(y_l3)]
            st_cur = st_t if rows == 1 else np.ndarray[(5632,), np.dtype[np.float32]]
            peer_cur = peer_t if rows == 1 else np.ndarray[(rows * MT,), np.dtype[np.float32]]

            def i32(v):
                return index.casts(T.i32(), v)

            if rows == 1:
                def core(w_f, x_f, y_f, tx_f, rx_f, rtp, st, cnt, plan, begin, block, emit, xblock, tail, peer_tx, peer_rx):
                    words = rtp.read()
                    for ph in range_(words[self.n_ph]):
                        plan(cnt, i32(ph), words[self.kinds], words[self.ntok], words[self.nslide], words[self.ph_flags])
                        for _ in range_(cnt[8]):
                            x = x_f.acquire(1)
                            begin(x, st, cnt)
                            for o in range_(cnt[1]):
                                for b in range_(cnt[2]):
                                    blk = w_f.acquire(1)
                                    block(blk, x, st, cnt, i32(o), i32(b))
                                    w_f.release(1)
                                for _ in range_(cnt[11]):
                                    ptx = tx_f.acquire(1)
                                    peer_tx(st, cnt, i32(o), ptx)
                                    tx_f.release(1)
                                    prx = rx_f.acquire(1)
                                    peer_rx(st, cnt, i32(o), prx)
                                    rx_f.release(1)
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
            else:
                def core(w_f, x_f, y_f, tx_f, rx_f, rtp, st, cnt, plan, begin, block, emit, xblock, tail, peer_tx, peer_rx, pre_x):
                    words = rtp.read()
                    for ph in range_(words[self.n_ph]):
                        plan(cnt, i32(ph), words[self.kinds], words[self.ntok], words[self.nslide], words[self.ph_flags])
                        for _ in range_(cnt[8]):
                            for px_i in range_(cnt[12]):
                                px = x_f.acquire(1)
                                pre_x(px, st, cnt, i32(px_i))
                                x_f.release(1)
                            x = x_f.acquire(1)
                            begin(x, st, cnt)
                            for o in range_(cnt[1]):
                                for b in range_(cnt[2]):
                                    blk = w_f.acquire(1)
                                    block(blk, x, st, cnt, i32(o), i32(b))
                                    w_f.release(1)
                                for _ in range_(cnt[11]):
                                    ptx = tx_f.acquire(1)
                                    peer_tx(st, cnt, i32(o), ptx)
                                    tx_f.release(1)
                                    prx = rx_f.acquire(1)
                                    peer_rx(st, cnt, i32(o), prx)
                                    rx_f.release(1)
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
                pairs = [(ObjectFifo(peer_cur, depth=1), ObjectFifo(peer_cur, depth=1)) for _ in range(2)]
                for j in range(CORES):
                    p, odd = j % 2, j >= 2
                    e2o, o2e = pairs[p]
                    tx_f = (o2e if odd else e2o).prod()
                    rx_f = (e2o if odd else o2e).cons()
                    tile = Tile(i, 2 + 2 * p + (1 if odd else 0))
                    rtp = Rtp([self.n_ph, self.kinds, self.ntok, self.nslide, self.ph_flags])
                    rtps.append(rtp)
                    place = Buffer(initial_value=np.array([0] * 6 + [i, j] + [0] * (4 if rows == 1 else 6), np.int32))
                    workers.append(
                        Worker(
                            core,
                            [w_l1[i][j].cons(), x_l1[i].cons(), y_l1[i][j].prod(), tx_f, rx_f, rtp, Buffer(st_cur), place, *kernels(self.eps, i, j, rows, self.has_att, self.has_conv, self.only_att)],
                            tile=tile,
                        )
                    )
            for name in ("Win", "Wout", "Wqkv", "Wgate", "Wgu", "Wdn", "Wh"):
                getattr(self, name).bind([f.prod(tile=Tile(i, 0)) for i, f in enumerate(w_l3)])
            for name in ("h", "r_in", "qkv_in", "wpost_mix", "wpre_mix", "wpost_mlp", "wpre_mlp", "taps", "wqn", "wkn", "ang"):
                getattr(self, name).bind([f.prod(tile=Tile(i, 0)) for i, f in enumerate(x_l3)])
            for name in ("conv_state", "conv_rows_state", "KV", "y_in", "y_conv", "y_qkv", "y_hn", "y_att", "y_mix", "y_r1", "y_r2", "y_act", "y_out", "yh"):
                getattr(self, name).bind([f.cons(tile=Tile(i, 0)) for i, f in enumerate(y_l3)])
            return Built(workers, rtps)

        def _await_waves(self, waves: list, make_wave, keep: int = 2):
            waves.append(make_wave())
            if len(waves) > keep:
                for t in waves.pop(0):
                    t.await_()

        def _flush_waves(self, waves: list, keep: int = 2):
            while waves:
                for t in waves.pop(0):
                    t.await_()

        def _sandwich_fills(self, h_src, r_src, wpost_op, wpre_op, lanes=range(COLS), embed_only=False, h_packed=0):
            rows = self.rows
            waves = []
            if rows == 1:
                self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=h_src, wait=True, managed=False) for l in lanes])
                self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=r_src, wait=True, managed=False) for l in lanes])
                self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=wpost_op, wait=True, managed=False) for l in lanes])
                self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=wpre_op, wait=True, managed=False) for l in lanes])
            else:
                if not embed_only:
                    if h_packed > 0:
                        nblk = H // h_packed
                        for r in range(rows):
                            self._await_waves(waves, lambda r=r: [self.h.fill(TAP((rows * H,), r * h_packed, [nblk, h_packed], [rows * h_packed, 1]), lane=l, source=h_src, wait=True, managed=False) for l in lanes])
                    else:
                        self._await_waves(waves, lambda: [self.h.fill(TAP((rows * H,), 0, [2 * rows, 1024], [1024, 1]), lane=l, source=h_src, wait=True, managed=False) for l in lanes])
                    self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=wpost_op, wait=True, managed=False) for l in lanes])
                self._await_waves(waves, lambda: [self.h.fill(TAP((rows * H,), 0, [2 * rows, 1024], [1024, 1]), lane=l, source=r_src, wait=True, managed=False) for l in lanes])
                self._await_waves(waves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=wpre_op, wait=True, managed=False) for l in lanes])
            self._flush_waves(waves)

        def _fill_q4_contig(self, op, N: int, K: int):
            # Standard q4nx layout (N // 64, K // 256, 2, 5120) streamed in 1 BD per lane (even/odd k paired on adjacent cores).
            cb_tot = N // 64
            kb_tot = K // KT
            per = 2 * kb_tot
            cbs = cb_tot // COLS
            total = cb_tot * per * HB
            half = BLOCK // 2
            w_lanes = [
                op.fill(TAP((total,), l * cbs * per * HB, [cbs, per, 2, half], [per * HB, HB, half, 1]), lane=l, wait=True, managed=False)
                for l in range(COLS - 1)
            ]
            first7 = (COLS - 1) * cbs * per
            blocks7 = cbs * per - 1
            whole7, rest7 = divmod(blocks7, per)
            if whole7:
                w_lanes.append(op.fill(TAP((total,), first7 * HB, [whole7, per, 2, half], [per * HB, HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
            if rest7:
                w_lanes.append(op.fill(TAP((total,), (first7 + whole7 * per) * HB, [rest7, 2, half], [HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
            for f in w_lanes:
                f.await_()
            f_a = op.fill(TAP((total,), (first7 + blocks7) * HB, [2, HB // 2], [HB // 2, 1]), lane=COLS - 1, wait=True, managed=False)
            f_b = op.fill(TAP((total,), 0, [BLOCK - HB], [1]), lane=COLS - 1, wait=True, managed=False)
            f_a.await_()
            f_b.await_()

        def _in(self):
            rows = self.rows
            if rows == 1:
                drains = [self.y_in.drain(TAP((3 * H,), l * 768, [6, 2, 4, 16], [128, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_r1.drain(TAP((H,), l * 256, [4, 4, 16], [16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            else:
                drains = [self.y_in.drain(TAP((rows * 3 * H,), l * rows * 768, [6 * rows, 2, 4, 16], [128, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_r1.drain(TAP((rows * H,), l * 256, [rows, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            self._sandwich_fills(None, self.r_in, self.wpost_mix, self.wpre_mix, embed_only=self.embed_only, h_packed=(64 if rows > 1 else 0))
            run = IN_BLOCKS * BLOCK // COLS
            wfs = [self.Win.fill(TAP((IN_BLOCKS * BLOCK,), l * run, [6, 52, 2, 2752], [52 * BLOCK, BLOCK, 2752, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            for f in (*wfs, *drains):
                f.await_()

        def _conv(self):
            rows = self.rows
            cr, cw = bound(self, "conv_read"), bound(self, "conv_write")
            if rows == 1:
                drains = [self.y_conv.drain(TAP((H,), l * 256, [4, 4, 16], [16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            else:
                drains = [self.y_conv.drain(TAP((rows * H,), l * 256, [rows, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [
                    self.conv_rows_state.drain(TAP((self.crsn,), l * 256, [(rows - 1) * 6, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False)
                    for l in range(COLS)
                ]
            drains += [
                self.conv_state.drain(TAP((self.csn,), l * 256, [6, 4, 4, 16], [H, 16, 64, 1]), lane=l, offset_parameter=cw, wait=True, managed=False)
                for l in range(COLS)
            ]
            waves = []
            if rows == 1:
                self._await_waves(waves, lambda: [self.h.fill(TAP((3 * H,), 0, [6, 1024], [1024, 1]), lane=l, source=self.y_in, wait=True, managed=False) for l in range(COLS)])
                self._await_waves(waves, lambda: [self.h.fill(TAP((3 * H,), 0, [2, 1024], [1024, 1]), lane=l, source=self.y_in, wait=True, managed=False) for l in range(COLS)])
            else:
                for r in range(rows):
                    self._await_waves(waves, lambda r=r: [self.h.fill(TAP((rows * 3 * H,), r * 128, [48, 128], [rows * 128, 1]), lane=l, source=self.y_in, wait=True, managed=False) for l in range(COLS)])
                    self._await_waves(waves, lambda r=r: [self.h.fill(TAP((rows * 3 * H,), r * 128, [2, 1024], [1024, 1]), lane=l, source=self.y_in, wait=True, managed=False) for l in range(COLS)])
            # Packet 1 & 2: taps[0..3] and taps[3..6]
            self._await_waves(waves, lambda: [self.taps.fill(TAP((CONV_K * H,), 0, [8, 1024], [1024, 1]), lane=l, wait=True, managed=False) for l in range(COLS)])
            self._await_waves(waves, lambda: [self.taps.fill(TAP((CONV_K * H,), 3 * H, [8, 1024], [1024, 1]), lane=l, wait=True, managed=False) for l in range(COLS)])
            # Packet 3 & 4: conv_state[0..3] and conv_state[2..5]
            self._await_waves(waves, lambda: [self.h.fill(TAP((self.csn,), 0, [8, 1024], [1024, 1]), lane=l, source=self.conv_state, offset_parameter=cr, wait=True, managed=False) for l in range(COLS)])
            self._await_waves(waves, lambda: [self.h.fill(TAP((self.csn,), 2 * H, [8, 1024], [1024, 1]), lane=l, source=self.conv_state, offset_parameter=cr, wait=True, managed=False) for l in range(COLS)])
            self._flush_waves(waves)
            for d in drains:
                d.await_()

        def _out(self):
            rows = self.rows
            if self.phases & PH_ATT:
                src = self.y_att
            elif self.phases & PH_CONV:
                src = self.y_conv
            else:
                src = self.h
            if rows == 1:
                drains = [self.y_mix.drain(TAP((H,), l * 256, [2, 2, 4, 16], [128, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            else:
                drains = [self.y_mix.drain(TAP((rows * H,), l * rows * 256, [2 * rows, 2, 4, 16], [128, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            waves = []
            self._await_waves(waves, lambda: [self.h.fill(TAP((rows * H,), 0, [2 * rows, 1024], [1024, 1]), lane=l, source=src, wait=True, managed=False) for l in range(COLS)])
            pad_k = (8 - 2 * rows)
            if pad_k:
                self._await_waves(waves, lambda: [self.h.fill(TAP((rows * H,), 0, [pad_k, 1024], [0, 1]), lane=l, source=src, wait=True, managed=False) for l in range(COLS)])
            self._flush_waves(waves)
            run = OUT_BLOCKS * BLOCK // COLS
            wfs = [self.Wout.fill(TAP((OUT_BLOCKS * BLOCK,), l * run, [2, 52, 2, 2752], [52 * BLOCK, BLOCK, 2752, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            for f in (*wfs, *drains):
                f.await_()

        def _qkv(self):
            rows = self.rows
            if rows == 1:
                drains = [self.y_qkv.drain(TAP((H + 2 * G * D,), l * 384, [3, 2, 4, 16], [128, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_r1.drain(TAP((H,), l * 256, [4, 4, 16], [16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_hn.drain(TAP((H,), l * 256, [4, 4, 16], [16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                self._sandwich_fills(None, self.r_in, self.wpost_mix, self.wpre_mix, h_packed=64)
                run = QKV_BLOCKS * BLOCK // COLS
                wfs = [self.Wqkv.fill(TAP((QKV_BLOCKS * BLOCK,), l * run, [3, 52, 2, 2752], [52 * BLOCK, BLOCK, 2752, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                for f in (*wfs, *drains):
                    f.await_()
            else:
                self._sandwich_fills(None, self.r_in, self.wpost_mix, self.wpre_mix, h_packed=64)
                run = QKV_BLOCKS * BLOCK // COLS
                dwaves, wwaves = [], []
                for o in range(3):
                    self._await_waves(dwaves, lambda o=o: [self.y_qkv.drain(TAP((rows * (H + 2 * G * D),), l * 384 + o * 128, [rows, 2, 4, 16], [H + 2 * G * D, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)])
                    self._await_waves(wwaves, lambda o=o: [self.Wqkv.fill(TAP((QKV_BLOCKS * BLOCK,), l * run + o * 52 * BLOCK, [52, 2, 2752], [BLOCK, 2752, 1]), lane=l, wait=True, managed=False) for l in range(COLS)])
                self._flush_waves(wwaves)
                self._flush_waves(dwaves)
                drains = [self.y_r1.drain(TAP((rows * H,), l * 256, [rows, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_hn.drain(TAP((rows * H,), l * 256, [rows, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                for d in drains:
                    d.await_()

        def _att(self):
            rows = self.rows
            kw, apos = bound(self, "kw"), bound(self, "apos")
            even_lanes = list(range(0, COLS, 2))
            drains = []
            for l in even_lanes:
                g = l // 2
                drains.append(self.KV.drain(TAP((self.kvn,), g * D, [rows * 2, 2, 4, 16], [G * D, 16, 32, 1]), lane=l, offset_parameter=kw, wait=True, managed=False))
                if rows == 1:
                    drains.append(self.y_att.drain(TAP((H,), g * 512, [8, 4, 16], [16, D, 1]), lane=l, wait=True, managed=False))
                else:
                    drains.append(self.y_att.drain(TAP((rows * H,), g * 512, [rows, 8, 4, 16], [H, 16, D, 1]), lane=l, wait=True, managed=False))
            hn_src = self.h if self.only_att else self.y_hn
            qkv_src = self.qkv_in if self.only_att else self.y_qkv
            xwaves = []
            if rows == 1:
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((H,), 0, [2, 1024], [1024, 1]), lane=l, source=hn_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((H + 2 * G * D,), (l // 2) * 512, [512], [1]), lane=l, source=qkv_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((H + 2 * G * D,), H + (l // 2) * D, [2, D], [G * D, 1]), lane=l, source=qkv_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.wqn.fill(TAP((D,), 0, [D], [1]), lane=l, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.wkn.fill(TAP((D,), 0, [D], [1]), lane=l, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.ang.fill(TAP((self.angn,), 0, [D], [1]), lane=l, offset_parameter=apos, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((H,), 0, [4992 // 64, 64], [0, 1]), lane=l, source=hn_src, wait=True, managed=False) for l in even_lanes])
            else:
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((rows * H,), 0, [2 * rows, 1024], [1024, 1]), lane=l, source=hn_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((rows * H,), 0, [8 - 2 * rows, 1024], [0, 1]), lane=l, source=hn_src, wait=True, managed=False) for l in even_lanes])
                qkv_tot = rows * (H + 2 * G * D)
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((qkv_tot,), (l // 2) * 512, [rows, 512], [H + 2 * G * D, 1]), lane=l, source=qkv_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((qkv_tot,), H + (l // 2) * D, [rows, D], [H + 2 * G * D, 1]), lane=l, source=qkv_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((qkv_tot,), H + G * D + (l // 2) * D, [rows, D], [H + 2 * G * D, 1]), lane=l, source=qkv_src, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.wqn.fill(TAP((D,), 0, [D], [1]), lane=l, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.wkn.fill(TAP((D,), 0, [D], [1]), lane=l, wait=True, managed=False) for l in even_lanes])
                self._await_waves(xwaves, lambda: [self.ang.fill(TAP((self.angn,), 0, [rows * D], [1]), lane=l, offset_parameter=apos, wait=True, managed=False) for l in even_lanes])
                pad_att = XO - (rows * 512 + 2 * rows * D + 2 * D + rows * D)
                self._await_waves(xwaves, lambda: [self.h.fill(TAP((rows * H,), 0, [pad_att // 64, 64], [0, 1]), lane=l, source=hn_src, wait=True, managed=False) for l in even_lanes])
            self._flush_waves(xwaves)
            wfs = [self.Wgate.fill(TAP((COLS * CORES * BLOCK,), l * CORES * BLOCK, [CORES, 2, 2752], [BLOCK, 2752, 1]), lane=l, wait=True, managed=False) for l in even_lanes]
            if self.sliding:
                first = bound(self, "kfirst_slide")
                rep = bound(self, "nkv_slide_1")
                kfs = [self.h.fill(TAP((self.kvn,), (l // 2) * D, [8, TOK, 2, D], [TOK * ROW, ROW, G * D, 1]), lane=l, source=self.KV, offset_parameter=first, repeat_parameter=rep, wait=True, managed=False) for l in even_lanes]
            else:
                max_chunks = max(1, (self.kvn // ROW) // 256)
                rep = bound(self, "nkv_full_1")
                kfs = [self.h.fill(TAP((self.kvn,), (l // 2) * D, [max_chunks, 256, 2, D], [256 * ROW, ROW, G * D, 1]), lane=l, source=self.KV, repeat_parameter=rep, wait=True, managed=False) for l in even_lanes]
            for f in (*wfs, *kfs, *drains):
                f.await_()

        def _glu(self):
            rows = self.rows
            if rows == 1:
                drains = [self.y_act.drain(TAP((INTER,), l * (INTER // COLS), [INTER // COLS], [1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_r2.drain(TAP((H,), l * 256, [4, 4, 16], [16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            else:
                drains = [self.y_act.drain(TAP((rows * INTER,), l * (INTER // COLS), [15, rows, 4, 16], [64, INTER, 16, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                drains += [self.y_r2.drain(TAP((rows * H,), l * 256, [rows, 4, 4, 16], [H, 16, 64, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            r_src = self.y_r1 if (self.phases & (PH_IN | PH_QKV)) else self.r_in
            self._sandwich_fills(self.y_mix, r_src, self.wpost_mlp, self.wpre_mlp, h_packed=(128 if rows > 1 else 0))
            self._fill_q4_contig(self.Wgu, 2 * INTER, H)
            for d in drains:
                d.await_()

        def _down(self):
            rows = self.rows
            if rows == 1:
                drains = [self.y_out.drain(TAP((H,), l * 256, [4, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                waves = []
                self._await_waves(waves, lambda: [self.h.fill(TAP((INTER,), 0, [15, 512], [512, 1]), lane=l, source=self.y_act, wait=True, managed=False) for l in range(COLS)])
                self._await_waves(waves, lambda: [self.h.fill(TAP((INTER,), 0, [512], [1]), lane=l, source=self.y_act, wait=True, managed=False) for l in range(COLS)])
                self._flush_waves(waves)
                self._fill_q4_contig(self.Wdn, H, INTER)
            else:
                drains = [self.y_out.drain(TAP((rows * H,), l * rows * 256, [4 * rows, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                pad_dn = XO - rows * 2560
                cbs = (H // 64) // COLS
                per = 2 * (INTER // KT)
                total = (H // 64) * per * HB
                half = BLOCK // 2
                for chunk in range(3):
                    hf = [self.h.fill(TAP((rows * INTER,), chunk * 2560, [rows, 2560], [INTER, 1]), lane=l, source=self.y_act, wait=True, managed=False) for l in range(COLS)]
                    pf = [self.h.fill(TAP((rows * INTER,), 0, [pad_dn], [1]), lane=l, source=self.y_act, wait=True, managed=False) for l in range(COLS)] if pad_dn else []
                    coff = chunk * 20 * HB
                    wf = [self.Wdn.fill(TAP((total,), l * cbs * per * HB + coff, [cbs, 20, 2, half], [per * HB, HB, half, 1]), lane=l, wait=True, managed=False) for l in range(COLS - 1)]
                    base7 = (COLS - 1) * cbs * per * HB + coff
                    if chunk < 2:
                        wf.append(self.Wdn.fill(TAP((total,), base7, [cbs, 20, 2, half], [per * HB, HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
                        for f in (*hf, *pf, *wf):
                            f.await_()
                    else:
                        wf.append(self.Wdn.fill(TAP((total,), base7, [cbs - 1, 20, 2, half], [per * HB, HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
                        wf.append(self.Wdn.fill(TAP((total,), base7 + (cbs - 1) * per * HB, [19, 2, half], [HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
                        for f in (*hf, *pf, *wf):
                            f.await_()
                        f_a = self.Wdn.fill(TAP((total,), base7 + ((cbs - 1) * per + 19) * HB, [2, HB // 2], [HB // 2, 1]), lane=COLS - 1, wait=True, managed=False)
                        f_b = self.Wdn.fill(TAP((total,), 0, [BLOCK - HB], [1]), lane=COLS - 1, wait=True, managed=False)
                        f_a.await_()
                        f_b.await_()
            for d in drains:
                d.await_()

        def _head(self):
            rows = self.rows
            cbs = HOUTS  # 250
            per = 2 * HKB  # 16
            total = H_BLOCKS * HB
            half = BLOCK // 2
            self._sandwich_fills(None, self.r_in, self.wpost_mlp, self.wpre_mlp, h_packed=(64 if rows > 1 else 0))
            dwaves = []
            wwaves = []
            # Interleave yh drains and Wh fills per 64-col-block chunk, keeping <= 2 waves queued per lane.
            chunks = list(range(0, cbs, 64))
            for idx, at in enumerate(chunks):
                cnt = min(64, cbs - at)
                dwaves.append([
                    self.yh.drain(TAP((rows * VOCAB * 2,), (l * cbs + at) * rows * 2 * 2 * MT, [cnt * rows, 2, 4, 16], [2 * 2 * MT, 16, 32, 1]), lane=l, wait=True, managed=False)
                    for l in range(COLS)
                ])
                is_last_chunk = (idx == len(chunks) - 1)
                if not is_last_chunk:
                    wwaves.append([
                        self.Wh.fill(TAP((total,), (l * cbs + at) * per * HB, [cnt, per, 2, half], [per * HB, HB, half, 1]), lane=l, wait=True, managed=False)
                        for l in range(COLS)
                    ])
                else:
                    # Wait all earlier Wh waves before lane 7's multi-part final tail so queue depth stays <= 3.
                    for w in wwaves:
                        for f in w:
                            f.await_()
                    wwaves = []
                    w_lanes = [
                        self.Wh.fill(TAP((total,), (l * cbs + at) * per * HB, [cnt, per, 2, half], [per * HB, HB, half, 1]), lane=l, wait=True, managed=False)
                        for l in range(COLS - 1)
                    ]
                    first7 = ((COLS - 1) * cbs + at) * per
                    blocks7 = cnt * per - 1
                    whole7, rest7 = divmod(blocks7, per)
                    if whole7:
                        w_lanes.append(self.Wh.fill(TAP((total,), first7 * HB, [whole7, per, 2, half], [per * HB, HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
                    if rest7:
                        w_lanes.append(self.Wh.fill(TAP((total,), (first7 + whole7 * per) * HB, [rest7, 2, half], [HB, half, 1]), lane=COLS - 1, wait=True, managed=False))
                    for f in w_lanes:
                        f.await_()
                    f_a = self.Wh.fill(TAP((total,), (first7 + blocks7) * HB, [2, HB // 2], [HB // 2, 1]), lane=COLS - 1, wait=True, managed=False)
                    f_b = self.Wh.fill(TAP((total,), 0, [BLOCK - HB], [1]), lane=COLS - 1, wait=True, managed=False)
                    f_a.await_()
                    f_b.await_()
                    break
                if len(dwaves) > 2:
                    for d in dwaves.pop(0):
                        d.await_()
                if len(wwaves) > 2:
                    for f in wwaves.pop(0):
                        f.await_()
            self._flush_waves(wwaves)
            self._flush_waves(dwaves)

        def sequence(self, rt):
            ph = self.phases
            if ph & PH_IN:
                self._in()
            if ph & PH_CONV:
                self._conv()
            if ph & PH_QKV:
                self._qkv()
            if ph & PH_ATT:
                self._att()
            if ph & PH_OUT:
                self._out()
            if ph & PH_GLU:
                self._glu()
            if ph & PH_DN:
                self._down()
            if ph & PH_H:
                self._head()

        def ops(self) -> int:
            return 2 * (3 * H * H + H * H + 2 * INTER * H)

        def reference(self, Win, Wout, Wqkv, Wgate, Wgu, Wdn, Wh, h, r_in, wpost_mix, wpre_mix, wpost_mlp, wpre_mlp, taps, wqn, wkn, ang, conv_state, KV, *, conv_read=0, conv_write=0, kw=0, apos=0, kfirst_slide=0, nkv_full_1=0, nkv_slide_1=0, ntok=0, nslide=0):
            ph, eps, rows = self.phases, float(self.eps), self.rows
            cs = np.array(conv_state, bfloat16).reshape(-1)
            crs = np.zeros(max(1, rows - 1) * (CONV_K - 1) * H, bfloat16)
            kv = np.array(KV, bfloat16).reshape(-1)
            y_in = np.zeros(rows * 3 * H, bfloat16)
            y_conv = np.zeros(rows * H, bfloat16)
            y_qkv = np.zeros(rows * (H + 2 * G * D), bfloat16)
            y_hn = np.zeros(rows * H, bfloat16)
            y_att = np.zeros(rows * H, bfloat16)
            y_mix = np.zeros(rows * H, bfloat16)
            y_r1 = np.zeros(rows * H, bfloat16)
            y_r2 = np.zeros(rows * H, bfloat16)
            y_act = np.zeros(rows * INTER, bfloat16)
            y_out = np.zeros(rows * H, bfloat16)
            yh = np.zeros(rows * VOCAB * 2, bfloat16)

            hv = np.asarray(h, np.float64).reshape(rows, H)
            rv = np.asarray(r_in, np.float64).reshape(rows, H)

            def do_sand(h_v, r_v, wp_post, wp_pre, embed=False):
                if embed:
                    return r_v.copy(), rms_norm(r_v, wp_pre, eps)
                rn = (rms_norm(h_v, wp_post, eps) + r_v).astype(bfloat16).astype(np.float64)
                return rn, rms_norm(rn, wp_pre, eps)

            if ph & PH_IN:
                w = q8x_dequant(Win, 3 * H, H).astype(np.float64)
                yr1, yin = [], []
                for r in range(rows):
                    r1_f, hn = do_sand(hv[r], rv[r], wpost_mix, wpre_mix, self.embed_only)
                    yr1.append(r1_f.astype(bfloat16))
                    yin.append((w @ hn).astype(bfloat16))
                y_r1[:] = np.concatenate(yr1)
                if rows == 1:
                    y_in[:] = yin[0]
                else:
                    # [col=0..7][o=0..5][r=0..rows-1][128]
                    y_in[:] = np.stack([y.reshape(8, 6, 128) for y in yin], axis=2).reshape(-1)
                rv = y_r1.astype(np.float64).reshape(rows, H)
            if ph & PH_CONV:
                hist = cs[int(conv_read) : int(conv_read) + (CONV_K - 1) * H].astype(np.float64).reshape(CONV_K - 1, H)
                ts = np.asarray(taps, np.float64).reshape(CONV_K, H)
                yin_r = y_in.reshape(rows, 3 * H) if rows == 1 else y_in.reshape(8, 6, rows, 128).transpose(2, 0, 1, 3).reshape(rows, 3 * H)
                yc = []
                for r in range(rows):
                    b, c, xv = yin_r[r, :H].astype(np.float64), yin_r[r, H : 2 * H].astype(np.float64), yin_r[r, 2 * H :].astype(np.float64)
                    u = (b * xv).astype(bfloat16).astype(np.float64)
                    v = (ts[-1] * u + (ts[:-1] * hist).sum(0)).astype(bfloat16).astype(np.float64)
                    yc.append((c * v).astype(bfloat16))
                    hist = np.concatenate([hist[1:], u[None, :]], axis=0).astype(bfloat16).astype(np.float64)
                    if r < rows - 1:
                        csz = (CONV_K - 1) * H
                        crs[r * csz : (r + 1) * csz] = hist.astype(bfloat16).reshape(-1)
                y_conv[:] = np.concatenate(yc)
                cs[int(conv_write) : int(conv_write) + (CONV_K - 1) * H] = hist.astype(bfloat16).reshape(-1)
            if ph & PH_QKV:
                w = q8x_dequant(Wqkv, H + 2 * G * D, H).astype(np.float64)
                yr1, yhn, yqkv = [], [], []
                for r in range(rows):
                    r1_f, hn = do_sand(hv[r], rv[r], wpost_mix, wpre_mix, self.embed_only)
                    yr1.append(r1_f.astype(bfloat16))
                    yhn.append(hn.astype(bfloat16))
                    yqkv.append((w @ hn).astype(bfloat16))
                y_r1[:] = np.concatenate(yr1)
                y_hn[:] = np.concatenate(yhn)
                y_qkv[:] = np.concatenate(yqkv)
                rv = y_r1.astype(np.float64).reshape(rows, H)
            if ph & PH_ATT:
                ang_all = np.asarray(ang, np.float64).reshape(-1)
                wqnf, wknf = np.asarray(wqn, np.float64).reshape(D), np.asarray(wkn, np.float64).reshape(D)
                yqkv_r = y_qkv.reshape(rows, H + 2 * G * D)
                qns, kns, vns = [], [], []
                for r in range(rows):
                    row_ang = ang_all[int(apos) + r * D : int(apos) + (r + 1) * D]
                    qf = yqkv_r[r, :H].astype(np.float64).reshape(AH, D)
                    kf = yqkv_r[r, H : H + G * D].astype(np.float64).reshape(G, D)
                    vf = yqkv_r[r, H + G * D :].astype(np.float64).reshape(G, D)
                    qn = two_halves_rope(np.stack([rms_norm(qf[i], wqnf, eps) for i in range(AH)]), row_ang).astype(bfloat16).astype(np.float64)
                    kn = two_halves_rope(np.stack([rms_norm(kf[i], wknf, eps) for i in range(G)]), row_ang).astype(bfloat16).astype(np.float64)
                    vn = vf.astype(bfloat16).astype(np.float64)
                    kv[int(kw) + r * ROW : int(kw) + r * ROW + G * D] = kn.astype(bfloat16).reshape(-1)
                    kv[int(kw) + r * ROW + G * D : int(kw) + r * ROW + 2 * G * D] = vn.astype(bfloat16).reshape(-1)
                    qns.append(qn)
                    kns.append(kn)
                    vns.append(vn)
                np_len = int(ntok)
                if self.sliding:
                    np_prev = min(np_len, WIN)
                    prev = kv[int(kfirst_slide) : int(kfirst_slide) + np_prev * ROW].astype(np.float64).reshape(np_prev, 2, G, D)
                else:
                    prev = kv[: np_len * ROW].astype(np.float64).reshape(np_len, 2, G, D)
                gw = unpack_gate_w(Wgate).astype(np.float64)
                yhn_r = y_hn.astype(np.float64).reshape(rows, H)
                scale = 1.0 / np.sqrt(D)
                yatts = []
                for r in range(rows):
                    keys = np.concatenate([prev[:, 0], np.stack(kns[: r + 1], axis=0)], axis=0)
                    vals = np.concatenate([prev[:, 1], np.stack(vns[: r + 1], axis=0)], axis=0)
                    gl = (gw @ yhn_r[r]).astype(bfloat16).astype(np.float64)
                    gate = (1.0 / (1.0 + np.exp(-gl))).astype(bfloat16).astype(np.float64)
                    o = np.zeros((AH, D), np.float64)
                    for hd in range(AH):
                        s = (keys[:, hd // 4] @ qns[r][hd]) * scale
                        p = np.exp(s - s.max()).astype(bfloat16).astype(np.float64)
                        o[hd] = ((p / p.sum()) @ vals[:, hd // 4]) * gate[hd]
                    yatts.append(o.reshape(-1).astype(bfloat16))
                y_att[:] = np.concatenate(yatts)
            if ph & PH_OUT:
                src = (y_att if self.use_o_in else y_conv).reshape(rows, H)
                w = q8x_dequant(Wout, H, H).astype(np.float64)
                ym = [(w @ src[r].astype(np.float64)).astype(bfloat16) for r in range(rows)]
                y_mix[:] = ym[0] if rows == 1 else np.stack([y.reshape(8, 2, 128) for y in ym], axis=2).reshape(-1)
            if ph & PH_GLU:
                r_src = y_r1.astype(np.float64).reshape(rows, H) if (ph & (PH_IN | PH_QKV)) else rv
                ymix_r = (y_mix.reshape(rows, H) if rows == 1 else y_mix.reshape(8, 2, rows, 128).transpose(2, 0, 1, 3).reshape(rows, H)).astype(np.float64)
                paired = iron_q4.dequantize(np.asarray(Wgu, np.uint8).reshape(-1, HB), 2 * INTER, H).astype(np.float64)
                gp, up = unpack_gu_paired(paired)
                yr2, yact = [], []
                for r in range(rows):
                    y_r2_f, hn = do_sand(ymix_r[r], r_src[r], wpost_mlp, wpre_mlp, False)
                    yr2.append(y_r2_f.astype(bfloat16))
                    gf, uf = gp @ hn, up @ hn
                    act = (gf / (1.0 + np.exp(-gf))) * uf
                    yact.append(act.astype(bfloat16))
                y_r2[:] = np.concatenate(yr2)
                y_act[:] = np.concatenate(yact)
            if ph & PH_DN:
                w = iron_q4.dequantize(np.asarray(Wdn, np.uint8).reshape(-1, HB), H, INTER).astype(np.float64)
                yact_r = y_act.astype(np.float64).reshape(rows, INTER)
                yo = [(w @ yact_r[r]).astype(bfloat16) for r in range(rows)]
                y_out[:] = yo[0] if rows == 1 else np.stack([y.reshape(8, 4, 64) for y in yo], axis=2).reshape(-1)
            if ph & PH_H:
                w = iron_q4.dequantize(np.asarray(Wh, np.uint8).reshape(-1, HB), VOCAB, H).astype(np.float64)
                k0 = [k for k in range(H) if (k // KT) % 2 == 0]
                k1 = [k for k in range(H) if (k // KT) % 2 == 1]
                blocks = []
                for r in range(rows):
                    _, hn = do_sand(hv[r], rv[r], wpost_mlp, wpre_mlp, False)
                    parts = [w[:, k0] @ hn[k0], w[:, k1] @ hn[k1]]
                    blocks.append(np.stack([p.reshape(-1, 2 * MT) for p in parts], 1))
                if rows == 1:
                    yh[:] = blocks[0].reshape(-1).astype(bfloat16)
                else:
                    # (blocks_tot, rows, 2 * 64)
                    yh[:] = np.stack(blocks, axis=1).reshape(-1).astype(bfloat16)
            return cs, crs, kv, y_in, y_conv, y_qkv, y_hn, y_att, y_mix, y_r1, y_r2, y_act, y_out, yh

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.03, 1.5e-2, note="q4nx, q8x, conv, attention and exp32")

    return Lfm3Step


def _check_step(args) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check
    import iron_q4

    bind_device("npu2", 8)
    rows = args.rows
    Step = step_operator()
    rng = np.random.default_rng(args.seed)
    pos = args.position
    max_seq = 1024
    slots = 3
    ph = PH_QKV | PH_ATT | PH_OUT | PH_GLU | PH_DN if args.attn else (PH_IN | PH_CONV | PH_OUT | PH_GLU | PH_DN)
    if args.head:
        ph = PH_H
    if args.phases:
        ph = args.phases

    def bf(shape, s=0.1):
        return (rng.standard_normal(shape).astype(np.float32) * s).astype(bfloat16)

    ang_tbl = bf((max_seq, D), 0.5)
    for p in range(max_seq):
        th = rng.uniform(-np.pi, np.pi, D // 2)
        ang_tbl[p, 0::2] = np.cos(th).astype(bfloat16)
        ang_tbl[p, 1::2] = np.sin(th).astype(bfloat16)

    win_d = q8x_table(rng.standard_normal((3 * H, H), np.float32) * 0.03)
    wout_d = q8x_table(rng.standard_normal((H, H), np.float32) * 0.03)
    wqkv_d = q8x_table(rng.standard_normal((H + 2 * G * D, H), np.float32) * 0.03)
    wgate_d = pack_gate_w(rng.standard_normal((AH, H), np.float32) * 0.03)
    gu_paired = pack_gu_paired(rng.standard_normal((INTER, H), np.float32) * 0.03, rng.standard_normal((INTER, H), np.float32) * 0.03)
    wgu_d = iron_q4.quantize(gu_paired)
    wdn_d = iron_q4.quantize(rng.standard_normal((H, INTER), np.float32) * 0.03)
    wh_d = iron_q4.quantize(rng.standard_normal((VOCAB, H), np.float32) * 0.02)
    h_d, r_d = bf((rows * H,), 0.5), bf((rows * H,), 0.5)
    wp_m, wpr_m = bf((H,), 1.0), bf((H,), 1.0)
    wp_f, wpr_f = bf((H,), 1.0), bf((H,), 1.0)
    taps_d, wqn_d, wkn_d = bf((CONV_K, H), 0.2), bf((D,), 1.0), bf((D,), 1.0)

    class Gr(iron.Graph):
        def __init__(self):
            self.Win, self.Wout, self.Wqkv, self.Wgate = iron.param(win_d), iron.param(wout_d), iron.param(wqkv_d), iron.param(wgate_d)
            self.Wgu, self.Wdn, self.Wh = iron.param(wgu_d), iron.param(wdn_d), iron.param(wh_d)
            self.h, self.r_in = iron.param(h_d), iron.param(r_d)
            self.qkv_in = iron.param(np.zeros((rows * (H + 2 * G * D),), bfloat16))
            self.wpost_mix, self.wpre_mix = iron.param(wp_m), iron.param(wpr_m)
            self.wpost_mlp, self.wpre_mlp = iron.param(wp_f), iron.param(wpr_f)
            self.taps, self.wqn, self.wkn, self.ang = iron.param(taps_d), iron.param(wqn_d), iron.param(wkn_d), iron.param(ang_tbl)
            self.cs = iron.state((slots * (CONV_K - 1) * H,), bfloat16)
            self.crs = iron.state((max(1, rows - 1) * (CONV_K - 1) * H,), bfloat16)
            self.kv = iron.state((max_seq * ROW,), bfloat16)

        def body(self, *, pos: iron.Scratchpad[np.int32]):
            C = 1024
            csz = (CONV_K - 1) * H
            np_slide = iron.clamp(pos, hi=WIN)
            if rows > 1 and args.attn and not args.phases:
                _, _, _, _, _, y_qkv, y_hn, _, _, y_r1, _, _, _, _ = Step.step(
                    self.Win, self.Wout, self.Wqkv, self.Wgate, self.Wgu, self.Wdn, self.Wh,
                    self.h, self.r_in, self.qkv_in, self.wpost_mix, self.wpre_mix, self.wpost_mlp, self.wpre_mlp,
                    self.taps, self.wqn, self.wkn, self.ang, self.cs, self.crs, self.kv,
                    kvn=max_seq * ROW, slots=slots, rows=rows, has_att=False, has_conv=False, angn=max_seq * D, phases=PH_QKV,
                    embed_only=args.embed, sliding=args.sliding, use_o_in=True,
                )
                _, _, _, _, _, _, _, y_att, _, _, _, _, _, _ = Step.step(
                    self.Win, self.Wout, self.Wqkv, self.Wgate, self.Wgu, self.Wdn, self.Wh,
                    y_hn, self.r_in, y_qkv, self.wpost_mix, self.wpre_mix, self.wpost_mlp, self.wpre_mlp,
                    self.taps, self.wqn, self.wkn, self.ang, self.cs, self.crs, self.kv,
                    kvn=max_seq * ROW, slots=slots, rows=rows, has_att=True, has_conv=False, only_att=True, angn=max_seq * D, phases=PH_ATT,
                    embed_only=args.embed, sliding=args.sliding, use_o_in=True,
                    kw=pos * ROW, apos=pos * D, kfirst_slide=iron.clamp(pos - WIN, lo=0) * ROW,
                    nkv_full_1=iron.clamp(pos - 1, lo=0) // 256,
                    nkv_slide_1=iron.clamp(np_slide - 1, lo=0) // TOK,
                    ntok=pos, nslide=pos,
                )
                _, _, _, _, _, _, _, _, _, _, y_r2, _, y_out, _ = Step.step(
                    self.Win, self.Wout, self.Wqkv, self.Wgate, self.Wgu, self.Wdn, self.Wh,
                    y_att, y_r1, self.qkv_in, self.wpost_mix, self.wpre_mix, self.wpost_mlp, self.wpre_mlp,
                    self.taps, self.wqn, self.wkn, self.ang, self.cs, self.crs, self.kv,
                    kvn=max_seq * ROW, slots=slots, rows=rows, has_att=False, has_conv=False, angn=max_seq * D, phases=PH_OUT | PH_GLU | PH_DN,
                    embed_only=args.embed, sliding=args.sliding, use_o_in=True,
                )
                return y_out, y_r2, y_att, y_qkv
            _, _, _, y_in, y_conv, y_qkv, _, y_att, _, _, y_r2, y_act, y_out, yh = Step.step(
                self.Win, self.Wout, self.Wqkv, self.Wgate, self.Wgu, self.Wdn, self.Wh,
                self.h, self.r_in, self.qkv_in, self.wpost_mix, self.wpre_mix, self.wpost_mlp, self.wpre_mlp,
                self.taps, self.wqn, self.wkn, self.ang, self.cs, self.crs, self.kv,
                kvn=max_seq * ROW, slots=slots, rows=rows, has_att=(rows == 1 or args.attn), has_conv=(rows == 1 or not args.attn), angn=max_seq * D, phases=ph,
                embed_only=args.embed, sliding=args.sliding, use_o_in=args.attn,
                conv_read=((pos + C - 1) // C) * csz, conv_write=(pos // C + 1) * csz,
                kw=pos * ROW, apos=pos * D, kfirst_slide=iron.clamp(pos - WIN, lo=0) * ROW,
                nkv_full_1=iron.clamp(pos - 1, lo=0) // 256,
                nkv_slide_1=iron.clamp(np_slide - 1, lo=0) // TOK,
                ntok=pos, nslide=pos,
            )
            if args.phases:
                return y_out if (ph & PH_DN) else (y_in if (ph & PH_IN) else (y_act if (ph & PH_GLU) else y_r2))
            if args.head:
                return yh
            if args.attn:
                return y_out, y_r2, y_att, y_qkv
            return y_out, y_r2, y_conv, y_in

        def reference(self, pos=0):
            C = 1024
            csz = (CONV_K - 1) * H
            cs0 = np.zeros(slots * (CONV_K - 1) * H, bfloat16)
            kv0 = np.zeros(max_seq * ROW, bfloat16)
            outs = Step(kvn=max_seq * ROW, slots=slots, rows=rows, angn=max_seq * D, phases=ph,
                        embed_only=args.embed, sliding=args.sliding, use_o_in=args.attn).reference(
                win_d, wout_d, wqkv_d, wgate_d, wgu_d, wdn_d, wh_d,
                h_d, r_d, wp_m, wpr_m, wp_f, wpr_f,
                taps_d, wqn_d, wkn_d, ang_tbl, cs0, kv0,
                conv_read=((pos + C - 1) // C) * csz, conv_write=(pos // C + 1) * csz,
                kw=pos * ROW, apos=pos * D, kfirst_slide=max(0, pos - WIN) * ROW,
                ntok=pos, nslide=pos,
            )
            _, _, _, y_in, y_conv, y_qkv, _, y_att, _, _, y_r2, y_act, y_out, yh = outs
            if args.phases:
                return y_out if (ph & PH_DN) else (y_in if (ph & PH_IN) else (y_act if (ph & PH_GLU) else y_r2))
            if args.head:
                return yh
            if args.attn:
                return y_out, y_r2, y_att, y_qkv
            return y_out, y_r2, y_conv, y_in

    g = Gr()
    cg = g.compile()
    m = export_graph(cg, args.out, "lfm3_step", {})
    write_check(g, m, args.out, {}, dict(pos=pos))
    print(f"{args.out}: Lfm3Step phases={ph} pos={pos} attn={args.attn} head={args.head}")
    return 0


def _check_gate(args) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    Gate = head_gate_operator()
    rng = np.random.default_rng(args.seed)
    M = 128

    class Gr(iron.Graph):
        def body(self, o, g):
            return Gate.step(o, g)

        def reference(self, o, g):
            return Gate(rows=M).reference(o, g)

    o_d = (rng.standard_normal((M, AH * D)).astype(np.float32) * 0.2).astype(bfloat16)
    g_d = (rng.standard_normal((M, AH)).astype(np.float32) * 0.5).astype(bfloat16)
    gr = Gr()
    cg = gr.compile(o=((M, AH * D), bfloat16), g=((M, AH), bfloat16))
    m = export_graph(cg, args.out, "head_gate", {})
    write_check(gr, m, args.out, {"o": o_d, "g": g_d}, {})
    return 0


def _check_swiglu(args) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    Glu = swiglu_pairs_operator()
    rng = np.random.default_rng(args.seed)
    M = 128

    class Gr(iron.Graph):
        def body(self, x):
            return Glu.step(x)

        def reference(self, x):
            return Glu(rows=M).reference(x)

    x_d = (rng.standard_normal((M, 2 * INTER)).astype(np.float32) * 0.3).astype(bfloat16)
    gr = Gr()
    cg = gr.compile(x=((M, 2 * INTER), bfloat16))
    m = export_graph(cg, args.out, "swiglu_pairs", {})
    write_check(gr, m, args.out, {"x": x_d}, {})
    return 0


def _check_dequant(args) -> int:
    import iron
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    Deq = q8x_dequant_operator()
    rng = np.random.default_rng(args.seed)
    N, K = 1024, H
    table = q8x_table(rng.standard_normal((N, K)).astype(np.float32) * 0.05)

    class Gr(iron.Graph):
        def __init__(self):
            self.t = iron.param(table)

        def body(self):
            w, _ = Deq.step(self.t, K=K)
            return w

        def reference(self):
            return Deq(blocks=table.shape[0], K=K).reference(table)[0]

    gr = Gr()
    cg = gr.compile()
    m = export_graph(cg, args.out, "lfm3_q8x_dequant", {})
    write_check(gr, m, args.out, {}, {})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Lfm3Step and helper kernels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out", type=Path)
    c.add_argument("--position", type=int, default=300)
    c.add_argument("--attn", action="store_true")
    c.add_argument("--sliding", action="store_true")
    c.add_argument("--embed", action="store_true")
    c.add_argument("--head", action="store_true")
    c.add_argument("--phases", type=int, default=0)
    c.add_argument("--rows", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    for name in ("gate", "swiglu", "dequant"):
        p = sub.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "check":
        return _check_step(a)
    if a.cmd == "gate":
        return _check_gate(a)
    if a.cmd == "swiglu":
        return _check_swiglu(a)
    if a.cmd == "dequant":
        return _check_dequant(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
