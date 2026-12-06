"""A MoE layer's gathered form on IRON: each expert's rows of a prompt chunk gathered into slots of
SLOT_ROWS rows, an expert a slot, and a slot's expert dequantized from the layer's q4nx tables at a
per-call offset (dequant_at) for the slot's GEMMs; the host then adds each row's experts' rows,
weighted, to the residual. Ming-Image's Ling (iron_bailing.py) takes it; it was LFM2-MoE's
(iron_lfm2moe.py, removed: docs/not-adopted/lfm2-moe.md), where the numbers below were measured.
"""

import functools
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

# A prompt chunk of more than ROW_MAX rows gathers each expert's rows into slots of SLOT_ROWS rows
# (the GEMM's rows are whole 256s), an expert with more rows taking further slots, and runs one
# command of GATHER_SLOTS slots once for every such slots, the slots' same
# operators in a row. A slot costs about 2 ms whatever its rows (0.7 ms dequantizing its expert's
# three tables on two cores a column, 0.84 its three GEMMs, of which 0.4 for 256 rows of
# products, 0.3 the Copy, the product and SiLU), so a chunk pays for the experts it uses, not for
# its rows: measured against every expert on every row (a layer of a 1024-row chunk 117 ms, of a
# 256-row one 81 ms; docs/design/amd-llm.md, with what was tried on a slot and not taken). More
# slots a command hold more dequantized weights together (2 x 7.3 MB a slot) and leave more of
# the last run's slots unused.
SLOT_ROWS = 256
GATHER_SLOTS = 4
GATHER_VALUES = [f"mg{j}" for j in range(GATHER_SLOTS)]


def bias16(bias) -> list:
    """The expert bias as the bf16 values the decode step's routing reads."""
    return [float(v) for v in np.asarray(bias, np.float32).astype(bfloat16).astype(np.float32)]


@functools.cache
def dequant_at(glu: bool):
    """iron_q4's QDequant over one expert of a layer's table, the expert a per-call byte offset
    (``at``): the expert's blocks dequantized to the (N, K) bf16 weight a slot's GEMM takes. With ``glu`` the table is the experts' gu_tables and ``parity`` picks
    the gate's (0) or the up's (1) column blocks (as iron_q4's glu_operators' select).

    Two cores a column, each one half (32 out-features) of the column's column blocks: a column
    block's pair of blocks is split in the memory tile and the halves' rows joined there. The
    same bits as QDequant's one core (compared on a layer's tables); 0.24 ms a table against 0.30
    (16 in a row). It is bound by what it moves (2.3 MB in, 7.3 MB of bf16 out): a stream out
    for each core gave no more."""
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import In, ObjectFifo, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call

    import iron_q4
    from iron.common import Built
    from iron_q4 import CB, K_TILE

    _, base = iron_q4.operators()
    HALF = CB // 2 * K_TILE  # a core's part of the output's object: 32 out-features of 256 in-features

    def build(self) -> Built:
        if self.fmt != "q4":
            raise ValueError(f"dequant_at: {self.fmt}, not q4")
        n, B = self.num_aie_columns, self.block_bytes
        cbs, kbs = self.N // CB // n, self.K // K_TILE
        blk_t = np.ndarray[(B,), np.dtype[np.uint8]]
        half_t = np.ndarray[(HALF,), np.dtype[bfloat16]]
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        # q4_dequant writing its first half: the output it is given is a half's object
        deq = ExternalFunction("q4_dequant", source_file=str(here / "q4_mv.cc"), arg_types=[blk_t, half_t, np.int32],
                               include_dirs=[str(kdir / "flm_gemma4"), str(kdir), config.cxx_header_path()],
                               compile_flags=[f"-DQ4_K={self.K}"], object_file_name=f"q4_dequant_half_{self.K}.o")
        w_f = [ObjectFifo(self.W.obj_type, depth=2) for _ in range(n)]
        o_f = [ObjectFifo(self.w.obj_type, depth=1) for _ in range(n)]
        w_c = [f.cons().split([0, B], obj_types=[blk_t, blk_t], tile=AnyMemTile) for f in w_f]
        o_c = [f.prod().join([0, HALF], obj_types=[half_t, half_t], depths=[1, 1], tile=AnyMemTile) for f in o_f]

        def core(w_f, o_f, deq):
            for _ in range_(cbs * kbs):
                o = o_f.acquire(1)
                w = w_f.acquire(1)
                deq(w, o, 0)
                w_f.release(1)
                o_f.release(1)

        workers = [Worker(core, [w_c[i][j].cons(), o_c[i][j].prod(), deq]) for i in range(n) for j in range(2)]
        self.W.bind([f.prod() for f in w_f])
        self.w.bind([f.cons() for f in o_f])
        return Built(workers, [])

    def expert_bytes(self) -> int:
        return (2 if glu else 1) * self.blocks * self.block_bytes

    def sequence(self, rt):
        n, B, N, K = self.num_aie_columns, self.block_bytes, self.N, self.K
        rows, total = N // n, self.trows * B
        at = self.at if self.at.per_call else None
        drains = []
        for lane in range(n):
            # the lane's column blocks, 256 in-features at a time, 64 rows of 256 each (QDequant's)
            tap = TAP((N, K), lane * rows * K, [rows // CB, K // K_TILE, CB, K_TILE], [CB * K, K_TILE, K, 1])
            drains.append(self.w.drain(tap, lane=lane, wait=True, managed=False))
        cb_bytes = 2 * (K // K_TILE) * B
        cbs = N // CB // n
        c = iron_q4._cb_chunk(cb_bytes)
        for lane in range(n):
            if glu:  # every other column block of the expert's gu_table
                tap = TAP((total,), (2 * lane * cbs + self.parity) * cb_bytes, [cbs, cb_bytes // c, c],
                          [2 * cb_bytes, c, 1])
            else:
                tap = TAP((total,), lane * cbs * cb_bytes, [cbs, cb_bytes // c, c], [cb_bytes, c, 1])
            self.W.fill(tap, lane=lane, offset_parameter=at, managed=False)
        for d in drains:
            d.await_()

    def reference(self, W, *, at=0):
        eb = expert_bytes(self)
        flat = np.asarray(W, np.uint8).reshape(-1)[int(at) : int(at) + eb]
        if not glu:
            return iron_q4.dequantize(flat, self.N, self.K).astype(bfloat16)
        t = iron_q4.dequantize(flat, 2 * self.N, self.K).reshape(self.N // CB, 2, CB, self.K)
        return t[:, self.parity].reshape(self.N, self.K).astype(bfloat16)

    body = dict(
        trows=param(array=True),  # blocks in the table
        at=per_call(derive=lambda op: 0),  # bytes: the expert's place in the table
        build=build, sequence=sequence, reference=reference, expert_bytes=expert_bytes,
        __annotations__={"trows": int},
        __doc__=dequant_at.__doc__,
    )
    if glu:
        body["parity"] = param(default=0, array=True)
        body["__annotations__"]["parity"] = int
    # an object a pair of blocks: the two halves of a column block's 256 in-features, a core each
    body["W"] = In(body["trows"], base.block_bytes, dtype=np.uint8, obj_shape=(2, base.block_bytes),
                   per=(base.num_aie_columns,))
    return type("QDequantGluAt" if glu else "QDequantAt", (base,), body)
