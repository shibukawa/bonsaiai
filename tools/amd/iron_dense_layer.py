"""Dense decoder resident decode step (DenseStep) for Qwen3, Qwen2, and PLaMo 3.

Decode runs every operator of a dense RMSNorm + GQA/RoPE + SwiGLU layer (+ lm_head)
as phases of one core program on 8 columns x 4 core rows, so the array is configured
once per token (`unexpanded_loads`, `bonsaiai_no_step_barrier = True`):

  PH_QKV  (1): [optional SandwichAdd] + RMSNorm + Q/K/V proj (+ bias) -> y_qkv, y_r1
  PH_ATT  (2): [active KV cols] optional Q/K RMSNorm + RoPE + KV write + GQA -> KV, y_att
  PH_OUT  (4): o_proj -> y_mix
  PH_GATE (8): [optional SandwichAdd] + RMSNorm + gate_proj -> y_gate, y_r2
  PH_UP  (16): up_proj * SiLU(y_gate) -> y_act (reuses st->x / st->sums from PH_GATE)
  PH_DOWN(32): down_proj -> y_out (auto-chunks K > 4096 into K_DOWN_PART0/PART/DOWN)
  PH_H   (64): [optional SandwichAdd] + final RMSNorm + lm_head -> yh

Reads standard `iron_q4.q_param` `(N // 64, K // 256, 2, B)` buffers directly (`q4`,
`q6`, `q8`) with zero prompt/decode weight duplication.

Unit check:
  python tools/amd/iron_dense_layer.py check /tmp/dense-chk --fmt q8
  go run ./tools/amd/elfconfigs /tmp/dense-chk/*.elf
  go run ./tools/amd/irongraph -runs 5 /tmp/dense-chk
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
MT, Y_MT, KT = 32, 16, 256
CB_Y = CORES * Y_MT  # 64 bf16 per column emit
XO = 4096  # x object bf16 elements (8192 bytes)
TOK = 32  # KV tokens per K or V x-object (32 * 128 = 4096 bf16)

FMT_CODE = {"q4": 4, "q6": 6, "q8": 8}
FMT_BYTES = {"q4": 5120, "q6": 6656, "q8": 8704}

PH_QKV, PH_ATT, PH_OUT, PH_GLU, PH_DOWN, PH_H = 1, 2, 4, 8, 16, 32
K_QKV, K_ATT, K_OUT, K_GLU, K_DOWN, K_H, K_DOWN_PART0, K_DOWN_PART = 1, 2, 3, 4, 6, 7, 8, 9


def _dn_segments(inter: int, cut: int) -> list[tuple[int, int, int]]:
    """Return [(piece_idx, k_off_in_piece, k_len), ...] for down_proj chunks <= XO."""
    bounds = [cut, inter] if cut > 0 else [inter]
    segs, prev = [], 0
    for pidx, b in enumerate(bounds):
        off = 0
        rem = b - prev
        while rem > 0:
            take = min(XO, rem)
            segs.append((pidx, off, take))
            off += take
            rem -= take
        prev = b
    return segs


def kinds_of(phases: int, inter: int, cut: int = 0) -> list[int]:
    out = []
    if phases & PH_QKV:
        out.append(K_QKV)
    if phases & PH_ATT:
        out.append(K_ATT)
    if phases & PH_OUT:
        out.append(K_OUT)
    if phases & PH_GLU:
        out.append(K_GLU)
    if phases & PH_DOWN:
        segs = _dn_segments(inter, cut)
        for c in range(len(segs) - 1):
            out.append(K_DOWN_PART0 if c == 0 else K_DOWN_PART)
        out.append(K_DOWN)
    if phases & PH_H:
        out.append(K_H)
    return out


def unexpanded_loads() -> None:
    """Keep IRON's full ELFs unexpanded when DenseStep designs are present."""
    from iron.common.image import compose

    if getattr(compose.Composition, "_bonsaiai_dense_unexpanded", False):
        return
    init = compose.Composition.__init__

    def unexpanded(self, seq):
        init(self, seq)
        if any(type(d.op).__name__ == "DenseStep" for d in self.designs.values()):
            self.expands = False

    compose.Composition.__init__ = unexpanded
    compose.Composition._bonsaiai_dense_unexpanded = True


@functools.cache
def dense_step_operator(
    h: int,
    inter: int,
    ah: int,
    g: int,
    d: int,
    vocab_pad: int,
    attn_fmt: str = "q8",
    mlp_fmt: str = "q8",
    head_fmt: str = "q8",
    head_norms: bool = True,
    qkv_bias: bool = False,
    sandwich: bool = False,
    win: int = 0,
    cut: int = 0,
    max_seq: int = 2048,
):
    import aie.dialects.index as index
    from aie.dialects.aie import T
    from aie.helpers.taplib import TensorAccessPattern as TAP
    from aie.iron import Buffer, In, InOut, ObjectFifo, Out, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import AnyMemTile, Tile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param, per_call, tunable, widths

    from iron.common import Built, Operator, Rtp

    ac, mc, hc = FMT_CODE[attn_fmt], FMT_CODE[mlp_fmt], FMT_CODE[head_fmt]
    ab, mb, hb = FMT_BYTES[attn_fmt], FMT_BYTES[mlp_fmt], FMT_BYTES[head_fmt]
    block_bytes = max(ab, mb, hb)
    h_pad = -(-h // KT) * KT
    att_in = ah * d
    att_in_pad = -(-att_in // KT) * KT
    inter_pad = -(-inter // KT) * KT
    x_cap = max(XO, h_pad, att_in_pad)
    cb_q = att_in // 64 // COLS
    cb_kv = (g * d) // 64 // COLS
    cb_qkv = cb_q + 2 * cb_kv
    cb_inter = inter // 64 // COLS
    cb_h = h // 64 // COLS
    houts = vocab_pad // 64 // COLS
    q_per_kv = ah // g
    q_chunks = 1 if q_per_kv == 2 else -(-q_per_kv // 4)
    att_emits = 4 if q_per_kv == 2 else (8 * q_chunks)
    yatt_per_g = (2 * d) if q_per_kv == 2 else (q_chunks * 4 * d)
    yatt_tot = g * yatt_per_g
    need_sums = 1 if 4 in (ac, mc, hc) else 0

    # Conservative state size in float32 elements (matches dense_state layout).
    max_kv_chunks = -(-max_seq // TOK)
    st_bytes = (
        128
        + x_cap * 2
        + cb_h * 32
        + (x_cap // 16 if need_sums else 64)
        + (cb_qkv * 32 + 64 if qkv_bias else 0)
        + max(64, cb_h * 128, q_chunks * (d * 6 + max_kv_chunks * TOK * 2) + 2 * d * 2 + 128)
        + 256
    )
    st_floats = -(-st_bytes // 64) * 16

    blk_t = np.ndarray[(block_bytes,), np.dtype[np.uint8]]
    half_t = np.ndarray[(Y_MT,), np.dtype[bfloat16]]
    x_t = np.ndarray[(XO,), np.dtype[bfloat16]]
    st_t = np.ndarray[(st_floats,), np.dtype[np.float32]]
    cnt_t = np.ndarray[(15,), np.dtype[np.int32]]
    peer_t = np.ndarray[(MT,), np.dtype[np.float32]]

    def kernels(eps: float, lane: int, has_att: bool):
        kdir = Path(config.aie_kernels_dir())
        here = Path(__file__).resolve().parent / "kernels"
        cols_per_kv = COLS // g
        att = has_att and ((lane % cols_per_kv) == 0)
        tag = "att" if att else "base"
        flags = [
            f"-DD_H={h}",
            f"-DD_INTER={inter}",
            f"-DD_AH={ah}",
            f"-DD_G={g}",
            f"-DD_D={d}",
            f"-DD_WIN={win}",
            f"-DD_EPS={float(eps)!r}f",
            f"-DD_ATTN_FMT={ac}",
            f"-DD_MLP_FMT={mc}",
            f"-DD_HEAD_FMT={hc}",
            f"-DD_BLOCK_BYTES={block_bytes}",
            f"-DD_HEAD_NORMS={1 if head_norms else 0}",
            f"-DD_QKV_BIAS={1 if qkv_bias else 0}",
            f"-DD_SANDWICH={1 if sandwich else 0}",
            f"-DD_HOUTS={houts}",
            f"-DD_CUT={cut}",
            f"-DD_MAX_SEQ={max_seq}",
            f"-DD_TAG={tag}",
            f"-DD_ATT={1 if att else 0}",
        ]
        sig = f"h{h}_i{inter}_c{cut}_m{max_seq}_a{ah}_g{g}_f{ac}{mc}{hc}_n{int(head_norms)}b{int(qkv_bias)}s{int(sandwich)}w{win}_{tag}_{abs(hash(float(eps))) % 10**8}"
        common = dict(
            source_file=str(here / "dense_layer.cc"),
            include_dirs=[str(here), str(kdir / "flm_gemma4"), str(kdir), config.cxx_header_path()],
            compile_flags=flags,
            object_file_name=f"dense_layer_{sig}.o",
        )
        f = lambda name, args: ExternalFunction(f"{tag}_{name}", arg_types=args, **common)  # noqa: E731
        i32 = np.int32
        return [
            f("dense_plan", [cnt_t, i32, i32, i32, i32, i32]),
            f("dense_pre", [x_t, st_t, cnt_t, i32]),
            f("dense_begin", [x_t, st_t, cnt_t]),
            f("dense_block", [blk_t, x_t, st_t, cnt_t, i32, i32]),
            f("dense_emit", [st_t, x_t, cnt_t, i32, i32, half_t]),
            f("dense_xblock", [x_t, st_t, cnt_t, i32]),
            f("dense_tail", [st_t, cnt_t, i32, half_t]),
            f("dense_peer_tx", [st_t, cnt_t, i32, peer_t]),
            f("dense_peer_rx", [st_t, cnt_t, i32, peer_t]),
        ]

    def bound(op, name):
        v = op.value(name)
        return v if v.per_call else None

    QKV_TOT = att_in + 2 * g * d
    QKV_BLOCKS = (QKV_TOT // MT) * (h_pad // KT)
    O_BLOCKS = (h // MT) * (att_in_pad // KT)
    GU_BLOCKS = (2 * inter // MT) * (h_pad // KT)
    DN0_K = cut if cut > 0 else inter
    DN1_K = (inter - cut) if cut > 0 else inter
    DN0_BLOCKS = (h // MT) * (-(-DN0_K // KT))
    DN1_BLOCKS = (h // MT) * (-(-DN1_K // KT))
    H_BLOCKS = (vocab_pad // MT) * (h_pad // KT)

    class DenseStep(Operator):
        aiecc_flags: ClassVar[tuple[str, ...]] = ("--reclaim-runtime-bds",)

        kvn: int = param()
        has_att: bool = param(default=True, array=True)
        angn: int = param(default=d, array=True)
        eps: float = param(default=1e-6, array=True)
        phases: int = param(default=PH_QKV | PH_ATT | PH_OUT | PH_GLU | PH_DOWN, array=True)
        embed_only: bool = param(default=False, array=True)
        sliding: bool = param(default=False, array=True)
        num_aie_columns: int = tunable(domain=widths)

        # Weights
        Wqkv = In(QKV_BLOCKS, ab, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))
        Wo = In(O_BLOCKS, ab, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))
        Wgu = In(GU_BLOCKS, mb, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))
        Wdn0 = In(DN0_BLOCKS, mb, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))
        Wdn1 = In(DN1_BLOCKS, mb, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))
        Wh = In(H_BLOCKS, hb, dtype=np.uint8, obj_shape=(CORES, block_bytes), per=(num_aie_columns,))

        # Inputs / Norms / Biases / Tables
        h_in = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        r_in = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpost_att = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpre_att = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpost_mlp = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpre_mlp = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpost_h = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wpre_h = In(h, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        qkv_bias_in = In(QKV_TOT, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wqn = In(d, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        wkn = In(d, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)
        ang = In(angn, obj_shape=(XO,), per=(num_aie_columns,), replicate=True)

        # Persistent KV Cache (separate keys & values matching iron.lm.KVCache)
        K_cache = InOut(kvn, obj_shape=(CB_Y,), per=(num_aie_columns,))
        V_cache = InOut(kvn, obj_shape=(CB_Y,), per=(num_aie_columns,))

        # Inter-phase / Output buffers
        y_qkv = Out(QKV_TOT, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_r1 = Out(h, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_att = Out(yatt_tot, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_mix = Out(h, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_r2 = Out(h, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_act = Out(inter, obj_shape=(CB_Y,), per=(num_aie_columns,))
        y_out = Out(h, obj_shape=(CB_Y,), per=(num_aie_columns,))
        yh = Out(vocab_pad, obj_shape=(CB_Y,), per=(num_aie_columns,))

        # Per-call parameters
        kw = per_call(derive=lambda op: 0)
        apos = per_call(derive=lambda op: 0)
        kfirst_slide = per_call(derive=lambda op: 0)
        nkv_full_1 = per_call(derive=lambda op: 0)
        nkv_slide_1 = per_call(derive=lambda op: 0)
        ntok = per_call(derive=lambda op: 0)
        n_ph = per_call(derive=lambda op: len(kinds_of(op.phases, inter, cut)))
        kinds0 = per_call(derive=lambda op: sum(k << (4 * i) for i, k in enumerate(kinds_of(op.phases, inter, cut)[:8])))
        kinds1 = per_call(derive=lambda op: sum(k << (4 * i) for i, k in enumerate(kinds_of(op.phases, inter, cut)[8:16])))
        ph_flags = per_call(derive=lambda op: (1 if op.embed_only else 0) | (2 if op.sliding else 0))

        def resolve(self, dev):
            return self.replace(num_aie_columns=COLS)

        def build(self) -> Built:
            n = self.num_aie_columns
            w_l3 = [ObjectFifo(self.Wqkv.obj_type, depth=2) for _ in range(n)]
            w_l1 = [f.cons().split([block_bytes * c for c in range(CORES)], obj_types=[blk_t] * CORES, depths=[2] * CORES, tile=Tile(i, 1)) for i, f in enumerate(w_l3)]
            x_l3 = [ObjectFifo(x_t, depth=1) for _ in range(n)]
            x_l1 = [f.cons().forward(obj_type=x_t, tile=Tile(i, 1)) for i, f in enumerate(x_l3)]
            y_l3 = [ObjectFifo(self.y_out.obj_type, depth=2) for _ in range(n)]
            y_l1 = [f.prod().join([Y_MT * c for c in range(CORES)], obj_types=[half_t] * CORES, depths=[1] * CORES, tile=Tile(i, 1)) for i, f in enumerate(y_l3)]

            def i32(v):
                return index.casts(T.i32(), v)

            def core(w_f, x_f, y_f, tx_f, rx_f, rtp, st, cnt, plan, pre, begin, block, emit, xblock, tail, peer_tx, peer_rx):
                words = rtp.read()
                for ph in range_(words[self.n_ph]):
                    plan(cnt, i32(ph), words[self.kinds0], words[self.kinds1], words[self.ntok], words[self.ph_flags])
                    for p in range_(cnt[12]):
                        xp = x_f.acquire(1)
                        pre(xp, st, cnt, i32(p))
                        x_f.release(1)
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

            workers, rtps = [], []
            for l in range(n):
                fns = kernels(self.eps, l, self.has_att)
                pairs = [(ObjectFifo(peer_t, depth=1), ObjectFifo(peer_t, depth=1)) for _ in range(2)]
                for c in range(CORES):
                    p, odd = c % 2, c >= 2
                    e2o, o2e = pairs[p]
                    tx_f = (o2e if odd else e2o).prod()
                    rx_f = (e2o if odd else o2e).cons()
                    t = Tile(l, 2 + 2 * p + (1 if odd else 0))
                    st = Buffer(st_t)
                    cnt = Buffer(initial_value=np.array([0] * 6 + [l, c] + [0] * 7, dtype=np.int32))
                    rtp = Rtp([self.n_ph, self.kinds0, self.kinds1, self.ntok, self.ph_flags])
                    rtps.append(rtp)
                    workers.append(
                        Worker(
                            core,
                            [w_l1[l][c].cons(), x_l1[l].cons(), y_l1[l][c].prod(), tx_f, rx_f, rtp, st, cnt, *fns],
                            tile=t,
                        )
                    )
            for name in ("Wqkv", "Wo", "Wgu", "Wdn0", "Wdn1", "Wh"):
                getattr(self, name).bind([f.prod(tile=Tile(i, 0)) for i, f in enumerate(w_l3)])
            for name in ("h_in", "r_in", "wpost_att", "wpre_att", "wpost_mlp", "wpre_mlp", "wpost_h", "wpre_h", "qkv_bias_in", "wqn", "wkn", "ang"):
                getattr(self, name).bind([f.prod(tile=Tile(i, 0)) for i, f in enumerate(x_l3)])
            for name in ("K_cache", "V_cache", "y_qkv", "y_r1", "y_att", "y_mix", "y_r2", "y_act", "y_out", "yh"):
                getattr(self, name).bind([f.cons(tile=Tile(i, 0)) for i, f in enumerate(y_l3)])
            return Built(workers, rtps)

        def _await_waves(self, waves, fn, depth: int = 2):
            waves.append(fn())
            if len(waves) >= depth:
                for t in waves.pop(0):
                    t.await_()

        def _flush_waves(self, waves):
            while waves:
                for t in waves.pop(0):
                    t.await_()

        def _fill_q_contig(self, op, N: int, K: int, fmt_bytes: int, k_off: int = 0, k_len: int | None = None,
                           cb_off: int = 0, total_cbs: int | None = None):
            cb_tot = N // 64
            kb_tot = -(-K // KT)
            k_take = 2 * (kb_tot if k_len is None else (k_len // KT))
            per = 2 * kb_tot
            cbs = cb_tot // COLS
            total = (cb_tot if total_cbs is None else total_cbs) * per * fmt_bytes
            half = block_bytes // 2
            pad_tail = block_bytes - fmt_bytes
            if pad_tail == 0:
                w_lanes = [
                    op.fill(TAP((total,), ((cb_off + l * cbs) * per + k_off * 2) * fmt_bytes, [cbs, k_take, 2, half], [per * fmt_bytes, fmt_bytes, half, 1]), lane=l, wait=True, managed=False)
                    for l in range(COLS)
                ]
                for f in w_lanes:
                    f.await_()
            else:
                w_lanes = [
                    op.fill(TAP((total,), ((cb_off + l * cbs) * per + k_off * 2) * fmt_bytes, [cbs, k_take, 2, half], [per * fmt_bytes, fmt_bytes, half, 1]), lane=l, wait=True, managed=False)
                    for l in range(COLS - 1)
                ]
                first7 = (cb_off + (COLS - 1) * cbs) * per + k_off * 2
                blocks7 = cbs * k_take - 1
                whole7, rest7 = divmod(blocks7, k_take)
                if whole7:
                    w_lanes.append(op.fill(TAP((total,), first7 * fmt_bytes, [whole7, k_take, 2, half], [per * fmt_bytes, fmt_bytes, half, 1]), lane=COLS - 1, wait=True, managed=False))
                if rest7:
                    w_lanes.append(op.fill(TAP((total,), (first7 + whole7 * per) * fmt_bytes, [rest7, 2, half], [fmt_bytes, half, 1]), lane=COLS - 1, wait=True, managed=False))
                for f in w_lanes:
                    f.await_()
                last_blk = (cb_off + (COLS - 1) * cbs) * per + (cbs - 1) * per + k_off * 2 + (k_take - 1)
                f_a = op.fill(TAP((total,), last_blk * fmt_bytes, [2, fmt_bytes // 2], [fmt_bytes // 2, 1]), lane=COLS - 1, wait=True, managed=False)
                f_b = op.fill(TAP((total,), 0, [pad_tail], [1]), lane=COLS - 1, wait=True, managed=False)
                f_a.await_()
                f_b.await_()

        def _fill_x_obj(self, waves, src, n: int):
            for off in range(0, n, XO):
                take = min(XO, n - off)
                self._await_waves(waves, lambda off=off, take=take: [self.h_in.fill(TAP((n,), off, [take], [1]), lane=l, source=src, wait=True, managed=False) for l in range(COLS)])
                if take < XO:
                    pad = XO - take
                    self._await_waves(waves, lambda pad=pad: [self.h_in.fill(TAP((n,), 0, [pad // 64, 64], [0, 1]), lane=l, source=src, wait=True, managed=False) for l in range(COLS)])

        def _pre_norm_fills(self, h_src, r_src, wpost_op, wpre_op, embed_only=False, extra_op=None):
            waves = []
            if embed_only:
                self._fill_x_obj(waves, r_src, h)
                self._fill_x_obj(waves, wpre_op, h)
            elif sandwich:
                self._fill_x_obj(waves, h_src, h)
                self._fill_x_obj(waves, wpost_op, h)
                self._fill_x_obj(waves, r_src, h)
                self._fill_x_obj(waves, wpre_op, h)
            else:
                self._fill_x_obj(waves, h_src, h)
                self._fill_x_obj(waves, r_src, h)
                self._fill_x_obj(waves, wpre_op, h)
            if extra_op is not None:
                self._fill_x_obj(waves, extra_op, QKV_TOT)
            self._flush_waves(waves)

        def _qkv(self):
            q_len = att_in
            kv_len = g * d
            drains = [self.y_qkv.drain(TAP((QKV_TOT,), l * (q_len // COLS), [cb_q, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            drains += [self.y_qkv.drain(TAP((QKV_TOT,), q_len + l * (kv_len // COLS), [cb_kv, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            drains += [self.y_qkv.drain(TAP((QKV_TOT,), q_len + kv_len + l * (kv_len // COLS), [cb_kv, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            drains += [self.y_r1.drain(TAP((h,), l * (h // COLS), [cb_h, 4, 16], [64, 16, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            self._pre_norm_fills(self.h_in, self.r_in, self.wpost_att, self.wpre_att, embed_only=self.embed_only, extra_op=(self.qkv_bias_in if qkv_bias else None))
            # Dummy x for begin()
            waves = []
            self._fill_x_obj(waves, self.r_in, h)
            self._flush_waves(waves)
            self._fill_q_contig(self.Wqkv, att_in, h_pad, ab, cb_off=0, total_cbs=QKV_TOT // 64)
            self._fill_q_contig(self.Wqkv, kv_len, h_pad, ab, cb_off=cb_q * COLS, total_cbs=QKV_TOT // 64)
            self._fill_q_contig(self.Wqkv, kv_len, h_pad, ab, cb_off=(cb_q + cb_kv) * COLS, total_cbs=QKV_TOT // 64)
            for dd in drains:
                dd.await_()

        def _att(self):
            kw, apos = bound(self, "kw"), bound(self, "apos")
            cols_per_kv = COLS // g
            active_lanes = list(range(0, COLS, cols_per_kv))
            kv_drains = []
            for l in active_lanes:
                gi = l // cols_per_kv
                kv_drains.append(self.K_cache.drain(TAP((self.kvn,), gi * d, [2, 4, 16], [16, 32, 1]), lane=l, offset_parameter=kw, wait=True, managed=False))
                kv_drains.append(self.V_cache.drain(TAP((self.kvn,), gi * d, [2, 4, 16], [16, 32, 1]), lane=l, offset_parameter=kw, wait=True, managed=False))

            qkv_src = self.y_qkv
            xwaves = []
            self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((QKV_TOT,), (l // cols_per_kv) * q_per_kv * d, [q_per_kv * d], [1]), lane=l, source=qkv_src, wait=True, managed=False) for l in active_lanes])
            self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((QKV_TOT,), att_in + (l // cols_per_kv) * d, [2, d], [g * d, 1]), lane=l, source=qkv_src, wait=True, managed=False) for l in active_lanes])
            if head_norms:
                self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((d,), 0, [d], [1]), lane=l, source=self.wqn, wait=True, managed=False) for l in active_lanes])
                self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((d,), 0, [d], [1]), lane=l, source=self.wkn, wait=True, managed=False) for l in active_lanes])
            self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((self.angn,), 0, [d], [1]), lane=l, source=self.ang, offset_parameter=apos, wait=True, managed=False) for l in active_lanes])
            pad_att = XO - (q_per_kv * d + 2 * d + (2 * d if head_norms else 0) + d)
            if pad_att > 0:
                self._await_waves(xwaves, lambda: [self.h_in.fill(TAP((h,), 0, [pad_att // 64, 64], [0, 1]), lane=l, source=self.h_in, wait=True, managed=False) for l in active_lanes])
            self._flush_waves(xwaves)
            for f in kv_drains:
                f.await_()

            att_drains = []
            for l in active_lanes:
                gi = l // cols_per_kv
                if q_per_kv == 2:
                    att_drains.append(self.y_att.drain(TAP((yatt_tot,), gi * yatt_per_g, [4, 2, 2, 16], [16, d, 64, 1]), lane=l, wait=True, managed=False))
                else:
                    att_drains.append(self.y_att.drain(TAP((yatt_tot,), gi * yatt_per_g, [q_chunks, 8, 4, 16], [4 * d, 16, d, 1]), lane=l, wait=True, managed=False))

            row = g * d
            if self.sliding and win > 0:
                first = bound(self, "kfirst_slide")
                rep = bound(self, "nkv_slide_1")
                nblocks = (win + TOK - 1) // TOK
                kfs = [self.h_in.fill(TAP((self.kvn,), (l // cols_per_kv) * d, [nblocks, TOK, 2, d // 2], [TOK * row, row, d // 2, 1]), lane=l, source=self.K_cache, offset_parameter=first, repeat_parameter=rep, wait=True, managed=False) for l in active_lanes]
                for f in kfs:
                    f.await_()
                vfs = [self.h_in.fill(TAP((self.kvn,), (l // cols_per_kv) * d, [nblocks, TOK, 2, d // 2], [TOK * row, row, d // 2, 1]), lane=l, source=self.V_cache, offset_parameter=first, repeat_parameter=rep, wait=True, managed=False) for l in active_lanes]
            else:
                max_chunks = max(1, (self.kvn // row) // TOK)
                rep = bound(self, "nkv_full_1")
                kfs = [self.h_in.fill(TAP((self.kvn,), (l // cols_per_kv) * d, [max_chunks, TOK, 2, d // 2], [TOK * row, row, d // 2, 1]), lane=l, source=self.K_cache, repeat_parameter=rep, wait=True, managed=False) for l in active_lanes]
                for f in kfs:
                    f.await_()
                vfs = [self.h_in.fill(TAP((self.kvn,), (l // cols_per_kv) * d, [max_chunks, TOK, 2, d // 2], [TOK * row, row, d // 2, 1]), lane=l, source=self.V_cache, repeat_parameter=rep, wait=True, managed=False) for l in active_lanes]
            for f in (*vfs, *att_drains):
                f.await_()

        def _out(self):
            drains = [self.y_mix.drain(TAP((h,), l * (h // COLS), [cb_h, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            waves = []
            if q_per_kv == 2 or q_per_kv % 4 == 0:
                self._await_waves(waves, lambda: [self.h_in.fill(TAP((yatt_tot,), 0, [yatt_tot], [1]), lane=l, source=self.y_att, wait=True, managed=False) for l in range(COLS)])
            else:
                self._await_waves(waves, lambda: [self.h_in.fill(TAP((yatt_tot,), 0, [g, q_per_kv * d], [yatt_per_g, 1]), lane=l, source=self.y_att, wait=True, managed=False) for l in range(COLS)])
            pad_o = XO - att_in
            if pad_o > 0:
                self._await_waves(waves, lambda: [self.h_in.fill(TAP((h,), 0, [pad_o // 64, 64], [0, 1]), lane=l, source=self.h_in, wait=True, managed=False) for l in range(COLS)])
            self._flush_waves(waves)
            self._fill_q_contig(self.Wo, h, att_in_pad, ab)
            for dd in drains:
                dd.await_()

        def _glu(self):
            drains = [self.y_act.drain(TAP((inter,), l * (inter // COLS), [cb_inter, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            drains += [self.y_r2.drain(TAP((h,), l * (h // COLS), [cb_h, 4, 16], [64, 16, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            r_src = self.y_r1 if (self.phases & PH_QKV) else self.r_in
            h_src = self.y_mix if (self.phases & PH_OUT) else self.h_in
            self._pre_norm_fills(h_src, r_src, self.wpost_mlp, self.wpre_mlp)
            waves = []
            self._fill_x_obj(waves, r_src, h)
            self._flush_waves(waves)
            self._fill_q_contig(self.Wgu, 2 * inter, h_pad, mb)
            for dd in drains:
                dd.await_()

        def _down(self):
            segs = _dn_segments(inter, cut)
            g_off = 0
            for ch, (pidx, k_off_p, take) in enumerate(segs):
                drains = []
                if ch == len(segs) - 1:
                    drains = [self.y_out.drain(TAP((h,), l * (h // COLS), [cb_h, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
                waves = []
                self._await_waves(waves, lambda g_off=g_off, take=take: [self.h_in.fill(TAP((inter,), g_off, [take], [1]), lane=l, source=self.y_act, wait=True, managed=False) for l in range(COLS)])
                if take < XO:
                    pad_d = XO - take
                    self._await_waves(waves, lambda pad_d=pad_d: [self.h_in.fill(TAP((h,), 0, [pad_d // 64, 64], [0, 1]), lane=l, source=self.h_in, wait=True, managed=False) for l in range(COLS)])
                self._flush_waves(waves)
                wdn_op = self.Wdn0 if pidx == 0 else self.Wdn1
                piece_k = DN0_K if pidx == 0 else DN1_K
                k_len = -(-take // KT) * KT
                self._fill_q_contig(wdn_op, h, piece_k, mb, k_off=k_off_p // KT, k_len=k_len)
                g_off += take
                for dd in drains:
                    dd.await_()

        def _head(self):
            drains = [self.yh.drain(TAP((vocab_pad,), l * houts * 64, [houts, 2, 2, 16], [64, 16, 32, 1]), lane=l, wait=True, managed=False) for l in range(COLS)]
            r_src = self.y_r2 if (self.phases & PH_GLU) else self.r_in
            h_src = self.y_out if (self.phases & PH_DOWN) else self.h_in
            self._pre_norm_fills(h_src, r_src, self.wpost_h, self.wpre_h)
            waves = []
            self._fill_x_obj(waves, r_src, h)
            self._flush_waves(waves)
            self._fill_q_contig(self.Wh, vocab_pad, h_pad, hb)
            for dd in drains:
                dd.await_()

        def sequence(self, rt):
            p = self.phases
            if p & PH_QKV:
                self._qkv()
            if p & PH_ATT:
                self._att()
            if p & PH_OUT:
                self._out()
            if p & PH_GLU:
                self._glu()
            if p & PH_DOWN:
                self._down()
            if p & PH_H:
                self._head()

    return DenseStep


def _rms_norm(x, g, eps: float) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return (x * np.asarray(g, np.float64) / np.sqrt(np.mean(x * x) + eps)).astype(bfloat16).astype(np.float64)


def _two_halves_rope(y: np.ndarray, ang: np.ndarray) -> np.ndarray:
    t = np.asarray(ang, np.float64).reshape(-1)
    c, s = t[0::2], t[1::2]
    h = y.shape[-1] // 2
    x1, x2 = y[..., :h], y[..., h:]
    out = np.empty_like(y)
    out[..., :h] = x1 * c - x2 * s
    out[..., h:] = x1 * s + x2 * c
    return out


def _check(out_dir: str, fmt: str = "q8", qkv_bias: bool = False, head_norms: bool = True, sandwich: bool = False,
           h: int = 1024, inter: int = 3072, ah: int = 16, g: int = 8, vocab_pad: int = 512, position: int = 40, cut: int = 0, phases: int = 0) -> None:
    import iron
    import iron_q4
    from iron_graph import bind_device, export_graph, write_check

    bind_device("npu2", 8)
    unexpanded_loads()
    rng = np.random.default_rng(7)
    d = 128
    eps = 1e-6
    slots = 64
    kvn = slots * g * d
    ang_table = np.zeros((slots, d), dtype=bfloat16)
    for pos in range(slots):
        freqs = pos / (10000.0 ** (np.arange(0, d, 2) / d))
        ang_table[pos, 0::2] = np.cos(freqs).astype(bfloat16)
        ang_table[pos, 1::2] = np.sin(freqs).astype(bfloat16)

    h_in = (rng.standard_normal(h) * 0.4).astype(bfloat16)
    r_in = (rng.standard_normal(h) * 0.4).astype(bfloat16)
    wpost_att = (1.0 + rng.standard_normal(h) * 0.05).astype(bfloat16)
    wpre_att = (1.0 + rng.standard_normal(h) * 0.05).astype(bfloat16)
    wpost_mlp = (1.0 + rng.standard_normal(h) * 0.05).astype(bfloat16)
    wpre_mlp = (1.0 + rng.standard_normal(h) * 0.05).astype(bfloat16)
    wpre_h = (1.0 + rng.standard_normal(h) * 0.05).astype(bfloat16)
    wqn = (1.0 + rng.standard_normal(d) * 0.05).astype(bfloat16)
    wkn = (1.0 + rng.standard_normal(d) * 0.05).astype(bfloat16)

    wq_f = (rng.standard_normal((ah * d, h)) * 0.05).astype(np.float32)
    wk_f = (rng.standard_normal((g * d, h)) * 0.05).astype(np.float32)
    wv_f = (rng.standard_normal((g * d, h)) * 0.05).astype(np.float32)
    wo_f = (rng.standard_normal((h, ah * d)) * 0.05).astype(np.float32)
    wgate_f = (rng.standard_normal((inter, h)) * 0.05).astype(np.float32)
    wup_f = (rng.standard_normal((inter, h)) * 0.05).astype(np.float32)
    wdn_f = (rng.standard_normal((h, inter)) * 0.05).astype(np.float32)
    wh_f = (rng.standard_normal((vocab_pad, h)) * 0.05).astype(np.float32)
    qkv_b = (rng.standard_normal(ah * d + 2 * g * d) * 0.05).astype(bfloat16)

    wqkv_q = iron_q4.quantize_fmt(np.concatenate([wq_f, wk_f, wv_f], axis=0), fmt)
    wo_q = iron_q4.quantize_fmt(wo_f, fmt)
    wgu_q = iron_q4.quantize_fmt(iron_q4.glu_table(wgate_f, wup_f), fmt)
    if cut > 0:
        wdn0_q = iron_q4.quantize_fmt(np.ascontiguousarray(wdn_f[:, :cut]), fmt)
        wdn1_q = iron_q4.quantize_fmt(np.ascontiguousarray(wdn_f[:, cut:]), fmt)
    else:
        wdn0_q = iron_q4.quantize_fmt(wdn_f, fmt)
        wdn1_q = wdn0_q
    wh_q = iron_q4.quantize_fmt(wh_f, fmt)

    kv_init = (rng.standard_normal((slots, 2, g, d)) * 0.2).astype(bfloat16)

    # Reference computation
    x_f = h_in.astype(np.float64)
    r_f = r_in.astype(np.float64)
    if sandwich:
        r1 = _rms_norm(x_f, wpost_att, eps) + r_f
    else:
        r1 = x_f + r_f
    hn1 = _rms_norm(r1, wpre_att, eps)
    qkv_w = iron_q4.dequantize_fmt(wqkv_q, ah * d + 2 * g * d, h, fmt).astype(np.float64)
    qkv_ref = qkv_w @ hn1
    q_ref = qkv_ref[:ah * d]
    k_ref = qkv_ref[ah * d:ah * d + g * d]
    v_ref = qkv_ref[ah * d + g * d:]
    if qkv_bias:
        q_ref += qkv_b[:ah * d].astype(np.float64)
        k_ref += qkv_b[ah * d:ah * d + g * d].astype(np.float64)
        v_ref += qkv_b[ah * d + g * d:].astype(np.float64)
    q_ref = q_ref.reshape(ah, d)
    k_ref = k_ref.reshape(g, d)
    v_ref = v_ref.reshape(g, d)
    ang = ang_table[position].astype(np.float64)
    if head_norms:
        q_ref = np.stack([_two_halves_rope(_rms_norm(q_ref[i], wqn, eps), ang) for i in range(ah)])
        k_ref = np.stack([_two_halves_rope(_rms_norm(k_ref[i], wkn, eps), ang) for i in range(g)])
    else:
        q_ref = _two_halves_rope(q_ref, ang)
        k_ref = _two_halves_rope(k_ref, ang)
    kv_ref = kv_init.copy().astype(np.float64)
    kv_ref[position, 0] = k_ref
    kv_ref[position, 1] = v_ref
    q_per_kv = ah // g
    att_out = np.zeros((ah, d), dtype=np.float64)
    for gi in range(g):
        ks = kv_ref[:position + 1, 0, gi]
        vs = kv_ref[:position + 1, 1, gi]
        for qi in range(q_per_kv):
            qh = q_ref[gi * q_per_kv + qi]
            sc = (ks @ qh) / np.sqrt(d)
            w = np.exp(sc - sc.max())
            w /= w.sum()
            att_out[gi * q_per_kv + qi] = w @ vs
    mix_ref = (iron_q4.dequantize_fmt(wo_q, h, ah * d, fmt).astype(np.float64) @ att_out.reshape(-1)).astype(bfloat16).astype(np.float64)
    if sandwich:
        r2 = _rms_norm(mix_ref, wpost_mlp, eps) + r1
    else:
        r2 = mix_ref + r1
    hn2 = _rms_norm(r2, wpre_mlp, eps)
    gu_w = iron_q4.dequantize_fmt(wgu_q, 2 * inter, h, fmt).astype(np.float64).reshape(inter // 64, 2, 64, h)
    gate_ref = gu_w[:, 0].reshape(inter, h) @ hn2
    up_ref = gu_w[:, 1].reshape(inter, h) @ hn2
    act_ref = (gate_ref / (1.0 + np.exp(-gate_ref))) * up_ref
    if cut > 0:
        dn_w0 = iron_q4.dequantize_fmt(wdn0_q, h, cut, fmt).astype(np.float64)
        dn_w1 = iron_q4.dequantize_fmt(wdn1_q, h, inter - cut, fmt).astype(np.float64)
        out_ref = (dn_w0 @ act_ref[:cut] + dn_w1 @ act_ref[cut:]).astype(bfloat16).astype(np.float64)
    else:
        out_ref = (iron_q4.dequantize_fmt(wdn0_q, h, inter, fmt).astype(np.float64) @ act_ref).astype(bfloat16).astype(np.float64)
    if sandwich:
        r3 = _rms_norm(out_ref, wpost_mlp, eps) + r2
    else:
        r3 = out_ref + r2
    hn3 = _rms_norm(r3, wpre_h, eps)
    logits_ref = iron_q4.dequantize_fmt(wh_q, vocab_pad, h, fmt).astype(np.float64) @ hn3

    Op = dense_step_operator(h, inter, ah, g, d, vocab_pad, fmt, fmt, fmt, head_norms=head_norms, qkv_bias=qkv_bias, sandwich=sandwich, cut=cut)
    phases = phases or (PH_QKV | PH_ATT | PH_OUT | PH_GLU | PH_DOWN | PH_H)

    class TestGraph(iron.Graph):
        def __init__(self):
            self.Wqkv = iron.param(wqkv_q)
            self.Wo = iron.param(wo_q)
            self.Wgu = iron.param(wgu_q)
            self.Wdn0 = iron.param(wdn0_q)
            self.Wdn1 = iron.param(wdn1_q)
            self.Wh = iron.param(wh_q)
            self.wpost_att = iron.param(wpost_att)
            self.wpre_att = iron.param(wpre_att)
            self.wpost_mlp = iron.param(wpost_mlp)
            self.wpre_mlp = iron.param(wpre_mlp)
            self.wpost_h = iron.param(wpost_mlp)
            self.wpre_h = iron.param(wpre_h)
            self.qkv_bias = iron.param(qkv_b)
            self.wqn = iron.param(wqn)
            self.wkn = iron.param(wkn)
            self.ang = iron.param(ang_table.reshape(-1))

        def body(self, h_x, r_x, k_c, v_c, *, pos: iron.Scratchpad[np.int32]):
            ntok = pos + 1
            outs = Op.step(
                self.Wqkv, self.Wo, self.Wgu, self.Wdn0, self.Wdn1, self.Wh,
                h_x, r_x, self.wpost_att, self.wpre_att, self.wpost_mlp, self.wpre_mlp, self.wpost_h, self.wpre_h,
                self.qkv_bias, self.wqn, self.wkn, self.ang,
                k_c, v_c,
                kvn=kvn, angn=slots * d, eps=eps, phases=phases, embed_only=False, sliding=False,
                kw=pos * (g * d),
                apos=pos * d,
                kfirst_slide=iron.clamp(pos - 0, lo=0) * (g * d),
                nkv_full_1=iron.clamp(pos - 1, lo=0) // TOK,
                nkv_slide_1=iron.clamp(pos - 1, lo=0) // TOK,
                ntok=ntok,
            )
            return outs[-1], outs[-2]

        def reference(self, h_x, r_x, k_c, v_c, pos=0):
            return logits_ref.astype(bfloat16), out_ref.astype(bfloat16)

    tg = TestGraph()
    cg = tg.compile(h_x=((h,), bfloat16), r_x=((h,), bfloat16), k_c=((kvn,), bfloat16), v_c=((kvn,), bfloat16))
    m = export_graph(cg, Path(out_dir), "dense_step", {})
    k_buf = np.ascontiguousarray(kv_init[:, 0]).reshape(-1)
    v_buf = np.ascontiguousarray(kv_init[:, 1]).reshape(-1)
    write_check(tg, m, Path(out_dir), {"h_x": h_in, "r_x": r_in, "k_c": k_buf, "v_c": v_buf}, {"pos": position})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out_dir")
    c.add_argument("--fmt", default="q8", choices=["q4", "q6", "q8"])
    c.add_argument("--qkv-bias", action="store_true")
    c.add_argument("--no-head-norms", action="store_true")
    c.add_argument("--sandwich", action="store_true")
    c.add_argument("--h", type=int, default=1024)
    c.add_argument("--inter", type=int, default=3072)
    c.add_argument("--ah", type=int, default=16)
    c.add_argument("--g", type=int, default=8)
    c.add_argument("--vocab-pad", type=int, default=512)
    c.add_argument("--position", type=int, default=40)
    c.add_argument("--cut", type=int, default=0)
    c.add_argument("--phases", type=int, default=0)
    args = p.parse_args()
    _check(
        args.out_dir,
        fmt=args.fmt,
        qkv_bias=args.qkv_bias,
        head_norms=not args.no_head_norms,
        sandwich=args.sandwich,
        h=args.h,
        inter=args.inter,
        ah=args.ah,
        g=args.g,
        vocab_pad=args.vocab_pad,
        position=args.position,
        cut=args.cut,
        phases=args.phases,
    )
