"""2- and 3-bit weights for the experts of a mixture of experts on the NPU (Qwen4-35B-A3B's on 16 and
24 GB machines), the formats of llama.cpp's K quants as internal/lowbit (the Mac's host experts) has
them: each row's 256 values a super block with an fp16 scale d, each 16 of them a sub block with a
4-bit k, each value an odd level times d k (q 0 .. 2^bits - 1, level 2 q - (2^bits - 1): ±1, ±3 of 2
bits, ±1 .. ±7 of 3). 2.31 and 3.31 bits a value where q4nx takes 5.

    PY=~/IRON/ironenv/bin/python
    $PY tools/amd/iron_lowbit.py error CHECKPOINT [--layer 20] [--experts 16]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

SUPER, SUB = 256, 16


def _levels(bits: int) -> np.ndarray:
    top = (1 << bits) - 1
    return (2 * np.arange(1 << bits) - top).astype(np.float32)  # ±1, ±3 ... ±top


def _code(x, s, bits: int):
    """The codes q of x at sub block scales s (broadcast): the nearest odd level."""
    top = (1 << bits) - 1
    safe = np.where(s > 0, s, 1)
    return np.clip(np.rint((x / safe + top) / 2), 0, top).astype(np.uint8)


def _err(x, w, s, bits: int):
    q = _code(x, s, bits)
    lv = (2 * q.astype(np.float32) - ((1 << bits) - 1)) * s
    d = x - lv
    return ((d * d) * w).sum(-1)


CHUNK = 128  # rows quantized at a time: each pass's temporaries in the cache, the chunks over threads


def quantize(w, bits: int, imp=None, d_dtype=np.float16):
    """quantize_rows over chunks of CHUNK rows, in threads (numpy lets go of the GIL; whole
    experts at once are bound by memory bandwidth: 4.0 -> 1.5 s for 16 of 1024 x 2048)."""
    w = np.asarray(w, np.float32)
    N = w.shape[0]
    if N <= CHUNK:
        return quantize_rows(w, bits, imp, d_dtype)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as ex:
        parts = list(ex.map(lambda r: quantize_rows(w[r : r + CHUNK], bits, imp, d_dtype), range(0, N, CHUNK)))
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(3))


def quantize_rows(w, bits: int, imp=None, d_dtype=np.float16):
    """K-quant codes of w (N, K), K a multiple of 256: (q (N, K) uint8, d (N, K / 256) d_dtype, k
    (N, K / 16) uint8). imp (K,) weighs each column's squared error (None: alike); d_dtype the
    scale's type (fp16 as llama.cpp's, bfloat16 as the NPU's blocks)."""
    w = np.asarray(w, np.float32)
    N, K = w.shape
    top = (1 << bits) - 1
    x = w.reshape(N, K // SUB, SUB)
    wt = np.ones((K,), np.float32) if imp is None else np.asarray(imp, np.float32)
    wt = np.broadcast_to(wt.reshape(1, K // SUB, SUB), x.shape)
    amax = np.abs(x).max(-1)  # (N, K/16)
    base = amax / top
    best, bestE = base.copy(), np.full(base.shape, np.inf, np.float32)
    for f in np.linspace(0.55, 1.15, 25, dtype=np.float32):  # the grid around the largest value
        s = base * f
        e = _err(x, wt, s[..., None], bits)
        better = e < bestE
        best, bestE = np.where(better, s, best), np.where(better, e, bestE)
    sb = best.reshape(N, K // SUPER, SUPER // SUB)
    d = (sb.max(-1) / 15).astype(d_dtype).astype(np.float32)  # (N, K/256)
    dd = d[..., None]
    k0 = np.rint(np.where(dd > 0, sb / np.where(dd > 0, dd, 1), 0))
    xs = x.reshape(N, K // SUPER, SUPER // SUB, SUB)
    ws = wt.reshape(xs.shape)
    kbest, kE = np.ones(sb.shape, np.float32), np.full(sb.shape, np.inf, np.float32)
    for delta in range(-2, 3):
        kk = np.clip(k0 + delta, 1, 15)
        e = _err(xs, ws, (dd * kk)[..., None], bits)
        better = e < kE
        kbest, kE = np.where(better, kk, kbest), np.where(better, e, kE)
    s = (dd * kbest)[..., None]
    q = _code(xs, s, bits).reshape(N, K)
    return q, d.astype(d_dtype), kbest.astype(np.uint8).reshape(N, K // SUB)


def dequantize(q, d, k, bits: int) -> np.ndarray:
    N, K = q.shape
    top = (1 << bits) - 1
    s = d.astype(np.float32).reshape(N, K // SUPER, 1, 1) * k.astype(np.float32).reshape(N, K // SUPER, SUPER // SUB, 1)
    lv = 2 * q.astype(np.float32).reshape(N, K // SUPER, SUPER // SUB, SUB) - top
    return (lv * s).reshape(N, K)


# --- the NPU's blocks (kernels/kq_mv.cc) ------------------------------------------------------

MT, KT, PR = 32, 256, 16  # a block's out- and in-features, a strip's out-features
UNITS = KT // 8


def block_bytes(bits: int) -> int:
    return 2 * MT + KT // SUB * MT // 2 + MT * KT * bits // 8  # 2368, 3392


def pack(q, d, k, bits: int) -> np.ndarray:
    """The NPU's blocks of codes q (N, K), scales d (N, K / 256, bf16) and k (N, K / 16), in q4nx's
    block order (iron_q4.pack's): uint8 (blocks, block_bytes(bits))."""
    from ml_dtypes import bfloat16

    q = np.asarray(q, np.uint8)
    N, K = q.shape
    nb, kb = N // MT, K // KT
    dd = np.asarray(d).astype(bfloat16).reshape(nb, MT, kb).transpose(0, 2, 1)  # [nb, kb, m]
    kk = np.asarray(k, np.uint8).reshape(nb, MT, kb, KT // SUB).transpose(0, 2, 3, 1)  # [nb, kb, g, m]
    knib = (kk[..., 0::2] | (kk[..., 1::2] << 4)).astype(np.uint8).reshape(nb, kb, -1)
    # codes [nb, kb, strip, unit, p]: p = kk * 16 + mm, kk the unit's 8 in-features, mm the strip's
    c = q.reshape(nb, MT // PR, PR, kb, UNITS, 8).transpose(0, 3, 1, 4, 5, 2).reshape(nb, kb, MT // PR, UNITS, 128)
    lo = c & 3
    lo = (lo[..., 0:32] | (lo[..., 32:64] << 2) | (lo[..., 64:96] << 4) | (lo[..., 96:128] << 6)).astype(np.uint8)
    parts = [np.ascontiguousarray(dd).view(np.uint8).reshape(nb, kb, -1), knib, lo.reshape(nb, kb, -1)]
    if bits == 3:  # the high bits a 128-bit mask a unit: bit p (byte p / 8, bit p % 8) of code p
        hb = ((c >> 2) & 1).astype(np.uint8)
        hi = np.packbits(hb, axis=-1, bitorder="little")
        parts.append(hi.reshape(nb, kb, -1))
    blocks = np.concatenate(parts, axis=-1)  # [nb, kb, bytes]
    B = block_bytes(bits)
    assert blocks.shape[-1] == B, blocks.shape
    blocks = blocks.reshape(N // (2 * MT), 2, kb, B).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(blocks.reshape(-1, B))


def unpack(blocks, N: int, K: int, bits: int) -> np.ndarray:
    """pack's blocks back to the weight (N, K), float32."""
    from ml_dtypes import bfloat16

    B = block_bytes(bits)
    nb, kb = N // MT, K // KT
    b = np.asarray(blocks, np.uint8).reshape(N // (2 * MT), kb, 2, B).transpose(0, 2, 1, 3).reshape(nb, kb, B)
    o = 0
    d = b[..., o : o + 2 * MT].copy().view(bfloat16).astype(np.float32)  # [nb, kb, m]
    o += 2 * MT
    kn = b[..., o : o + KT // SUB * MT // 2]
    o += KT // SUB * MT // 2
    kk = np.empty((nb, kb, KT // SUB * MT), np.uint8)
    kk[..., 0::2], kk[..., 1::2] = kn & 15, kn >> 4
    kk = kk.reshape(nb, kb, KT // SUB, MT)
    lo = b[..., o : o + MT * KT // 4].reshape(nb, kb, MT // PR, UNITS, 32)
    o += MT * KT // 4
    c = np.concatenate([(lo >> (2 * i)) & 3 for i in range(4)], axis=-1)  # [.., 128]
    if bits == 3:
        hi = b[..., o : o + MT * KT // 8].reshape(nb, kb, MT // PR, UNITS, 16)
        c = c | (np.unpackbits(hi, axis=-1, bitorder="little") << 2)
    # [nb, kb, strip, unit, kk, mm] -> (N, K)
    q = c.reshape(nb, kb, MT // PR, UNITS, 8, PR).transpose(0, 2, 5, 1, 3, 4).reshape(N, K)
    dfull = d.transpose(0, 2, 1).reshape(N, kb)
    kfull = kk.transpose(0, 3, 1, 2).reshape(N, K // SUB)
    return dequantize(q, dfull, kfull, bits)


def quantize_blocks(w, bits: int, imp=None) -> np.ndarray:
    """w (N, K) as the NPU's blocks (iron_q4.quantize_fmt's q2k and q3k)."""
    from ml_dtypes import bfloat16

    q, d, k = quantize(w, bits, imp, d_dtype=bfloat16)
    return pack(q, d, k, bits)


def bits_per_value(bits: int) -> float:
    return bits + 4 / SUB + 16 / SUPER


def _error(a) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
    from ref_qwen4 import Safetensors

    import iron_q4

    st = Safetensors(Path(a.checkpoint))
    p = f"model.language_model.layers.{a.layer}.mlp.experts."
    if p + "gate_up_proj" not in st:
        p = f"model.layers.{a.layer}.mlp.experts."
    gu, dn = st.raw(p + "gate_up_proj"), st.raw(p + "down_proj")
    rng = np.random.default_rng(0)
    picks = rng.choice(gu.shape[0], a.experts, replace=False)
    tot = {}
    for e in picks:
        for name, w in (("gate_up", np.asarray(gu[e], np.float32)), ("down", np.asarray(dn[e], np.float32))):
            ref = (w * w).sum()
            for fmt in ("q4nx", "q3k", "q2k"):
                if fmt == "q4nx":
                    wq = iron_q4.dequantize(iron_q4.quantize(w), *w.shape)
                else:
                    b = 3 if fmt == "q3k" else 2
                    wq = dequantize(*quantize(w, b), b)
                err = ((w - wq) ** 2).sum()
                t = tot.setdefault((name, fmt), [0.0, 0.0])
                t[0] += err
                t[1] += ref
    for (name, fmt), (e, r) in sorted(tot.items()):
        bpv = 5.0 if fmt == "q4nx" else bits_per_value(3 if fmt == "q3k" else 2)
        print(f"{name:8s} {fmt}: {bpv:.2f} bits, relative RMS error {np.sqrt(e / r):.4f}")
    return 0


def _check_experts(a) -> int:
    """MoEExperts (iron_moeprobe's) on tables of a.experts random experts and the shared one in a.fmt,
    8 picked by per-call values, against its reference."""
    import iron
    from iron import Scratchpad
    from iron_graph import bind_device, export_graph, write_check
    from ml_dtypes import bfloat16

    import iron_moe
    import iron_moeprobe

    bind_device("npu2", 8)
    E, K, NE, N = a.experts, 2048, 512, 2048
    rng = np.random.default_rng(1)
    s_in, s_dn = 1 / np.sqrt(K), 1 / np.sqrt(NE)
    gus = [iron_moeprobe.gu_table(rng.standard_normal((NE, K)).astype(np.float32) * s_in,
                                  rng.standard_normal((NE, K)).astype(np.float32) * s_in) for _ in range(E + 1)]
    dns = [rng.standard_normal((N, NE)).astype(np.float32) * s_dn for _ in range(E + 1)]
    gu = iron_moe.quantize_experts(gus, a.fmt)
    dn = iron_moe.quantize_experts(dns, a.fmt)
    gb, db = gu.nbytes // (E + 1), dn.nbytes // (E + 1)
    EX = iron_moeprobe.experts_operator(a.fmt)
    picks = [int(x) for x in rng.choice(E, 8, replace=False)]
    WV = iron_moeprobe.WV

    class Graph(iron.Graph):
        def __init__(self):
            self.gu, self.dn = iron.param(gu), iron.param(dn)

        def body(self, x, w, r, *, e0: Scratchpad[np.int32] = np.int32(0), e1: Scratchpad[np.int32] = np.int32(0),
                 e2: Scratchpad[np.int32] = np.int32(0), e3: Scratchpad[np.int32] = np.int32(0),
                 e4: Scratchpad[np.int32] = np.int32(0), e5: Scratchpad[np.int32] = np.int32(0),
                 e6: Scratchpad[np.int32] = np.int32(0), e7: Scratchpad[np.int32] = np.int32(0)):
            e = [e0, e1, e2, e3, e4, e5, e6, e7]
            return EX.step(self.gu, self.dn, x, w, r, grows=gu.shape[0], drows=dn.shape[0], K=K, NE=NE, N=N,
                           **{f"e{i}": e[i] * gb for i in range(8)}, **{f"d{i}": e[i] * db for i in range(8)})

        def reference(self, x, w, r, *, e0=0, e1=0, e2=0, e3=0, e4=0, e5=0, e6=0, e7=0):
            e = [e0, e1, e2, e3, e4, e5, e6, e7]
            op = EX(grows=gu.shape[0], drows=dn.shape[0], K=K, NE=NE, N=N)
            return op.reference(gu, dn, x, w, r, **{f"e{i}": e[i] * gb for i in range(8)},
                                **{f"d{i}": e[i] * db for i in range(8)})

    g = Graph()
    cg = g.compile(x=(K,), w=(WV,), r=(N,))
    m = export_graph(cg, a.out, "kqexperts", dict(fmt=a.fmt, experts=E))
    x = (rng.standard_normal(K)).astype(bfloat16)
    wv = np.zeros(WV, np.float32)
    wv[:9] = rng.uniform(0.05, 0.3, 9)
    r = (rng.standard_normal(N) * 0.1).astype(bfloat16)
    write_check(g, m, a.out, dict(x=x, w=wv.astype(bfloat16), r=r), {f"e{i}": picks[i] for i in range(8)})
    print(f"{a.out}: MoEExperts in {a.fmt}, experts {picks} of {E}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("error", help="each format's error on a layer's experts of a checkpoint")
    e.add_argument("checkpoint")
    e.add_argument("--layer", type=int, default=20)
    e.add_argument("--experts", type=int, default=16)
    x = sub.add_parser("experts", help="export a graph of MoEExperts on random tables in a format and its check")
    x.add_argument("out", type=Path)
    x.add_argument("--fmt", default="q2k", choices=("q4", "q2k", "q3k"))
    x.add_argument("--experts", type=int, default=16)
    a = ap.parse_args(argv)
    return _check_experts(a) if a.cmd == "experts" else _error(a)


if __name__ == "__main__":
    sys.exit(main())
