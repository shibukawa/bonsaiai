"""q8x tables: a projection's weights as kernels/q8x.h's blocks, for gpt-oss's and LFM3's decode
layers (iron_gptoss_layer.py, iron_lfm3_layer.py) and their prompt chunks' Q8XDequant.

A block is 32 out-features by 160 in-features: the bf16 scales ([group of 32][out-feature]), the
int8 codes (strips of 16 out-features, each [in-feature][16]), the out-features' bias in the first
k-block (zero after): 5504 bytes, an mx4 block's. The table is [column][out-block][k-block][core]
for the 8 columns of 4 cores, a core's out-blocks one after another.
"""

import numpy as np
from ml_dtypes import bfloat16

COLS, CORES = 8, 4
MT, QKT = 32, 160  # a block's out-features and in-features
BLOCK = 5504


def q8x_table(w, bias=None) -> np.ndarray:
    """w (N, K) and bias (N,) (none: zeros) as q8x blocks (uint8 (blocks, BLOCK)): codes and
    scales as iron_q4's quantize8 (K padded to whole blocks with zeros)."""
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
    if bias is not None:
        b = np.zeros((nb, kb, MT), bfloat16)
        b[:, 0] = np.asarray(bias, np.float32).reshape(nb, MT)
        blk[..., 5440:] = b.view(np.uint8)
    per = nb // COLS // CORES
    blk = blk.reshape(COLS, per, CORES, kb, BLOCK).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(blk.reshape(-1, BLOCK))


def q8x_dequant(t, N: int, K: int):
    """q8x_table's weights (N, K) float32 and bias (N,)."""
    KP = -(-K // QKT) * QKT
    nb, kb = N // MT, KP // QKT
    per = nb // COLS // CORES
    blk = np.asarray(t, np.uint8).reshape(COLS, per, kb, CORES, BLOCK).transpose(0, 1, 3, 2, 4).reshape(nb, kb, BLOCK)
    sc = blk[..., :320].copy().view(bfloat16).astype(np.float32).reshape(nb, kb, QKT // 32, MT)
    c = blk[..., 320:5440].copy().view(np.int8).reshape(nb, kb, MT // 16, QKT, 16)
    codes = c.transpose(0, 2, 4, 1, 3).reshape(N, KP).astype(np.float32)
    scale = sc.transpose(0, 3, 1, 2).reshape(N, KP // 32)
    bias = blk[:, 0, 5440:].copy().view(bfloat16).astype(np.float32).reshape(N)
    return (codes * np.repeat(scale, 32, 1))[:, :K], bias
