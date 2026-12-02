"""The parts of the IRON graphs of the image models (and some others) that tools/amd's scripts
share: the weights' readers (Safetensors, RandomWeights), bf16 and the command boundaries, the
precisions and the DiT's formats (PREC, DIT_FMT), the DiT's attention, the Qwen-Image VAE's
stages (VaeStage, vae_stages) and a DiT's group banks (variant_bank).

They were in iron_anima.py, which every script then imported: a change of Anima's own export
(its arguments, its text encoder) changed every script's ToolsHash (internal/recipe). Here, they
change only with what the scripts share; iron_anima.py imports them as the others do.
"""
import dataclasses
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import iron
import iron.functional as F
from iron import Precision
from iron.operators.copy import Copy
from iron.operators.mha import MHA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iron_graph import trim_zeros  # noqa: E402
import iron_mha  # noqa: E402


@dataclasses.dataclass
class Precisions:
    """The matmuls' precision of each part (IRON's Precision; set from the command line).

    MEDIUM rounds A and B to bfp16 for the multiplies and is about 6.5 times faster than HIGH on
    the DiT's projections (2.1 against 13.3 ms at 4096 x 2048 x 2048), so the DiT, which runs 8
    or more times an image, keeps it; the text encoder runs once and takes HIGHEST.
    """

    text: Precision = Precision.HIGHEST
    dit: Precision = Precision.MEDIUM
    vae: Precision = Precision.MEDIUM


PREC = Precisions()


@dataclasses.dataclass
class DitFormats:
    """The DiT blocks' weights (set from the command line): "bfp16" (the default: packed on the
    host as flm.ProjectionGEMM reads B, 9 bits a weight, iron_q4.bfp16_pack), iron_q4's q8 (8.5
    bits) or q4nx (5), or bf16. q8 and q4 are dequantized to bf16 on the device for each GEMM;
    bfp16 is the format AIE2P's matrix instruction multiplies (Precision.MEDIUM rounds bf16 weights
    to it in every call), so the GEMM reads it as it is: no dequantize operator, half the bytes of
    bf16, one rounding (nearest even). ``attn`` is the self- and cross-attention's q, k, v and
    output projections, ``mlp`` the GELU MLP's two. The adaLN modulations (in-features 256 on
    their second linear, no whole blocks), the embeddings and the final layer stay bf16.

    bfp16 against q8 (docs/design/image-amd.md): a 1024² block 154 -> about 135 ms with the rest of
    docs/design/image-amd.md, the first step's velocity error to diffusers' fp32 0.0246 (q8 0.0253, bf16 0.0232),
    the bank 464 -> 479 MiB. q8 draws nearly what bf16 draws (latent cosine to diffusers' fp32
    0.961 against bf16's 0.966) in 3.4 GiB of pinned memory instead of 5.0; q4 (2.7 GiB) changes
    the picture (0.78): the DiT of an 8-step distilled model carries 4 bits' rounding into the
    image.
    """

    attn: str = "bfp16"
    mlp: str = "bfp16"
    # The attention's products (dit_attention): "qk" (QK^T through bfp16), "qkpv" (and P*V) or
    # "bf16" (both bf16, as IRON's MHA)
    mha: str = "qk"
    # The MLP's GELU: "even" (iron_gelu.GELUEven: the tanh form, its argument in float32, IRON's
    # tanh table, rounded to nearest even; 4096 x 8192 in 7 against 21 ms), "erf" (IRON's exact
    # kernel, correctly rounded) or "tanh" (IRON's tanh kernel: bf16 inner terms changed the
    # pictures)
    gelu: str = "even"
    # The cross-attention: "trim" (one call of every patch over the prompt's text rows, a
    # per-call word nt; the zero rows past them counted in the softmax, iron_mha's zero_keys:
    # docs/design/image-amd.md) or "chunks" (512 patches a call over all 512 rows, before docs/design/image-amd.md)
    cross: str = "trim"


DIT_FMT = DitFormats()


# --- weights ---------------------------------------------------------------------------


class Safetensors:
    """A .safetensors file's tensors by name, as numpy views (bf16 through ml_dtypes)."""

    DTYPES = {"BF16": bfloat16, "F16": np.float16, "F32": np.float32}

    def __init__(self, path: Path, prefix: str = ""):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        self.base = 8 + n
        self.header = {k.removeprefix(prefix): v for k, v in header.items() if k.startswith(prefix)}
        self.data = np.memmap(path, dtype=np.uint8, mode="r")

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def __getitem__(self, name: str) -> np.ndarray:
        t = self.header[name]
        a, b = t["data_offsets"]
        return self.data[self.base + a : self.base + b].view(self.DTYPES[t["dtype"]]).reshape(t["shape"])


class RandomWeights(Safetensors):
    """A checkpoint's names and shapes with weights drawn at random (norm weights 1): to check
    the graphs' compile, speed and agreement before (or without) the real weights."""

    def __init__(self, path: Path, prefix: str = "", seed: int = 0):
        super().__init__(path, prefix)
        self.rng = np.random.default_rng(seed)

    def __getitem__(self, name: str) -> np.ndarray:
        shape = self.header[name]["shape"]
        if "norm" in name and len(shape) == 1:
            return np.ones(shape, np.float32)
        fan = shape[-1] if len(shape) > 1 else 1
        return (self.rng.standard_normal(shape) / math.sqrt(fan)).astype(np.float32)


def command_boundary() -> None:
    """End the command here: an empty host step. A command's control code must fit the device
    heap (64 MiB on Linux 7.0) and its run amdxdna's 2 s, so a long graph is several."""
    iron.on_host(lambda: None)


def bf(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, np.float32).astype(bfloat16))


def dit_attention(q, k, v, zero_keys: int = 0):
    """The DiT's attention of (rows, heads, 128) q, k, v: iron_mha.ImageMHA, 64-key blocks, with
    QK^T through bfp16 (``--dit-mha qk``), P*V too (``qkpv``) or both bf16 (``bf16``: IRON's MHA's
    products, 1.7x as long as qk; docs/design/image-amd.md). ``zero_keys``: k and v bounded, standing for
    that many rows, zeros past the bound (iron_mha.attention)."""
    m = DIT_FMT.mha
    return iron_mha.attention(q, k, v, d=q.shape[-1], qk_bfp16=m != "bf16", pv_bfp16=m == "qkpv",
                              zero_keys=zero_keys)


def half_rope_table(rows: int, dim: int, theta: float) -> np.ndarray:
    """Hugging Face's RoPE (two halves) at positions 0..rows-1, cos and sin interleaved."""
    inv = 1.0 / theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    a = np.arange(rows, dtype=np.float64)[:, None] * inv[None]
    out = np.empty((rows, dim), np.float32)
    out[:, ::2] = np.cos(a)
    out[:, 1::2] = np.sin(a)
    return out


# --- the VAE decoder ---------------------------------------------------------------------
#
# The Qwen-Image VAE (Wan 2.1's) decoding one frame: every causal 3D convolution is its last
# temporal tap (the two frames before the first are zeros) and the temporal upsampling is not
# run (the first frame's time_conv is skipped). An image is held channel last in a zero-padded
# grid: (H + 2) rows of Wp = W + 16 pixels (a zero column before the image, 15 after) and a
# zero pixel before and after, so that a 3 x 3 convolution of the band of H rows is one GEMM
# over its im2col rows (Copy gathers each pixel's 3 x 3 neighbours, which the zeros pad), and
# whose interior Copy writes back. The pads are never written, so they stay zero; RMS norms and
# SiLU keep zeros zero. Wp is a multiple of 16 so a chunk's rows are whole 256-row GEMM tiles.

VAE_PAD = 16
# The 3 x 3 convolutions (--vae-conv): "grid" (iron_gridgemm.GridGEMM reads the grid's rows in
# place: one GEMM a convolution, or one a kernel row summed, as iron_sana's; docs/design/image-amd.md) or
# "im2col" (a Copy gathers each pixel's 3 x 3 neighbours into rows 9 C wide, then one GEMM)
VAE_CONV = ["grid"]
VAE_TAP_ROWS = 64  # image rows a GridGEMM takes at once
# flm.ProjectionGEMM gives each of its 8 columns of cores a tile of out-features (tile_n, 64 by
# default): a convolution to 128 channels kept 2 columns busy and to 256 channels 4. gemm_tile_n
# picks the widest tile that fills the 8 columns (16 for 128 channels, 32 for 256).
VAE_TILE_N = [False]  # FLUX.2 klein's exports set it (iron_flux2klein.py); the other VAEs are not exported with it yet


def gemm_tile_n(n: int):
    """The n tile of a GEMM to n out-features (VAE_TILE_N): None is IRON's default."""
    if not VAE_TILE_N[0]:
        return None
    for t in (64, 32, 16):
        if n % t == 0 and n // t >= 8:
            return t
    return 16 if n % 16 == 0 else None


@dataclasses.dataclass(frozen=True)
class GridShape:
    H: int
    W: int
    C: int

    @property
    def Wp(self) -> int:
        """A padded row's pixels: W and VAE_PAD, and as many more as make it a multiple of 16
        (a picture whose latents are no multiple of 16 across: 832 x 1248's 104), so that a chunk
        of 16 rows is whole transfers."""
        return self.W + VAE_PAD + (-self.W % 16)

    @property
    def Ha(self) -> int:
        """The image rows the convolutions run over: H, rounded up to 16 (the rows past H zeros,
        never written: a chunk's rows there are computed and not copied)."""
        return -(-self.H // 16) * 16

    @property
    def rows(self) -> int:
        """The padded rows and a zero pixel either side, rounded up to 256 rows (zeros) so a
        copy of the whole grid splits into even transfers."""
        return -(-((self.Ha + 2) * self.Wp + 2) // 256) * 256

    def chunks(self, R: int) -> list:
        """The chunks of R image rows over Ha: (first row, the image's rows of it)."""
        return [(r0, min(R, self.H - r0)) for r0 in range(0, self.Ha, R)]

    def tap_rows(self) -> int:
        """Image rows a GridGEMM takes at once: a multiple of 16 dividing Ha, at most VAE_TAP_ROWS."""
        return max(r for r in range(16, min(VAE_TAP_ROWS, self.Ha) + 1, 16) if self.Ha % r == 0)

    @property
    def band(self) -> int:
        """The row of pixel (0, -1): the band of the image's rows starts there."""
        return 1 + self.Wp

    def pixel(self, y: int, x: int) -> int:
        return self.band + y * self.Wp + 1 + x

    def chunk(self, cin: int) -> int:
        """Image rows a convolution takes at once: a multiple of 16 dividing H, its im2col rows
        (9 * cin wide) at most 64 MiB."""
        best = 16
        for r in range(16, self.Ha + 1, 16):
            if self.Ha % r == 0 and r * self.Wp * 9 * cin * 2 <= 64 << 20:
                best = r
        assert self.Ha % best == 0 and best * self.Wp % 256 == 0, (self, best)
        return best


def attn_rows(n: int) -> int:
    """The VAE's attention's rows for n pixels: n where MHA takes them (whole 64-row blocks),
    else whole rounds of 256 (VaeStage.attn_masked)."""
    return n if n % 64 == 0 else -(-n // 256) * 256


def pipelines(rows: int) -> int:
    """MHA's pipelines for rows queries: up to 8, each whole 64-row rounds."""
    return next(p for p in (8, 4, 2, 1) if rows % (64 * p) == 0)


def tap(shape: tuple, offset: int, sizes: list, strides: list):
    from aie.helpers.taplib import TensorAccessPattern

    return TensorAccessPattern(shape, offset, sizes, strides)


class VaeStage(iron.Graph):
    """A run of the VAE decoder's modules, from one padded grid to the next (or, ending with the
    head, to the image's pixels, dense, 64 channels of which the first three are RGB).

    ``ops``: ("in",) the latents' unnormalization and post_quant_conv (one 1 x 1 affine) then
    conv_in; ("res", path, cin, cout); ("attn", path); ("up", path, cin, cout), nearest 2x and
    the 3 x 3 convolution to cout; ("head",) norm_out, SiLU, conv_out.
    """

    def __init__(self, ops: list, g: GridShape, w: Safetensors, vae_cfg: dict):
        self.ops, self.g_in = ops, g
        self.params = []  # the weights, held in a list so the graph records them
        self._index = {}  # a weight's index in params by its name
        self.states = []
        for op in ops:
            kind = op[0]
            if kind == "in":
                C = 64
                mean, std = np.asarray(vae_cfg["latents_mean"]), np.asarray(vae_cfg["latents_std"])
                pq = np.asarray(w["post_quant_conv.weight"], np.float32)[:, :, 0, 0, 0]  # (16, 16)
                pb = np.asarray(w["post_quant_conv.bias"], np.float32)
                a = np.zeros((C, C), np.float32)
                a[:16, :16] = pq * std[None, :]
                b = np.zeros(C, np.float32)
                b[:16] = pq @ mean + pb
                self._param("in.w", a)
                self._param("in.b", b)
                self._conv3("conv_in", w, "decoder.conv_in", C)
            elif kind == "res":
                _, path, cin, cout = op
                self._param(f"{path}.norm1", np.asarray(w[f"{path}.norm1.gamma"], np.float32).reshape(-1))
                self._conv3(f"{path}.conv1", w, f"{path}.conv1", cin)
                self._param(f"{path}.norm2", np.asarray(w[f"{path}.norm2.gamma"], np.float32).reshape(-1))
                self._conv3(f"{path}.conv2", w, f"{path}.conv2", cout)
                if cin != cout:
                    self._param(f"{path}.sc.w", np.asarray(w[f"{path}.conv_shortcut.weight"], np.float32)[:, :, 0, 0, 0])
                    self._param(f"{path}.sc.b", np.asarray(w[f"{path}.conv_shortcut.bias"], np.float32))
            elif kind == "attn":
                _, path = op
                self._param(f"{path}.norm", np.asarray(w[f"{path}.norm.gamma"], np.float32).reshape(-1))
                qkv = np.asarray(w[f"{path}.to_qkv.weight"], np.float32)[:, :, 0, 0]
                qb = np.asarray(w[f"{path}.to_qkv.bias"], np.float32)
                C = qkv.shape[1]
                for i, n in enumerate("qkv"):
                    self._param(f"{path}.{n}.w", qkv[i * C : (i + 1) * C])
                    self._param(f"{path}.{n}.b", qb[i * C : (i + 1) * C])
                self._param(f"{path}.proj.w", np.asarray(w[f"{path}.proj.weight"], np.float32)[:, :, 0, 0])
                self._param(f"{path}.proj.b", np.asarray(w[f"{path}.proj.bias"], np.float32))
                n = g.H * g.W  # the attention runs before any upsampling in its stage
                p = attn_rows(n)
                if p != n:  # attn_masked's constants
                    self._param(f"eye{C}", np.eye(C, dtype=np.float32))
                    m = np.zeros((p, 64), np.float32)
                    m[n:, 0] = -30000.0
                    self._param(f"mask{n}", m)
                    self._param("ones256x64", np.ones((256, 64), np.float32))
            elif kind == "up":
                _, path, cin, cout = op
                wt = np.asarray(w[f"{path}.upsamplers.0.resample.1.weight"], np.float32)  # (cout, cin, 3, 3)
                if VAE_CONV[0] == "grid":
                    self._up_phases(f"{path}.up", wt)
                else:
                    self._conv_weight(f"{path}.up", wt.transpose(0, 2, 3, 1).reshape(wt.shape[0], -1))
                self._param(f"{path}.up.b", np.asarray(w[f"{path}.upsamplers.0.resample.1.bias"], np.float32))
            elif kind == "head":
                self._param("head.norm", np.asarray(w["decoder.norm_out.gamma"], np.float32).reshape(-1))
                # (channels, 96, 3, 3): 3, or Ming's 4 (RGBA)
                wt = np.asarray(w["decoder.conv_out.weight"], np.float32)[:, :, 2]
                ch = wt.shape[0]
                full = np.zeros((64,) + wt.shape[1:], np.float32)
                full[:ch] = wt
                self._conv_weight("head", full.transpose(0, 2, 3, 1).reshape(64, -1))
                b = np.zeros(64, np.float32)
                b[:ch] = np.asarray(w["decoder.conv_out.bias"], np.float32)
                self._param("head.b", b)
            else:
                raise ValueError(op)

    def _param(self, name: str, x) -> None:
        self._index[name] = len(self.params)
        self.params.append(iron.param(bf(x)))

    def w(self, name: str):
        return self.params[self._index[name]]

    def has(self, name: str) -> bool:
        return name in self._index

    def _conv3(self, name: str, w: Safetensors, path: str, cin_padded: int) -> None:
        """A causal 3 x 3 x 3 convolution's last temporal tap (_conv_weight), its input channels
        zero-padded to cin_padded."""
        wt = np.asarray(w[f"{path}.weight"], np.float32)[:, :, 2]  # (cout, cin, 3, 3)
        co, ci = wt.shape[:2]
        full = np.zeros((co, cin_padded, 3, 3), np.float32)
        full[:, :ci] = wt
        self._conv_weight(name, full.transpose(0, 2, 3, 1).reshape(co, -1))
        self._param(f"{name}.b", np.asarray(w[f"{path}.bias"], np.float32))

    # The rows (or columns) of a 3 x 3 kernel each low-resolution tap of an output phase takes,
    # after a nearest 2x: phase 0 (an even output row) reads the low rows y - 1 (the kernel's
    # top row) and y (its middle and bottom rows); phase 1 reads y (top and middle) and y + 1.
    PHASE_TAPS = {0: ((-1, (0,)), (0, (1, 2))), 1: ((0, (0, 1)), (1, (2,)))}

    def _up_phases(self, name: str, wt: np.ndarray) -> None:
        """A nearest 2x and the 3 x 3 convolution wt (cout, cin, 3, 3) as four 2 x 2
        convolutions at the low resolution, one an output phase (py, px), for GridGEMM (as
        iron_sana's): a low row's two taps are two adjacent pixels, 2 cin contiguous, so
        ``name.qPYPX`` (cout, a 4 cin) is one GEMM, or ``name.qPYPXA`` (cout, 2 cin) one a low row
        where 2 cin passes GridGEMM's k tile of 512."""
        cin = wt.shape[1]
        for py in range(2):
            for px in range(2):
                taps = [[sum(wt[:, :, dy, dx] for dy in rows for dx in cols) for _, cols in self.PHASE_TAPS[px]]
                        for _, rows in self.PHASE_TAPS[py]]
                rows2 = [np.concatenate(t, axis=1) for t in taps]
                if 2 * cin <= 512:
                    self._param(f"{name}.q{py}{px}", np.concatenate(rows2, axis=1))
                else:
                    for a in range(2):
                        self._param(f"{name}.q{py}{px}{a}", rows2[a])

    def _conv_weight(self, name: str, im2col: np.ndarray) -> None:
        """A 3 x 3 convolution's (cout, dy 3 cin + dx cin + ci) matrix: ``name.w`` (im2col), or
        for GridGEMM ``name.g`` (one GEMM, while a kernel row's 3 cin fits its k tile of 512) or
        ``name.g0``..``g2`` (a kernel row each)."""
        three = im2col.shape[1] // 3
        if VAE_CONV[0] != "grid":
            self._param(f"{name}.w", im2col)
        elif three <= 512:
            self._param(f"{name}.g", im2col)
        else:
            for dy in range(3):
                self._param(f"{name}.g{dy}", im2col[:, dy * three : (dy + 1) * three])

    # --- the operations on grids (inside body) ---

    def new_grid(self, g: GridShape):
        s = iron.state((g.rows, g.C))
        self.states.append(s)
        return s

    @staticmethod
    def view(s):
        """A state as a handle the operators take: a view of all of it."""
        return s[0 : s.shape[0]]

    def interior_from(self, src, g: GridShape, dst, offset_rows: int = 0, rows: int | None = None) -> None:
        """Copy the interior of ``rows`` image rows from ``src`` (a grid's band rows, or a chunk of
        them, ``(rows * Wp, C)``) into the grid ``dst`` from image row ``offset_rows``."""
        R = g.H if rows is None else rows
        C, Wp = g.C, g.Wp
        n = src.shape[0] if getattr(src, "shape", None) else R * Wp  # a chunk's rows: the last may copy fewer
        Copy.step(src, dst,
                  src=tap((n, C), C, [R, g.W * C], [Wp * C, 1]),
                  dst=tap((g.rows, C), g.pixel(offset_rows, 0) * C, [R, g.W * C], [Wp * C, 1]))

    def conv3(self, x, g: GridShape, wname: str, cout: int, out=None):
        """The 3 x 3 convolution of the grid x (channels g.C) into a new grid (or out)."""
        gout = GridShape(g.H, g.W, cout)
        out = self.new_grid(gout) if out is None else out
        Wp, C = g.Wp, g.C
        if self.has(f"{wname}.g") or self.has(f"{wname}.g0"):
            # the grid's rows read in place by the GEMM (iron_gridgemm.GridGEMM): no im2col
            # copy (9 times the grid, 6.8 GB/s), one GEMM or one a kernel row
            from iron.operators.flm.gemm.design import Epilogue
            from iron_gridgemm import GridGEMM

            R = g.tap_rows()
            kw = dict(b_col_maj=True, epilogue_modes=(Epilogue.NONE,), precision=PREC.vae, tile_n=gemm_tile_n(cout))
            for r0, valid in g.chunks(R):
                n = R * Wp
                if self.has(f"{wname}.g"):
                    s0 = g.band + r0 * Wp - Wp - 1
                    MA = n + 2 * Wp + 2
                    y = GridGEMM.step(x[s0 : s0 + MA], self.w(f"{wname}.g"), M=n, MA=MA, CA=C,
                                      k_stride=Wp * C, k_tile=3 * C, **kw)
                else:
                    y = None
                    for dy in range(3):
                        s0 = g.band + r0 * Wp + (dy - 1) * Wp - 1
                        t = GridGEMM.step(x[s0 : s0 + n + 2], self.w(f"{wname}.g{dy}"), M=n, MA=n + 2, CA=C, **kw)
                        y = t if y is None else y + t
                y = y + self.w(f"{wname}.b")
                self.interior_from(y, gout, out, r0, valid)
                command_boundary()  # a chunk's control code (the device heap holds 64 MiB)
            return self.view(out), gout
        R = g.chunk(g.C)
        for r0, valid in g.chunks(R):
            n = R * Wp
            cols = Copy.step(x, src=tap((g.rows, C), (g.band + r0 * Wp - Wp - 1) * C,
                                        [R, Wp, 3, 3 * C], [Wp * C, C, Wp * C, 1])).reshape(n, 9 * C)
            y = F.linear(cols, self.w(f"{wname}.w"), self.w(f"{wname}.b"), precision=PREC.vae)
            self.interior_from(y, gout, out, r0, valid)
        return self.view(out), gout

    def conv1(self, x, g: GridShape, wname: str, cout: int):
        """A 1 x 1 convolution (with bias) of the grid x into a new grid of cout channels."""
        gout = GridShape(g.H, g.W, cout)
        out = self.new_grid(gout)
        R = g.chunk(g.C)
        for r0, valid in g.chunks(R):
            s = g.band + r0 * g.Wp
            y = F.linear(x[s : s + R * g.Wp], self.w(f"{wname}.w"), self.w(f"{wname}.b"), precision=PREC.vae)
            self.interior_from(y, gout, out, r0, valid)
        return self.view(out), gout

    def norm_silu(self, x, g: GridShape, gamma: str):
        # RMS_norm: x / ||x|| * sqrt(C) * gamma = RMSNorm without eps (zeros stay zero)
        return F.silu(F.rms_norm(x, (g.C,), self.w(gamma), 1e-12))

    def res(self, x, g: GridShape, path: str, cout: int):
        h = x
        if g.C != cout:
            h, _ = self.conv1(x, g, f"{path}.sc", cout)
        a, ga = self.conv3(self.norm_silu(x, g, f"{path}.norm1"), g, f"{path}.conv1", cout)
        b, gb = self.conv3(self.norm_silu(a, ga, f"{path}.norm2"), ga, f"{path}.conv2", cout)
        return b + h, gb

    def attn(self, x, g: GridShape, path: str):
        if attn_rows(g.H * g.W) != g.H * g.W:
            return self.attn_masked(x, g, path)
        n, C, Wp = g.H * g.W, g.C, g.Wp
        dense = Copy.step(x, src=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1])).reshape(n, C)
        h = F.rms_norm(dense, (C,), self.w(f"{path}.norm"), 1e-12)
        q, k, v = (F.linear(h, self.w(f"{path}.{c}.w"), self.w(f"{path}.{c}.b"), precision=PREC.vae) for c in "qkv")
        o = MHA.step(q.reshape(n, 1, C), k.reshape(n, 1, C), v.reshape(n, 1, C), heads_interleaved=True,
                     kv_interleaved=True, causal=False, d=C, num_pipelines=pipelines(n)).reshape(n, C)
        o = dense + F.linear(o, self.w(f"{path}.proj.w"), self.w(f"{path}.proj.b"), precision=PREC.vae)
        out = self.new_grid(g)
        Copy.step(o, out, dst=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1]))
        return self.view(out), g

    def attn_masked(self, x, g: GridShape, path: str):
        """attn over pixels that are no whole 64-row blocks of MHA (832 x 1248's 104 x 156
        latents): the pixels and zeros to whole rounds of 256 rows, the scores as GEMMs (256
        queries a pass) plus a term that is -30000 at a pad's key (its weight 0), the softmax,
        and P V^T (iron_chroma_parts.FluxVaeStage.attn's way)."""
        from iron.operators.softmax import Softmax

        n, C, Wp = g.H * g.W, g.C, g.Wp
        p = attn_rows(n)
        ds = iron.state((p, C))
        self.states.append(ds)
        Copy.step(x, ds, src=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1]),
                  dst=tap((p, C), 0, [g.H, g.W * C], [g.W * C, 1]))
        dense = self.view(ds)
        H = Precision.HIGHEST
        h = F.rms_norm(dense, (C,), self.w(f"{path}.norm"), 1e-12)
        q, k, v = (F.linear(h, self.w(f"{path}.{c}.w"), self.w(f"{path}.{c}.b"), precision=PREC.vae) for c in "qkv")
        q = q * (C ** -0.5)
        vt = F.linear(self.w(f"eye{C}"), v, precision=H)  # (C, p): V's transpose, exactly
        Qc = 256
        ms = iron.state((Qc, p))
        self.states.append(ms)
        ms[0:Qc] = F.linear(self.w("ones256x64"), self.w(f"mask{n}"), precision=H)
        ob = iron.state((p, C))
        self.states.append(ob)
        for r0 in range(0, p, Qc):
            if r0 and r0 % (16 * Qc) == 0:
                command_boundary()
            sc = F.linear(q[r0 : r0 + Qc], k, precision=H) + self.view(ms)  # (Qc, p)
            ob[r0 : r0 + Qc] = F.linear(Softmax.step(sc), vt, precision=H)
        command_boundary()
        o = dense + F.linear(self.view(ob), self.w(f"{path}.proj.w"), self.w(f"{path}.proj.b"), precision=PREC.vae)
        out = self.new_grid(g)
        Copy.step(o, out, src=tap((p, C), 0, [g.H, g.W * C], [g.W * C, 1]),
                  dst=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1]))
        return self.view(out), g

    def up(self, x, g: GridShape, path: str, cout: int):
        """Nearest 2x (each pixel to a 2 x 2 block), then the 3 x 3 convolution to cout."""
        if self.has(f"{path}.up.q00") or self.has(f"{path}.up.q000"):
            return self.up_phases(x, g, path, cout)
        gu = GridShape(2 * g.H, 2 * g.W, g.C)
        u = self.new_grid(gu)
        C = g.C
        for dy in range(2):
            for dx in range(2):
                Copy.step(x, u,
                          src=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W, C], [g.Wp * C, C, 1]),
                          dst=tap((gu.rows, C), gu.pixel(dy, dx) * C, [g.H, g.W, C], [2 * gu.Wp * C, 2 * C, 1]))
        return self.conv3(self.view(u), gu, f"{path}.up", cout)

    def up_phases(self, x, g: GridShape, path: str, cout: int):
        """up() at the low resolution (_up_phases): for each output phase, one GEMM (or one a
        low row, summed) over runs of x's grid rows read in place, copied into every other row
        and pixel of the output grid. 4/9 of the products, and no upsampled grid (as iron_sana's)."""
        from iron.operators.flm.gemm.design import Epilogue
        from iron_gridgemm import GridGEMM

        gout = GridShape(2 * g.H, 2 * g.W, cout)
        out = self.new_grid(gout)
        Wp, C = g.Wp, g.C
        kw = dict(b_col_maj=True, epilogue_modes=(Epilogue.NONE,), precision=PREC.vae, tile_n=gemm_tile_n(cout))
        R = g.tap_rows()
        for r0, valid in g.chunks(R):
            n = R * Wp
            for py in range(2):
                for px in range(2):
                    oy0, ox0 = self.PHASE_TAPS[py][0][0], self.PHASE_TAPS[px][0][0]
                    s0 = g.band + (r0 + oy0) * Wp + ox0
                    if self.has(f"{path}.up.q{py}{px}"):
                        MA = n + Wp + 2
                        y = GridGEMM.step(x[s0 : s0 + MA], self.w(f"{path}.up.q{py}{px}"), M=n, MA=MA, CA=C,
                                          k_stride=Wp * C, k_tile=2 * C, **kw)
                    else:
                        y = None
                        for a in range(2):
                            t = GridGEMM.step(x[s0 + a * Wp : s0 + a * Wp + n + 2], self.w(f"{path}.up.q{py}{px}{a}"),
                                              M=n, MA=n + 2, CA=C, **kw)
                            y = t if y is None else y + t
                    y = y + self.w(f"{path}.up.b")
                    # logical row i is the output of the low pixel band + r0 Wp + i: row 1 is (r0, 0)
                    Copy.step(y, out, src=tap((n, cout), cout, [valid, g.W, cout], [Wp * cout, cout, 1]),
                              dst=tap((gout.rows, cout), gout.pixel(2 * r0 + py, px) * cout, [valid, g.W, cout],
                                      [2 * gout.Wp * cout, 2 * cout, 1]))
            command_boundary()  # a chunk's control code (the device heap holds 64 MiB)
        return self.view(out), gout

    def body(self, x):
        g = self.g_in
        for op in self.ops:
            kind = op[0]
            if kind == "in":
                a, ga = self.conv1(x, g, "in", 64)
                x, g = self.conv3(a, ga, "conv_in", 384)
            elif kind == "res":
                x, g = self.res(x, g, op[1], op[3])
            elif kind == "attn":
                x, g = self.attn(x, g, op[1])
            elif kind == "up":
                x, g = self.up(x, g, op[1], op[3])
            elif kind == "head":
                h = self.norm_silu(x, g, "head.norm")
                y, gy = self.conv3(h, g, "head", 64)
                n = g.H * g.W
                return Copy.step(y, src=tap((gy.rows, 64), gy.pixel(0, 0) * 64, [g.H, g.W * 64], [gy.Wp * 64, 1])).reshape(n, 64)
        self.g_out = g
        # a state's view is no output of the graph's own: return a copy (a residual sum is one)
        return x if self.ops[-1][0] == "res" else Copy.step(x)


def vae_stages(width: int, height: int) -> list[tuple[list, GridShape]]:
    """The decoder in stages each under amdxdna's 2 s at 1024 x 1024, with each one's input grid."""
    h, w = height // 8, width // 8
    d = "decoder"
    s = [
        ([("in",), ("res", f"{d}.mid_block.resnets.0", 384, 384), ("attn", f"{d}.mid_block.attentions.0"),
          ("res", f"{d}.mid_block.resnets.1", 384, 384)], GridShape(h, w, 64)),
        ([("res", f"{d}.up_blocks.0.resnets.{i}", 384, 384) for i in range(3)] + [("up", f"{d}.up_blocks.0", 384, 192)],
         GridShape(h, w, 384)),
        ([("res", f"{d}.up_blocks.1.resnets.0", 192, 384)] + [("res", f"{d}.up_blocks.1.resnets.{i}", 384, 384) for i in (1, 2)],
         GridShape(2 * h, 2 * w, 192)),
        ([("up", f"{d}.up_blocks.1", 384, 192), ("res", f"{d}.up_blocks.2.resnets.0", 192, 192)], GridShape(2 * h, 2 * w, 384)),
        ([("res", f"{d}.up_blocks.2.resnets.{i}", 192, 192) for i in (1, 2)], GridShape(4 * h, 4 * w, 192)),
        ([("up", f"{d}.up_blocks.2", 192, 96)], GridShape(4 * h, 4 * w, 192)),
    ]
    s += [([("res", f"{d}.up_blocks.3.resnets.{i}", 96, 96)], GridShape(8 * h, 8 * w, 96)) for i in range(3)]
    s.append(([("head",)], GridShape(8 * h, 8 * w, 96)))
    return s


# --- export ------------------------------------------------------------------------------


def variant_bank(compiled, other, out: Path, name: str) -> dict:
    """The bank images of ``compiled`` with ``other``'s weights in place of its own: ``other``
    is the same graph class built with another group's weights, recorded at the same shapes;
    weights are matched by their attribute paths."""
    rec = other.record(**{h.name: (tuple(h.shape), h.dtype) for h in compiled.recording.inputs})
    theirs = {h.name: t for t, h in rec.weights.values()}
    seq = compiled.sequence
    from iron_export import _place

    images = {}
    for tensor, handle in compiled.recording.weights.values():
        kind, offset, length = _place(seq, handle.ref())
        if kind not in images:
            size = next(a["bytes"] for a in seq_arguments(seq) if a["kind"] == kind)
            images[kind] = np.lib.format.open_memmap(out / f"{name}_{kind}.npy.tmp", mode="w+", dtype=np.uint8, shape=(size,))
        t = theirs[handle.name]
        b = np.ascontiguousarray(np.asarray(t).astype(np.dtype(seq.buffer_dtype(handle.ref())))).view(np.uint8).reshape(-1)
        assert b.size <= length, (handle.name, b.size, length)
        images[kind][offset : offset + b.size] = b
    names = {}
    for kind, img in images.items():
        img.flush()
        fn = f"{name}_{kind}.bin"
        with open(out / fn, "wb") as f:
            f.write(memoryview(img))
        del img
        (out / f"{name}_{kind}.npy.tmp").unlink()
        trim_zeros(out / fn)
        names[kind] = fn
    return names


def seq_arguments(seq) -> list:
    return [dict(kind=k, bytes=int(n)) for k, n in seq.buffer_sizes.arguments().items()]
