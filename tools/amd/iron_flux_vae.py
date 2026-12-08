"""FLUX's VAE decoder on IRON (diffusers' AutoencoderKL, 16 latent channels at an 8th of the sides),
in stages (FluxVaeStage, vae_stages): the latents' unscaling (z / scaling_factor + shift_factor),
conv_in, the mid block (two ResnetBlock2D and a one-head attention of 512 channels over every
pixel), four up blocks of three ResnetBlock2D (the first three ending in a nearest 2x and a 3 x 3
convolution), GroupNorm(32, eps 1e-6) and SiLU before every convolution, conv_norm_out, conv_out
to RGB. FLUX.2 klein (iron_flux2klein.py), FLUX.3 klein (iron_flux3klein.py) and Ming-Image
(iron_ming_dit.py) take it. It was written for Chroma1 (iron_chroma_parts.py, removed with its T5
text encoder: docs/not-adopted/chroma1.md), where the numbers below were measured.

The VAE's GroupNorm (IRON has none, nor a reciprocal square root). On the device, from GEMMs and
RMS norms (``FluxVaeStage.group_norm``) over the image's pixels (np of them, C channels, groups of
Cg), dense and channel last:

  1. the channels' sums over the pixels: one GEMM of a ones block (16, np / Q) by the pixels
     viewed (np / Q, Q C), a second one folding the Q partial sums and averaging each group
     (a constant (C, Q C)): minus each channel's group mean m~ (bf16);
  2. the pixels centred, d - m~ (a row added to every row: its rounding is the centred value's);
  3. the centred pixels transposed, (C, np), exactly (``F.linear(eye, d)``), and cut into rows of
     L = 4096 values of one channel each: a group's Cg np / L rows are contiguous;
  4. each row's L2 norm without a square root operator: RMS-normalize the row (y = u / rms(u)),
     then sum(y u) / sqrt(L) = ||u|| (an elementwise product and a GEMM against a row of
     1 / sqrt(L)); the rows' plain sums (a GEMM) give the residual mean r of the centred values;
  5. the reciprocal square root of a group's sum of squares S: the group's k row norms n_j and a
     constant c in one row of width W, RMS-normalized with eps (np Cg eps_gn - c^2) / W: the output
     at c is c sqrt(W) / sqrt(sum n_j^2 + np Cg eps_gn) = (c sqrt(W) / sqrt(np Cg)) / sqrt(var + eps)
     exactly, the constant folded with gamma into the GEMM that spreads each group's value to
     its channels (a);
  6. y = (d - m~) a + (beta - r a): the shift by r makes the mean the exact one (m~ is bf16; a
     group's |mean| / std reaches 6.3 in this decoder), and the products and sums are each rounded
     once from values of the normalized output's size.

About 20 operators a norm; nothing on the host. The pads of the grid stay zero: the norm reads
the image's pixels (a copy of the grid's interior), and SiLU's output is copied back into a fresh
zero-padded grid for the 3 x 3 convolution that reads it.

Measured at 512 x 512 (IRON's reference against diffusers' float32 decoder, the latents of a
picture encoded by the VAE): the mid block's output cosine 0.99997, the up blocks' 0.99994,
0.99983, 0.99997, 0.99999, the image's 0.99998, rel RMS 0.7 %, PSNR 53.6 dB. 10 stages, 129
commands. IRON's reference does not round the convolutions' operands to bfp16 as the device's
Precision.MEDIUM does (``--vae-precision``; Anima's VAE runs it), nor does it model the cores'
rounding of bf16 results: neither is measured here (nothing ran on the NPU).

The grids, the 3 x 3 convolutions (GridGEMM), the 2x upsampling as four phase convolutions at the
low resolution, the stages' export, are iron_shared.VaeStage's; the attention's GEMMs (one head of
512 channels) iron_dit.VaeStage's.
"""

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Precision
from iron.operators.copy import Copy
from iron.operators.gemm import GEMM
from iron.operators.softmax import Softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iron_shared  # noqa: E402
import iron_dit  # noqa: E402
from iron_shared import GridShape, command_boundary, tap  # noqa: E402


HIGHEST = Precision.HIGHEST


def f32(x) -> np.ndarray:
    return np.asarray(x, np.float32)


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


# --- the FLUX VAE decoder ------------------------------------------------------------------


GROUPS = 32
GN_EPS = 1e-6
GN_ROW = 4096  # the transposed pixels' rows (step 3)
GN_C = 2.0 ** -5  # the constant beside a group's row norms (step 5)
BIG_NORM = 1 << 26  # a norm (or 1 x 1 convolution) over more elements is cut into commands (FluxVaeStage.cut)
GN_PIXELS = 262144  # a big norm's transposes and row sums take this many pixels a command
ATTN_ROWS = 4096  # the mid block's attention over at most this many pixels in one pass
# HOST_NORM: a GroupNorm as two operators and a host step (iron_groupnorm: the channels' sums and
# sums of squares in one pass, the host's float64 arithmetic between two commands, then y = x a
# + b), in place of group_norm's 20 operators. The stage's meta lists its norms (``norms``) for
# bonsaiai's anima.VAE; IRON's reference cannot run such a stage (the row the host writes is zero).
HOST_NORM = [False]


@dataclasses.dataclass(frozen=True)
class NormShape:
    """A GroupNorm's geometry over np pixels of C channels (FluxVaeStage.group_norm)."""

    np: int
    C: int

    @property
    def cg(self) -> int:
        return self.C // GROUPS

    @property
    def q(self) -> int:
        """The column sums' fold: the pixels viewed (np / q, q C), np / q at most 4096, but q C at
        most 32768: the GEMM walks B's rows of q C in 512-column blocks, and a shim DMA's outer
        count is 64 at most (1024 x 1024's 256-channel norms took np / q 8192)."""
        ok = [q for q in range(1, self.np + 1) if self.np % q == 0 and (self.np // q) % 64 == 0]
        q = next(q for q in ok if self.np // q <= 4096)
        if q * self.C > 32768:
            q = max(q for q in ok if q * self.C <= 32768)
        return q

    @property
    def L(self) -> int:
        return max(d for d in range(64, GN_ROW + 1, 64) if self.np % d == 0)

    @property
    def R(self) -> int:
        return self.C * self.np // self.L

    @property
    def k(self) -> int:
        """A group's rows (row norms)."""
        return self.cg * self.np // self.L

    @property
    def W(self) -> int:
        """The width of a group's row of norms and the constant."""
        return -(-(self.k + 1) // 64) * 64

    def __post_init__(self):
        if HOST_NORM[0]:  # the host's statistics over the grid's lines: any pixels (832 x 1248's 104 x 156 latents)
            assert self.C % GROUPS == 0, self
            return
        assert self.C % GROUPS == 0 and self.R % 64 == 0 and self.k + 1 <= 4096, self
        assert self.np * self.cg * GN_EPS > GN_C**2, self  # step 5's eps is positive


class FluxVaeStage(iron_dit.VaeStage):
    """iron_shared.VaeStage for FLUX's decoder (2-D convolutions, 16 latent channels, GroupNorm).

    Ops: ("in",) the latents' unscaling (a 1 x 1 affine of the 16 channels, in a grid of 64) and
    conv_in; ("res", path, cin, cout); ("attn", path); ("up", path, cin, cout) nearest 2x and the
    3 x 3 convolution; ("head",) conv_norm_out, SiLU, conv_out (to 64 channels, RGB first).
    """

    def __init__(self, ops: list, g: GridShape, w, vae_cfg: dict):
        self.ops, self.g_in = ops, g
        self.params, self._index, self.states = [], {}, []
        self._consts = {}
        self._gn_grids = []
        gg = g
        for op in ops:
            kind = op[0]
            if kind == "in":
                a, b = self.in_affine(w, vae_cfg)
                self._param("in.w", a)
                self._param("in.b", b)
                self._conv3("conv_in", w, "decoder.conv_in", 64)
                gg = GridShape(gg.H, gg.W, f32(w["decoder.conv_in.weight"]).shape[0])
            elif kind == "res":
                _, path, cin, cout = op
                self._gn(f"{path}.norm1", w, path + ".norm1", NormShape(gg.H * gg.W, cin))
                self._conv3(f"{path}.conv1", w, f"{path}.conv1", cin)
                self._gn(f"{path}.norm2", w, path + ".norm2", NormShape(gg.H * gg.W, cout))
                self._conv3(f"{path}.conv2", w, f"{path}.conv2", cout)
                if cin != cout:
                    self._param(f"{path}.sc.w", f32(w[f"{path}.conv_shortcut.weight"])[:, :, 0, 0])
                    self._param(f"{path}.sc.b", f32(w[f"{path}.conv_shortcut.bias"]))
                gg = GridShape(gg.H, gg.W, cout)
            elif kind == "attn":
                _, path = op
                C = gg.C
                self._gn(f"{path}.norm", w, path + ".group_norm", NormShape(gg.H * gg.W, C))
                s = C ** -0.5  # the scores' scale, folded into the queries
                self._param(f"{path}.q.w", f32(w[f"{path}.to_q.weight"]) * s)
                self._param(f"{path}.q.b", f32(w[f"{path}.to_q.bias"]) * s)
                for n in "kv":
                    self._param(f"{path}.{n}.w", f32(w[f"{path}.to_{n}.weight"]))
                    self._param(f"{path}.{n}.b", f32(w[f"{path}.to_{n}.bias"]))
                self._param(f"{path}.proj.w", f32(w[f"{path}.to_out.0.weight"]))
                self._param(f"{path}.proj.b", f32(w[f"{path}.to_out.0.bias"]))
                self._const(f"eye{C}", np.eye(C, dtype=np.float32))
                self._attn_mask(gg.H * gg.W)
            elif kind == "up":
                _, path, cin, cout = op
                wt = f32(w[f"{path}.upsamplers.0.conv.weight"])  # (cout, cin, 3, 3)
                self._up_phases(f"{path}.up", wt)
                self._param(f"{path}.up.b", f32(w[f"{path}.upsamplers.0.conv.bias"]))
                gg = GridShape(2 * gg.H, 2 * gg.W, cout)
            elif kind == "head":
                self._gn("head.norm", w, "decoder.conv_norm_out", NormShape(gg.H * gg.W, gg.C))
                wt = f32(w["decoder.conv_out.weight"])  # (3, 128, 3, 3)
                full = np.zeros((64,) + wt.shape[1:], np.float32)
                full[:3] = wt
                self._conv_weight("head", full.transpose(0, 2, 3, 1).reshape(64, -1))
                b = np.zeros(64, np.float32)
                b[:3] = f32(w["decoder.conv_out.bias"])
                self._param("head.b", b)
            else:
                raise ValueError(op)

    LATENT = 16  # the latents' channels (the first grid's are 64 wide)

    def in_affine(self, w, vae_cfg: dict):
        """The 1 x 1 affine before conv_in, (64, 64) and (64,) over the first grid's channels:
        the latents' unscaling, z / scaling_factor + shift_factor."""
        sc, sh = float(vae_cfg["scaling_factor"]), float(vae_cfg["shift_factor"])
        a = np.zeros((64, 64), np.float32)
        a[np.arange(16), np.arange(16)] = 1 / sc
        b = np.zeros(64, np.float32)
        b[:16] = sh
        return a, b

    def _const(self, name: str, x) -> None:
        """A constant shared by the stage's norms (made once)."""
        if name not in self._index:
            self._param(name, x)

    @staticmethod
    def attn_rows(n: int) -> int:
        """The mid block's attention's rows for n pixels: n, or whole rounds of 256 (a picture
        whose latents are no multiple of 256 pixels: 832 x 1248's 104 x 156), the pads no key."""
        return -(-n // 256) * 256

    def _attn_mask(self, n: int) -> None:
        """The scores' term of the attention over n pixels padded (attn_rows): 0 for a pixel, a
        large negative for a pad (its weight e^-30000: 0)."""
        p = self.attn_rows(n)
        if p != n:
            # the term of every query's scores as a GEMM's output: ones (Qc, 64) by (p, 64) whose
            # first column is the term (a row's broadcast over 16384 columns takes a DMA
            # descriptor a row, more than a channel's 16)
            m = np.zeros((p, 64), np.float32)
            m[n:, 0] = -30000.0
            self._const(f"mask{n}", m)
            qc = p if p <= ATTN_ROWS else 256  # attn's queries a pass
            self._const(f"ones{qc}x64", np.ones((qc, 64), np.float32))

    def _gn(self, name: str, w, path: str, s: NormShape) -> None:
        """A GroupNorm's constants (group_norm): its own (the group means' fold Gm, the residual
        means' Gr, gamma and the step-5 factor spread to the channels, beta) and the shared ones.
        With HOST_NORM, its gamma and beta for the host (host_norm)."""
        if HOST_NORM[0]:
            if not hasattr(self, "norm_specs"):
                self.norm_specs, self.norms = {}, []
            self.norm_specs[name] = dict(channels=s.C, groups=GROUPS, pixels=s.np, eps=GN_EPS,
                                         gamma=[float(v) for v in f32(w[f"{path}.weight"])],
                                         beta=[float(v) for v in f32(w[f"{path}.bias"])])
            return
        C, cg, q, k = s.C, s.cg, s.q, s.k
        grp = np.arange(C) // cg
        same = (grp[:, None] == grp[None, :]).astype(np.float32)
        self._param(f"{name}.gm", np.tile(same, (1, q)) * (-1.0 / (s.np * cg)))  # (C, q C)
        P = s.np if s.np * C <= BIG_NORM else min(s.np, GN_PIXELS)  # group_norm's chunk of pixels
        Rc, kc = C * P // s.L, cg * P // s.L
        self._param(f"{name}.gr", (grp[:, None] == (np.arange(Rc) // kc)[None, :]).astype(np.float32) / (s.np * cg))
        gamma = f32(w[f"{path}.weight"])
        factor = math.sqrt(s.np * cg) / (GN_C * math.sqrt(s.W))
        gam = np.zeros((C, 64), np.float32)
        gam[np.arange(C), grp] = gamma * factor
        self._param(f"{name}.gamma", gam)
        self._param(f"{name}.beta", f32(w[f"{path}.bias"]))
        self._const(f"ones{s.np // q}", np.ones((16, s.np // q), np.float32))
        self._const(f"ones{s.L}", np.ones((16, s.L), np.float32))
        self._const(f"root{s.L}", np.full((16, s.L), 1 / math.sqrt(s.L), np.float32))
        sel = np.zeros((16, s.W), np.float32)
        sel[0, k] = 1
        self._const(f"sel{s.W}.{k}", sel)
        tail = np.zeros((GROUPS, s.W - k), np.float32)
        tail[:, 0] = GN_C
        self._const(f"tail{s.W}.{k}", tail)
        self._const(f"eye{C}", np.eye(C, dtype=np.float32))

    # --- inside body ---

    def host_norm(self, x, rows: int, C: int, name: str):
        """GroupNorm(32) of x (rows, C), whose rows past the image's pixels are zeros (a grid's
        pads), with the host's arithmetic (HOST_NORM): (rows, C), the pads' rows not zero.

        ChannelStats writes each line's sums into a state the host reads when the command ends;
        the host writes each channel's factor and term into the row RowAffine reads in the next
        command. The norm's entry in ``self.norms`` names the two states."""
        import iron_groupnorm as gn

        P = gn.line_pixels(C)
        lines, L = rows // P, P * C
        assert rows % P == 0, (rows, P)
        # the sums over longer lines (a line's sums are 2 C float32: an eighth of the line's
        # bytes at 8192 values), into one state the stage's norms use in turn
        PS = gn.stats_pixels(C)
        slines = rows // PS
        assert rows % PS == 0, (rows, PS)
        n = slines * 2 * C
        if getattr(self, "_stats", None) is None or self._stats.shape[0] < n:
            self._stats_name = f"gn{len(self.norms)}.stats"
            self._stats = iron.state((n,), dtype=np.float32, name=self._stats_name)
            self.states.append(self._stats)
        i = len(self.norms)
        row = iron.state((L,), name=f"gn{i}.row")
        self.states.append(row)
        gn.ChannelStats.step(x.reshape(slines, PS * C), self._stats[0:n].reshape(slines, 2 * C), channels=C)
        command_boundary()  # the host's step: the sums are whole, the row is not read yet
        self.norms.append(dict(self.norm_specs[name], name=name, stats=self._stats_name, stats_bytes=4 * n, row=f"gn{i}.row"))
        return gn.RowAffine.step(x.reshape(lines, L), row[0:L], channels=C).reshape(rows, C)

    def group_norm(self, d, s: NormShape, name: str):
        """GroupNorm(32) of the dense pixels d (np, C), gamma and beta: (np, C) (module doc)."""
        if HOST_NORM[0]:  # d's rows: the pixels, and the attention's pads (attn_rows)
            return self.host_norm(d, d.shape[0], s.C, name)
        C, q, L, R, k, W = s.C, s.q, s.L, s.R, s.k, s.W
        # 1. minus the group means, per channel (bf16)
        cs = GEMM.step(self.w(f"ones{s.np // q}"), d.reshape(s.np // q, q * C), b_col_maj=False, precision=HIGHEST)
        negm = F.linear(cs, self.w(f"{name}.gm"), precision=HIGHEST)  # (16, C)
        cut = self.cut(s)
        cut()
        # 2. centred
        ce = d + negm[0:1].reshape(C)
        cut()
        # 3-4 over chunks of at most GN_PIXELS pixels (a big norm's; one chunk otherwise): each
        # chunk transposed, (C, P), in rows of L values of a channel (a group's k_c rows contiguous),
        # each row's norm sum(rms_norm(u) u) / sqrt(L) into the group's row of norms (step 5), and
        # the rows' sums folded into the residual means
        fin = iron.state((64, W))
        self.states.append(fin)
        P = s.np if s.np * C <= BIG_NORM else min(s.np, GN_PIXELS)
        Rc, kc = C * P // L, s.cg * P // L
        r = None
        for p0 in range(0, s.np, P):
            rows = F.linear(self.w(f"eye{C}"), ce[p0 : p0 + P], precision=HIGHEST).reshape(Rc, L)
            cut()
            y = F.rms_norm(rows, (L,), None, 1e-30)
            cut()
            yu = y * rows
            cut()
            norms = F.linear(self.w(f"root{L}"), yu, precision=HIGHEST)  # (16, Rc): row 0
            sums = F.linear(self.w(f"ones{L}"), rows, precision=HIGHEST)  # (16, Rc): row 0
            j = p0 // P
            Copy.step(norms, fin, src=tap((16, Rc), 0, [GROUPS, kc], [kc, 1]),
                      dst=tap((64, W), j * kc, [GROUPS, kc], [W, 1]))
            rc = F.linear(sums, self.w(f"{name}.gr"), precision=HIGHEST)[0:1].reshape(C)  # the centred values' group means
            r = rc if r is None else r + rc
            cut()
        # 5. a group's k norms and the constant in a row of W, RMS-normalized
        Copy.step(self.w(f"tail{W}.{k}"), fin, dst=tap((64, W), k, [GROUPS, W - k], [W, 1]))
        eps = (s.np * s.cg * GN_EPS - GN_C**2) / W
        yf = F.rms_norm(self.view(fin), (W,), None, eps)
        col = F.linear(self.w(f"sel{W}.{k}"), yf, precision=HIGHEST)  # (16, 64): row 0 the groups' values
        a = F.linear(col, self.w(f"{name}.gamma"), precision=HIGHEST)[0:1].reshape(C)  # gamma / sqrt(var + eps)
        # 6. y = (d - m~) a + (beta - r a)
        b = (r * a) * -1.0 + self.w(f"{name}.beta")
        cut()
        y = ce * a
        cut()
        return y + b

    @staticmethod
    def cut(s: NormShape):
        """command_boundary for a norm over more than BIG_NORM elements (1024 x 1024's last block:
        each of its passes over 0.5 GB is its own command, under amdxdna's 2 s), else nothing."""
        big = s.np * s.C > BIG_NORM
        return command_boundary if big else (lambda: None)

    def dense(self, x, g: GridShape):
        n, C, Wp = g.H * g.W, g.C, g.Wp
        return Copy.step(x, src=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1])).reshape(n, C)

    def to_grid(self, y, g: GridShape):
        out = self.new_grid(g)
        Copy.step(y, out, dst=tap((g.rows, g.C), g.pixel(0, 0) * g.C, [g.H, g.W * g.C], [g.Wp * g.C, 1]))
        return self.view(out)

    def norm_silu(self, x, g: GridShape, name: str):
        """GroupNorm and SiLU of the grid x into a fresh grid (its pads zero)."""
        s = NormShape(g.H * g.W, g.C)
        cut = self.cut(s)
        if HOST_NORM[0]:
            # over the grid as it is: its pads are zeros in the sums; the norm and SiLU leave them
            # not zero, and only the image's pixels are copied into the fresh grid
            y = self.host_norm(x, g.rows, g.C, name)
            cut()
            y = F.silu(y)
            cut()
            out = self.new_grid(g)
            C, Wp = g.C, g.Wp
            t = tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [Wp * C, 1])
            Copy.step(y, out, src=t, dst=t)
            cut()
            return self.view(out)
        d = self.dense(x, g)
        cut()
        y = self.group_norm(d, s, name)
        cut()
        y = F.silu(y)
        cut()
        out = self.to_grid(y, g)
        cut()
        return out

    def conv1(self, x, g: GridShape, wname: str, cout: int):
        """iron_anima's 1 x 1 convolution, a command every 128 image rows on a big grid."""
        if g.H * g.W * g.C <= BIG_NORM:
            return super().conv1(x, g, wname, cout)
        gout = GridShape(g.H, g.W, cout)
        out = self.new_grid(gout)
        R = g.chunk(g.C)
        for r0, valid in g.chunks(R):
            if r0 and r0 % 128 == 0:
                command_boundary()
            s0 = g.band + r0 * g.Wp
            y = F.linear(x[s0 : s0 + R * g.Wp], self.w(f"{wname}.w"), self.w(f"{wname}.b"), precision=iron_shared.PREC.vae)
            self.interior_from(y, gout, out, r0, valid)
        command_boundary()
        return self.view(out), gout

    def attn(self, x, g: GridShape, path: str):
        """GroupNorm, then iron_dit.VaeStage's one-head attention as GEMMs, the residual."""
        n, C = g.H * g.W, g.C
        p = self.attn_rows(n)
        if p == n:
            d = self.dense(x, g)
        else:  # the pixels, then zeros to whole rounds of 256 rows: the pads' scores masked out
            ds = iron.state((p, C))
            self.states.append(ds)
            Copy.step(x, ds, src=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [g.Wp * C, 1]),
                      dst=tap((p, C), 0, [g.H, g.W * C], [g.W * C, 1]))
            d = self.view(ds)
        h = self.group_norm(d, NormShape(n, C), f"{path}.norm")
        qh, kh, vh = (F.linear(h, self.w(f"{path}.{c}.w"), self.w(f"{path}.{c}.b"), precision=HIGHEST) for c in "qkv")
        vt = F.linear(self.w(f"eye{C}"), vh, precision=HIGHEST)  # (C, n): V's transpose, exactly
        # queries a pass: the scores (Qc, p); a row longer than 4096 streams, 48 rows a core at most
        Qc = p if p <= ATTN_ROWS else 256
        mask = lambda s: s  # noqa: E731
        if p != n:  # the pads' term, the same for every pass: (Qc, p), once
            mt = F.linear(self.w(f"ones{Qc}x64"), self.w(f"mask{n}"), precision=HIGHEST)
            ms = iron.state((Qc, p))
            self.states.append(ms)
            ms[0:Qc] = mt
            mask = lambda s: s + self.view(ms)  # noqa: E731
        if Qc == p:
            o = F.linear(Softmax.step(mask(F.linear(qh, kh, precision=HIGHEST))), vt, precision=HIGHEST)
        else:
            ob = iron.state((p, C))
            self.states.append(ob)
            for r0 in range(0, p, Qc):
                if r0 and r0 % (16 * Qc) == 0:
                    command_boundary()
                s = mask(F.linear(qh[r0 : r0 + Qc], kh, precision=HIGHEST))  # (Qc, p)
                ob[r0 : r0 + Qc] = F.linear(Softmax.step(s), vt, precision=HIGHEST)
            o = self.view(ob)
        o = d + F.linear(o, self.w(f"{path}.proj.w"), self.w(f"{path}.proj.b"), precision=iron_shared.PREC.vae)
        if p == n:
            return self.to_grid(o, g), g
        out = self.new_grid(g)
        Copy.step(o, out, src=tap((p, C), 0, [g.H, g.W * C], [g.W * C, 1]),
                  dst=tap((g.rows, C), g.pixel(0, 0) * C, [g.H, g.W * C], [g.Wp * C, 1]))
        return self.view(out), g

    def body(self, x):
        g = self.g_in
        for op in self.ops:
            kind = op[0]
            if kind == "in":
                a, ga = self.conv1(x, g, "in", 64)
                x, g = self.conv3(a, ga, "conv_in", self.w("conv_in.b").shape[0])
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
            if op is not self.ops[-1]:
                command_boundary()
        self.g_out = g
        return x if self.ops[-1][0] == "res" else Copy.step(x)


def vae_stages(cfg: dict, width: int, height: int) -> list:
    """The decoder in stages (each under amdxdna's 2 s), with each one's input grid."""
    h, w = height // 8, width // 8
    d = "decoder"
    ch = list(reversed(cfg["block_out_channels"]))  # 512 512 256 128
    n = cfg["layers_per_block"] + 1
    mid = ch[0]
    s = [([("in",), ("res", f"{d}.mid_block.resnets.0", mid, mid), ("attn", f"{d}.mid_block.attentions.0"),
           ("res", f"{d}.mid_block.resnets.1", mid, mid)], GridShape(h, w, 64))]
    prev = mid
    for i, cout in enumerate(ch):
        p = f"{d}.up_blocks.{i}"
        res = [("res", f"{p}.resnets.{j}", prev if j == 0 else cout, cout) for j in range(n)]
        up = [("up", p, cout, cout)] if i < len(ch) - 1 else []
        if i < 2:  # 64^2 and 128^2 (at 512 x 512): the block in one stage
            s.append((res + up, GridShape(h, w, prev)))
        else:  # a residual block a stage
            for j, r in enumerate(res):
                s.append(([r] + (up if j == n - 1 else []), GridShape(h, w, r[2])))
        prev = cout
        if up:
            h, w = 2 * h, 2 * w
    s.append(([("head",)], GridShape(h, w, ch[-1])))
    return s


def grid_of(dense: np.ndarray, g: GridShape) -> np.ndarray:
    """Dense channel-last pixels (H W, C) in a zero-padded grid (rows, g.C)."""
    x = np.zeros((g.rows, g.C), np.float32)
    C = dense.shape[1]
    for y in range(g.H):
        x[g.pixel(y, 0) : g.pixel(y, 0) + g.W, :C] = dense[y * g.W : (y + 1) * g.W]
    return x


def _check_input(st, g: GridShape, rng) -> np.ndarray:
    x = np.zeros((g.rows, g.C), np.float32)
    C = st.LATENT if st.ops[0][0] == "in" else g.C
    for y in range(g.H):
        x[g.pixel(y, 0) : g.pixel(y, 0) + g.W, :C] = rng.standard_normal((g.W, C))
    return x
