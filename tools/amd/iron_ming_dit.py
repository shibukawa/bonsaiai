#!/usr/bin/env python3
"""Ming-Image-0.2-Design's image model (inclusionAI/Ming-Image-0.2-Design, MIT) on IRON: the DiT and
the VAE's decoder for AMD's NPU. The text encoder is tools/amd/iron_bailing.py's.

The DiT (Ming's diffusion/transformer.py DiffusionTransformer, Z-Image's S3-DiT shape: 6.15B, 3840
wide, 30 heads of 128, no biases in the blocks) runs single-stream blocks over the image's and the
caption's rows together:

- the caption: cap_embedder (RMSNorm, Linear 2560 -> 3840) of the connector's 256 rows, then the
  directvlm rows (Ming's proj_directvlm: RMSNorm of hidden states 5, 12 and 20 side by side, 6144,
  Linear to 3840) of the prompt's tokens; the two context_refiner blocks (no modulation) over them.
  It does not depend on the timestep: one run a picture (``caption``).
- the image: 2 x 2 patches of the VAE's 16 latent channels (64), all_x_embedder (``dit_in``); the
  two noise_refiner blocks over its rows (``noise``); the 30 blocks over [image rows, caption rows]
  (``blocks``); all_final_layer (``dit_out``: layer norm without weights, times 1 + scale, Linear).
- a block (TransformerBlock): x += RMSNorm2(attention(RMSNorm1(x) (1 + scale_msa))) tanh(gate_msa);
  x += RMSNorm_ffn2(SwiGLU(RMSNorm_ffn1(x) (1 + scale_mlp))) tanh(gate_mlp). The host gives each
  block's four rows with the norms' weights folded in: n1 = attention_norm1 (1 + scale_msa), g1 =
  attention_norm2 tanh(gate_msa), n2 = ffn_norm1 (1 + scale_mlp), g2 = ffn_norm2 tanh(gate_mlp), so a
  block is four RMSNorms by its inputs' weights. The modulations follow the timestep alone, and the
  scheduler's 12 steps are fixed (FlowMatchEuler, static shift 6 for every size: sigmas()), so
  they are computed here: ``time.f32`` holds each step's rows (model.json's time: the sigmas) (``mods``: the noise refiner's and the blocks', ``final``: dit_out's
  1 + scale).
- RoPE: three axes of 32, 48 and 48 (theta 256, pairs (2i, 2i + 1) of a head: iron_dit.head_perm).
  Caption row i is at (1 + i, 0, 0), the image's patch (h, w) at (L + 1, h, w), L the caption's
  rows rounded up to 32 (Ming's SEQ_MULTI_OF); the pads are masked (no keys).

The rows: the image's N patches padded to whole rounds of 512 (P: 4096 for every ~1 MP size, 1024
for 512 x 512); the caption a slot of ``caption_slot`` (1024) rows: 256 connector rows, then up to
768 prompt tokens. The keys of an attention are bounded to the real rows (nk, a word of each call):
the blocks' keys are packed as [the image's N, the caption's], as iron_flux3klein's singles.

Sizes: ``--size 1024 512 832x1248 ...`` makes one export of them all; the blocks' banks are the
first size's (weights stored once), other sizes' graphs are in sizes/WxH on them. Each size has its
VAE (sizes/WxH/vae); time.f32 is every size's.

The connector's rows: Ming's connector (Qwen2.5-1.5B over the learned queries' hidden states) gives
nearly the same rows for every prompt (1.5 % apart), and a picture drawn with another prompt's is
the same picture: fixed rows (data/ming_connector.bf16, ``--connector``) go in connector.f32, so the
text encoder runs the prompt's tokens alone and no connector runs.

The text encoder: text/ (export_text, TEXT_ARGS; --images: an edit's reference as image tokens).

An edit's reference (part edit, the ~1 MP sizes): the VAE's encoder (vae_enc) and the edit graphs of
two frames; and Ming's vision tower (vision/: vit_in, vit_blocks, vit_out of vit_grid's grid, each
size's on the first's banks), whose image tokens the text encoder reads before the instruction.

The VAE: Ming's AutoencoderKLQwenImage is Qwen-Image's (z 16, /8) with a 4-channel (RGBA) head:
iron_anima's decoder; its manifest's latents_std is 1 / scaling_factor (8.0064) and latents_mean 0.

  python tools/amd/iron_ming_dit.py ~/models/Ming-Image-0.2-Design OUT --size 1024 512
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Precision, Scratchpad
from iron.operators.copy import Copy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iron_shared  # noqa: E402
import iron_dit  # noqa: E402
import iron_flux2klein as k2  # noqa: E402
from iron_shared import bf, command_boundary, variant_bank  # noqa: E402
from iron_graph import bind_device, export_graph, write_check  # noqa: E402

ROUND = 512  # the attention's rows in whole rounds
SHORT_SLOT = 512  # the short caption slot's rows (blocks_c512): 256 connector rows + up to 256 tokens
SHORT_NAME = f"blocks_c{SHORT_SLOT}"
# Ming's connector rows every prompt takes (bf16, 256 x 2560): the mean of its connector's output
# over four prompts of different kinds (Ming's own code on the CPU in float32; each prompt's 0.8-1.1 %
# from the mean), MIT as the checkpoint
CONNECTOR = Path(__file__).resolve().parent / "data" / "ming_connector.bf16"
SEQ_MULTI_OF = 32  # Ming's: the caption's and the image's rows rounded up to this
PREC = Precision.MEDIUM


@dataclasses.dataclass(frozen=True)
class MingConfig:
    width: int = 1024
    height: int = 1024
    caption_slot: int = 1024  # the caption's rows in the graphs: 256 connector rows + up to 768 tokens
    connector: int = 256  # the connector's rows (Ming's learned queries, 16 x 16)
    hidden: int = 3840
    heads: int = 30
    head_dim: int = 128
    mlp: int = 10240
    latent: int = 64  # a patch: 2 x 2 x 16
    cap_dim: int = 2560
    vlm_dim: int = 6144  # hidden states 5, 12 and 20 of Ling side by side
    axes: tuple = (32, 48, 48)
    theta: float = 256.0
    eps: float = 1e-5
    layers: int = 30
    refiners: int = 2
    group: int = 2  # blocks a bank
    # the latents' frames: 1, or 2 for an edit (the picture's, then the reference's: Ming's
    # patchify_and_embed of the image and image_ref side by side on the frame axis)
    frames: int = 1

    @property
    def gh(self) -> int:
        return self.height // 16

    @property
    def gw(self) -> int:
        return self.width // 16

    @property
    def tokens(self) -> int:
        return self.frames * self.gh * self.gw

    @property
    def image_rows(self) -> int:
        return -(-self.tokens // ROUND) * ROUND

    @property
    def rows(self) -> int:
        return self.image_rows + self.caption_slot

    @property
    def max_text(self) -> int:
        return self.caption_slot - self.connector


@dataclasses.dataclass
class Formats:
    proj: str = "bfp16"  # the blocks' projections (iron_q4's bfp16, q8, q6, q4 or bf16)
    # the blocks' SwiGLU MLPs' (w1, w3, w2): q4 (two thirds of the weights; 6.6 -> 4.6 GB, the
    # pictures' text the same as bfp16's on Ming's prompts, the whole DiT in q4 not: 2026-11-29)
    mlp: str = "q4"
    mha: str = "qkpv"


FMT = Formats()


def caption_positions(c: MingConfig) -> np.ndarray:
    """The caption slot's rows' ids (1 + i, 0, 0)."""
    pos = np.zeros((c.caption_slot, 3))
    pos[:, 0] = 1 + np.arange(c.caption_slot)
    return pos


def image_positions(c: MingConfig, caption: int) -> np.ndarray:
    """The image's rows' ids (L + 1, h, w), L the caption's ``caption`` rows rounded up to 32; the
    pads' 0."""
    L = -(-caption // SEQ_MULTI_OF) * SEQ_MULTI_OF
    pos = np.zeros((c.image_rows, 3))
    n = c.gh * c.gw
    for f in range(c.frames):  # frame f at L + 1 + f (an edit's reference the second)
        pos[f * n : (f + 1) * n, 0] = L + 1 + f
        pos[f * n : (f + 1) * n, 1] = np.repeat(np.arange(c.gh), c.gw)
        pos[f * n : (f + 1) * n, 2] = np.tile(np.arange(c.gw), c.gh)
    return pos


def angles(c: MingConfig, pos: np.ndarray) -> np.ndarray:
    return iron_dit.rope_angles(c, pos)


# --- the DiT -----------------------------------------------------------------------------


def stream(c: MingConfig, w, p: str) -> k2._Stream:
    """A block's projections (Ming's TransformerBlock under prefix p)."""
    f = lambda n: np.asarray(w[p + n], np.float32)  # noqa: E731
    s = k2._Stream(c, f("attention.to_q.weight"), f("attention.to_k.weight"), f("attention.to_v.weight"),
                   f("attention.norm_q.weight"), f("attention.norm_k.weight"), o=f("attention.to_out.0.weight"))
    mf = FMT.mlp or FMT.proj
    s.gate, s.up, s.down = (iron_dit.qparam(f(n), mf) for n in ("feed_forward.w1.weight", "feed_forward.w3.weight",
                                                                 "feed_forward.w2.weight"))
    return s


def block(s, x, n1, g1, n2, g2, c: MingConfig, ang, ks, vs, nk, n: int, out, keys=None):
    """A TransformerBlock over x's n rows, its norms' weights n1, g1, n2, g2 (module docstring);
    the keys x's rows (or keys: runs (to, from, rows) of them packed so), the first nk. The result
    is in out (a state: a step may not write its input)."""
    H, D, E = c.heads, c.head_dim, c.hidden
    h = F.rms_norm(x, (E,), weight=n1, eps=c.eps)
    q, k, v = k2.qkv(s, h, c, ang)
    k, v = k.reshape(n, H, D), v.reshape(n, H, D)
    for to, at, rows in keys or ((0, 0, n),):
        ks[to : to + rows] = k[at : at + rows]
        vs[to : to + rows] = v[at : at + rows]
    o = iron_shared.dit_attention(q.reshape(n, H, D), ks[:nk], vs[:nk]).reshape(n, E)
    x = x + F.rms_norm(F.linear(o, s.o, precision=PREC), (E,), weight=g1, eps=c.eps)
    h = F.rms_norm(x, (E,), weight=n2, eps=c.eps)
    f = F.linear(k2.swiglu(s, h), s.down, precision=PREC)
    out[0:n] = x + F.rms_norm(f, (E,), weight=g2, eps=c.eps)
    return Copy.step(out[0:n])


class Caption(k2._Blocks):
    """The caption's rows, once a picture: cap_embedder of the connector's rows ``conn``
    (connector, 2560) and proj_directvlm of the prompt's hidden states ``h`` (max_text, 6144),
    then the context_refiner blocks over the slot (keys: the first nk, 256 + the prompt's)."""

    def __init__(self, c: MingConfig, w, mlp):
        self.c = c
        self.n = c.refiners
        f = lambda n: np.asarray(w[n], np.float32)  # noqa: E731
        self.cap_norm = k2.vec(f("cap_embedder.0.weight"))
        self.cap_w, self.cap_b = k2.vec(f("cap_embedder.1.weight")), k2.vec(f("cap_embedder.1.bias"))
        # the norm's weight folded into the Linear's columns (a weighted RMSNorm is at most 4096 wide)
        nw = np.asarray(mlp["proj_directvlm.0.weight"], np.float32)
        self.vlm_w = k2.vec(np.asarray(mlp["proj_directvlm.1.weight"], np.float32) * nw[None, :])
        self.vlm_b = k2.vec(np.asarray(mlp["proj_directvlm.1.bias"], np.float32))
        for j in range(self.n):
            p = f"context_refiner.{j}."
            self.put(j, "c", stream(c, w, p))
            for name in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
                setattr(self, f"b{j}_{name}", k2.vec(f(p + name + ".weight")))
        n, H, D = c.caption_slot, c.heads, c.head_dim
        self.x = iron.state((n, c.hidden))
        self.ks, self.vs = iron.state((n, H, D)), iron.state((n, H, D))
        self.out = iron.state((n, c.hidden))

    def body(self, conn, h, angles, *, nk: Scratchpad[np.int32]):
        c = self.c
        P = Precision.HIGHEST
        C = c.connector
        a = F.rms_norm(conn, (c.cap_dim,), weight=self.cap_norm, eps=c.eps)
        self.x[0:C] = F.linear(a, self.cap_w, self.cap_b, precision=P)
        b = F.rms_norm(h, (c.vlm_dim,), eps=1e-5)
        self.x[C : c.caption_slot] = F.linear(b, self.vlm_w, self.vlm_b, precision=P)
        x = Copy.step(self.x[0 : c.caption_slot])
        for j in range(self.n):
            norms = [getattr(self, f"b{j}_{name}") for name in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")]
            x = block(self.s(j, "c"), x, *norms, c, angles, self.ks, self.vs, nk, c.caption_slot, self.out)
            command_boundary()
        return x


class Blocks(k2._Blocks):
    """``n`` modulated blocks (the noise refiner's over the image's rows, or the blocks' over
    [image rows, caption slot]) from block ``first`` of ``prefix``; ``mods`` (n x 4 hidden): each
    block's n1, g1, n2, g2; ``angles`` (rows, head_dim); keys the first nk, packed as [the image's
    N, the caption's] where the rows hold both."""

    def __init__(self, c: MingConfig, prefix: str, n: int, rows: int, first: int = 0, w=None, joint: bool = False):
        self.c, self.n, self.rows, self.joint = c, n, rows, joint
        for j in range(n):
            self.put(j, "b", stream(c, w, f"{prefix}.{first + j}."))
        H, D = c.heads, c.head_dim
        self.ks, self.vs = iron.state((rows, H, D)), iron.state((rows, H, D))
        self.out = iron.state((rows, c.hidden))

    def body(self, x, mods, angles, *, nk: Scratchpad[np.int32]):
        c = self.c
        E, N, P = c.hidden, c.tokens, c.image_rows
        keys = ((0, 0, N), (N, P, c.caption_slot)) if self.joint and N < P else None
        for j in range(self.n):
            m = [mods[(4 * j + r) * E : (4 * j + r + 1) * E] for r in range(4)]
            x = block(self.s(j, "b"), x, *m, c, angles, self.ks, self.vs, nk, self.rows, self.out, keys)
            command_boundary()
        return x


class DitIn(iron.Graph):
    """all_x_embedder of the image's patches (rows, 64)."""

    def __init__(self, c: MingConfig, w):
        self.w = k2.vec(w["all_x_embedder.2-1.weight"])
        self.b = k2.vec(w["all_x_embedder.2-1.bias"])

    def body(self, x):
        return F.linear(x, self.w, self.b, precision=Precision.HIGHEST)


class DitOut(iron.Graph):
    """all_final_layer: layer norm without weights (eps 1e-6) times ``scale`` (1 + the host's
    adaLN), Linear to the patches (64)."""

    def __init__(self, c: MingConfig, w):
        self.c = c
        self.w = k2.vec(w["all_final_layer.2-1.linear.weight"])
        self.b = k2.vec(w["all_final_layer.2-1.linear.bias"])

    def body(self, x, scale):
        h = F.layer_norm(x, (self.c.hidden,), weight=scale, eps=1e-6)
        return F.linear(h, self.w, self.b, precision=Precision.HIGHEST)


# --- the timesteps -----------------------------------------------------------------------


def sigmas(steps: int, shift: float = 6.0) -> np.ndarray:
    """FlowMatchEulerDiscreteScheduler's sigmas (steps + 1) as Ming's pipeline gets them: it sets
    sigma_min 0 and asks for dynamic shifting by writing the scheduler's config, which the
    scheduler (made already) does not read, so every size takes the static shift: sigma =
    linspace(1, 0, steps), shift sigma / (1 + (shift - 1) sigma), then 0 (checked against diffusers
    0.36). The last step is from 0 to 0: it leaves the latents as they are."""
    s = np.linspace(1.0, 0.0, steps)
    s = shift * s / (1 + (shift - 1) * s)
    return np.append(s, 0.0)


def time_rows(c: MingConfig, w, steps: int) -> dict:
    """Each step's sigma and modulation rows (module docstring): mods (steps, refiners + layers,
    4, hidden), final (steps, hidden), float32; the same for every size."""
    f = lambda n: np.asarray(w[n], np.float64)  # noqa: E731
    sig = sigmas(steps)
    E = c.hidden
    blocks = [f"noise_refiner.{i}." for i in range(c.refiners)] + [f"layers.{i}." for i in range(c.layers)]
    ada = [(f(p + "adaLN_modulation.0.weight"), f(p + "adaLN_modulation.0.bias")) for p in blocks]
    norms = [[f(p + n + ".weight") for n in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")] for p in blocks]
    fw, fb = f("all_final_layer.2-1.adaLN_modulation.1.weight"), f("all_final_layer.2-1.adaLN_modulation.1.bias")
    w0, b0 = f("t_embedder.mlp.0.weight"), f("t_embedder.mlp.0.bias")
    w2, b2 = f("t_embedder.mlp.2.weight"), f("t_embedder.mlp.2.bias")
    mods = np.zeros((steps, len(blocks), 4, E), np.float32)
    final = np.zeros((steps, E), np.float32)
    for i in range(steps):
        t = (1000 - sig[i] * 1000) / 1000 * 1000  # the pipeline's (1000 - timestep) / 1000, times t_scale
        e = iron_dit.timestep_sinusoid(t).astype(np.float64) @ w0.T + b0
        e = e / (1 + np.exp(-e))
        cvec = e @ w2.T + b2  # adaln_input (256)
        for b, ((aw, ab), nw) in enumerate(zip(ada, norms)):
            sm, gm, sp, gp = np.split(cvec @ aw.T + ab, 4)
            mods[i, b] = [nw[0] * (1 + sm), nw[1] * np.tanh(gm), nw[2] * (1 + sp), nw[3] * np.tanh(gp)]
        sc = cvec / (1 + np.exp(-cvec))
        final[i] = 1 + (sc @ fw.T + fb)
    return dict(sigmas=sig.astype(np.float32), mods=mods, final=final)


# --- the export --------------------------------------------------------------------------


def dit_weights(root: Path):
    return iron_dit.Checkpoint(root / "transformer", random=ARGS.random)


def mlp_weights(root: Path):
    cls = iron_shared.RandomWeights if ARGS.random else iron_shared.Safetensors
    return cls(root / "mlp" / "model.safetensors")


def export_dit(root: Path, out: Path, c: MingConfig, check: bool, first: MingConfig | None, sized: str) -> None:
    """The DiT's graphs of c's size (iron_flux3klein.export_dit's way): the first size every graph
    and the blocks' banks; another size, in sized, the graphs whose rows differ, on the first's
    banks."""
    w = dit_weights(root)
    rng = np.random.default_rng(0)
    meta = dict(config=dict(dataclasses.asdict(c), image_rows=c.image_rows, tokens=c.tokens), weights=FMT.proj, mlp=FMT.mlp or FMT.proj, mha=FMT.mha)
    E, N, P, T = c.hidden, c.tokens, c.image_rows, c.caption_slot
    first_size = first is None
    own_rows = first_size or P != first.image_rows
    at = lambda name: name if first_size else f"{sized}/{name}"  # noqa: E731
    small = []
    if own_rows:
        small += [
            ("dit_in", at("dit_in"), lambda: DitIn(c, w), dict(x=(P, c.latent)),
             lambda: (dict(x=bf(rng.standard_normal((P, c.latent)))), {})),
            ("dit_out", at("dit_out"), lambda: DitOut(c, w), dict(x=(P, E), scale=(E,)),
             lambda: (dict(x=bf(rng.standard_normal((P, E))), scale=bf(1 + 0.1 * rng.standard_normal(E))), {})),
        ]
    if first_size:
        small.insert(0, ("caption", "caption", lambda: Caption(c, w, mlp_weights(root)),
                         dict(conn=(c.connector, c.cap_dim), h=(c.max_text, c.vlm_dim), angles=(T, c.head_dim)),
                         lambda: (dict(conn=bf(rng.standard_normal((c.connector, c.cap_dim))),
                                       h=bf(rng.standard_normal((c.max_text, c.vlm_dim))),
                                       angles=bf(angles(c, caption_positions(c)))), dict(nk=c.connector + 40))))
    for part, name, make, shapes, inputs in small:
        if part not in ARGS.parts:
            continue
        t0 = time.time()
        g = make()
        cg = g.compile(**shapes)
        m = export_graph(cg, out / name, Path(name).name, meta)
        print(f"{name}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if check:
            x, values = inputs()
            write_check(g, m, out / name, x, values)
    ang_joint = angles(c, np.concatenate([image_positions(c, c.connector + 40), caption_positions(c)]))
    blocks = []
    if own_rows:
        blocks.append(("noise", at("noise"), lambda i: Blocks(c, "noise_refiner", c.refiners, P, 0, w), P, 1, c.refiners,
                       angles(c, image_positions(c, c.connector + 40)), N))
    blocks.append(("blocks", at("blocks"), lambda i: Blocks(c, "layers", c.group, c.rows, i, w, joint=True), c.rows,
                   c.layers // c.group, c.group, ang_joint, N + c.connector + 40))
    # the blocks again over a caption slot of SHORT_SLOT rows, for prompts of up to SHORT_SLOT - 256
    # tokens (most): 4608 rows at ~1 MP, not 5120 (the blocks' time is their rows'), on the same banks
    cs = dataclasses.replace(c, caption_slot=SHORT_SLOT)
    blocks.append(("blocks", at(SHORT_NAME), lambda i: Blocks(cs, "layers", cs.group, cs.rows, i, w, joint=True), cs.rows,
                   cs.layers // cs.group, cs.group,
                   angles(cs, np.concatenate([image_positions(cs, cs.connector + 40), caption_positions(cs)])),
                   N + cs.connector + 40))
    if "edit" in ARGS.parts and c.gh * c.gw >= 4096 - ROUND:  # ~1 MP sizes: Ming edits at 1024
        # an edit: the latents' two frames (the picture's, then the reference's), dit_in and the
        # noise refiner over their rows, the blocks over them and the caption slot, on the same
        # banks; dit_out takes the first frame's rows (the size's own)
        ce = dataclasses.replace(c, frames=2)
        Pe, Ne = ce.image_rows, ce.tokens
        small_edit = ("edit_dit_in", at("edit_dit_in"), lambda: DitIn(ce, w), dict(x=(Pe, ce.latent)))
        t0 = time.time()
        g = small_edit[2]()
        m = export_graph(g.compile(**small_edit[3]), out / small_edit[1], small_edit[0], dict(meta, config=dict(
            dataclasses.asdict(ce), image_rows=Pe, tokens=Ne)))
        print(f"{small_edit[1]}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        blocks.append(("noise", at("edit_noise"), lambda i: Blocks(ce, "noise_refiner", ce.refiners, Pe, 0, w), Pe, 1,
                       ce.refiners, angles(ce, image_positions(ce, ce.connector + 40)), Ne))
        blocks.append(("blocks", at("edit_blocks"), lambda i: Blocks(ce, "layers", ce.group, ce.rows, i, w, joint=True),
                       ce.rows, ce.layers // ce.group, ce.group,
                       angles(ce, np.concatenate([image_positions(ce, ce.connector + 40), caption_positions(ce)])),
                       Ne + ce.connector + 40))
    for part, name, make, rows, groups, group, ang, nk in blocks:
        if part not in ARGS.parts and Path(name).name not in ARGS.parts and not (
                "edit" in ARGS.parts and Path(name).name.startswith("edit_")):  # --parts blocks_c512: those alone
            continue
        t0 = time.time()
        g = make(0)
        cg = g.compile(x=(rows, E), mods=(4 * group * E,), angles=(rows, c.head_dim))
        d = out / name
        gc = g.c  # the graph's own shape (an edit's two frames)
        m = export_graph(cg, d, Path(name).name, dict(meta, config=dict(dataclasses.asdict(gc), image_rows=gc.image_rows,
                                                                        tokens=gc.tokens), groups=groups, group=group, rows=rows))
        print(f"{name}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        variants = [{k: b["image"] for k, b in m["banks"].items()}]
        shared = name != part and iron_dit.share_banks(m, d, out / part)
        if shared:
            rel = "../" * name.count("/") + f"../{part}/"
            variants = [{k: f.replace(f"../{part}/", rel) for k, f in v.items()} for v in shared]
            for b in m["banks"].values():
                if b.get("image"):
                    b["image"] = b["image"].replace(f"../{part}/", rel)
            print(f"{name}: the banks are {part}'s: stored once", flush=True)
        for i in range(1, 1 if ARGS.one_group or shared else groups):
            variants.append(variant_bank(cg, make(i * group), d, f"bank_g{i}"))
            print(f"{name}: bank of blocks {i * group}..{(i + 1) * group - 1}", flush=True)
        m["variants"] = variants
        (d / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        if check:
            mods = np.concatenate([1 + 0.1 * rng.standard_normal(E) for _ in range(4 * group)])
            write_check(g, m, d, dict(x=bf(rng.standard_normal((rows, E))), mods=bf(mods), angles=bf(ang)), dict(nk=nk))
    if first_size:  # time.f32: every step's mods then every step's final, float32 (shapes in model.json)
        tr = time_rows(c, w, ARGS.steps)
        with open(out / "time.f32", "wb") as fh:
            fh.write(np.ascontiguousarray(tr["mods"], np.float32).tobytes())
            fh.write(np.ascontiguousarray(tr["final"], np.float32).tobytes())
        TIME.update(sigmas=[float(x) for x in tr["sigmas"]], mods=list(tr["mods"].shape), final=list(tr["final"].shape))


def export_vae(root: Path, out: Path, width: int, height: int, check: bool, only: list | None, name: str) -> None:
    """iron_anima's Qwen-Image decoder of Ming's VAE (4-channel head), in stages."""
    cls = iron_shared.RandomWeights if ARGS.random else iron_shared.Safetensors
    w = cls(root / "vae" / "diffusion_pytorch_model.safetensors")
    cfg = json.loads((root / "vae" / "config.json").read_text())
    z, sf = cfg["z_dim"], cfg["scaling_factor"]
    cfg = dict(cfg, latents_mean=[float(cfg.get("shift_factor") or 0.0)] * z, latents_std=[1.0 / sf] * z)
    stages = iron_shared.vae_stages(width, height)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, (ops, g) in enumerate(stages):
        if only and i not in only:
            continue
        t0 = time.time()
        st = iron_shared.VaeStage(ops, g, w, cfg)
        cg = st.compile(x=(g.rows, g.C))
        go = st.g_out if ops[-1][0] != "head" else None
        meta = dict(stage=i, ops=[list(o) for o in ops], grid_in=dataclasses.asdict(g),
                    grid_out=None if go is None else dataclasses.asdict(go), pad=iron_shared.VAE_PAD,
                    width=width, height=height, latents_mean=cfg["latents_mean"], latents_std=cfg["latents_std"])
        m = export_graph(cg, d / f"s{i}", f"vae_s{i}", meta)
        print(f"{name} s{i}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if check:
            x = np.zeros((g.rows, g.C), np.float32)
            for y in range(g.H):
                x[g.pixel(y, 0) : g.pixel(y, 0) + g.W] = rng.standard_normal((g.W, g.C))
            if ops[0][0] == "in":
                x[:, 16:] = 0
            write_check(st, m, d / f"s{i}", dict(x=bf(x)))
    (d / "manifest.json").write_text(json.dumps(dict(stages=len(stages), width=width, height=height, pad=iron_shared.VAE_PAD,
                                                     channels=4, latents_mean=cfg["latents_mean"],
                                                     latents_std=cfg["latents_std"]), indent=1) + "\n")


# The text encoder (iron_bailing.py through iron_export_lm.py iron_bailing:Bailing, in text/): q4nx experts in 4
# places every layer shares (a prompt runs a layer at a time), q, k and v in q8, o_proj and layer 0's
# MLP in q4, no head, hidden states 5, 12 and 20 out; a context of 1024 (the caption slot takes up
# to 768 tokens of the prompt). On Ming's prompts its NPU buffers peak at 472 MiB.
TEXT_ARGS = ["--q4", "--attn", "q8", "--attn-o", "q4", "--mlp", "q4", "--expert-places", "4", "--shared-places",
             "--images", "--max-seq-len", "1024", "--prefill-chunk", "1024"]


def export_text(root: Path, out: Path, c: MingConfig) -> None:
    """text/: Ming's language model exported by iron_export_lm.py iron_bailing:Bailing (TEXT_ARGS) from a
    checkpoint folder of mllm/ (ming_ling_checkpoint.py), in a process of its own (IRON's installs
    are global)."""
    import subprocess

    here = Path(__file__).resolve().parent
    ckpt = out / "ling-checkpoint"
    subprocess.run([sys.executable, str(here / "ming_ling_checkpoint.py"), str(root), str(ckpt)], check=True)
    if c.max_text > 1024:
        raise SystemExit(f"the caption slot's {c.max_text} tokens pass the text encoder's context of 1024")
    t0 = time.time()
    subprocess.run([sys.executable, str(here / "iron_export_lm.py"), "iron_bailing:Bailing", str(ckpt), str(out / "text"), *TEXT_ARGS,
                    "--device", ARGS.device, "--cols", str(ARGS.cols)], check=True)
    import shutil

    shutil.rmtree(ckpt)  # links to mllm/'s files
    print(f"text: exported in {time.time() - t0:.0f} s", flush=True)


# --- the vision tower (an edit's reference as the text encoder's image tokens) --------------


@dataclasses.dataclass(frozen=True)
class VitConfig:
    """Qwen2.5-VL's vision tower as Ming holds it (vision.*, linear_proj.*) on a grid of gh x gw
    patches of 14 pixels, both multiples of 8 (a window of 112 pixels, 8 x 8 patches, is always
    whole: an attention of its 64 rows; the full-attention blocks over every patch): vit_grid's of
    a size."""

    gh: int = 48
    gw: int = 48
    hidden: int = 1280
    heads: int = 16
    head_dim: int = 80  # padded to PAD_DIM in the projections (IRON's MHA takes multiples of 64)
    mlp: int = 3456
    depth: int = 32
    group: int = 8  # blocks a graph: 7 windowed, then 1 full (fullatt_block_indexes 7, 15, 23, 31)
    patch_in: int = 1176  # 3 x 2 x 14 x 14
    merged: int = 8192  # the merger's out
    text: int = 2048  # linear_proj's out: the language model's hidden size
    eps: float = 1e-6
    theta: float = 10000.0

    @property
    def rows(self) -> int:
        return self.gh * self.gw

    @property
    def windows(self) -> int:
        return (self.gh // 8) * (self.gw // 8)


VIT_PAD_DIM = 128  # a head's features in the graphs: its 80, padded with zeros


def vit_head_perm(c: VitConfig) -> np.ndarray:
    """Where each of a head's 80 features goes in its 128: rotate_half's pair (i, i + 40) at IRON's
    RoPE pair (i, i + 64); the others zero (index -1)."""
    D, P = c.head_dim, VIT_PAD_DIM
    perm = -np.ones(P, np.int64)
    perm[: D // 2] = np.arange(D // 2)
    perm[P // 2 : P // 2 + D // 2] = np.arange(D // 2, D)
    return perm


def vit_pad_rows(w: np.ndarray, c: VitConfig) -> np.ndarray:
    """A projection's out-features (heads x 80, ...) as heads x 128 (vit_head_perm), zeros between."""
    perm = vit_head_perm(c)
    w = np.asarray(w, np.float32).reshape(c.heads, c.head_dim, *w.shape[1:])
    out = np.zeros((c.heads, VIT_PAD_DIM) + w.shape[2:], np.float32)
    keep = perm >= 0
    out[:, keep] = w[:, perm[keep]]
    return out.reshape(c.heads * VIT_PAD_DIM, *w.shape[2:])


def vit_angles(c: VitConfig, pos: np.ndarray) -> np.ndarray:
    """IRON's RoPE table (rows, 128) of the patches' (h, w) positions pos: frequency j < 20 of h, j
    < 40 of w (Qwen2_5_VisionRotaryEmbedding of head_dim / 2), the padded pairs angle 0."""
    half = c.head_dim // 2  # 40: 20 frequencies an axis
    inv = 1.0 / (c.theta ** (np.arange(0, half, 2, dtype=np.float64) / half))  # (20,)
    ang = np.zeros((pos.shape[0], VIT_PAD_DIM // 2))
    ang[:, : half // 2] = pos[:, 0:1] * inv
    ang[:, half // 2 : half] = pos[:, 1:2] * inv
    out = np.empty((pos.shape[0], VIT_PAD_DIM), np.float32)
    out[:, ::2] = np.cos(ang)
    out[:, 1::2] = np.sin(ang)
    return out


def vit_vec(w):
    return iron.param(bf(np.asarray(w, np.float32)))


class VitIn(iron.Graph):
    """patch_embed of the patches (rows, 1280: their 1176 values, zeros after)."""

    def __init__(self, c: VitConfig, w):
        pe = np.asarray(w["vision.patch_embed.proj.weight"], np.float32).reshape(c.hidden, -1)
        full = np.zeros((c.hidden, c.hidden), np.float32)
        full[:, : pe.shape[1]] = pe
        self.w = vit_vec(full)

    def body(self, x):
        return F.linear(x, self.w, precision=Precision.HIGHEST)


class VitBlocks(iron.Graph):
    """``group`` vision blocks from block ``first`` over the patches in window order (rows, 1280):
    each x += proj(attention(norm1 x)); x += MLP(norm2 x). The first group - 1 attend within each
    window of 64 rows (the windows made heads of one attention), the last over every row."""

    def __init__(self, c: VitConfig, first: int, w):
        self.c = c
        P = VIT_PAD_DIM
        scale = (P / c.head_dim) ** 0.5  # IRON's MHA scales by 1 / sqrt(128): 1 / sqrt(80) folded in
        f = lambda n: np.asarray(w[n], np.float32)  # noqa: E731
        for j in range(c.group):
            p = f"vision.blocks.{first + j}."
            qkv, qb = f(p + "attn.qkv.weight"), f(p + "attn.qkv.bias")
            E = c.hidden
            for i, n in enumerate("qkv"):
                wt = vit_pad_rows(qkv[i * E : (i + 1) * E], c)
                bt = vit_pad_rows(qb[i * E : (i + 1) * E], c)
                if n == "q":
                    wt, bt = wt * scale, bt * scale
                setattr(self, f"b{j}_{n}", vit_vec(wt))
                setattr(self, f"b{j}_{n}b", vit_vec(bt))
            proj = f(p + "attn.proj.weight")  # (E, heads x 80): its in-features padded as q's
            setattr(self, f"b{j}_o", vit_vec(vit_pad_rows(proj.T, c).T))
            setattr(self, f"b{j}_ob", vit_vec(f(p + "attn.proj.bias")))
            for n in ("gate", "up", "down"):
                setattr(self, f"b{j}_{n}", vit_vec(f(p + f"mlp.{n}_proj.weight")))
                setattr(self, f"b{j}_{n}b", vit_vec(f(p + f"mlp.{n}_proj.bias")))
            setattr(self, f"b{j}_n1", vit_vec(f(p + "norm1.weight")))
            setattr(self, f"b{j}_n2", vit_vec(f(p + "norm2.weight")))
        self.out = iron.state((c.rows, c.hidden))

    def body(self, x, angles):
        import iron_mha
        from iron_shared import tap

        c = self.c
        N, E, H, P = c.rows, c.hidden, c.heads, VIT_PAD_DIM
        C, W = H * P, c.windows
        prec = Precision.HIGHEST
        g = lambda j, n: getattr(self, f"b{j}_{n}")  # noqa: E731
        for j in range(c.group):
            h = F.rms_norm(x, (E,), weight=g(j, "n1"), eps=c.eps)
            q, k, v = (F.linear(h, g(j, n), g(j, n + "b"), precision=prec) for n in "qkv")
            q = F.rope(q.reshape(N * H, P), angles).reshape(N, C)
            k = F.rope(k.reshape(N * H, P), angles).reshape(N, C)
            if j < c.group - 1:  # within each window: (64 rows, windows x heads)
                win = lambda t: Copy.step(t, src=tap((N, C), 0, [64, W, C], [C, 64 * C, 1])).reshape(64, W * H, P)  # noqa: E731
                # a window's 64 rows are one round of one pipeline (MHA wants whole rounds of 64 on each)
                o = iron_mha.ImageMHA.step(win(q), win(k), win(v), heads_interleaved=True, kv_interleaved=True,
                                           causal=False, num_pipelines=1, B_q=32, pv_cores=2, qk_bfp16=False,
                                           pv_bfp16=False, exp=iron_mha.EXP[0])
                o = Copy.step(o.reshape(64, W * C), src=tap((64, W * C), 0, [W, 64, C], [C, W * C, 1])).reshape(N, C)
            else:
                # whole rounds of 64 rows on each pipeline: 2304 rows = 36 rounds, 4 pipelines
                pipes = next(n for n in (8, 4, 2, 1) if N % (64 * n) == 0)
                o = iron_mha.ImageMHA.step(q.reshape(N, H, P), k.reshape(N, H, P), v.reshape(N, H, P),
                                           heads_interleaved=True, kv_interleaved=True, causal=False,
                                           num_pipelines=pipes, B_q=32, pv_cores=2, qk_bfp16=False,
                                           pv_bfp16=False, exp=iron_mha.EXP[0]).reshape(N, C)
            x = x + F.linear(o, g(j, "o"), g(j, "ob"), precision=prec)
            h = F.rms_norm(x, (E,), weight=g(j, "n2"), eps=c.eps)
            a = F.silu(F.linear(h, g(j, "gate"), g(j, "gateb"), precision=prec)) * F.linear(h, g(j, "up"), g(j, "upb"), precision=prec)
            self.out[0:N] = x + F.linear(a, g(j, "down"), g(j, "downb"), precision=prec)
            x = Copy.step(self.out[0:N])
            command_boundary()
        return x


class VitOut(iron.Graph):
    """The merger (ln_q, each merged unit's 4 patches side by side, Linear, GELU, Linear) and
    linear_proj (Linear, GELU, Linear) of the patches in window order: (rows / 4, 2048), in the
    windows' order of merged units (the host puts them back and L2-normalizes them). IRON's GEMM at
    full precision takes up to about 2048 out-features (more ran out of a shim tile's buffer
    descriptors), so the merger's 5120 and 8192 are pieces: the next Linear sums its pieces'
    products (no concatenation)."""

    P0, P2 = 2560, 2048  # the merger's two Linears' out pieces

    def __init__(self, c: VitConfig, w):
        self.c = c
        f = lambda n: np.asarray(w[n], np.float32)  # noqa: E731
        self.ln = vit_vec(f("vision.merger.ln_q.weight"))
        m0, m0b = f("vision.merger.mlp.0.weight"), f("vision.merger.mlp.0.bias")
        m2, m2b = f("vision.merger.mlp.2.weight"), f("vision.merger.mlp.2.bias")
        p0, p0b = f("linear_proj.0.weight"), f("linear_proj.0.bias")
        self.n0, self.n2 = m0.shape[0] // self.P0, m2.shape[0] // self.P2
        for i in range(self.n0):
            r = slice(i * self.P0, (i + 1) * self.P0)
            setattr(self, f"m0_{i}", vit_vec(m0[r]))
            setattr(self, f"m0b_{i}", vit_vec(m0b[r]))
        for j in range(self.n2):
            r = slice(j * self.P2, (j + 1) * self.P2)
            for i in range(self.n0):
                setattr(self, f"m2_{j}_{i}", vit_vec(m2[r, i * self.P0 : (i + 1) * self.P0]))
            setattr(self, f"m2b_{j}", vit_vec(m2b[r]))
            setattr(self, f"p0_{j}", vit_vec(p0[:, r]))
        self.p0b = vit_vec(p0b)
        self.p2, self.p2b = vit_vec(f("linear_proj.2.weight")), vit_vec(f("linear_proj.2.bias"))

    def body(self, x):
        c = self.c
        prec = Precision.HIGHEST
        g = lambda n: getattr(self, n)  # noqa: E731
        h = F.rms_norm(x, (c.hidden,), weight=self.ln, eps=c.eps).reshape(c.rows // 4, 4 * c.hidden)
        a = [F.gelu(F.linear(h, g(f"m0_{i}"), g(f"m0b_{i}"), precision=prec), approximate="none") for i in range(self.n0)]
        z = None
        for j in range(self.n2):
            y = F.linear(a[0], g(f"m2_{j}_0"), g(f"m2b_{j}"), precision=prec)
            for i in range(1, self.n0):
                y = y + F.linear(a[i], g(f"m2_{j}_{i}"), precision=prec)
            t = F.linear(y, g(f"p0_{j}"), self.p0b if j == 0 else None, precision=prec)
            z = t if z is None else z + t
        z = F.gelu(z, approximate="none")
        return F.linear(z, self.p2, self.p2b, precision=prec)


def vit_grid(width: int, height: int) -> tuple[int, int]:
    """The vision tower's grid (patches high, wide) of a reference drawn at width x height: Ming's
    processor's sides (process_vision_info's smart_resize, then the image processor's to 451584
    pixels: whole 28s) rounded to whole windows of 112 pixels (8 patches), as the graphs take
    them (Ming's own keep 28s: a window cut at the edge)."""
    import math

    def smart(h, w, factor, lo, hi):
        hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
        if hb * wb > hi:
            beta = math.sqrt(h * w / hi)
            hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
        elif hb * wb < lo:
            beta = math.sqrt(lo / (h * w))
            hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
        return hb, wb

    h1, w1 = smart(height, width, 28, 4 * 28 * 28, 1024 * 28 * 28)
    h2, w2 = smart(h1, w1, 28, 451584, 451584)
    # the windows nearest the aspect of about as many (within a quarter of Ming's area)
    area, want = h2 * w2 / 112**2, math.log(h2 / w2)
    best = min(((a, b) for a in range(1, 13) for b in range(1, 13) if abs(a * b - area) <= area / 4),
               key=lambda ab: (round(abs(math.log(ab[0] / ab[1]) - want), 6), abs(ab[0] * ab[1] - area)))
    return 8 * best[0], 8 * best[1]


def shared_with(m: dict, d: Path, first: Path):
    """iron_dit.share_banks of graph dir d (manifest m) on the same graph's in first, the paths
    made relative to d: the variants, or None (d keeps its own)."""
    import os

    shared = iron_dit.share_banks(m, d, first)
    if not shared:
        return None
    rel = os.path.relpath(first, d) + "/"
    fix = lambda f: f.replace(f"../{first.name}/", rel)  # noqa: E731
    for b in m["banks"].values():
        if b.get("image"):
            b["image"] = fix(b["image"])
    return [{k: fix(f) for k, f in v.items()} for v in shared]


def export_vit(ckpt: Path, out: Path, c: VitConfig, check: bool, name: str, first: str | None = None) -> None:
    """name/: vit_in, vit_blocks (a group of blocks a bank variant) and vit_out of grid c; with
    first (another size's vision/), on its banks where they are byte for byte its."""
    w = iron_dit.Checkpoint(ckpt / "mllm", random=ARGS.random)
    d = out / name
    rng = np.random.default_rng(0)
    meta = dict(config=dataclasses.asdict(c))
    t0 = time.time()

    def write(m, gname, variants):
        """m's manifest: on first's banks where they are its, else variants (None: one bank)."""
        shared = shared_with(m, d / gname, out / first / gname) if first else None
        if shared:
            print(f"{name}/{gname}: the banks are {first}'s: stored once", flush=True)
            m["variants"] = shared
        elif variants:
            m["variants"] = variants
        (d / gname / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        return shared is not None

    for gname, make, shapes in (("vit_in", lambda: VitIn(c, w), dict(x=(c.rows, c.hidden))),
                                ("vit_out", lambda: VitOut(c, w), dict(x=(c.rows, c.hidden)))):
        g = make()
        m = export_graph(g.compile(**shapes), d / gname, gname, meta)
        print(f"{name}/{gname}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if first:
            write(m, gname, None)
            m.pop("variants", None)  # one bank: no variants
            (d / gname / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        if check:
            write_check(g, m, d / gname, dict(x=bf(0.1 * rng.standard_normal((c.rows, c.hidden)))))
    g = VitBlocks(c, 0, w)
    cg = g.compile(x=(c.rows, c.hidden), angles=(c.rows, VIT_PAD_DIM))
    groups = c.depth // c.group
    m = export_graph(cg, d / "vit_blocks", "vit_blocks", dict(meta, groups=groups, group=c.group))
    print(f"{name}/vit_blocks: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
    if not (first and write(m, "vit_blocks", None)):
        variants = [{k: b["image"] for k, b in m["banks"].items()}]
        for i in range(1, 1 if ARGS.one_group else groups):
            variants.append(variant_bank(cg, VitBlocks(c, i * c.group, w), d / "vit_blocks", f"bank_g{i}"))
        m["variants"] = variants
        (d / "vit_blocks" / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    if check:
        pos = np.stack(np.meshgrid(np.arange(c.gh), np.arange(c.gw), indexing="ij"), -1).reshape(-1, 2)
        write_check(g, m, d / "vit_blocks", dict(x=bf(rng.standard_normal((c.rows, c.hidden))),
                                                  angles=bf(vit_angles(c, pos.astype(np.float64)))))


# --- the VAE's encoder (an edit's reference) ------------------------------------------------


def make_enc_stage():
    """The Qwen-Image VAE's encoder in stages (iron_shared.VaeStage's grids, norms and causal
    convolutions' last temporal tap), for an edit's reference: ("enc_in",) conv_in of the RGBA
    pixels (in a grid of 64 channels); ("res", path, cin, cout); ("attn", path) (the mid block's);
    ("down", path, c) a resample's 3 x 3 convolution of stride 2 padded on the right and below
    (iron_flux2klein's Downsample2D; a frame's resample, so its time_conv is not run);
    ("enc_head",) norm_out, SiLU, conv_out and quant_conv folded: the latents' means times the
    scaling factor (Ming's pipeline takes the mode), the first 16 of 64 channels."""
    from iron_shared import GridShape, attn_rows, tap

    class QwenEncStage(iron_shared.VaeStage):
        def __init__(self, ops: list, g, w, vae_cfg: dict):
            self.ops, self.g_in = ops, g
            self.params, self._index, self.states = [], {}, []
            f = lambda n: np.asarray(w[n], np.float32)  # noqa: E731
            gg = g
            for op in ops:
                kind = op[0]
                if kind == "enc_in":
                    self._conv3("conv_in", w, "encoder.conv_in", 64)
                    gg = GridShape(gg.H, gg.W, f("encoder.conv_in.weight").shape[0])
                elif kind == "res":
                    _, path, cin, cout = op
                    self._param(f"{path}.norm1", f(f"{path}.norm1.gamma").reshape(-1))
                    self._conv3(f"{path}.conv1", w, f"{path}.conv1", cin)
                    self._param(f"{path}.norm2", f(f"{path}.norm2.gamma").reshape(-1))
                    self._conv3(f"{path}.conv2", w, f"{path}.conv2", cout)
                    if cin != cout:
                        self._param(f"{path}.sc.w", f(f"{path}.conv_shortcut.weight")[:, :, 0, 0, 0])
                        self._param(f"{path}.sc.b", f(f"{path}.conv_shortcut.bias"))
                    gg = GridShape(gg.H, gg.W, cout)
                elif kind == "attn":
                    _, path = op
                    self._param(f"{path}.norm", f(f"{path}.norm.gamma").reshape(-1))
                    qkv = f(f"{path}.to_qkv.weight")[:, :, 0, 0]
                    qb = f(f"{path}.to_qkv.bias")
                    C = qkv.shape[1]
                    for i, n in enumerate("qkv"):
                        self._param(f"{path}.{n}.w", qkv[i * C : (i + 1) * C])
                        self._param(f"{path}.{n}.b", qb[i * C : (i + 1) * C])
                    self._param(f"{path}.proj.w", f(f"{path}.proj.weight")[:, :, 0, 0])
                    self._param(f"{path}.proj.b", f(f"{path}.proj.bias"))
                    n = gg.H * gg.W
                    pr = attn_rows(n)
                    if pr != n:  # attn_masked's constants
                        self._param(f"eye{C}", np.eye(C, dtype=np.float32))
                        m = np.zeros((pr, 64), np.float32)
                        m[n:, 0] = -30000.0
                        self._param(f"mask{n}", m)
                        self._param("ones256x64", np.ones((256, 64), np.float32))
                elif kind == "down":
                    _, path, c = op
                    wt = f(f"{path}.resample.1.weight")  # (c, c, 3, 3): a 2-D convolution
                    self._conv_weight(f"{path}.down", wt.transpose(0, 2, 3, 1).reshape(c, -1))
                    self._param(f"{path}.down.b", f(f"{path}.resample.1.bias"))
                    gg = GridShape(gg.H // 2, gg.W // 2, c)
                elif kind == "enc_head":
                    self._param("head.norm", f("encoder.norm_out.gamma").reshape(-1))
                    wq, bq = f("quant_conv.weight")[:, :, 0, 0, 0], f("quant_conv.bias")
                    wt = np.einsum("om,mcyx->ocyx", wq, f("encoder.conv_out.weight")[:, :, 2])  # (32, 384, 3, 3)
                    b = wq @ f("encoder.conv_out.bias") + bq
                    L = wt.shape[0] // 2  # the means (the log variances are not read)
                    sf = float(vae_cfg["scaling_factor"])
                    full = np.zeros((64,) + wt.shape[1:], np.float32)
                    full[:L] = wt[:L] * sf
                    self._conv_weight("head", full.transpose(0, 2, 3, 1).reshape(64, -1))
                    b64 = np.zeros(64, np.float32)
                    b64[:L] = (b[:L] - float(vae_cfg.get("shift_factor") or 0.0)) * sf
                    self._param("head.b", b64)
                else:
                    raise ValueError(op)

        def down(self, x, g, path: str):
            C = g.C
            y, gy = self.conv3(x, g, f"{path}.down", C)
            command_boundary()
            gout = GridShape(g.H // 2, g.W // 2, C)
            out = self.new_grid(gout)
            Copy.step(y, out,
                      src=tap((gy.rows, C), gy.pixel(1, 1) * C, [gout.H, gout.W, C], [2 * gy.Wp * C, 2 * C, 1]),
                      dst=tap((gout.rows, C), gout.pixel(0, 0) * C, [gout.H, gout.W, C], [gout.Wp * C, C, 1]))
            return self.view(out), gout

        def body(self, x):
            g = self.g_in
            for op in self.ops:
                kind = op[0]
                if kind == "enc_in":
                    x, g = self.conv3(x, g, "conv_in", self.params[self._index["conv_in.b"]].shape[0])
                elif kind == "res":
                    x, g = self.res(x, g, op[1], op[3])
                elif kind == "attn":
                    x, g = self.attn(x, g, op[1])
                elif kind == "down":
                    x, g = self.down(x, g, op[1])
                elif kind == "enc_head":
                    h = self.norm_silu(x, g, "head.norm")
                    y, gy = self.conv3(h, g, "head", 64)
                    n = g.H * g.W
                    return Copy.step(y, src=tap((gy.rows, 64), gy.pixel(0, 0) * 64, [g.H, g.W * 64],
                                                [gy.Wp * 64, 1])).reshape(n, 64)
                if op is not self.ops[-1]:
                    command_boundary()
            self.g_out = g
            return x if self.ops[-1][0] == "res" else Copy.step(x)

    return QwenEncStage


def enc_stages(width: int, height: int) -> list:
    """The encoder in stages each under amdxdna's 2 s at ~1 MP (a residual block a stage at the
    full size, as the decoder's), with each one's input grid."""
    from iron_shared import GridShape

    e = "encoder.down_blocks"
    h, w = height, width
    return [
        ([("enc_in",), ("res", f"{e}.0", 96, 96)], GridShape(h, w, 64)),
        ([("res", f"{e}.1", 96, 96)], GridShape(h, w, 96)),
        ([("down", f"{e}.2", 96), ("res", f"{e}.3", 96, 192)], GridShape(h, w, 96)),
        ([("res", f"{e}.4", 192, 192), ("down", f"{e}.5", 192)], GridShape(h // 2, w // 2, 192)),
        ([("res", f"{e}.6", 192, 384), ("res", f"{e}.7", 384, 384), ("down", f"{e}.8", 384)], GridShape(h // 4, w // 4, 192)),
        ([("res", f"{e}.9", 384, 384), ("res", f"{e}.10", 384, 384), ("res", "encoder.mid_block.resnets.0", 384, 384),
          ("attn", "encoder.mid_block.attentions.0"), ("res", "encoder.mid_block.resnets.1", 384, 384), ("enc_head",)],
         GridShape(h // 8, w // 8, 384)),
    ]


def export_encoder(root: Path, out: Path, width: int, height: int, check: bool, only: list | None, name: str) -> None:
    """vae_enc/s*: the encoder's stages; its manifest's channels 4 (RGBA) and latent 16."""
    cls = iron_shared.RandomWeights if ARGS.random else iron_shared.Safetensors
    w = cls(root / "vae" / "diffusion_pytorch_model.safetensors")
    cfg = json.loads((root / "vae" / "config.json").read_text())
    Stage = make_enc_stage()
    stages = enc_stages(width, height)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, (ops, g) in enumerate(stages):
        if only and i not in only:
            continue
        t0 = time.time()
        st = Stage(ops, g, w, cfg)
        cg = st.compile(x=(g.rows, g.C))
        go = st.g_out if ops[-1][0] != "enc_head" else None
        meta = dict(stage=i, ops=[list(o) for o in ops], grid_in=dataclasses.asdict(g),
                    grid_out=None if go is None else dataclasses.asdict(go), pad=iron_shared.VAE_PAD, width=width, height=height)
        m = export_graph(cg, d / f"s{i}", f"vae_enc_s{i}", meta)
        print(f"{name} s{i}: compiled in {time.time() - t0:.0f} s; {m['graph']['plan']}", flush=True)
        if check:
            x = np.zeros((g.rows, g.C), np.float32)
            for y in range(g.H):
                x[g.pixel(y, 0) : g.pixel(y, 0) + g.W] = rng.standard_normal((g.W, g.C))
            if ops[0][0] == "enc_in":
                x[:, 4:] = 0
            write_check(st, m, d / f"s{i}", dict(x=bf(x)))
    (d / "manifest.json").write_text(json.dumps(dict(stages=len(stages), width=width, height=height, pad=iron_shared.VAE_PAD,
                                                     channels=4, latent=16), indent=1) + "\n")


def size_dir(width: int, height: int) -> str:
    return f"sizes/{width}x{height}"


def write_model(root: Path, out: Path, sizes: list, c: MingConfig) -> None:
    (out / "model.json").write_text(json.dumps(dict(
        name=root.name, steps=ARGS.steps, connector=c.connector, caption_slot=c.caption_slot, max_text=c.max_text,
        width=sizes[0][0], height=sizes[0][1], sizes=[list(s) for s in sizes], weights=FMT.proj, time=TIME), indent=1) + "\n")


ARGS = None
TIME: dict = {}  # model.json's time: the sigmas and time.f32's shapes


def main(argv=None) -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="Ming-Image's folder (transformer/, vae/, mlp/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", nargs="+", default=["1024", "512"])
    ap.add_argument("--parts", nargs="*", default=["text", "caption", "dit_in", "noise", "blocks", "dit_out", "vae", "edit"])
    ap.add_argument("--stages", type=int, nargs="*")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--connector", type=Path, default=CONNECTOR,
                    help="the connector's 256 rows every prompt takes (256 x 2560, bf16 if FILE ends in .bf16, else float32), "
                         "written as connector.f32: Ming's connector output is nearly the same for every prompt, and a fixed one "
                         "draws the same picture (default: data/ming_connector.bf16)")
    ap.add_argument("--proj", default=FMT.proj, choices=("bf16", "q8", "q6", "q4", "bfp16"))
    ap.add_argument("--mlp", default=FMT.mlp, choices=("bf16", "q8", "q6", "q4", "bfp16"),
                    help="the blocks' MLPs' format where not --proj's (two thirds of the DiT's weights)")
    ap.add_argument("--mha", default=FMT.mha, choices=("qk", "qkpv", "bf16"))
    ap.add_argument("--exp", default="mid", choices=("exact", "mid", "instruction"))
    ap.add_argument("--one-group", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="npu2")
    ap.add_argument("--cols", type=int, default=8)
    ARGS = a = ap.parse_args(argv)
    FMT.proj, FMT.mha, FMT.mlp = a.proj, a.mha, a.mlp
    k2.FMT.proj, k2.FMT.mha = a.proj, a.mha
    k2.ARGS = argparse.Namespace(random=a.random, one_group=a.one_group, parts=a.parts)
    iron_shared.DIT_FMT.mha = a.mha
    import iron_mha

    iron_mha.EXP[0] = a.exp
    import iron_q4

    iron_q4.PREFILL["q4"] = "bf16"
    iron_q4.install_linear()
    bind_device(a.device, a.cols)
    a.out.mkdir(parents=True, exist_ok=True)
    sizes = list(dict.fromkeys(k2.parse_size(x) for x in a.size))
    first = MingConfig(width=sizes[0][0], height=sizes[0][1])
    if "text" in a.parts:
        export_text(a.root, a.out, first)
    for i, s in enumerate(sizes):
        c = MingConfig(width=s[0], height=s[1])
        export_dit(a.root, a.out, c, a.check, None if i == 0 else first, size_dir(*s))
    iron_shared.VAE_TILE_N[0] = True
    import iron_chroma_parts

    iron_chroma_parts.HOST_NORM[0] = True
    if "vision" in a.parts or "edit" in a.parts:  # an edit's reference for the text encoder: each ~1 MP size's grid
        firsts = None
        for i, (w, h) in enumerate(sizes):
            if (w // 16) * (h // 16) >= 4096 - ROUND:
                gh, gw = vit_grid(w, h)
                name = "vision" if i == 0 else f"{size_dir(w, h)}/vision"
                export_vit(a.root, a.out, VitConfig(gh=gh, gw=gw), a.check and i == 0, name, firsts)
                firsts = firsts or name
    if "edit" in a.parts or "vae_enc" in a.parts:  # an edit's reference: the encoder of each ~1 MP size (Ming edits at 1024)
        for i, (w, h) in enumerate(sizes):
            if (w // 16) * (h // 16) >= 4096 - ROUND:
                export_encoder(a.root, a.out, w, h, a.check and i == 0, a.stages, "vae_enc" if i == 0 else f"{size_dir(w, h)}/vae_enc")
    if "vae" in a.parts:
        for i, (w, h) in enumerate(sizes):
            export_vae(a.root, a.out, w, h, a.check and i == 0, a.stages, "vae" if i == 0 else f"{size_dir(w, h)}/vae")
    if a.connector is not None:
        if str(a.connector).endswith(".bf16"):
            cn = (np.fromfile(a.connector, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            cn = np.fromfile(a.connector, np.float32)
        if cn.size != first.connector * first.cap_dim:
            raise SystemExit(f"--connector: {cn.size} values, not {first.connector} x {first.cap_dim}")
        cn.tofile(a.out / "connector.f32")
    write_model(a.root, a.out, sizes, first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
