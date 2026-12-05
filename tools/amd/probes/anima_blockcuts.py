"""One Anima DiT block cut after each of its stages, for timing its operations on AMD's NPU.

IRON's commands report no time of their own operations, so a block (iron_anima.DitBlock, the
export's formats: bfp16 weights, ``qk`` attention, exact exponent, ``trim`` cross-attention,
GELUEven) is compiled up to stage K (2 to 16) and each is run alone; the differences between
the cuts are the stages' times. The weights are random in the checkpoint's shapes (no
checkpoint needed); the shapes are those of a picture (--size, default 1024: 4096 rows). Each
cut is a graph directory OUT/cutK with its inputs in check/ (no reference outputs):

    python tools/amd/probes/anima_blockcuts.py OUT                 # in IRON's environment, about 4 min
    for k in $(seq 2 16); do go run ./tools/amd/irongraph -runs 10 -check=false OUT/cut$k; done

The stages (a cut returns the stage's last value):

     2  adaLN rows and LayerNorm of the self-attention     10  cross-attention (nt keys, zeros counted)
     3  q, k, v projections                                11  its output projection, gate, residual
     4  q and k RMSNorm per head                           12  adaLN and LayerNorm of the MLP
     5  RoPE of q and k                                    13  MLP layer 1
     6  self-attention                                     14  GELU
     7  its output projection, gate, residual              15  MLP layer 2
     8  adaLN and LayerNorm of the cross-attention         16  gate and residual (the whole block)
     9  cross q, k, v projections and norms

Stage 1 (the adaLN rows alone) cannot be a cut: a graph returns no slice. The sum of the
differences matches the whole block (1024 x 1024: 113.2 against 113.8 ms of a dit_blocks
command / 4, docs/design/image-amd.md).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import iron
import iron.functional as F
from iron import Scratchpad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/amd
import iron_anima as A  # noqa: E402
import iron_headnorm  # noqa: E402
import iron_mha  # noqa: E402
import iron_q4  # noqa: E402
from iron_graph import _raw, bind_device, export_graph  # noqa: E402
from iron_shared import PREC, bf, dit_attention  # noqa: E402

LAST = 16


def random_block(c: A.DitConfig, rng) -> dict:
    """Block 0's weights in the checkpoint's names and shapes, drawn at random."""
    E, T, D = c.hidden, c.text_dim, c.head_dim
    p = "blocks.0"
    w = {}

    def draw(shape):
        return (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)

    for a, kv in (("self_attn", E), ("cross_attn", T)):
        for name, shape in (("q_proj", (E, E)), ("k_proj", (E, kv)), ("v_proj", (E, kv)), ("output_proj", (E, E))):
            w[f"{p}.{a}.{name}.weight"] = draw(shape)
        w[f"{p}.{a}.q_norm.weight"] = np.ones(D, np.float32)
        w[f"{p}.{a}.k_norm.weight"] = np.ones(D, np.float32)
    w[f"{p}.mlp.layer1.weight"] = draw((c.mlp, E))
    w[f"{p}.mlp.layer2.weight"] = draw((E, c.mlp))
    for a in ("self_attn", "cross_attn", "mlp"):
        w[f"{p}.adaln_modulation_{a}.1.weight"] = draw((c.adaln_lora, E))
        w[f"{p}.adaln_modulation_{a}.2.weight"] = draw((3 * E, c.adaln_lora))
    return w


class Cut(iron.Graph):
    """DitBlock.body up to stage ``k`` (the module docstring)."""

    def __init__(self, c: A.DitConfig, w: dict, k: int):
        self.c, self.k = c, k
        self.scratch = iron.state((c.rows, c.hidden))
        self.b = A.DitBlock(c, self.scratch)
        self.b.load(w, 0)
        self.one = iron.param(bf(np.ones(c.hidden)))

    def body(self, x, temb, et, ctx=None, angles=None, *, nt: Scratchpad[np.int32], nk: Scratchpad[np.int32]):
        c, b, one, K = self.c, self.b, self.one, self.k
        E, H, D, n = c.hidden, c.heads, c.head_dim, x.shape[0]
        act = F.silu(et)
        shift, scale, gate = b.ada[0].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        if K == 2:
            return h
        sa = b.self_attn
        q = F.linear(h, sa.q, precision=PREC.dit)
        k = F.linear(h, sa.k, precision=PREC.dit)
        v = F.linear(h, sa.v, precision=PREC.dit)
        if K == 3:
            return v
        q = iron_headnorm.rms_norm(q, sa.qn, 1e-6, D).reshape(n * H, D)
        k = iron_headnorm.rms_norm(k, sa.kn, 1e-6, D).reshape(n * H, D)
        if K == 4:
            return k
        q, k = F.rope(q, angles), F.rope(k, angles)
        if K == 5:
            return k
        k, v = k.reshape(n, H, D)[:nk], v.reshape(n, H, D)[:nk]
        o = dit_attention(q.reshape(n, H, D), k, v)
        if K == 6:
            return o
        x = x + sa.out(o.reshape(n, E)) * gate
        if K == 7:
            return x
        shift, scale, gate = b.ada[1].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        if K == 8:
            return h
        L = ctx.shape[0]
        q, k, v = b.cross_attn.qkv(h, ctx, n, L)
        if K == 9:
            return q
        q, k, v = q.reshape(n, H, D), k.reshape(L, H, D), v.reshape(L, H, D)
        o = dit_attention(q, k[:nt], v[:nt], zero_keys=L).reshape(n, E)
        if K == 10:
            return o
        x = x + b.cross_attn.out(o) * gate
        if K == 11:
            return x
        shift, scale, gate = b.ada[2].rows(act, temb, 3)
        h = F.layer_norm(x, (E,), weight=scale + one, eps=1e-6) + shift
        if K == 12:
            return h
        h = F.linear(h, b.mlp_1, precision=PREC.dit)
        if K == 13:
            return h
        h = A.dit_gelu(h)
        if K == 14:
            return h
        h = F.linear(h, b.mlp_2, precision=PREC.dit)
        if K == 15:
            return h
        return x + h * gate


def export_cut(c: A.DitConfig, w: dict, k: int, out: Path, prompt_rows: int) -> None:
    E, T = c.hidden, c.text_dim
    shapes = dict(x=(c.rows, E), temb=(3 * E,), et=(E,))
    if k >= 5:  # a graph takes only the inputs its steps read
        shapes["angles"] = (c.rows, c.head_dim)
    if k >= 9:
        shapes["ctx"] = (c.text_tokens, T)
    g = Cut(c, w, k)
    m = export_graph(g.compile(**shapes), out, f"cut{k}", dict(stage=k, width=c.width, height=c.height))
    rng = np.random.default_rng(k)
    ctx = rng.standard_normal((c.text_tokens, T)) * 0.5
    ctx[prompt_rows:] = 0
    inputs = dict(x=rng.standard_normal((c.rows, E)), temb=rng.standard_normal(3 * E) * 0.5,
                  et=rng.standard_normal(E), ctx=ctx, angles=A.angles_input(c))
    d = out / "check"
    d.mkdir(exist_ok=True)
    for h in m["graph"]["inputs"]:
        (d / f"in_{h['name']}.bin").write_bytes(_raw(bf(inputs[h["name"]]), h["dtype"]))
    (d / "values.json").write_text(json.dumps(dict(nt=prompt_rows, nk=c.tokens)) + "\n")
    print(f"cut{k}: {out}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", default="1024", help="the picture (iron_anima.parse_size: 1024, 512, 832x1248, ...)")
    ap.add_argument("--cuts", type=int, nargs="*", default=list(range(2, LAST + 1)), help="the stages to cut after (2 to 16)")
    ap.add_argument("--prompt-rows", type=int, default=19, help="the conditioning's rows before its zeros (nt)")
    a = ap.parse_args(argv)
    if any(k < 2 or k > LAST for k in a.cuts):
        ap.error(f"--cuts: 2 to {LAST}")
    # the export's formats (iron_anima.main's defaults)
    iron_q4.PREFILL["q4"] = "bf16"
    iron_q4.install_linear()
    iron_mha.EXP[0] = "exact"
    bind_device("npu2", 8)
    w_, h_ = A.parse_size(a.size)
    c = A.DitConfig(width=w_, height=h_)
    if c.rows != c.tokens:
        ap.error(f"--size {a.size}: {c.tokens} patches, not whole rounds of 512 (a square of 512 or 1024)")
    w = random_block(c, np.random.default_rng(0))
    for k in a.cuts:
        export_cut(c, w, k, a.out / f"cut{k}", a.prompt_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
