"""A small Inkling 2 checkpoint of random weights, in the form bonsaiai-dev mxfp4 writes.

The derived checkpoint's form (internal/llm/inkling2's DeriveHostExperts): the experts NVFP4
(w13_values U8 codes, w13_scales FP8 bytes a 16, w13_factor F32 an expert; gate and up rows
interleaved) or, in q8_layers, Q8 (I8 by 32, an fp16 scale a block); every other tensor BF16 under
model.llm. with the release's names. For checking iron_inkling2.py and inkling2_ref.py against
transformers (tools/ref/ref_inkling2.py) on shapes that run in seconds.

    python tools/amd/inkling2_tiny.py OUT [--hidden 256 --heads 4 --kv-heads 2 --head-dim 64 ...]

The full size's shapes but few layers and experts: --hidden 2304 --heads 24 --kv-heads 8
--head-dim 128 --inter 1152 --experts 16 --top 8.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_ref import Config, layer_prefix  # noqa: E402


def write_safetensors(path: Path, tensors: dict) -> None:
    """tensors: name -> (dtype string, numpy array of the stored bytes' type)."""
    head, off, blobs = {}, 0, []
    for k in sorted(tensors):
        dt, a = tensors[k]
        b = np.ascontiguousarray(a).tobytes()
        head[k] = dict(dtype=dt, shape=list(a.shape), data_offsets=[off, off + len(b)])
        blobs.append(b)
        off += len(b)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def bf16(a) -> tuple:
    return "BF16", np.asarray(a, np.float32).astype(bfloat16).view(np.uint16)


def e4m3_byte(x) -> np.ndarray:
    """Positive float32 to the nearest float8_e4m3fn byte (normal range)."""
    x = np.asarray(x, np.float64)
    e = np.clip(np.floor(np.log2(x)), -6, 8)
    m = np.clip(np.rint((x / 2.0 ** e - 1) * 8), 0, 7)
    carry = m == 8
    return (((e + 7).astype(np.int32) << 3) | m.astype(np.int32)).astype(np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--inter", type=int, default=64)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--rel-extent", type=int, default=24)
    ap.add_argument("--floor", type=float, default=8, help="log_scaling_n_floor: small, so that positions past it scale")
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--loop", default="6,12", help="the loop's core layers [start, end)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--q8", default="15", help="the layers whose experts are Q8 (comma separated)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    d, H, G, D, I, E = a.hidden, a.heads, a.kv_heads, a.head_dim, a.inter, a.experts
    ls, le = (int(x) for x in a.loop.split(","))
    q8 = [int(x) for x in a.q8.split(",") if x]
    types = ["hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(a.layers)]
    tc = {
        "model_type": "inkling2_loop_text", "hidden_size": d, "num_hidden_layers": a.layers, "vocab_size": a.vocab,
        "unpadded_vocab_size": a.vocab - 8, "num_attention_heads": H, "num_key_value_heads": G, "head_dim": D,
        "d_rel": 16, "rel_extent": a.rel_extent, "q_bias": False, "o_bias": False, "log_scaling_n_floor": a.floor,
        "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6, "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [i for i, t in enumerate(types) if t == "hybrid_sliding"], "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "swa_head_dim": D, "swa_num_attention_heads": H,
        "swa_num_key_value_heads": G, "sliding_window_size": a.window, "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True, "n_routed_experts": E, "num_experts_per_tok": a.top,
        "n_shared_experts": 0, "intermediate_size": I, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
        "route_scale": 8.0, "use_gate_bias": True,
        "loop_config": {"core_start": ls, "core_end": le, "num_passes": 3, "gate_rank": a.rank, "is_varloop": False},
    }
    raw = {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "eos_token_id": a.vocab - 9, "text_config": tc,
           "bonsaiai_host_experts": {"from": "inkling2_tiny.py", "q8_layers": q8}}
    c = Config(raw)
    t = {}

    def n(name, shape, std=None, mean=0.0):
        fan = shape[-1] if len(shape) > 1 else 1
        s = std if std is not None else 1 / np.sqrt(fan)
        t["model.llm." + name] = bf16(mean + rng.standard_normal(shape) * s)

    n("embed.weight", (a.vocab, d), 1.0)
    n("embed_norm.weight", (d,), 0.1, 1.0)
    n("norm.weight", (d,), 0.1, 1.0)
    n("unembed.weight", (a.vocab, d), 2 / np.sqrt(d))
    n("attn_res.output_query", (d,), 0.3)
    L = le - ls
    n("middle_cycle_cross_pass_queries", (2 * L, d), 0.3)
    n("middle_cycle_cross_pass_kv_queries", (2 * L, d), 0.3)
    for l in range(a.layers):
        p = f"layers.{l}."
        at = p + "attn."
        sliding = c.sliding(l)
        if sliding:
            n(p + "attn_norm.weight", (d,), 0.1, 1.0)
            n(at + "k_sconv.weight", (G * D, 1, 4), 0.3)
            n(at + "v_sconv.weight", (G * D, 1, 4), 0.3)
        else:
            for x in ("q", "k", "v"):
                n(p + x + "_input_norm.weight", (d,), 0.1, 1.0)
            for x in ("k", "v"):
                n(at + x + "_sconv.static_w", (4, G * D), 0.3)
                n(at + x + "_sconv.weight_proj", (G * 4, d), 0.3 / np.sqrt(d))
        n(at + "wq_du.weight", (H * D, d))
        n(at + "wk_dv.weight", (G * D, d), 3 / np.sqrt(d))
        n(at + "wv_dv.weight", (G * D, d))
        n(at + "wo_ud.weight", (d, H * D))
        n(at + "gate_attn.weight", (H * D, d))
        n(at + "attn_sink_proj.weight", (H, d), 2 / np.sqrt(d))
        n(at + "wr_du.weight", (H * 16, d))
        n(at + "rel_logits_proj.proj", (16, c.rel_extent_of(l)), 0.5)
        n(at + "q_l2_clip.scale", (H, D), 1.0, 4.0)
        n(at + "rel_l2_clip.scale", (H, 16), 1.0, 3.0)
        n(p + "attn_sconv.weight", (d, 1, 4), 0.3)
        n(p + "mlp_sconv.weight", (d, 1, 4), 0.3)
        n(p + "mlp_norm.weight", (d,), 0.1, 1.0)
        n(p + "mlp.gate.weight", (E, d), 2 / np.sqrt(d))
        t["model.llm." + p + "mlp.gate.bias"] = ("F32", (rng.standard_normal(E) * 0.1).astype(np.float32))
        if l > 0:
            n(f"attn_res.attn_queries.{l - 1}", (d,) if sliding else (3, d), 0.3)
        n(f"attn_res.mlp_queries.{l}", (d,), 0.3)
        if ls <= l < le:
            for g in ("attn", "k", "v", "mlp"):
                cp = p + "controllers." + g + "."
                n(cp + "down_weight", (a.rank, 2 * d))
                n(cp + "forget_weight", (d, a.rank), 0.5 / np.sqrt(a.rank))
                n(cp + "gain_weight", (d, a.rank), 0.5 / np.sqrt(a.rank))
        ep = "model.llm." + p + "mlp.experts."
        for src, rows, cols in (("w13", 2 * I, d), ("w2", d, I)):
            if l in q8:
                vals = rng.integers(-127, 128, (E, rows, cols), dtype=np.int8)
                sc = (np.abs(rng.standard_normal((E, rows, cols // 32))) + 0.5) / (127 * np.sqrt(cols)) * 2
                t[ep + src + "_values"] = ("I8", vals)
                t[ep + src + "_scales"] = ("U8", sc.astype(np.float16).view(np.uint8).reshape(E, rows, cols // 16))
            else:
                t[ep + src + "_values"] = ("U8", rng.integers(0, 256, (E, rows, cols // 2), dtype=np.uint8))
                t[ep + src + "_scales"] = ("U8", e4m3_byte(np.exp2(rng.uniform(-2, 2, (E, rows, cols // 16)))))
                t[ep + src + "_factor"] = ("F32", (np.exp2(rng.uniform(-1, 1, E)) / (3 * np.sqrt(cols))).astype(np.float32))
    a.out.mkdir(parents=True, exist_ok=True)
    write_safetensors(a.out / "model.safetensors", t)
    (a.out / "config.json").write_text(json.dumps(raw, indent=1) + "\n")
    print(f"{a.out}: {len(t)} tensors, {c.runs()} layer runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
