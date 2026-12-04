"""float32 reference of Inkling 2 (inkling2_loop: thinkingmachines/Inkling-2-Mini) from the checkpoint
bonsaiai-dev writes with its experts as the host runs them (internal/llm/inkling2's
DeriveHostExperts: NVFP4 as released, the MXFP8 layers made Q8), a decoder layer at a time:
transformers' Inkling2LoopForCausalLM (5.26 or later) is built on the meta device and each layer's
weights are read just before it runs and dropped after, its experts dequantized to float32 (about
4 GB a layer of Inkling-2-Mini's; 9 GB held at most).

The names are transformers' own: the checkpoint's are renamed by its conversion mapping
(conversion_mapping.py's inkling2_loop_text), the message queries merged and the NVFP4 experts
dequantized by its operations (Inkling2LoopMergeMessageQueries, Inkling2LoopDequantizeExperts,
Interleave), so that the reference does not share this repository's reading of the model.

    PY="env PYTHONPATH=$HOME/models/tf-5.26 $HOME/models/ref-venv/bin/python"
    $PY tools/ref/ref_inkling2.py DERIVED_DIR build/inkling2/ref --chat "日本の首都はどこですか？"
    $PY tools/ref/ref_inkling2.py DERIVED_DIR build/inkling2/ref --ids IDS.json

It writes, besides tools/ref/ref_logits.py's PREFIX.ids.bin, PREFIX.hidden.bin (the token
embeddings and each layer's output: Layers = 48 of Inkling-2-Mini's, each pass of the loop its own)
and PREFIX.logits.bin, what the programs of internal/llm/inkling2 take and give between them, a
layer at a time (Layers x seq x hidden, float32): PREFIX.moe_x.bin (the experts' input),
PREFIX.moe_o.bin (their weighted output), PREFIX.resid.bin (the residual the experts' output is
added to, after post_mlp_convolution), PREFIX.blk_V.bin (the hidden state entering a layer that
starts a block) and PREFIX.loop_P.bin (pass P's output). It prints the largest magnitude of every
layer's output and of the norms' inputs (what an fp16 program squares) and the top tokens.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, d: Path):
        idx = sorted(d.glob("*.safetensors.index.json"))
        if idx:
            wm = json.loads(idx[0].read_text())["weight_map"]
            files = sorted(set(wm.values()))
        else:
            files = [p.name for p in sorted(d.glob("*.safetensors"))]
            wm = None
        self.handles = {f: safe_open(str(d / f), "pt") for f in files}
        if wm is None:
            wm = {k: f for f, h in self.handles.items() for k in h.keys()}
        self.index = wm

    def get(self, name):
        return self.handles[self.index[name]].get_tensor(name)

    def raw(self, name):
        """A tensor's bytes as uint8 (the derived checkpoint's U8 and I8 tensors)."""
        t = self.get(name)
        return t.view(torch.uint8) if t.dtype != torch.uint8 else t


def renamer():
    from transformers import conversion_mapping as cm
    from transformers.core_model_loading import WeightRenaming

    rules = [t for t in cm.get_checkpoint_conversion_mapping("inkling2_loop_text") if isinstance(t, WeightRenaming)]

    def rename(k):
        for t in rules:
            k, _ = t.rename_source_key(k)
        return k

    return rename


class _F32:
    """A stand-in for the model to transformers' expert dequantization: the parameters are float32."""

    def get_parameter(self, name):
        return torch.empty(0, dtype=torch.float32)


def q8(w, s, rows, cols):
    """The derived checkpoint's Q8 (experts, rows, cols): int8 by 32 (a block's even values, then its
    odd ones) and an fp16 scale a block."""
    E = w.shape[0]
    v = w.view(torch.int8).reshape(E, rows, cols // 32, 2, 16).to(torch.float32)
    v = v.transpose(-1, -2).reshape(E, rows, cols // 32, 32)  # back to the values' order
    sc = s.reshape(E, rows, cols // 32, 2).contiguous().view(torch.float16).to(torch.float32)
    return (v * sc).reshape(E, rows, cols)


def experts(ck, p, cfg, l, q8_layers):
    """Decoder layer l's experts as transformers holds them: gate_up_proj (experts, 2 inter, hidden),
    the gate the first half of the rows, and down_proj (experts, hidden, inter)."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

    E, H, I = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
    out = {}
    for src, dst, rows, cols in (("w13", "gate_up_proj", 2 * I, H), ("w2", "down_proj", H, I)):
        if l in q8_layers:
            t = q8(ck.raw(p + src + "_q8"), ck.raw(p + src + "_q8_scales"), rows, cols)
        else:
            pats = ["w", "s", "a", "d"]
            ins = {"w": ck.raw(p + src + "_nvfp4").reshape(E, rows, cols // 2),
                   "s": ck.raw(p + src + "_nvfp4_scales").view(torch.float8_e4m3fn).reshape(E, rows, cols // 16),
                   "a": ck.get(p + src + "_factor").to(torch.float32),
                   "d": torch.ones(1)}
            t = Inkling2LoopDequantizeExperts().convert(ins, pats, [dst], model=_F32(), full_layer_name=dst)[dst]
        if src == "w13":
            t = Interleave(dim=1).convert({dst: t}, [dst], [dst])[dst]
        out["mlp.experts." + dst] = t.to(torch.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("out", help="prefix of the files written")
    ap.add_argument("--chat", help="a user message, in the chat template")
    ap.add_argument("--ids", help="token ids (JSON list)")
    ap.add_argument("--seq", type=int, default=0, help="keep the first SEQ tokens")
    a = ap.parse_args()
    d = Path(a.dir)
    from accelerate import init_empty_weights
    from transformers.core_model_loading import Inkling2LoopMergeMessageQueries
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    cfg_all = json.loads((d / "config.json").read_text())
    q8_layers = set(cfg_all.get("bonsaiai_host_experts", {}).get("q8_layers") or [])
    tc = Inkling2LoopTextConfig(**cfg_all["text_config"])
    tc._attn_implementation = "eager"
    if a.ids:
        ids = json.loads(Path(a.ids).read_text())
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(d))
        text = tok.apply_chat_template([{"role": "user", "content": a.chat}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        print("prompt:", repr(text))
    if a.seq:
        ids = ids[: a.seq]
    torch.set_default_dtype(torch.float32)
    with init_empty_weights(include_buffers=False):
        model = Inkling2LoopForCausalLM(tc)
    model.eval()
    ck = Checkpoint(d)
    rename = renamer()
    by_module = {}
    for k in ck.index:
        if k.startswith("model.llm.") and ".mlp.experts." not in k and "middle_cycle_cross_pass" not in k:
            by_module[rename(k)] = k

    def set_(module, name, value):
        *path, leaf = name.split(".")
        m = module
        for p in path:
            m = getattr(m, p)
        old = getattr(m, leaf)
        if isinstance(old, torch.nn.Parameter):
            setattr(m, leaf, torch.nn.Parameter(value.to(torch.float32), requires_grad=False))
        else:
            setattr(m, leaf, value.to(torch.float32))

    layers = model.model.layers
    names = {i: [k for k in by_module if k.startswith(f"model.layers.{i}.")] for i in range(len(layers))}
    used = set()
    calls = []  # per call: (layer, h_in, h_out, moe_x, moe_o, conv_out)
    cur = {}
    norm_in = []

    def pre(mod, args, kwargs, i):
        for k in names[i]:
            v = ck.get(by_module[k])
            if k == "lm_head.weight":
                v = v[: tc.unpadded_vocab_size]
            set_(mod, k[len(f"model.layers.{i}."):], v)
            used.add(by_module[k])
        for k, v in experts(ck, f"model.llm.layers.{i}.mlp.experts.", tc, i, q8_layers).items():
            set_(mod, k, v)
        h = args[0] if args else kwargs["hidden_states"]
        cur.clear()
        cur.update(layer=i, h_in=h.detach().clone())

    def post(mod, args, kwargs, out, i):
        o = out[0] if isinstance(out, (tuple, list)) else out
        calls.append((i, cur["h_in"], o.detach().clone(), cur["moe_x"], cur["moe_o"], cur["conv"]))
        mod.to_empty(device="meta")
        return out

    for i, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda m, a_, k_, i=i: pre(m, a_, k_, i), with_kwargs=True)
        layer.register_forward_hook(lambda m, a_, k_, o, i=i: post(m, a_, k_, o, i), with_kwargs=True)
        layer.mlp.register_forward_pre_hook(lambda m, a_: cur.__setitem__("moe_x", a_[0].detach().clone()))
        layer.mlp.register_forward_hook(lambda m, a_, o: cur.__setitem__("moe_o", o.detach().clone()))
        layer.post_mlp_convolution.register_forward_hook(lambda m, a_, k_, o: cur.__setitem__("conv", o.detach().clone()), with_kwargs=True)
    for name, mod in model.named_modules():
        if name.endswith("layernorm") or name.endswith(".norm"):
            mod.register_forward_pre_hook(lambda m, a_, name=name: norm_in.append((name, float(a_[0].abs().max()))))
    # the rest: embeddings, norms, the attention residuals' queries, unembed, the message queries
    for k, ckname in by_module.items():
        if k.startswith("model.layers."):
            continue
        v = ck.get(ckname)
        if k == "lm_head.weight":
            v = v[: tc.unpadded_vocab_size]  # Inkling2UnpadVocab
        set_(model, k, v)
        used.add(ckname)
    qs = ["model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"]
    merged = Inkling2LoopMergeMessageQueries().convert({qs[0]: ck.get(qs[0]), qs[1]: ck.get(qs[1])}, qs, ["q"])["q"]
    set_(model, "model.message_input.query", merged)
    used.update(qs)
    for i in range(len(layers)):
        used.update(by_module[k] for k in names[i])
    missing = [n for n in ck.index if n.startswith("model.llm.") and ".mlp.experts." not in n and n not in used]
    if missing:
        sys.exit(f"checkpoint tensors not set: {missing[:10]}")
    for n, p in model.named_parameters():
        if p.device.type == "meta" and not n.startswith("model.layers."):
            sys.exit(f"parameter {n} not set")

    x = torch.tensor([ids])
    with torch.no_grad():
        emb = model.model.embed_tokens.weight[x[0]].clone()  # the table's rows, before embed_norm
        out = model(x, use_cache=False)
    seq, H = len(ids), tc.hidden_size
    L = len(calls)
    prefix = Path(a.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    def f32(name, t):
        np.asarray(t.detach().float().numpy(), dtype=np.float32).tofile(f"{prefix}.{name}.bin")

    np.asarray(ids, dtype=np.int32).tofile(f"{prefix}.ids.bin")
    f32("hidden", torch.cat([emb[None]] + [c[2][0][None] for c in calls]))
    f32("logits", out.logits[0])
    f32("moe_x", torch.stack([c[3].reshape(seq, H) for c in calls]))
    f32("moe_o", torch.stack([c[4].reshape(seq, H) for c in calls]))
    f32("resid", torch.stack([(c[2] - c[5])[0] for c in calls]))
    # the named values between the programs, by layer of Layers (internal/llm/inkling2's Config)
    start, end, passes = tc.loop_layer_index_start, tc.loop_layer_index_end, tc.loop_num_passes
    for v, c in enumerate(calls):
        w = c[0]
        p = (v - start) // (end - start) if start <= v < start + passes * (end - start) else -1
        if w % tc.n_layers_per_attn_res_block == 0 and not (p > 0 and v == start + p * (end - start)):
            f32(f"blk_{v}", c[1][0])
        if p >= 0 and p < passes - 1 and v == start + (p + 1) * (end - start) - 1:
            f32(f"loop_{p}", c[2][0])
    (Path(f"{prefix}.json")).write_text(json.dumps({"model_type": "inkling2_loop", "seq": seq, "hidden_size": H, "num_layers": L,
                                                   "vocab_size": tc.unpadded_vocab_size, "dtype": "float32", "output": "logits"}))
    for v, c in enumerate(calls):
        print(f"layer {v} (weights {c[0]}): max |out| {float(c[2].abs().max()):.1f}")
    worst = sorted(norm_in, key=lambda t: -t[1])[:10]
    print("largest norm inputs:", ", ".join(f"{n} {v:.1f}" for n, v in worst))
    top = torch.topk(out.logits[0, -1].float(), 5)
    print("next:", [(int(i), round(float(v), 2)) for v, i in zip(top.values, top.indices)])


if __name__ == "__main__":
    main()
