"""float32 reference of Ming-Image-0.2-Design's text to image on the CPU with Ming's own code
(inclusionAI/Ming-Image: modeling_bailing_moe_v2.py, diffusion/transformer.py,
diffusion/autoencoder_kl_qwenimage.py), each repeated layer's weights read just before it runs
(stream_weights.py), so a 16 GB Mac runs it:

    PY=~/models/ref-venv/bin/python   # torch, diffusers, transformers, accelerate, safetensors, tokenizers, pillow
    $PY tools/ref/ref_ming_image.py cond  --code MING_CODE --model MING_DIR --prompt "..." OUT
    $PY tools/ref/ref_ming_image.py dit   --code MING_CODE --model MING_DIR --size 512 --seed 42 OUT
    $PY tools/ref/ref_ming_image.py vae   --code MING_CODE --model MING_DIR OUT [--latents FILE]

MING_CODE is a checkout of github.com/inclusionAI/Ming-Image, MING_DIR the model's folder (mllm/,
mlp/, connector/, transformer/, vae/, scheduler/). OUT gets, as float32 files with a .json of
their shapes:

- cond: ids.json (the text in Ming's chat template); hidden5/12/20.f32 (the text rows);
  directvlm.f32 (proj_directvlm of them: the DiT's second caption, text rows x 3840);
  scale_embeds.f32 (the 256 learned queries' rows through Ling, proj_in, the connector and
  proj_out: the DiT's first caption, 256 x 2560).
- dit: noise.f32 (1, 16, h/8, w/8; torch.manual_seed(seed) as Ming's pipeline, or --noise
  FILE), sigmas.json, step<i>.f32 (the latents after each step), latents.f32 (the last).
- vae: image.png (and rgba.f32, 4 x h x w in [-1, 1]) of latents.f32.

The text is generation's default: 12 steps, no CFG (cfg 1.0), Ming's dynamic shift.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_weights import Checkpoint, streamed  # noqa: E402

SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
HIDDEN = (5, 12, 20)
SCALE = 16  # img_gen_scales


def save(out: Path, name: str, t):
    a = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)
    a.astype("<f4").tofile(out / f"{name}.f32")
    (out / f"{name}.json").write_text(json.dumps(list(a.shape)))


def load(path: Path):
    shape = json.loads(path.with_suffix(".json").read_text())
    return torch.from_numpy(np.fromfile(path, "<f4").reshape(shape))


def cond(a):
    from tokenizers import Tokenizer

    sys.path.insert(0, a.code)
    import modeling_bailing_moe_v2 as mb
    from configuration_bailing_moe_v2 import BailingMoeV2Config

    model = Path(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mllm = model / "mllm"
    raw = json.loads((mllm / "config.json").read_text())["llm_config"]
    cfg = BailingMoeV2Config(**raw)
    cfg._attn_implementation = "eager"
    image_embeds, thw_in = None, None
    if a.image:  # an edit: Ming's processor (the image to the vision tower, the reference to the VAE)
        from PIL import Image
        from processing_bailingmm2 import load_bailingmm2_processor

        proc = load_bailingmm2_processor(mllm)
        msgs = [{"role": "HUMAN", "content": [{"type": "image", "image": a.image}, {"type": "text", "text": a.prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        image_inputs, _, _ = proc.process_vision_info(msgs)
        ref = Image.open(a.image).convert("RGBA")
        inputs = proc(text=[text], images=image_inputs, return_tensors="pt", image_gen_highres=a.size,
                      image_gen_ref_images=ref, image_gen_input_channels=4)
        ids = inputs["input_ids"][0].tolist()
        thw_in = inputs["image_grid_thw"]
        save(out, "pixel_values", inputs["pixel_values"])
        save(out, "image_grid_thw", thw_in)
        save(out, "ref_pixels", inputs["image_gen_pixel_values_reference"][0])
        from qwen2_5_vit import Qwen2_5_VLVisionConfig, Qwen2_5_VisionTransformer

        vraw = json.loads((mllm / "config.json").read_text())["vision_config"]
        vraw["_attn_implementation"] = "sdpa"  # flash attention is not on the CPU
        vcfg = Qwen2_5_VLVisionConfig(**vraw)
        vcfg._attn_implementation = "sdpa"
        vis = streamed(lambda: Qwen2_5_VisionTransformer(vcfg), mllm, ["blocks"], torch.float32,
                       rename=lambda n: n[len("vision."):] if n.startswith("vision.") else "skip." + n, skip=("skip.",))
        ck = Checkpoint(mllm)
        with torch.no_grad():
            v = vis(inputs["pixel_values"].float(), grid_thw=thw_in)
            save(out, "vision", v)
            h = torch.nn.functional.gelu(v @ ck.get("linear_proj.0.weight").float().T + ck.get("linear_proj.0.bias").float())
            h = h @ ck.get("linear_proj.2.weight").float().T + ck.get("linear_proj.2.bias").float()
            image_embeds = torch.nn.functional.normalize(h, dim=-1)
        save(out, "image_embeds", image_embeds)
        del vis
    else:
        tok = Tokenizer.from_file(str(mllm / "tokenizer.json"))
        eos = json.loads((mllm / "special_tokens_map.json").read_text())["eos_token"]
        eos = eos["content"] if isinstance(eos, dict) else eos
        text = SYSTEM + eos + "<role>HUMAN</role>" + a.prompt + eos + "<role>ASSISTANT</role>"
        ids = tok.encode(text, add_special_tokens=False).ids
    (out / "ids.json").write_text(json.dumps(ids))
    n = len(ids)
    # Ming's append_input_ids_with_multiscale_learnable_tokens and appand_learnable_tokens (one scale)
    patch = cfg.image_patch_token
    gen = [patch + 1] + [patch] * (SCALE * SCALE) + [patch + 2]
    input_ids = torch.tensor([ids + gen])
    thw = torch.tensor([[1, 2, SCALE * SCALE * 2]])
    if thw_in is not None:
        thw = torch.cat([thw_in, thw])
    mlp = Checkpoint(model / "mlp")
    queries = mlp.get(f"query_tokens_dict.{SCALE}x{SCALE}").float()

    def rename(name):  # the checkpoint's model.model.* is BailingMoeV2ForCausalLM's model.*
        return name[len("model."):] if name.startswith("model.") else name

    lm = streamed(lambda: mb.BailingMoeV2ForCausalLM(cfg), mllm, ["model.layers"], torch.float32, rename=rename,
                  skip=("vision.", "linear_proj.", "lm_head."))
    if a.lut4:  # the routed experts palettized (minghidden lut4), after the layer's own weights
        from safetensors.numpy import load_file

        def swap(mod, args, kwargs, i):
            f = Path(a.lut4) / f"lut4-layer-{i:02d}.safetensors"
            if not f.exists():
                return None
            t = load_file(str(f))
            for e, ex in enumerate(mod.mlp.experts):
                for n in ("gate", "up", "down"):
                    lut = t[f"{e}.{n}.lut"].astype(np.float32)
                    b = t[f"{e}.{n}"]
                    idx = np.stack([b & 15, b >> 4], -1).reshape(lut.shape[0] * 16, -1).astype(np.int64)
                    w = np.take_along_axis(np.repeat(lut, 16, 0), idx, 1)
                    getattr(ex, f"{n}_proj").weight = torch.nn.Parameter(torch.from_numpy(w), requires_grad=False)
            return None

        for i, layer in enumerate(lm.model.layers):
            layer.register_forward_pre_hook(lambda m, a_, k, i=i: swap(m, a_, k, i), with_kwargs=True)
    with torch.no_grad():
        q = queries if image_embeds is None else torch.cat([image_embeds.float(), queries])
        emb, image_mask, _ = lm.model.prompt_wrap_navit(input_ids, cfg, query_embeds_image=q)
        o = lm.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), inputs_embeds=emb,
                     image_grid_thw=thw, image_mask=image_mask, use_cache=False, output_hidden_states=True)
    hs = o.hidden_states
    for i in HIDDEN:
        save(out, f"hidden{i}", hs[i][0, :n])
    nw, W, b = mlp.get("proj_directvlm.0.weight").float(), mlp.get("proj_directvlm.1.weight").float(), mlp.get("proj_directvlm.1.bias").float()
    x = torch.cat([hs[i][0, :n] for i in HIDDEN], -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * nw
    save(out, "directvlm", x @ W.T + b)
    q = hs[-1][0, n + 1 : n + 1 + SCALE * SCALE]
    del lm
    from transformers import AutoConfig, AutoModelForCausalLM

    ccfg = AutoConfig.from_pretrained(model / "connector")
    con = streamed(lambda: AutoModelForCausalLM.from_config(ccfg), model / "connector", ["model.layers"], torch.float32)
    for layer in con.model.layers:
        layer.self_attn.is_causal = False
    with torch.no_grad():
        h = q @ mlp.get("proj_in.weight").float().T + mlp.get("proj_in.bias").float()
        c = con(inputs_embeds=h[None], attention_mask=torch.ones(1, 1, h.shape[0], h.shape[0]), output_hidden_states=True).hidden_states[-1][0]
        save(out, "scale_embeds", c @ mlp.get("proj_out.weight").float().T + mlp.get("proj_out.bias").float())
    print(f"{out}: {n} text rows", file=sys.stderr)


def sigmas_for(steps, seq_len):
    """Ming's pipeline: FlowMatchEulerDiscreteScheduler with dynamic shifting, sigma_min 0, mu of
    calculate_shift."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0, use_dynamic_shifting=True)
    if seq_len >= 4096:
        max_len, max_shift = seq_len, 1.35
    else:
        max_len, max_shift = 4096, 1.15
    m = (max_shift - 0.5) / (max_len - 256)
    mu = seq_len * m + (0.5 - m * 256)
    s.sigma_min = 0.0
    s.set_timesteps(steps, mu=mu)
    return s


def dit(a):
    sys.path.insert(0, a.code)
    from diffusion.transformer import DiffusionTransformer

    model = Path(a.model)
    out = Path(a.out)
    cfg = json.loads((model / "transformer" / "config.json").read_text())
    import inspect

    known = inspect.signature(DiffusionTransformer.__init__).parameters
    cfg = {k: v for k, v in cfg.items() if k in known}
    tr = streamed(lambda: DiffusionTransformer(**cfg), model / "transformer", ["layers", "noise_refiner", "context_refiner"], torch.float32)
    stats = {}
    if a.stats:  # E[x^2] of each linear's input by column, over every row of every step
        def hook(name):
            def f(_m, args):
                x = args[0].detach().float().reshape(-1, args[0].shape[-1])
                e = stats.setdefault(name, [torch.zeros(x.shape[-1], dtype=torch.float64), 0])
                e[0] += (x.double() ** 2).sum(0)
                e[1] += x.shape[0]
            return f

        for name, m in tr.named_modules():
            if isinstance(m, torch.nn.Linear):
                m.register_forward_pre_hook(hook(name))
    c1 = load(out / "scale_embeds.f32")
    c2 = load(out / "directvlm.f32")
    h = w = a.size
    if a.noise:
        noise = load(Path(a.noise))
    else:
        noise = torch.randn((1, 16, h // 8, w // 8), generator=torch.manual_seed(a.seed), dtype=torch.float32)
    save(out, "noise", noise)
    ref = None
    if (out / "ref_pixels.f32").exists():  # an edit: the reference through the VAE's encoder (mode), scaled
        from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

        v = AutoencoderKLQwenImage.from_pretrained(model / "vae", torch_dtype=torch.float32)
        px = load(out / "ref_pixels.f32")
        with torch.no_grad():
            z = v.encode(px[None].unsqueeze(2)).latent_dist.mode()
        ref = ((z - 0.0) * 8.0064)[0]  # (16, 1, h/8, w/8)
        save(out, "ref_latents", ref[:, 0])
        h, w = px.shape[-2], px.shape[-1]
        del v
        if a.noise is None:
            noise = torch.randn((1, 16, h // 8, w // 8), generator=torch.manual_seed(a.seed), dtype=torch.float32)
            save(out, "noise", noise)
    sch = sigmas_for(a.steps, (h // 16) * (w // 16))
    (out / "sigmas.json").write_text(json.dumps([float(v) for v in sch.sigmas]))
    lat = noise.clone()
    for i, t in enumerate(sch.timesteps):
        tm = (1000 - t.expand(1)) / 1000
        with torch.no_grad():
            o = tr([lat.unsqueeze(2)[0]], tm, [c1], cap_feats_2=[c2], ref_x=None if ref is None else [ref], return_dict=False)[0][0]
        pred = -o[:, 0].float()[None]
        lat = sch.step(pred, t, lat, return_dict=False)[0]
        save(out, f"step{i}", lat)
        print(f"step {i}: t {float(t):.1f}, |latents| {float(lat.abs().max()):.2f}", file=sys.stderr)
    save(out, "latents", lat)
    if a.stats:  # added to the file's sums (one file over several prompts), as NAME.weight.x2 of Weights' dit. names
        from safetensors.torch import load_file, save_file

        path = Path(a.stats)
        old = load_file(str(path)) if path.exists() else {}
        acc = {}
        for name, (sm, n) in stats.items():
            k = f"dit.{name}.weight"
            ps, pn = old.get(k + ".sum"), old.get(k + ".n")
            acc[k + ".sum"] = (sm + (ps.double() if ps is not None else 0)).float()
            acc[k + ".n"] = torch.tensor([n + (int(pn.item()) if pn is not None else 0)], dtype=torch.float64).float()
            acc[k + ".x2"] = acc[k + ".sum"] / acc[k + ".n"]
        save_file(acc, str(path))
        print(f"E[x^2] of {len(stats)} linears -> {path}", file=sys.stderr)


def vae(a):
    sys.path.insert(0, a.code)
    from PIL import Image
    from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

    model = Path(a.model)
    out = Path(a.out)
    v = AutoencoderKLQwenImage.from_pretrained(model / "vae", torch_dtype=torch.float32)
    z = load(Path(a.latents) if a.latents else out / "latents.f32")
    with torch.no_grad():
        img = v.decode(z.unsqueeze(2) / v.config.scaling_factor + v.config.shift_factor, return_dict=False)[0][:, :, 0]
    save(out, "rgba", img[0])
    rgb = ((img[0, :3].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    Image.fromarray(rgb).save(out / "image.png")
    alpha = img[0, 3]
    print(f"{out}/image.png; alpha min {float(alpha.min()):.3f} mean {float(alpha.mean()):.3f}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cond", "dit", "vae"):
        s = sub.add_parser(name)
        s.add_argument("--code", required=True)
        s.add_argument("--model", required=True)
        s.add_argument("out")
        if name == "cond":
            s.add_argument("--prompt", required=True)
            s.add_argument("--lut4", help="the routed experts from minghidden lut4's files")
            s.add_argument("--image", help="an edit of this image (the vision tower's input and the DiT's reference)")
            s.add_argument("--size", type=int, default=1024, help="with --image: the picture's resolution bucket")
        if name == "dit":
            s.add_argument("--size", type=int, default=1024)
            s.add_argument("--seed", type=int, default=42)
            s.add_argument("--steps", type=int, default=12)
            s.add_argument("--noise")
            s.add_argument("--stats", help="add E[x^2] of each linear's input to this safetensors file")
        if name == "vae":
            s.add_argument("--latents")
    a = ap.parse_args()
    torch.set_num_threads(8)
    {"cond": cond, "dit": dit, "vae": vae}[a.cmd](a)


if __name__ == "__main__":
    main()
