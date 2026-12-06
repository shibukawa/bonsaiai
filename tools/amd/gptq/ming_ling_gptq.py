#!/usr/bin/env python3
"""GPTQ for the 4-bit parts of Ming-Image's language model (Ling, iron_bailing.py), a decoder layer
at a time (qwen36_gptq.py's way: Ling's experts are Qwen3.6's shape).

The calibration texts run through the model a layer at a time: a layer's weights are read from the
shards, the texts' hidden states before it are kept, its 4-bit weights are chosen by GPTQ
(qwen36_gptq.gptq_q4) and the texts go through it, quantized, to the next layer. The 4-bit weights
are the ones the export (iron_export_lm.py iron_bailing:Bailing --q4) quantizes to q4nx:

- each routed expert's gate and up as one table (gu_table), against H of the tokens the router
  sends it; its down against H of its activations (silu(g) u of the quantized gate and up)
- the shared expert's table and down (the table is the experts' tables' last), against every token
- o_proj (``dense``) where the export takes it in q4 (--attn-o q4), against the attention's output

The routers, the norms, q, k and v (q8 in the export) and layer 0's dense MLP stay as they are. An
expert the calibration sends fewer than --min-tokens tokens keeps the export's rounding. The
model is Ming's own code (modeling_bailing_moe_v2.py, --src), in float32.

The evaluation texts run alongside with the checkpoint's weights, the export's rounding and GPTQ's
codes; the script prints, per layer, the relative error of each against the checkpoint's hidden
state.

    PYTHONPATH=<transformers 4.57> ref-venv/bin/python tools/amd/gptq/ming_ling_gptq.py \\
        ~/models/Ming-Ling ~/models/Ming-Image-0.2-Design-src OUT
    python tools/amd/iron_export_lm.py iron_bailing:Bailing ~/models/Ming-Ling EXPORT --q4 --q4-codes OUT/codes ...

CKPT is ming_ling_checkpoint.py's folder; OUT/codes is iron_q4.load_codes' layout.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/amd
from q4_gptq import CALIB_DATA  # noqa: E402
from qwen36_gptq import Codes, gptq_q4, gu_table, rtn, texts, untable  # noqa: E402

CALIB = [CALIB_DATA / "wikitext2-train.txt", CALIB_DATA / "wiki40b-ja-calib.txt"]
EVAL = [CALIB_DATA / "wikitext2-test.txt", CALIB_DATA / "wiki40b-ja-eval.txt"]


def build(ckpt: Path, src: Path):
    """Ling on the meta device (Ming's BailingMoeV2ForCausalLM) and a reader of its tensors."""
    import torch
    from safetensors import safe_open

    sys.path.insert(0, str(src))
    from configuration_bailing_moe_v2 import BailingMoeV2Config
    from modeling_bailing_moe_v2 import BailingMoeV2ForCausalLM

    cfg = json.loads((ckpt / "config.json").read_text())
    config = BailingMoeV2Config(**cfg)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = BailingMoeV2ForCausalLM(config)
    where = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}

    def tensor(name):  # Ming's shards hold the language model under BailingMM2's own "model."
        stored = "model." + name
        f = where[stored]
        if f not in files:
            files[f] = safe_open(str(ckpt / f), framework="pt")
        return files[f].get_tensor(stored).float()

    def put(module, prefix, load):
        for n, p in list(module.named_parameters(recurse=True)):
            owner, _, leaf = n.rpartition(".")
            m = module.get_submodule(owner) if owner else module
            t = tensor(prefix + n) if load else torch.empty(p.shape, device="meta")
            m._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)

    for name in ("model.word_embeddings", "model.norm"):
        put(model.get_submodule(name), name + ".", True)
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(config=config)
    model.eval()
    return model, put, config


def layer_kwargs(model, B: int, L: int):
    """Each layer's keyword arguments for B sequences of L tokens (qwen36_gptq.layer_kwargs)."""
    import torch

    layers = model.model.layers
    got = [None] * len(layers)

    class Record(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def forward(self, h, **kw):
            got[self.i] = kw
            return (h,)

    saved = list(layers)
    for i in range(len(layers)):
        layers[i] = Record(i)
    with torch.no_grad():
        model.model(input_ids=torch.zeros((B, L), dtype=torch.long), use_cache=False)
    for i, m in enumerate(saved):
        layers[i] = m
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("src", type=Path, help="Ming's code (modeling_bailing_moe_v2.py)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--calib-seqs", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--eval-seqs", type=int, default=4)
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.1)
    ap.add_argument("--min-tokens", type=int, default=32)
    ap.add_argument("--experts-a-batch", type=int, default=32)
    ap.add_argument("--no-o", action="store_true", help="leave o_proj (the export's --attn-o q8)")
    ap.add_argument("--layers", type=int, default=0, help="only the first ones (a trial)")
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from transformers import PreTrainedTokenizerFast

    t0 = time.time()
    tok = PreTrainedTokenizerFast(tokenizer_file=str(a.ckpt / "tokenizer.json"))
    calib = texts(CALIB, tok, a.calib_len, a.calib_seqs)
    calib = calib[: len(calib) // a.batch * a.batch]
    ev = texts(EVAL, tok, a.eval_len, a.eval_seqs)
    print(f"{len(calib)} calibration sequences of {a.calib_len}, {len(ev)} evaluation of {a.eval_len}", flush=True)
    model, put, cfg = build(a.ckpt, a.src)
    layers = model.model.layers
    n_layers = a.layers or len(layers)
    kw_c = layer_kwargs(model, a.batch, a.calib_len)
    kw_e = layer_kwargs(model, 1, a.eval_len)
    emb = model.model.word_embeddings
    with torch.no_grad():
        X = torch.cat([emb(torch.tensor(calib[i: i + a.batch])) for i in range(0, len(calib), a.batch)])
        E = [emb(torch.tensor([s])) for s in ev]
    streams = dict(ref=list(E), rtn=list(E), gptq=list(E))
    codes = Codes(a.out)
    NE, n_exp = cfg.moe_intermediate_size, cfg.num_experts
    log = []

    def run(layer, x, kw):
        out = layer(x, **kw)
        return out[0] if isinstance(out, tuple) else out

    def grab_input(layer, module, x_all, kw):
        """The inputs of ``module`` (a forward pre-hook) over the calibration's batches, stopping
        there."""
        seen = []

        class Stop(Exception):
            pass

        def grab(m, args):
            seen.append(args[0].reshape(-1, args[0].shape[-1]))
            raise Stop

        hook = module.register_forward_pre_hook(grab)
        with torch.no_grad():
            for i in range(0, len(x_all), a.batch):
                try:
                    run(layer, x_all[i: i + a.batch], kw)
                except Stop:
                    pass
        hook.remove()
        return torch.cat(seen)

    for li in range(n_layers):
        tl = time.time()
        layer = layers[li]
        put(layer, f"model.layers.{li}.", True)
        o = layer.attention.dense
        orig = dict(o=o.weight.data.clone())
        gptq_w, rtn_w = dict(o=orig["o"]), dict(o=orig["o"])
        if not a.no_o:  # o_proj against the attention's output
            ao = grab_input(layer, o, X, kw_c[li])
            c, s, m = gptq_q4(orig["o"][None], (ao.T @ ao).double()[None], a.damp)
            gptq_w["o"] = torch.as_tensor(codes.put(f"layers.{li}.dense", orig["o"].numpy(), c[0], s[0], m[0]))
            rtn_w["o"] = torch.as_tensor(rtn(orig["o"].numpy()))
            del ao
            o.weight.data = gptq_w["o"]
        mlp = layer.mlp
        moe = hasattr(mlp, "experts")
        done, counts = [], [0]
        if moe:
            ex, sh = mlp.experts, mlp.shared_experts
            orig.update(g=[e.gate_proj.weight.data.clone() for e in ex], u=[e.up_proj.weight.data.clone() for e in ex],
                        d=[e.down_proj.weight.data.clone() for e in ex], sg=sh.gate_proj.weight.data.clone(),
                        su=sh.up_proj.weight.data.clone(), sd=sh.down_proj.weight.data.clone())
            hn = grab_input(layer, mlp, X, kw_c[li])  # after the (GPTQ'd) attention and the norm
            with torch.no_grad():
                top, _, _ = mlp.gate(hn)
            for w in (gptq_w, rtn_w):
                w.update(g=list(orig["g"]), u=list(orig["u"]), d=list(orig["d"]))
            tokens = [torch.nonzero((top == e).any(-1)).flatten() for e in range(n_exp)]
            counts = [len(t) for t in tokens]
            done = [e for e in range(n_exp) if counts[e] >= a.min_tokens]
            for e in range(n_exp):
                gq, uq = untable(rtn(gu_table(orig["g"][e].numpy(), orig["u"][e].numpy())), NE)
                rtn_w["g"][e], rtn_w["u"][e] = torch.as_tensor(gq), torch.as_tensor(uq)
                rtn_w["d"][e] = torch.as_tensor(rtn(orig["d"][e].numpy()))
                if e not in done:
                    gptq_w["g"][e], gptq_w["u"][e], gptq_w["d"][e] = rtn_w["g"][e], rtn_w["u"][e], rtn_w["d"][e]
            for b0 in range(0, len(done), a.experts_a_batch):
                batch = done[b0: b0 + a.experts_a_batch]
                tabs = [gu_table(orig["g"][e].numpy(), orig["u"][e].numpy()) for e in batch]
                H = torch.stack([(hn[tokens[e]].T @ hn[tokens[e]]).double() for e in batch])
                c, s, m = gptq_q4(torch.as_tensor(np.stack(tabs)), H, a.damp)
                acts = []
                for j, e in enumerate(batch):
                    gq, uq = untable(codes.put(f"layers.{li}.experts.{e}.gate_up", tabs[j], c[j], s[j], m[j]), NE)
                    gptq_w["g"][e], gptq_w["u"][e] = torch.as_tensor(gq), torch.as_tensor(uq)
                    x = hn[tokens[e]]
                    acts.append(F.silu(x @ gptq_w["g"][e].T) * (x @ gptq_w["u"][e].T))
                H = torch.stack([(t.T @ t).double() for t in acts])
                c, s, m = gptq_q4(torch.stack([orig["d"][e] for e in batch]), H, a.damp)
                for j, e in enumerate(batch):
                    gptq_w["d"][e] = torch.as_tensor(codes.put(f"layers.{li}.experts.{e}.down",
                                                               orig["d"][e].numpy(), c[j], s[j], m[j]))
            # the shared expert: its table (gate and up) and its down, against every token
            Hs = (hn.T @ hn).double()[None]
            sg, su, sd = orig["sg"].numpy(), orig["su"].numpy(), orig["sd"].numpy()
            tab = gu_table(sg, su)
            c, s, m = gptq_q4(torch.as_tensor(tab[None]), Hs, a.damp)
            gq, uq = untable(codes.put(f"layers.{li}.shared.table", tab, c[0], s[0], m[0]), NE)
            act = F.silu(hn @ torch.as_tensor(gq).T) * (hn @ torch.as_tensor(uq).T)
            c, s, m = gptq_q4(torch.as_tensor(sd[None]), (act.T @ act).double()[None], a.damp)
            dq = codes.put(f"layers.{li}.shared.down", sd, c[0], s[0], m[0])
            gptq_w.update(sg=torch.as_tensor(gq), su=torch.as_tensor(uq), sd=torch.as_tensor(dq))
            rq, ru = untable(rtn(tab), NE)
            rtn_w.update(sg=torch.as_tensor(rq), su=torch.as_tensor(ru), sd=torch.as_tensor(rtn(sd)))
            del hn, act

        def use(w):
            o.weight.data = w["o"]
            if moe:
                for e, m_ in enumerate(ex):
                    m_.gate_proj.weight.data, m_.up_proj.weight.data, m_.down_proj.weight.data = w["g"][e], w["u"][e], w["d"][e]
                sh.gate_proj.weight.data, sh.up_proj.weight.data, sh.down_proj.weight.data = w["sg"], w["su"], w["sd"]

        errs = {}
        with torch.no_grad():
            for name, w in (("ref", orig if moe else dict(o=orig["o"])), ("rtn", rtn_w), ("gptq", gptq_w)):
                if name == "ref" and moe:
                    w = dict(o=orig["o"], g=orig["g"], u=orig["u"], d=orig["d"], sg=orig["sg"], su=orig["su"], sd=orig["sd"])
                use(w)
                streams[name] = [run(layer, x, kw_e[li]) for x in streams[name]]
            for name in ("rtn", "gptq"):
                errs[name] = float(np.mean([((x - r).norm() / r.norm()).item()
                                            for x, r in zip(streams[name], streams["ref"])]))
            use(gptq_w)
            X = torch.cat([run(layer, X[i: i + a.batch], kw_c[li]) for i in range(0, len(X), a.batch)])
        put(layer, f"model.layers.{li}.", False)
        codes.write()
        rec = dict(layer=li, calibrated=len(done), fewest=min(counts), most=max(counts),
                   rtn=round(errs["rtn"], 5), gptq=round(errs["gptq"], 5), seconds=round(time.time() - tl))
        log.append(rec)
        print(json.dumps(rec), flush=True)
    result = dict(layers=log, damp=a.damp, calib_seqs=len(calib), calib_len=a.calib_len, seconds=round(time.time() - t0))
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{a.out}: {len(codes.index)} weights' codes, {result['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
