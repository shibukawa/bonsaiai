"""How many of a DFlash2 drafter's drafts a target would keep (tau: tokens a check gives, the kept
drafts and the target's own), estimated on the CPU: the target (a Hugging Face Qwen3.5 checkpoint,
float32) answers each prompt greedily; then at each step from the answer's first token the drafter
(tools/ref/ref_dflash2.py's numpy Drafter, the target's hidden states of its aux layers as features)
proposes a block, its candidates the top-k of the target's head and the selector's greedy walk; the
drafts kept are those equal to the answer's next tokens (the target's own greedy choices), and the
next step starts after them and the target's token.

    ~/.cache/bonsaiai/dev/ref-venv/bin/python tools/ref/dflash2_accept.py TARGET DRAFTER [--tokens 256] [--feat in|out]

--feat: the features of layer i are the state entering it (in: hidden_states[i]) or leaving it (out:
hidden_states[i + 1]).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref_dflash2 import Drafter  # noqa: E402

PROMPTS = [
    "Write a Go function that parses a CSV line with quoted fields, and a table test for it.",
    "In Python, write a function that merges overlapping intervals, with a short explanation.",
    "Fix the bug: `for i := 0; i <= len(xs); i++ { sum += xs[i] }` and explain it in one sentence.",
    "日本語で、Goのcontextパッケージの役割を3文で説明してください。",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=Path)
    ap.add_argument("drafter", type=Path)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--feat", choices=["in", "out"], default="in")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.target)
    model = AutoModelForImageTextToText.from_pretrained(a.target, dtype=torch.float32).eval()
    cfg = json.loads((a.drafter / "config.json").read_text())
    dr = Drafter(a.drafter, cfg)
    layers = dr.dc["target_layer_ids"]
    bsz, topk, mask = dr.dc["block_size"], dr.dc["selector_top_k"], dr.dc["mask_token_id"]
    emb = model.get_input_embeddings().weight.detach().float().numpy()
    head = model.get_output_embeddings().weight.detach().float().numpy()
    sel_w = dr.g("candidate_selector.hidden_projection.weight")
    taus = []
    for prompt in PROMPTS[: a.prompts]:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt")
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
        out = model.generate(ids, max_new_tokens=a.tokens, do_sample=False)
        seq = out[0].tolist()
        n0 = ids.shape[1]
        hs = model(input_ids=out, output_hidden_states=True).hidden_states
        off = 0 if a.feat == "in" else 1
        feats = np.concatenate([hs[i + off][0].float().numpy() for i in layers], -1)  # (T, 5 D)
        p, kept, steps = n0, [], 0
        while p < len(seq) - 1:
            # the anchor is the token at p (the last one decided), the context the features before it
            x = emb[[seq[p]] + [mask] * (bsz - 1)]
            h = dr.forward(feats[:p], x, p)[1:]
            logits = h @ head.T
            proj = h @ sel_w.T
            cands, unary = [], []
            for e in range(bsz - 1):
                top = np.argpartition(-logits[e], topk)[:topk]
                top = top[np.argsort(-logits[e][top], kind="stable")]
                cands.append(top), unary.append(logits[e][top])
            drafts = dr.walk(seq[p], cands, unary, proj)
            k = 0
            while k < len(drafts) and p + 1 + k < len(seq) and drafts[k] == seq[p + 1 + k]:
                k += 1
            kept.append(k)
            steps += 1
            p += k + 1
        tau = (len(seq) - 1 - n0) / max(steps, 1)
        taus.append(tau)
        print(f"{prompt[:40]!r}: {len(seq) - n0} tokens, {steps} checks, tau {tau:.2f} "
              f"(drafts kept a check {np.mean(kept):.2f})", flush=True)
    print(f"mean tau {np.mean(taus):.2f} ({a.feat})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
