"""float32 reference of a DFlash2 drafter (sglang's DFlash2DraftModel, models/dflash.py, with
speculative/dflash_worker_v2.py's draft block and CandidateSelector's greedy walk) in numpy, run
on the blocks bonsaiai's drafter dumped (BONSAIAI_DEV=dflash.dump=DIR, internal/chat/dflash.go),
to compare with what the Neural Engine computed.

A dump has, for every few blocks, the target's features of the context (block-N.f16, fp16 rows of
len(target_layer_ids) x hidden) and a JSON a block: the context's rows (pos), the anchor, the
Neural Engine's candidates of each draft row (top_k of the target's output layer on a part of the
vocabulary, draft-vocab.json), their logits, the rows' selector projections and the drafts.

    python3 -I tools/ref/ref_dflash2.py DRAFTER_DIR DUMP_DIR --tables TABLES --head CHECKPOINT

DRAFTER_DIR: config.json, model.safetensors and draft-vocab.json; TABLES: a safetensors file with
the target's embedding table (bonsaiai's tables.safetensors); CHECKPOINT: the target's checkpoint
with lm_head.weight (a directory with model.safetensors.index.json, or a file). numpy only.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


class Safetensors:
    """A checkpoint's tensors (a file or an index's shards), mapped, read as float32."""

    def __init__(self, path):
        path = Path(path)
        index = path / "model.safetensors.index.json" if path.is_dir() else None
        if index is not None and index.exists():
            files = sorted({path / f for f in json.loads(index.read_text())["weight_map"].values()})
        elif path.is_dir():
            files = [path / "model.safetensors"]
        else:
            files = [path]
        self.t = {}
        for f in files:
            if not f.exists():
                continue
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            for name, t in header.items():
                self.t[name] = (f, 8 + n + t["data_offsets"][0], t["dtype"], tuple(t["shape"]))

    def find(self, suffix):
        names = [n for n in self.t if n.endswith(suffix)]
        if len(names) != 1:
            raise KeyError(f"{suffix}: {names}")
        return names[0]

    def raw(self, name):
        f, off, dt, shape = self.t[name]
        np_dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dt]
        return dt, np.memmap(f, dtype=np_dt, mode="r", offset=off, shape=shape)

    def get(self, name, rows=None):
        dt, a = self.raw(name)
        if rows is not None:
            a = a[rows]
        if dt == "BF16":
            return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, dtype=np.float32)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos, theta):
    """neox rotary over the last axis of x (..., hd), positions pos (rows)."""
    hd = x.shape[-1]
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    a = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([a, a], -1)), np.sin(np.concatenate([a, a], -1))
    shape = (len(pos),) + (1,) * (x.ndim - 2) + (hd,)
    cos, sin = cos.reshape(shape).astype(np.float32), sin.reshape(shape).astype(np.float32)
    half = hd // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


def flatten(cfg):
    """The decoder's settings and the drafter's (dflash_config) of sglang's config.json or of
    vLLM speculators' (transformer_layer_config; models/dflash's attention masks)."""
    if "speculators_model_type" not in cfg:
        return cfg, cfg["dflash_config"], False
    c = dict(cfg["transformer_layer_config"])
    c["rope_theta"] = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
    dc = {k: cfg[k] for k in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "mask_token_id")}
    dc["target_layer_ids"] = cfg["aux_hidden_state_layer_ids"]
    return c, dc, True


class Drafter:
    def __init__(self, d, cfg):
        self.w = Safetensors(d / "model.safetensors")
        self.c, self.dc, self.speculators = flatten(cfg)
        cfg = self.c
        self.eps = cfg.get("rms_norm_eps", 1e-6)
        self.theta = cfg.get("rope_theta") or cfg["rope_scaling"]["rope_theta"]
        self.cache = {}

    def visible(self, l, kpos, bpos, anchor):
        """(b, keys): which keys (positions kpos, the context's then the block's) the block's rows
        (bpos) see in layer l. sglang: causal, within the window of each row. speculators
        (create_anchor_block_mask_mod): the whole block; the context's positions before the anchor,
        within the window before it in a sliding layer, all of them in a full one."""
        win = self.c["sliding_window"]
        if not self.speculators:
            return (kpos[None, :] <= bpos[:, None]) & (bpos[:, None] - kpos[None, :] < win)
        block = kpos[None, :] >= anchor
        if self.c["layer_types"][l] == "full_attention":
            ctx = kpos[None, :] < anchor
        else:
            ctx = (kpos[None, :] < anchor) & (kpos[None, :] >= anchor - win)
        return np.broadcast_to(block | ctx, (len(bpos), len(kpos)))

    def g(self, name):
        if name not in self.cache:
            self.cache[name] = self.w.get(name)
        return self.cache[name]

    def conv(self, p, x):
        """DFlashGroupedConv.prepare on x (b, d): the input convolved, and finish for the output."""
        k, gs = self.dc["conv_kernel_size"], self.dc["conv_group_size"]
        b, d = x.shape
        groups = d // gs
        proj = x @ self.g(p + "kernel_projection.weight").T  # (b, 2*k*groups)
        coef = proj.reshape(b, 2, k, groups)[..., None].repeat(gs, -1).reshape(b, 2, k, d)
        coef = coef + self.g(p + "base_kernel")[None]

        def apply(side, v):
            out = coef[:, side, 0] * v
            for tap in range(1, k):
                shifted = np.concatenate([np.zeros((tap, d), np.float32), v[:-tap]], 0)
                out = out + coef[:, side, tap] * shifted
            return out

        return apply(0, x), lambda v: apply(1, v)

    def forward(self, feats, x, anchor_pos):
        """The block's final hidden states (b, d): feats (P, features) the context (positions
        anchor_pos-P .. anchor_pos-1), x (b, d) the block's embeddings."""
        c = self.c
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        b, d = x.shape
        win = c["sliding_window"]
        P = len(feats)
        ctx = rms(feats @ self.g("fc.weight").T, self.g("hidden_norm.weight"), self.eps)
        cpos = np.arange(anchor_pos - P, anchor_pos)
        bpos = np.arange(anchor_pos, anchor_pos + b)
        h = x.copy()
        for l in range(c["num_hidden_layers"]):
            lp = f"layers.{l}."
            a = lp + "self_attn."
            kn, qn = self.g(a + "k_norm.weight"), self.g(a + "q_norm.weight")
            kc = rope(rms((ctx @ self.g(a + "k_proj.weight").T).reshape(P, nkv, hd), kn, self.eps), cpos, self.theta)
            vc = (ctx @ self.g(a + "v_proj.weight").T).reshape(P, nkv, hd)
            hn = rms(h, self.g(lp + "input_layernorm.weight"), self.eps)
            hc, finish = self.conv(lp + "attention_conv.", hn)
            q = rope(rms((hc @ self.g(a + "q_proj.weight").T).reshape(b, nh, hd), qn, self.eps), bpos, self.theta)
            kb = rope(rms((hc @ self.g(a + "k_proj.weight").T).reshape(b, nkv, hd), kn, self.eps), bpos, self.theta)
            vb = (hc @ self.g(a + "v_proj.weight").T).reshape(b, nkv, hd)
            K, V = np.concatenate([kc, kb], 0), np.concatenate([vc, vb], 0)  # (P+b, nkv, hd)
            kpos = np.concatenate([cpos, bpos])
            vis = self.visible(l, kpos, bpos, anchor_pos)  # (b, P+b)
            rep = nh // nkv
            Kh, Vh = np.repeat(K, rep, 1), np.repeat(V, rep, 1)  # (P+b, nh, hd)
            s = np.einsum("bhd,khd->hbk", q, Kh) / np.sqrt(hd)
            s = np.where(vis[None], s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o = np.einsum("hbk,khd->bhd", s, Vh).reshape(b, nh * hd) @ self.g(a + "o_proj.weight").T
            h = h + finish(o)
            hn = rms(h, self.g(lp + "post_attention_layernorm.weight"), self.eps)
            mc, finish = self.conv(lp + "mlp_conv.", hn)
            m = lp + "mlp."
            gt, up = mc @ self.g(m + "gate_proj.weight").T, mc @ self.g(m + "up_proj.weight").T
            h = h + finish((gt / (1 + np.exp(-gt)) * up) @ self.g(m + "down_proj.weight").T)
        return rms(h, self.g("norm.weight"), self.eps)

    def walk(self, anchor, cands, unary, proj):
        """CandidateSelector's greedy path."""
        A = self.w.raw("candidate_selector.predecessor_codebook")[1]
        B = self.w.raw("candidate_selector.successor_codebook")[1]
        bf = lambda a: (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        pred, out = anchor, []
        for e in range(len(cands)):
            scores = unary[e] + bf(B[cands[e]]) @ (bf(A[pred]) * proj[e])
            pred = int(cands[e][int(np.argmax(scores))])
            out.append(pred)
        return out


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drafter")
    ap.add_argument("dump")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--blocks", type=int, default=20)
    a = ap.parse_args()
    d, dump = Path(a.drafter), Path(a.dump)
    cfg = json.loads((d / "config.json").read_text())
    dr = Drafter(d, cfg)
    tables, head = Safetensors(a.tables), Safetensors(a.head)
    emb_name = tables.find("embed_tokens.weight")
    # the target's output layer (Gemma's is its embedding table), of the rows the program has
    head_name = head.find("lm_head.weight") if any(n.endswith("lm_head.weight") for n in head.t) else head.find("embed_tokens.weight")
    vocab = head.t[head_name][3][0]
    dv = d / "draft-vocab.json"
    ids = np.array(json.loads(dv.read_text()), np.int64) if dv.exists() else np.arange(vocab)
    lm = head.get(head_name, ids)
    sel_w = dr.g("candidate_selector.hidden_projection.weight")
    cfg = dr.c
    feats_w = len(dr.dc["target_layer_ids"]) * cfg["hidden_size"]
    b, topk, mask = dr.dc["block_size"], dr.dc["selector_top_k"], dr.dc["mask_token_id"]
    blocks = sorted(dump.glob("block-*.json"))[: a.blocks]
    tot = dict(n=0, same_drafts=0, draft_tok=0, draft_tok_same=0, cand_overlap=0.0, cos_h=[], cos_unary=[], cos_proj=[], prefix=[])
    for f in blocks:
        r = json.loads(f.read_text())
        pos, base = r["pos"], r["base"]
        if pos == 0:
            continue
        feats = np.fromfile(f.with_suffix(".f16"), dtype=np.float16, count=pos * feats_w).reshape(pos, feats_w).astype(np.float32)
        feats = feats[-cfg["sliding_window"]:]
        x = tables.get(emb_name, [r["anchor"]] + [mask] * (b - 1))
        h = dr.forward(feats, x, pos)[1:]
        logits = h @ lm.T
        proj = h @ sel_w.T
        cands, unary = [], []
        for e in range(b - 1):
            top = np.argsort(-logits[e], kind="stable")[:topk]
            cands.append(ids[top]), unary.append(logits[e][top])
        drafts = dr.walk(r["anchor"], cands, unary, proj)
        got = r["drafts"]
        k = 0
        while k < len(got) and got[k] == drafts[k]:
            k += 1
        tot["prefix"].append(k)
        tot["n"] += 1
        tot["same_drafts"] += int(k == len(got))
        tot["draft_tok"] += len(got)
        tot["draft_tok_same"] += sum(int(x == y) for x, y in zip(got, drafts))
        tot["cand_overlap"] += np.mean([len(set(map(int, c)) & set(r["candidates"][e])) / topk for e, c in enumerate(cands)])
        # the Neural Engine's unary logits and projections against the reference's of the same candidates
        ref_unary = [logits[e][np.searchsorted(ids, r["candidates"][e])] for e in range(b - 1)]
        tot["cos_unary"].append(cos(ref_unary, r["unary"]))
        tot["cos_proj"].append(cos(proj, r["proj"]))
        print(f"{f.name}: context {pos}, drafts {got} / reference {drafts}: the same first {k}", flush=True)
    n = max(tot["n"], 1)
    print(f"blocks {tot['n']}: the same drafts {tot['same_drafts']} ({tot['same_drafts'] / n:.0%}), draft tokens the same "
          f"{tot['draft_tok_same']} of {tot['draft_tok']}, mean same prefix {np.mean(tot['prefix']):.2f}; "
          f"candidates in the reference's top {topk}: {tot['cand_overlap'] / n:.1%}; "
          f"cos of the candidates' logits {np.mean(tot['cos_unary']):.5f} (min {np.min(tot['cos_unary']):.5f}), "
          f"of the projections {np.mean(tot['cos_proj']):.5f} (min {np.min(tot['cos_proj']):.5f})")


if __name__ == "__main__":
    sys.exit(main())
