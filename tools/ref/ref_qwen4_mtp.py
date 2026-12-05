"""How often Qwen4-MoE's multi-token prediction layer (mtp.) guesses the token the model itself
chooses next: the acceptance rate of its drafts in speculative decoding (greedy), in float32
numpy from ref_qwen4's forward.

The layer is transformers' MtpLayerHC (modeling_layers.py; the checkpoint's names in
conversion_mapping.py's MtpModel): at position t it reads the model's last streams h_t (before
the mixer, hc_count x hidden) and the embedding of token t+1:

    e = fc_embedding(rms(embed(t+1)) (1 + pre_fc_norm_embedding))
    x = fc_hidden(group_rms(h_t) (1 + pre_fc_norm_hidden)) per stream, + e on each
    x = Qwen4's decoder layer mtp.layers.0 (full attention at position t+1, its MoE, gated residuals)
    logits = lm_head(mtp.hyper_connection_mixer(x))          # guesses token t+2

The sequence is a chat's prompt (chat_template.jinja, thinking off) and an answer (a file: what the
export generated). Over the answer's positions it counts the draft equal to the model's own argmax
at t+1 (what speculative decoding keeps), and equal to the text's token t+2.

    PY=~/IRON/ironenv/bin/python
    $PY tools/ref/ref_qwen4_mtp.py CHECKPOINT NGRAM --prompt "..." --answer FILE [--tokenizer tokenizer.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ref_qwen4 import Qwen4, silu  # noqa: E402


class Qwen4MTP(Qwen4):
    window_from = 0

    def moe(self, f, p):
        """ref_qwen4's MoE with each expert's rows together (one read of its weights)."""
        c = self.c
        logits = f @ self.g(p + "gate.weight").T
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind="stable")[:, : c["num_experts_per_tok"]]
        w = np.take_along_axis(pr, top, axis=-1)
        w /= w.sum(-1, keepdims=True)
        I = c["moe_intermediate_size"]
        out = np.zeros_like(f)
        for e in np.unique(top):
            rows, k = np.nonzero(top == e)
            gu = self.expert(p + "experts.gate_up_proj", e)
            m = f[rows] @ gu.T
            y = (silu(m[:, :I]) * m[:, I:]) @ self.expert(p + "experts.down_proj", e).T
            out[rows] += w[rows, k][:, None] * y
        sh = silu(f @ self.g(p + "shared_expert.gate_proj.weight").T) * (f @ self.g(p + "shared_expert.up_proj.weight").T)
        sh = sh @ self.g(p + "shared_expert.down_proj.weight").T
        return out + sh * (1 / (1 + np.exp(-(f @ self.g(p + "shared_expert_gate.weight").T))))

    def attention(self, x, p, pos0=0):
        """ref_qwen4's attention at positions pos0 .. (the MTP layer's: one past the model's)."""
        return super().attention(x, p) if pos0 == 0 else self._attn_at(x, p, pos0)

    def _attn_at(self, x, p, pos0):
        import math

        from ref_qwen4 import sigmoid

        c = self.c
        T = x.shape[0]
        H, G, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rp = c.get("rope_parameters", {})
        rot = int(hd * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        theta = rp.get("rope_theta", c.get("rope_theta"))
        qg = (x @ self.g(p + "q_proj.weight").T).reshape(T, H, 2 * hd)
        q, gate = qg[:, :, :hd], qg[:, :, hd:]
        k = (x @ self.g(p + "k_proj.weight").T).reshape(T, G, hd)
        v = (x @ self.g(p + "v_proj.weight").T).reshape(T, G, hd)

        def rms(t, name):
            return t / np.sqrt((t * t).mean(-1, keepdims=True) + self.eps) * (1 + self.g(name))

        q, k = rms(q, p + "q_norm.weight"), rms(k, p + "k_norm.weight")
        inv = 1.0 / theta ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
        ang = (pos0 + np.arange(T))[:, None] * inv[None, :]
        cos = np.concatenate([np.cos(ang), np.cos(ang)], -1).astype(np.float32)[:, None, :]
        sin = np.concatenate([np.sin(ang), np.sin(ang)], -1).astype(np.float32)[:, None, :]

        def rope(t):
            r, rest = t[..., :rot], t[..., rot:]
            half = rot // 2
            rh = np.concatenate([-r[..., half:], r[..., :half]], -1)
            return np.concatenate([r * cos + rh * sin, rest], -1)

        q, k = rope(q), rope(k)
        k = np.repeat(k, H // G, axis=1)
        v = np.repeat(v, H // G, axis=1)
        s = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
        s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)[None]
        if self.window_from:  # the MTP layer attending only to rows from window_from (and its own row)
            mask = np.zeros((T, T), np.float32)
            mask[:, : self.window_from] = -np.inf
            np.fill_diagonal(mask, 0)
            s = s + mask[None]
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, v) * sigmoid(gate)
        return o.reshape(T, -1) @ self.g(p + "o_proj.weight").T

    def streams(self, ids):
        """The model's last streams (T, hc_count x hidden) and its logits (T, vocab)."""
        c, P = self.c, self.p
        x = np.asarray(self.w.raw(P + "embed_tokens.weight")[ids], np.float32)
        h = np.tile(x, (1, self.N))
        for l in range(c["num_hidden_layers"]):
            lp = f"{P}layers.{l}."
            if l == self.ple_layer:
                h = self.ple(h, ids, lp + "ple.")
            mixed, inj = self.hyper(h, lp + "attn_hyper_connection.", True)
            if c["layer_types"][l] == "linear_attention":
                o = self.gdn(mixed, lp + "linear_attn.")
            else:
                o = self.attention(mixed, lp + "self_attn.")
            h = self.inject(h, inj, o)
            f, inj = self.hyper(h, lp + "mlp_hyper_connection.", True)
            h = self.inject(h, inj, self.moe(f, lp + "mlp."))
            print(f"layer {l}", end="\r", file=sys.stderr)
        mixed, _ = self.hyper(h, P + "hyper_connection_mixer.", False)
        return h, mixed @ self.head().T

    def head(self):
        if not hasattr(self, "_head"):
            self._head = self.g("lm_head.weight" if "lm_head.weight" in self.w else self.p + "embed_tokens.weight")
        return self._head

    def mtp(self, h, ids):
        """The MTP layer's logits at positions 0 .. T-2 (row t guesses token t+2)."""
        P, N, D = self.p, self.N, self.D
        T = len(ids) - 1
        e = np.asarray(self.w.raw(P + "embed_tokens.weight")[ids[1:]], np.float32)
        e = e / np.sqrt((e * e).mean(-1, keepdims=True) + self.eps) * (1 + self.g("mtp.pre_fc_norm_embedding.weight"))
        e = e @ self.g("mtp.fc_embedding.weight").T
        hn = self.group_rms(h[:T], "mtp.pre_fc_norm_hidden.weight").reshape(T, N, D)
        x = (hn @ self.g("mtp.fc_hidden.weight").T + e[:, None, :]).reshape(T, N * D)
        lp = "mtp.layers.0."
        mixed, inj = self.hyper(x, lp + "attn_hyper_connection.", True)
        x = self.inject(x, inj, self.attention(mixed, lp + "self_attn.", pos0=1))
        f, inj = self.hyper(x, lp + "mlp_hyper_connection.", True)
        x = self.inject(x, inj, self.moe(f, lp + "mlp."))
        mixed, _ = self.hyper(x, "mtp.hyper_connection_mixer.", False)
        return mixed @ self.head().T


def chat_ids(tok, ckpt: Path, prompt: str, answer: str):
    import jinja2

    src = ckpt / "chat_template.jinja"
    if not src.exists():
        src = ckpt / "tokenizer-compat" / "chat_template.jinja"
    import re

    # transformers' {% generation %} marks (assistant masks): not jinja's
    t = jinja2.Environment().from_string(re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", src.read_text()))
    head = t.render(messages=[dict(role="user", content=prompt)], add_generation_prompt=True, enable_thinking=False)
    a = tok.encode(head, add_special_tokens=False).ids
    b = tok.encode(answer, add_special_tokens=False).ids
    return a, b


def check_device(a):
    """ironlm -mtp's row 0 (the MTP layer on a prompt's next token, its own cache empty) against
    the reference's row of the prompt's last position, attending to itself alone."""
    d = Path(a.device)
    j = json.loads((d / "mtp.json").read_text())
    ids = [int(t) for t in j["prompt"]] + [int(j["next"])]
    dev = np.fromfile(d / j["logits"], np.float32)
    m = Qwen4MTP(Path(a.checkpoint), Path(a.ngram), a.quant)
    h, _ = m.streams(ids[:-1])
    h = np.concatenate([h, h[-1:]])  # streams of len(ids) rows: the last unread
    t = len(ids) - 2  # the prompt's last position: h_t and token t+1 = next
    m.window_from = t
    ref = m.mtp(h, ids)[t]
    n = min(len(ref), len(dev))
    r, v = ref[:n].astype(np.float64), dev[:n].astype(np.float64)
    keep = v > -1e29  # a head on the draft vocabulary (ironlm puts the rest far below): its rows alone
    if not keep.all():
        print(f"draft vocabulary: {int(keep.sum())} rows; the reference's top {int(r.argmax())} "
              f"{'in' if keep[r.argmax()] else 'not in'} it", file=sys.stderr)
        r, v = np.where(keep, r, -1e30), v
        r_k, v_k = r[keep], v[keep]
        cos = float(r_k @ v_k / np.linalg.norm(r_k) / np.linalg.norm(v_k))
        print(json.dumps(dict(cosine=cos, top_ref=int(r.argmax()), top_device=int(v.argmax()),
                              worst=float(np.abs(r_k - v_k).max() / np.abs(r_k).max()))))
        return
    cos = float(r @ v / np.linalg.norm(r) / np.linalg.norm(v))
    print(json.dumps(dict(cosine=cos, top_ref=int(r.argmax()), top_device=int(v.argmax()),
                          worst=float(np.abs(r - v).max() / np.abs(r).max()))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("ngram")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--answer", default="", help="a file: the answer's text")
    ap.add_argument("--device", default="", help="a directory ironlm -mtp wrote: its MTP row against this one's")
    ap.add_argument("--quant", action="store_true", help="the weights through an export's formats (ref_qwen4's)")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--max", type=int, default=200, help="the answer's tokens read")
    ap.add_argument("--answer-only", action="store_true",
                    help="the MTP layer's attention reads the answer's rows alone (no MTP cache of the prompt)")
    a = ap.parse_args()
    if a.device:
        return check_device(a)
    from tokenizers import Tokenizer

    ckpt = Path(a.checkpoint)
    tok = Tokenizer.from_file(a.tokenizer or str(ckpt / "tokenizer-compat" / "tokenizer.json"))
    text = "\n".join(l for l in Path(a.answer).read_text().splitlines()
                     if not l.startswith(("generation:", "prompt tokens")) and " prompt tokens in " not in l)
    head, ans = chat_ids(tok, ckpt, a.prompt, text.strip())
    ids = head + ans[: a.max]
    m = Qwen4MTP(ckpt, Path(a.ngram))
    h, logits = m.streams(ids)
    main_top = logits.argmax(-1)  # row t: the model's choice for token t+1
    m.window_from = len(head) - 1 if a.answer_only else 0
    draft = m.mtp(h, ids).argmax(-1)  # row t: the guess for token t+2
    start = len(head) - 1  # rows whose t+1 is in the answer
    rows = range(start, len(ids) - 2)
    keep = [int(draft[t] == main_top[t + 1]) for t in rows]
    text_hit = [int(draft[t] == ids[t + 2]) for t in rows]
    follows = [int(main_top[t] == ids[t + 1]) for t in rows]  # the f32 model agrees with the answer
    n = len(keep)
    print(json.dumps(dict(rows=n, accepted=sum(keep) / n, text=sum(text_hit) / n,
                          model_follows_text=sum(follows) / n)))
    print(tok.decode([int(t) for t in draft[start:start + 40]]), file=sys.stderr)


if __name__ == "__main__":
    main()
