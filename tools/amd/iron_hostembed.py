"""A language model's token embeddings on the host: iron_hostple's embed.bin, and on the device
embed_rows, (prefill_chunk, hidden_size) bf16 the host fills with a call's tokens' rows in order
before each call. For the models whose quantized head no longer gives the embeddings in bf16
(Qwen3, Qwen3.5, Bailing, PLaMo 3: HostEmbed; gpt-oss and LFM3, whose lookups are their own:
embed_on_host). Only the modules that import this one read it (amdtools.LMHash).
"""

import functools

import numpy as np
from ml_dtypes import bfloat16

import iron
from iron.lm import CausalLM
from iron.operators.copy import Copy

import iron_hostple


def embed_on_host(model, embed=None) -> None:
    """model's token embeddings (embed, else model.model.embed_tokens' weight) to the host table,
    the device's copy replaced by a row of zeros (no longer read), and model.embed_rows made."""
    c, m = model.config, model.model
    if embed is None:
        embed = np.asarray(m.embed_tokens.weight)
    iron_hostple._TABLES.setdefault(id(model), {})[iron_hostple.EMBED] = embed.astype(bfloat16)
    m.embed_tokens.weight = iron.param(np.zeros((1, c.hidden_size), bfloat16))  # no longer read
    model.embed_rows = iron.state((c.prefill_chunk, c.hidden_size), bfloat16, name=iron_hostple.EMBED)


class HostEmbed:
    """A CausalLM's lookup from embed_rows once embed_on_host has run (host_embed), its own before.
    A mixin ahead of CausalLM: class Model(HostEmbed, CausalLM)."""

    host_embed = False

    def embed_on_host(self) -> None:
        embed_on_host(self)
        self.host_embed = True

    def lookup(self, ids):
        # The embeddings from embed_rows, which the host filled with the call's tokens in order.
        if not self.host_embed:
            return super().lookup(ids)
        shape = getattr(ids, "shape", ())
        if len(shape) == 0:
            return Copy.step(self.embed_rows[:1])
        bound = getattr(ids, "valid", None) or {}
        return Copy.step(self.embed_rows[: bound[0]] if 0 in bound else self.embed_rows[: shape[0]])

    @functools.wraps(CausalLM.body)
    def body(self, ids=None, **values):
        if ids is not None and self.host_embed:
            # a version's input must be read, and no table is left to gather from (iron_hostple)
            Copy.step(ids, dtype=np.int32)
        return super().body(ids, **values)
