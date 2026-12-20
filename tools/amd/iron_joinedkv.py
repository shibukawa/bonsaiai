"""IRON's MHA over one array of keys and values: a layer's cache held once.

LFM3's decode step (iron_lfm3_layer.Lfm3Step) attends over ``kv``, a row the position's keys then its
values (``(rows, 2, groups, head_dim)``), which its kernel reads a group's key and value of together.
A prompt chunk attended with IRON's MHA over the cache's ``keys`` and ``values``, two more arrays of
the same rows, and the runtime copied the rows between them (internal/llm/iron rows.go, joinKV and
splitKV): the cache was held twice.

``JoinedKVMHA`` reads both from ``kv`` seen as ``(rows, 2 * groups, head_dim)``: the keys are its
first ``groups`` heads, the values the next ``groups``. Its K and V are the same array; the values'
descriptors start ``groups`` heads on. ``JoinedKVCache`` writes a call's keys and values into ``kv``
and attends with it, in a ``KVCache``'s place (without a window: LFM3's attention has none).
"""

import dataclasses

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import In, TaskGroup, ceildiv
from aie.utils.compile.jit.params import Select, param

from iron.common import Unresolvable
from iron.operators.copy import Copy
from iron.common.declare.operand import concrete
from iron.operators.mha import MHA


class JoinedKVMHA(MHA):
    """MHA whose K and V are one ``(kv_len, 2 * num_KV_heads, d)`` array: keys, then values."""

    kv_heads2: int = param(derive=lambda op: 2 * op.num_KV_heads, repr=False)

    # Q, K, V and O again, in MHA's order (the operands are positional in that order)
    Q = MHA.Q
    K = In(
        Select(
            MHA.kv_interleaved,
            (MHA.kv_len, kv_heads2, MHA.d),
            (kv_heads2, MHA.kv_len, MHA.d),
        ),
        obj_shape=(MHA.d, MHA.B_kv),
        per=(MHA.kv_lanes,),
    )
    V = In(
        Select(
            MHA.kv_interleaved,
            (MHA.kv_len, kv_heads2, MHA.d),
            (kv_heads2, MHA.kv_len, MHA.d),
        ),
        obj_shape=(MHA.B_kv, MHA.pv_width),
        per=(MHA.kv_lanes, MHA.pv_cores),
    )
    O = MHA.O  # noqa: E741 -- an operand name

    def reference(self, Q, K, V, s_q=None, s_kv=None):
        G = self.num_KV_heads
        if self.kv_interleaved:
            K, V = K[:, :G], V[:, G:]
        else:
            K, V = K[:G], V[G:]
        return super().reference(Q, K, V, s_q, s_kv)

    def sequence(self, rt):
        """MHA.sequence, the values read from the heads after the keys'."""
        kv_heads = self.num_KV_heads
        group = self.num_heads // kv_heads
        rows = self.join_rows
        blocks = ceildiv(self.seq_pad, rows * self.q_shims)
        B_kv = self.B_kv
        kv_blocks = ceildiv(self.kv_tokens, B_kv)
        kv_valid = self.kv_blocks if self.kv_blocks.per_call else None

        def by_head(buffer, interleaved):
            tap = TensorAccessPattern.full(buffer.shape)
            return tap.permute((1, 0, 2)) if interleaved else tap

        def q_rows(buffer, head0, shim):
            heads = by_head(buffer, self.heads_interleaved)[head0 : head0 + group]
            by_shim = heads.split(1, self.q_shims * rows)
            return by_shim[:, :, shim * rows : (shim + 1) * rows]

        def kv_rows(buffer, kv_head, reads):
            # the values are the heads after the keys': V's descriptors start kv_heads on
            if buffer is self.V:
                kv_head += kv_heads
            head = by_head(buffer, self.kv_interleaved)[kv_head, : kv_blocks * B_kv]
            return head.split(0, B_kv).repeat(reads)

        if self.packed:
            steps = kv_heads // self.num_pipelines
            width = 1 << (group.bit_length() - 1)

            def packed_rows(buffer, kv_head):
                heads = by_head(buffer, self.heads_interleaved)
                if width == group:
                    heads = heads[kv_head * group : (kv_head + 1) * group, 0]
                    return heads.coalesce().repeat(self.B_q // group)
                first = heads[kv_head * group : kv_head * group + width, 0]
                (stride0,) = concrete(first.strides[:1], first)
                both = TensorAccessPattern(
                    first.tensor_dims,
                    first.offset,
                    (2, *first.sizes),
                    ((group - width) * stride0, *first.strides),
                )
                return both.coalesce().repeat(self.B_q // (2 * width))

            for step in range(steps):
                owned = [p * steps + step for p in range(self.num_pipelines)]
                tg = TaskGroup()
                for kv_head in owned:
                    self.Q.fill(packed_rows(self.Q, kv_head), lane=0, group=tg)
                for p, kv_head in enumerate(owned):
                    for x in (self.K, self.V):
                        x.fill(
                            kv_rows(x, kv_head, 1),
                            lane=p,
                            group=tg,
                            length_parameter=kv_valid,
                            length_unit=B_kv * x.shape[-1],
                        )
                for kv_head in owned:
                    self.O.drain(packed_rows(self.O, kv_head), lane=0, group=tg, wait=True)
                tg.finish()
            return

        cores, pv_width = self.pv_cores, self.pv_width
        dev = self.dev
        if dev is None:
            raise Unresolvable("JoinedKVMHA: sequence() needs a bound device")
        iterations = 1 << dev.get_dma_bd_iter_bits(0, 0)
        for kv_head in range(kv_heads):
            head0 = kv_head * group
            tg = TaskGroup()
            for shim in range(self.q_shims):
                self.Q.fill(q_rows(self.Q, head0, shim), lane=shim, group=tg)
            for shim in range(self.q_shims):
                for h in range(cores):
                    self.O.drain(
                        q_rows(self.O, head0, shim)[..., h * pv_width : (h + 1) * pv_width],
                        lane=shim * cores + h,
                        group=tg,
                        wait=True,
                    )
            reads = group * blocks
            for first in range(0, reads, iterations):
                count = min(iterations, reads - first)
                self.K.fill(
                    kv_rows(self.K, kv_head, count),
                    group=tg,
                    length_parameter=kv_valid,
                    length_unit=B_kv * self.K.shape[-1],
                )
                for h in range(cores):
                    self.V.fill(
                        kv_rows(self.V, kv_head, count)[..., h * pv_width : (h + 1) * pv_width],
                        lane=h,
                        group=tg,
                        length_parameter=kv_valid,
                        length_unit=B_kv * pv_width,
                    )
            tg.finish()


_STAGES: dict = {}


def _staging(span: int, G: int, D: int):
    """A prompt chunk's span of a windowed layer's keys and values, one state shared by every layer
    of that shape (the layers run one after another), as iron_window's."""
    import iron

    key = (span, G, D)
    if key not in _STAGES:
        _STAGES[key] = iron.state((span, 2 * G, D))
    return _STAGES[key]


def attend_joined(kv, call, q, k, v, chunk: int, scale: float | None = None, window: int | None = None):
    """A ``KVCache.attend`` over ``kv`` ``(rows, 2, groups, head_dim)``: the call's keys and values
    ``(rows, groups, head_dim)`` written into it, ``q`` ``(rows, heads, head_dim)`` attended over its
    positions up to the call's (within ``window`` positions before each query, its KVCache's: a
    sliding layer); ``(rows, heads * head_dim)``.

    A sliding layer's prompt chunk reads its window alone, as iron_window's does: the ``chunk +
    window`` rows ending at ``start + chunk`` (64 row blocks) copied into a staging state, one run of
    whole rows here, and attended over with the window's mask; the rows past the call's cut from the
    output. A decode step does not come here (Lfm3Step)."""
    import dataclasses as _dc

    import iron
    import iron_window

    rows, _, G, D = kv.shape
    n, H, _ = q.shape
    flat = kv.reshape(rows, 2 * G * D)
    for x, part in ((k, 0), (v, 1)):
        cols = slice(part * G * D, (part + 1) * G * D)
        if call.prompt:
            # the chunk's every row, its padding past the call's rows too (a view's rows take no
            # per-call bound): those positions are past the call's, written again before a step
            # or a chunk reads them, and masked until then (the cache has the chunk's rows more)
            flat[call.start : call.start + chunk, cols] = x.reshape(x.shape[0], G * D)
        else:
            flat[call.position, cols] = x.reshape(G * D)
    joined = kv.reshape(rows, 2 * G, D)
    span = iron_window.spans(chunk, window)[0] if window is not None else None
    if call.prompt and span is not None and span < rows - chunk and (rows - chunk) % iron_window.SPAN_BLOCK == 0:
        end = call.start + chunk
        first = iron.clamp(end - span, lo=0)
        count = iron.clamp(end, hi=span)
        stage = _staging(span, G, D)
        Copy.step(joined[first : first + span][:count], stage[:span])
        q = _dc.replace(q, valid={})
        o = JoinedKVMHA.step(q, stage[:count], stage[:count], num_KV_heads=G, heads_interleaved=True,
                             kv_interleaved=True, window=window, scale=scale)
        _mark_cut()
        return o[: call.rows].reshape(n, H * D)
    both = joined[: call.position + 1]
    o = JoinedKVMHA.step(q, both, both, num_KV_heads=G, heads_interleaved=True, kv_interleaved=True,
                         window=window, scale=scale)
    if call.prompt:
        _mark_cut()
    return o.reshape(n, H * D)


# A prompt chunk's command starts after each attention (install_cuts). IRON's packaging cuts a
# command at SCRATCHPAD_WORDS per-call words; the writes into keys and values took a layer's words
# (their rows bounded per call), which cut LFM3's chunk into 11 commands, one an attention layer.
# The writes into kv take none (the chunk's every row), so the chunk would be one command, whose
# control code the device's heap (64 MiB) does not take (CREATE_BO: resource temporarily
# unavailable): the cuts are made here, where they were.
_CUT_AFTER: list = []


def _mark_cut() -> None:
    """Note that a command starts after the last step recorded so far."""
    from iron.common.declare.operator import graph_recorder

    recorder = graph_recorder.get()
    if recorder is not None and recorder.steps:
        _CUT_AFTER.append(recorder.steps[-1])


def install_cuts() -> None:
    """Cut a prompt chunk's commands after the steps _mark_cut noted, in IRON's packaging (the
    decode step, one command, as it is); and give JoinedKVMHA's per-call words the form of IRON's
    MHA's in the manifest (_install_words)."""
    import iron.common.graph.compiled as compiled

    _install_words()

    if getattr(compiled.plan, "_bonsaiai_joinedkv", False):
        return
    plan = compiled.plan

    def cut_plan(dev, recording, *args, **kwargs):
        chosen = plan(dev, recording, *args, **kwargs)
        steps = recording.steps
        cuts = {i + 1 for i, s in enumerate(steps) if any(s is t for t in _CUT_AFTER)}
        cuts = {i for i in cuts if 0 < i < len(steps)}
        if not cuts or not chosen.full_elf or not recording.inputs:
            return chosen
        commands = tuple(sorted(set(chosen.commands) | cuts))
        reasons = [*chosen.reasons, f"a command also starts after each attention: {sorted(cuts)}"]
        return dataclasses.replace(chosen, reasons=reasons, commands=commands)

    cut_plan._bonsaiai_joinedkv = True
    compiled.plan = cut_plan


def _install_words() -> None:
    """Write JoinedKVMHA's derived words (s_q, q_start, ...) as IRON's MHA's: they read the bounds,
    which its K and V in one array do not change, and the runtime derives them by that name (Go's
    iron.Derived). Here, not in iron_manifest.py, which every AMD export reads: a change there
    would raise every model's recipe version."""
    import iron_manifest

    if getattr(iron_manifest._derived_entry, "_bonsaiai_joinedkv", False):
        return
    entry = iron_manifest._derived_entry

    def derived_entry(w, derived: dict, version: str) -> dict:
        op, name, counts = derived[w.symbol]
        if type(op).__name__ != "JoinedKVMHA":
            return entry(w, derived, version)
        const = {}
        for k in iron_manifest.MHA_CONSTANTS:
            v = getattr(op, k)
            const[k] = None if v is None else (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
        return dict(derived=dict(op="MHA", name=name, const=const, extents={k: iron_manifest._form(e) for k, e in counts.items()}))

    derived_entry._bonsaiai_joinedkv = True
    iron_manifest._derived_entry = derived_entry
