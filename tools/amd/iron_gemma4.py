"""Gemma 4 whose prompt chunks skip the KV-shared layers for every row but the last.

An application kept in bonsaiai over amd/IRON's Gemma 4 (``iron.applications.gemma4``),
exported by ``iron_export_lm.py iron_gemma4:Gemma4Tail`` and ``gemma4mm``.

Gemma 4's last ``num_kv_shared_layers`` layers (20 of E2B's 35) write no keys or
values: they attend over the cache of the last earlier layer of their kind. A prompt
chunk keeps only the caches, plus the logits after its last row, so the shared layers'
outputs matter only for that last row. A chunk therefore runs every row through the
layers that own a cache, then the last row alone through the shared layers, as the
decode step runs them (one query at its position over the owners' caches, already
holding the chunk's rows). The caches and the logits are the full chunk's; the
shared layers' work is one row's, not ``rows``'.

With iron_hostple (the per-layer token table on the host), the host writes every row's
per-layer inputs as for any chunk; the last row reads its own (``_Tail.row``). Its chunk keeps
IRON's 32 scratchpad words a command (``SCRATCHPAD_WORDS``), not iron_hostple's 24.
"""

import dataclasses
from typing import Any

from iron.applications.gemma4.audio import AudioTower
from iron.applications.gemma4.model import Gemma4, Gemma4Multimodal
from iron.applications.gemma4.vision import VisionTower
from iron.lm import Multimodal
from iron.lm.causal import Call
from iron.operators.copy import Copy

# The scratchpad words of a prompt chunk's command with iron_hostple. Its 24 splits the full
# model's long commands (iron_hostple.SCRATCHPAD_WORDS); here the shared layers are light (the
# slowest command 0.87 s at position 3072 for E2B, 6 commands), and 24 cut them in two: then the
# next chunk's first command hung on the device until amdxdna's timeout (a decode step between
# chunks hid it). 32 runs them in one command.
SCRATCHPAD_WORDS = 32


# The step before each recording's tail (its last row through the shared layers), by identity.
_TAIL_AFTER: list = []


def _mark_tail() -> None:
    """Note where the recording's tail starts, for ``install_tail_boundary``."""
    from iron.common.declare.operator import graph_recorder

    recorder = graph_recorder.get()
    if recorder is not None and recorder.steps:
        _TAIL_AFTER.append(recorder.steps[-1])


def install_tail_boundary() -> None:
    """Start a command where a prompt chunk's tail starts, in IRON's packaging.

    IRON starts a command wherever the next step's words would overflow a command's scratchpad
    (``SCRATCHPAD_WORDS``), so the cuts move with every change to the layers' words. A cut inside
    the tail made the next chunk's first command hang (docs/design/amd-llm.md), as did, with
    iron_window, one that left the head's draw a command of its own (docs/design/amd-llm.md; Go's chunkBarrier
    is what that hang needed). Starting a command exactly at the tail keeps the tail, the head and
    the draw in one command (their words fit), as in the exports measured, wherever the layers
    before put their cuts.
    """
    import iron.common.graph.compiled as compiled
    from iron.common.image import packaging

    if getattr(compiled.plan, "_bonsaiai_tail", False):
        return
    plan = compiled.plan

    def tail_plan(dev, recording, *args, step_words=None, **kwargs):
        chosen = plan(dev, recording, *args, step_words=step_words, **kwargs)
        steps = recording.steps
        at = next((i + 1 for i, s in enumerate(steps) if any(s is t for t in _TAIL_AFTER)), None)
        if at is None or not chosen.full_elf or step_words is None or at >= len(step_words):
            return chosen
        hosted = {s.at for s in recording.host if 0 < s.at < len(steps)}
        commands, held = [], frozenset()
        for i, words in enumerate(step_words):
            if i and (i in hosted or i == at or len(held | words) > packaging.SCRATCHPAD_WORDS):
                commands.append(i)
                held = frozenset()
            held |= words
        reasons = [*chosen.reasons, f"Gemma4Tail: a command starts at the tail (step {at}): {commands}"]
        return dataclasses.replace(chosen, reasons=reasons, commands=tuple(commands))

    tail_plan._bonsaiai_tail = True
    compiled.plan = tail_plan


@dataclasses.dataclass(kw_only=True)
class _Tail(Call):
    """A prompt chunk's last row run as a decode step: ``row``, its row in the chunk."""

    row: Any = None


class Gemma4Tail(Gemma4):
    """``Gemma4`` whose prompt chunks run the shared layers on their last row alone."""

    bonsaiai_name = "Gemma4"  # the manifest's model: bonsaiai's chat format for Gemma 4

    @property
    def first_shared(self) -> int:
        c = self.config
        return c.num_hidden_layers - c.num_kv_shared_layers

    def from_rows(self, x, ids, *, token, position, start, rows, rope_start):
        # As CausalLM.from_rows, with the token the tail gathers its per-layer rows by.
        return self.forward(
            x,
            Call(prompt=True, start=start, rows=rows, position=position, rope_start=rope_start, ids=ids, token=token),
        )

    def forward(self, x, call: Call):
        first = self.first_shared
        if not call.prompt or call.token is None or first >= len(self.layers):
            return super().forward(x, call)
        E = self.config.hidden_size
        call.embeddings = x
        for rope in (layer.rope for layer in self.layers):
            if rope is not None and rope not in call.ropes:
                call.ropes[rope] = rope.rows(call)
        x = self.positions(x, call)
        for i in range(first):
            x = self.layer(call, i, self.layers[i], x)
        # The last row, as a decode step at the chunk's last position: its embedding
        # (the per-layer inputs' projection reads it) and its token (their gather).
        last = call.rows - 1
        tail = _Tail(
            prompt=False,
            start=call.position,
            rows=call.rows,
            position=call.position,
            rope_start=call.rope_start,
            ids=call.token,
            token=call.token,
            embeddings=Copy.step(call.embeddings[last]).reshape(1, E),
            row=last,
        )
        _mark_tail()
        for rope in (layer.rope for layer in self.layers[first:]):
            if rope is not None and rope not in tail.ropes:
                tail.ropes[rope] = rope.rows(tail)
        x = Copy.step(x[last]).reshape(1, E)
        for i in range(first, len(self.layers)):
            x = self.layer(tail, i, self.layers[i], x)
        return self.draw(self.head(x), call)


class Gemma4TailMultimodal(Gemma4Multimodal):
    """``Gemma4Multimodal`` on ``Gemma4Tail``."""

    def __init__(self, config, weights):
        assert config.vision is not None and config.audio is not None
        assert config.image_token_id is not None and config.audio_token_id is not None
        self.config, self.weights = config, weights
        towers = {
            config.image_token_id: VisionTower(config.vision, weights.model),
            config.audio_token_id: AudioTower(config.audio, weights.model),
        }
        Multimodal.__init__(self, Gemma4Tail(config, weights), towers)


class Gemma4Full(Gemma4):
    """IRON's own Gemma4, every row of a prompt chunk through every layer (iron_export_lm.py's
    MODEL iron_gemma4:Gemma4Full)."""

    bonsaiai_name = "Gemma4"


class Gemma4MultimodalFull(Gemma4Multimodal):
    """IRON's own Gemma4Multimodal (iron_gemma4:Gemma4MultimodalFull)."""


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------
# What its models' exports take beyond a CausalLM's is here, not in iron_export_lm.py, which
# every language model's export reads: a change to them changes the keys of this module's exports
# alone (amdtools.LMHash).


def bonsaiai_arguments(ap, name: str) -> None:
    ap.add_argument("--q4", action="store_true",
                    help="the MLP's projections and the head in 4 bits (q4nx, iron_q4), the token embeddings on "
                         "the host; the attention's in --attn")
    ap.add_argument("--attn", choices=("q8", "q4", "bf16"), default="q8",
                    help="with --q4, the attention's projections: q8 (8.5 bits a weight), q4 or bf16")
    ap.add_argument("--device-ple", action="store_true",
                    help="keep the per-layer token table on the device (IRON's own gathers) instead of on the "
                         "host (iron_gemma4ple: 4.4 GiB less pinned memory for E2B)")
    ap.add_argument("--ple", choices=("int8", "bf16"), default="int8",
                    help="how ple.bin stores the per-layer token table on the host: int8 with an fp16 scale "
                         "a layer's slice of a row (half the file: E2B 4.4 -> 2.2 GiB, KL 0.00005 from bf16; "
                         "docs/design/performance.md), or bf16 as the checkpoint has it")


def bonsaiai_model(a, name: str):
    models = {"Gemma4Tail": Gemma4Tail, "Gemma4TailMultimodal": Gemma4TailMultimodal,
              "Gemma4Full": Gemma4Full, "Gemma4MultimodalFull": Gemma4MultimodalFull}
    if name not in models:
        raise SystemExit(f"{__name__} makes {', '.join(models)}, not {name}")
    if not a.device_ple:
        import iron_gemma4ple

        if name.endswith("Full"):
            iron_gemma4ple.install(q4=a.q4, attn=a.attn, ple=a.ple)
        else:
            iron_gemma4ple.install(q4=a.q4, attn=a.attn, words=SCRATCHPAD_WORDS, ple=a.ple)
            install_tail_boundary()
    elif a.q4:
        raise SystemExit(f"--q4: not built for {name} with --device-ple")
    return models[name]


def multimodal(model):
    """iron_export_lm.py's bonsaiai_multimodal of Gemma 4 with its vision and audio towers."""
    mc = model.config
    v, au = mc.vision, mc.audio
    text = model.text
    mm = dict(
        image_token_id=int(mc.image_token_id), audio_token_id=int(mc.audio_token_id),
        boi_token_id=int(mc.boi_token_id), eoi_token_id=int(mc.eoi_token_id),
        boa_token_id=int(mc.boa_token_id), eoa_token_id=int(mc.eoa_token_id),
        placeholders=[int(t) for t in model.at],  # the order of the placed version's before
        vision=dict(
            pooling_kernel_size=int(v.pooling_kernel_size), patch_size=int(v.patch_size),
            image_tokens=int(v.image_tokens), patches=int(v.patches), largest=[int(x) for x in v.largest],
            chunk=int(v.chunk),
            image_chunks=int(model.towers[mc.image_token_id].processor.resample.image_chunks),
            groups=[[int(g[0]), int(g[1])] for g in model.towers[mc.image_token_id].groups],
        ),
        audio=dict(sample_rate=int(au.sample_rate), frame=int(au.frame), hop=int(au.hop),
                   max_samples=int(au.max_samples), max_tokens=int(au.max_tokens)),
        tower_values={str(t): [f"{model.tower_inputs[t]}_{x}" for x in model.tower_values[t]] for t in model.towers},
    )
    # the text model's name, which picks bonsaiai's chat format (Gemma4Tail is Gemma4)
    return mm, text, getattr(text, "bonsaiai_name", type(text).__name__)


def grids(model) -> dict:
    """iron_export_lm.py's bonsaiai_grids of Gemma 4's towers: the vision tower's, then the audio
    tower's."""
    it, at = model.config.image_token_id, model.config.audio_token_id
    vt, vn = model.towers[it], model.tower_inputs[it]
    au, an = model.towers[at], model.tower_inputs[at]
    return {vn: lambda compiled: _vision_grid(compiled, vt, vn), an: lambda compiled: _audio_grid(compiled, au, an)}


def _vision_grid(compiled, tower, name) -> dict:
    """Every scratchpad word of the vision tower for each image size it can run at, as bonsaiai
    feeds it: the image resized on the host to the processor's size (out_height by
    out_width, hk by wk blocks of pool * patch pixels, hk * wk soft tokens at most the
    budget), so the tower's own resampling is 1:1. Keyed by (hk, wk)."""
    c = tower.config
    side = c.pooling_kernel_size * c.patch_size
    addr = set(compiled.recording.addresses)
    # Words of a buffer's address are computed at run time from their forms.
    gridded = [w for w in compiled.words if not (w.form is not None and w.form.value.name in addr)]
    pairs, values = [], {w.symbol: [] for w in gridded}
    zero = {x.name: 0 for x in compiled.recording.values}
    for hk in range(1, c.image_tokens + 1):
        for wk in range(1, c.image_tokens // hk + 1):
            oh, ow = hk * side, wk * side
            v = dict(zero)
            own = dict(n=oh // c.patch_size * (ow // c.patch_size), hk=hk, wk=wk, walked=tower.walked(hk, wk),
                       height=oh, width=ow, out_height=oh, out_width=ow)
            v.update({f"{name}_{k}": x for k, x in own.items()})
            pairs.append([hk, wk])
            for w in gridded:
                values[w.symbol].append(int(w(v)))
    return dict(side=side, pairs=pairs, values=values)


def _audio_grid(compiled, tower, name) -> dict:
    """Every scratchpad word of the audio tower for each count of valid feature frames, which
    the clip's length decides and n and tokens follow from. Keyed by frames."""
    c = tower.config
    addr = set(compiled.recording.addresses)
    gridded = [w for w in compiled.words if not (w.form is not None and w.form.value.name in addr)]
    keys, values = [], {w.symbol: [] for w in gridded}
    zero = {x.name: 0 for x in compiled.recording.values}
    for frames in range(1, 4 * c.max_tokens + 1):
        tokens = c.tokens(frames)
        if tokens > c.max_tokens:
            break
        v = dict(zero)
        v.update({f"{name}_n": -(-frames // 2), f"{name}_frames": frames, f"{name}_tokens": tokens})
        keys.append(frames)
        for w in gridded:
            values[w.symbol].append(int(w(v)))
    return dict(frames=keys, values=values)


Gemma4TailMultimodal.bonsaiai_multimodal = multimodal
Gemma4TailMultimodal.bonsaiai_grids = grids
Gemma4MultimodalFull.bonsaiai_multimodal = multimodal
Gemma4MultimodalFull.bonsaiai_grids = grids
