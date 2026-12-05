"""Ling's mixture of experts (``bailing_moe_v2``: BailingMoeV2ForCausalLM, the language model of
inclusionAI's Ming-Image-0.2-Design, Ling-mini-2.0's shape) on IRON's shared decoder (``iron.lm``),
as the text encoder of an image model: a prompt chunk writes the hidden states the image model
reads, and the memory it takes is kept small.

An application of amd/IRON kept in bonsaiai (IRON has none for Ling), exported by
``iron_export_lm.py iron_bailing:Bailing``. Its shape is read from the checkpoint's ``config.json`` (Ming's
``mllm/config.json`` holds it as ``llm_config``: tools/amd/ming_ling_checkpoint.py writes a
checkpoint folder of it); the structure follows Ming's modeling_bailing_moe_v2.py:

- Every layer is pre-normed (``input_layernorm``, ``post_attention_layernorm``), RMSNorm by
  ``weight``; the final norm is ``norm``.
- Attention: q, k and v one projection (``query_key_value``, rows q, k, v), q and k RMS-normed
  per head (``q_norm``, ``k_norm``), RoPE of ``rope_theta`` rotating the first
  ``partial_rotary_factor`` of each head (rotate_half), no biases, ``dense`` the output.
  Ming's ``video_rope`` gives a text token the same position on its three axes, which is plain
  RoPE: the rows of text are built here (an image's or a learned query's rows are not).
- The first ``first_k_dense_replace`` feed-forwards are a SwiGLU MLP; the others
  ``num_experts`` SwiGLU experts of ``moe_intermediate_size``, ``num_experts_per_tok`` a token,
  and ``num_shared_experts`` shared one(s) of as many times that size, added unweighted. The
  routing (BailingMoeV2Gate): s = sigmoid(router logits); the experts are in ``n_group``
  groups, a group scored by the sum of its two largest s + ``expert_bias``; the ``topk_group``
  best groups' experts are the only ones chosen from, the top of s + bias; each weighted by s
  over the chosen's sum (+ 1e-20) times ``routed_scaling_factor``. Ming's MultiRouter has a
  router for image and audio rows too: a text row takes ``gate``.

The experts and the shared expert are q4nx tables of every expert of a layer, the shared one
the tables' last (as Qwen3.6's, iron_qwen35.SparseMoe, whose experts have Ling's shape).

- A decode step's MoE layer is two commands, as Qwen3.6's (iron_moe.py): A ends with the router's
  GEMV and MoERouteSigmoid (kernels/moe_route_sigmoid.cc with the groups and the shared
  expert's weight), which writes the routing weights and command B's scratchpad; B is
  iron_moe_ops' MoEExperts (the 8 experts and the shared one, read in place).
- A prompt chunk's MoE layer gathers each expert's rows into slots of SLOT_ROWS rows, an expert a
  slot, LFM2-MoE's gathered form (iron_moe_slots: SLOT_ROWS, dequant_at): the host
  routes the chunk (bonsaiai's moe_gather), writes the slots' rows and runs one command of
  GATHER_SLOTS slots once for every such slots, the slots' experts per-call offsets in the
  tables; the shared expert is one more expert whose slots take every row, so its weights are
  held once (the tables' copy, which the decode step reads too). The host then adds each row's
  experts' rows, weighted, and the shared expert's to the residual (``moe_gather_combine``).
  No form a row at a time: the image model's prompts are long (its learned queries alone are
  258 rows).
- With ``install(places=P)`` (``iron_export_lm.py --expert-places P``) a MoE layer's tables hold P
  places of an expert's tables, then the shared expert; every expert is in the export's
  experts.bin and bonsaiai copies those a decode step or a pass of slots chose into places
  (internal/llm/iron/pool.go).

For the image model a prompt chunk writes the rows of the hidden states of HIDDEN (Ming's
``selected_hidden_states_layers``: hidden state i is layer i's input, the last the final norm's
output) into the states ``bonsaiai_hidden<i>`` (prefill_chunk, hidden), which bonsaiai reads after each
chunk (iron.Model's ChunkDone). With ``headless`` the head is a block of zero rows: its logits are
not read, and the vocabulary's 157184 rows would be the largest part of the device's memory.

With ``images`` (``--images``, Ming's edits: a reference image's rows in the prompt) the router's
logits are the text router's (``gate``) then, from column ROUTER_ROWS, the image router's
(``image_gate``, its own bias: the host step's ``image_bias``), and the host routes a row of the
image's by the second (bonsaiai's ImageRows); the host writes the image's rows into the embeddings'
state (in place of its patch tokens'), and a prompt chunk's RoPE rows come from the state
ROPE_ROWS, which the host fills for every chunk: Ming's video_rope gives an image row three
positions (time, height, width), frequency f < 24 of the height where even, else of the width, the
others of the time (BailingMoeV2's apply_rotary_pos_emb), so no table holds them.

With install() (``iron_export_lm.py iron_bailing:Bailing --q4``) the attention's projections are in ``attn``,
the dense MLP's in ``mlp`` (q4 by default); the experts are q4nx whatever install says; the
token embeddings go to the host (iron_hostple's embed.bin).
"""

import dataclasses
import functools
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))

import iron  # noqa: E402
import iron.functional as F  # noqa: E402
from iron import Precision, lm  # noqa: E402
from iron.lm import CausalLM, DecoderConfig, DecoderLayer, Linear  # noqa: E402
from iron.operators.copy import Copy  # noqa: E402

import iron_moe_slots  # noqa: E402
import iron_moe  # noqa: E402
import iron_moe_ops  # noqa: E402
import iron_qwen3  # noqa: E402

TOP = iron_moe_ops.TOP  # experts a token: MoEExperts' 8
WV = iron_moe_ops.WV  # routing weights MoEExperts reads: the 8 chosen, the shared expert's, zeros
SLOTS = iron_moe.SLOTS  # command B's scratchpad words (the route's image)
EPS = 1e-20  # BailingMoeV2Gate's: the chosen scores' sum's

# install()'s formats (iron_q4's), by part; empty: bf16 (the experts are q4nx either way).
QUANT: dict[str, str] = {}

# A prompt chunk's command: IRON cuts one when its scratchpad words would pass this (as
# LFM2-MoE's was); each MoE layer also ends one (its host combine).
SCRATCHPAD_WORDS = 24

# A prompt chunk's experts: each expert's rows in slots of SLOT_ROWS rows (the GEMM's rows are
# whole 256s), GATHER_SLOTS slots a command (iron_moe_slots'). An expert's slot dequantizes its
# three tables (2 MB of q4nx, 6 MB of bf16 out) and runs its GEMMs on its rows.
SLOT_ROWS = iron_moe_slots.SLOT_ROWS
GATHER_SLOTS = iron_moe_slots.GATHER_SLOTS
GATHER_VALUES = iron_moe_slots.GATHER_VALUES

# The hidden states a prompt chunk writes out (Ming's selected_hidden_states_layers): hidden
# state i is layer i's input (0 the embeddings), the last (num_hidden_layers) the final norm's
# output, as transformers' output_hidden_states.
HIDDEN = (5, 12, 20)
HIDDEN_NAME = "bonsaiai_hidden{}"

# The head's rows where headless: zeros, a whole block of the GEMV's columns.
HEADLESS_ROWS = 512

# With fewer places than experts (install(places=P)): a MoE layer's tables hold P places of an
# expert's tables, zeros in the image, then the shared expert; every expert's tables go to the
# export's experts.bin (by MoE layer in order, the gate-up tables of every expert then the down
# tables) and bonsaiai copies an expert into a place when it is chosen (pool.go).
POOL = dict(out=None, places=0, layers={})

# With shared places (install's shared_places): the one set of tables every MoE layer reads, P
# places and no shared expert of its own (the shared expert is each layer's expert number
# num_experts in experts.bin, copied in as the others are). A prompt chunk runs a layer at a time,
# so a layer needs places for a pass's slots alone: the places are 19 times fewer, and the decode
# step (whose operator reads the shared expert as the tables' last) is not run.
SHARED_TABLES: dict = {}

# Whether the head is HEADLESS_ROWS zero rows (install's headless).
HEAD = dict(headless=True)

# Whether the prompt takes an image's rows (install's images: module docstring): the router's
# rows of each router, padded to a whole column block (ROUTER_ROWS), and the state of a chunk's
# RoPE rows the host writes.
IMAGES = dict(on=False)
ROUTER_ROWS = 256
ROPE_ROWS = "bonsaiai_rope_rows"


def install(attn: str = "q4", mlp: str = "q4", head: str = "q4", places: int = 0, out=None,
            headless: bool = True, hidden=HIDDEN, shared_places: bool = False, attn_o: str | None = None,
            images: bool = False) -> None:
    """Build Ling with its projections in these formats ("q4", "q6", "q8" or "bf16"), F.linear
    running iron_q4's on them, the token embeddings on the host.

    ``places``: the places of a MoE layer's experts' tables, 0 for one an expert (at least a
    decode step's TOP); ``out`` the export's directory (experts.bin); ``headless`` a head of zero
    rows (``head`` then unused); ``hidden`` the hidden states a prompt chunk writes out;
    ``shared_places`` every MoE layer's places one set of tables (SHARED_TABLES: at least a pass's
    GATHER_SLOTS places, no decode step); ``attn_o`` o_proj's format where not ``attn``'s;
    ``images`` the prompt's image rows (IMAGES: module docstring; with shared_places)."""
    import iron_hostple
    import iron_q4
    from iron.common.image import packaging

    global HIDDEN
    for part, fmt in dict(attn=attn, mlp=mlp, head=head).items():
        if fmt not in ("q4", "q6", "q8", "bf16"):
            raise ValueError(f"{part} in {fmt}: q4, q6, q8 or bf16")
    if places and out is None:
        raise ValueError("places: out names the export's directory for experts.bin")
    if shared_places and not places:
        raise ValueError("shared_places: with places")
    if images and not shared_places:
        raise ValueError("images: with shared_places (no decode step)")
    if places and places < (GATHER_SLOTS if shared_places else max(TOP, GATHER_SLOTS)):
        raise ValueError(f"places: {places}, fewer than a pass's experts")
    iron_q4.install_linear()
    QUANT.update(attn=attn, mlp=mlp, head=head, attn_o=attn_o or attn)
    POOL.update(out=out, places=int(places or 0), layers={}, shared=bool(shared_places))
    SHARED_TABLES.clear()
    HEAD.update(headless=bool(headless))
    IMAGES.update(on=bool(images))
    HIDDEN = tuple(int(i) for i in hidden)
    packaging.SCRATCHPAD_WORDS = min(packaging.SCRATCHPAD_WORDS, SCRATCHPAD_WORDS, iron_hostple.SCRATCHPAD_WORDS)


@dataclasses.dataclass(frozen=True)
class BailingConfig(DecoderConfig):
    """``DecoderConfig`` with Ling's experts, their groups and partial RoPE."""

    first_k_dense_replace: int = dataclasses.field(default=1, kw_only=True)
    num_experts: int = dataclasses.field(default=256, kw_only=True)
    num_experts_per_tok: int = dataclasses.field(default=TOP, kw_only=True)
    moe_intermediate_size: int = dataclasses.field(default=512, kw_only=True)
    num_shared_experts: int = dataclasses.field(default=1, kw_only=True)
    n_group: int = dataclasses.field(default=8, kw_only=True)
    topk_group: int = dataclasses.field(default=4, kw_only=True)
    routed_scaling_factor: float = dataclasses.field(default=2.5, kw_only=True)
    partial_rotary_factor: float = dataclasses.field(default=0.5, kw_only=True)
    # iron_qwen3.Qwen3Attention's: q and k normed per head, no biases
    head_norms: bool = lm.not_json(True, kw_only=True)
    qkv_bias: bool = lm.not_json(False, kw_only=True)
    precision: Precision = lm.not_json(Precision.MEDIUM, kw_only=True)

    @classmethod
    def from_json(cls, data: dict, source="config.json") -> "BailingConfig":
        """``DecoderConfig.from_json``.

        Raises:
            ValueError: ``data`` asks for what is not built: another model, biases, scaled RoPE,
                experts routed otherwise or not of MoEExperts' shape.
        """
        if data.get("model_type") != "bailing_moe_v2":
            raise ValueError(f"{source}: model_type {data.get('model_type')!r} is not bailing_moe_v2")
        if data.get("use_qkv_bias") or data.get("use_bias"):
            raise ValueError(f"{source}: biases are not built here")
        scaling = data.get("rope_scaling") or {}
        if scaling and (scaling.get("type") or scaling.get("rope_type")) not in ("video_rope", "3D") or scaling.get("factor"):
            raise ValueError(f"{source}: rope_scaling {scaling} is not built here")
        if data.get("num_experts_per_tok") != TOP or not data.get("norm_topk_prob", True) or data.get("norm_softmax"):
            raise ValueError(f"{source}: experts other than {TOP} a token by sigmoid over their sum are not built here")
        if not data.get("use_expert_bias", True) or data.get("num_shared_experts") != 1:
            raise ValueError(f"{source}: routing without the expert bias or other than one shared expert is not built here")
        if data.get("num_experts", 256) % 16 or data.get("moe_intermediate_size", 512) % 128:
            raise ValueError(f"{source}: {data.get('num_experts')} experts of {data.get('moe_intermediate_size')}")
        # a text row's three positions are one: plain RoPE (module docstring)
        data = {k: v for k, v in data.items() if k != "rope_scaling"}
        return super().from_json(data, source)

    def __post_init__(self):
        super().__post_init__()
        if self.partial_rotary_factor != 1.0:
            object.__setattr__(self, "rotary_dim", int(self.head_dim * self.partial_rotary_factor))
        if self.num_experts % self.n_group or self.topk_group > self.n_group:
            raise ValueError(f"BailingConfig: {self.num_experts} experts in {self.n_group} groups, {self.topk_group} chosen")

    def moe(self, i: int) -> bool:
        """Whether layer ``i``'s feed-forward is the experts."""
        return i >= self.first_k_dense_replace


# --- the decode step's routing ---------------------------------------------------------------


def route_reference(logits, bias, experts: int, groups: int, group_top: int, top: int = TOP,
                    scale: float = 1.0, shared: bool = True):
    """The chosen experts (BailingMoeV2Gate's group_limited_topk on sigmoid + bias, ties to the
    lower index) and the routing weights (WV: the chosen's, the shared expert's 1, zeros), as
    MoERouteSigmoid with groups (float32 inside)."""
    x = np.asarray(logits, np.float32).reshape(-1)[:experts]
    s = (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32)
    pick = s + np.asarray(bias, np.float32).reshape(-1)[:experts]
    g = pick.reshape(groups, -1)
    two = np.sort(g, axis=1)[:, -2:].sum(axis=1)
    kept = np.argsort(-two, kind="stable")[:group_top]
    mask = np.full(groups, -np.inf, np.float32)
    mask[kept] = 0
    pick = (g + mask[:, None]).reshape(-1)
    ids = np.argsort(-pick, kind="stable")[:top]
    w = np.zeros(WV, np.float32)
    w[:top] = s[ids] * (scale / (s[ids].sum() + np.float32(EPS)))
    if shared:
        w[top] = 1
    return ids.astype(np.int32), w.astype(bfloat16)


@functools.cache
def route_operator():
    """MoERouteSigmoid (kernels/moe_route_sigmoid.cc) with Ling's groups, epsilon and shared
    expert: LFM2-MoE's operator (iron_lfm2moe.py, removed) built with ROUTE_GROUPS, ROUTE_GROUP_TOP, ROUTE_EPS and
    ROUTE_SHARED."""
    from aie.iron import In, ObjectFifo, Out, TaskGroup, Worker
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config
    from aie.utils.compile.jit.params import param
    from aie.utils.verify import Tolerance

    from iron.common import Built, Operator

    class MoERouteGroups(Operator):
        """``w, image = route(logits, program)``: one token's top-``top`` of ``experts`` by sigmoid
        and the expert bias within the ``group_top`` best of ``groups`` groups (the program's last
        words, bf16), the shared expert's weight 1, and the scratchpad image of their offsets
        (iron_moe's MoERoute)."""

        n: int = param(array=True)  # the logits row (the router's rows, padded)
        experts: int = param(default=256, array=True)
        top: int = param(default=TOP, array=True)
        groups: int = param(default=8, array=True)
        group_top: int = param(default=4, array=True)
        slots: int = param(default=SLOTS, array=True)
        scale: float = param(default=1.0, array=True)
        words: int = param(derive=lambda op: 4 * op.slots + op.experts // 2, repr=False)
        wv: int = param(default=WV, init=False, repr=False)
        picked: int = param(default=-1, repr=False)  # PICKED's key on the host

        logits = In(n, obj_shape=(n,), depth=1)
        program = In(words, dtype=np.int32, obj_shape=(words,), depth=1)
        w = Out(wv, obj_shape=(wv,), depth=1)
        image = Out(slots, dtype=np.int32, obj_shape=(slots,), depth=1)

        def build(self) -> Built:
            kdir = Path(config.aie_kernels_dir())
            here = Path(__file__).resolve().parent / "kernels"
            kernel = ExternalFunction(
                "moe_route_sigmoid",
                source_file=str(here / "moe_route_sigmoid.cc"),
                include_dirs=[str(kdir), config.cxx_header_path()],
                compile_flags=[f"-DROUTE_EXPERTS={self.experts}", f"-DROUTE_TOP={self.top}",
                               f"-DROUTE_SLOTS={self.slots}", f"-DROUTE_W={self.wv}",
                               f"-DROUTE_SCALE={float(self.scale)!r}f", f"-DROUTE_GROUPS={self.groups}",
                               f"-DROUTE_GROUP_TOP={self.group_top}", f"-DROUTE_EPS={EPS!r}f", "-DROUTE_SHARED=1"],
                arg_types=[self.logits.obj_type, self.program.obj_type, self.w.obj_type, self.image.obj_type],
                object_file_name=f"moe_route_groups_{self.experts}_{self.top}_{self.groups}_{self.group_top}.o",
            )
            fl, fp = ObjectFifo(self.logits.obj_type, depth=1), ObjectFifo(self.program.obj_type, depth=1)
            fw, fi = ObjectFifo(self.w.obj_type, depth=1), ObjectFifo(self.image.obj_type, depth=1)

            def core(fl, fp, fw, fi, k):
                lg, pr, w, im = fl.acquire(1), fp.acquire(1), fw.acquire(1), fi.acquire(1)
                k(lg, pr, w, im)
                fl.release(1)
                fp.release(1)
                fw.release(1)
                fi.release(1)

            worker = Worker(core, [fl.cons(), fp.cons(), fw.prod(), fi.prod(), kernel])
            self.logits.bind(fl.prod())
            self.program.bind(fp.prod())
            self.w.bind(fw.cons())
            self.image.bind(fi.cons())
            return Built([worker], [])

        def sequence(self, rt):
            tg = TaskGroup()
            self.logits.fill(group=tg)
            self.program.fill(group=tg)
            self.w.drain(group=tg, wait=True)
            self.image.drain(group=tg, wait=True)
            tg.finish()

        def ops(self) -> int:
            return self.top * self.experts

        def reference(self, logits, program):
            prog = np.asarray(program, np.int32).reshape(-1)
            bias = prog[4 * self.slots :].view(bfloat16).astype(np.float32)
            ids, w = route_reference(logits, bias, self.experts, self.groups, self.group_top, self.top,
                                     float(self.scale))
            if self.picked >= 0:
                iron_moe_ops.PICKED[self.picked] = [int(i) for i in ids]
            p = prog[: 4 * self.slots].astype(np.int64).reshape(self.slots, 4)
            img = np.where(p[:, 0] < 0, p[:, 2], ids[np.clip(p[:, 0], 0, self.top - 1)] * p[:, 1] + p[:, 2])
            return w, (img << p[:, 3]).astype(np.int32)

        def tolerance(self) -> Tolerance:
            return Tolerance.relative(0.02, 1e-3, note="exp_f32 and a float divide, rounded to bf16")

    return MoERouteGroups


# --- the model -------------------------------------------------------------------------------


class BailingAttention(iron_qwen3.Qwen3Attention):
    """Ling's attention: Qwen3Attention on the checkpoint's own fused ``query_key_value`` (rows q,
    k, v) and ``dense`` (renamed o_proj); q and k normed per head; RoPE on the first rotary_dim
    columns of a head (IRON's Attention.rotate)."""

    def projections(self, c) -> None:
        E, D = c.hidden_size, self.head_dim
        self.query_key_value = Linear(E, (self.heads + 2 * self.groups) * D, False, precision=c.precision)
        self.q_proj = self.k_proj = self.v_proj = None

    def load_state_dict(self, tree, *, path: str = "") -> None:
        iron.Graph.load_state_dict(self, tree, path=path)
        H, G, D = self.heads, self.groups, self.head_dim
        self.runs = (H * D, G * D, G * D)
        self.qkv = self.query_key_value
        self.qkv._bound = True
        self.query_key_value = None


class _Expert(iron.Graph):
    """An expert's ``gate_proj``, ``up_proj`` and ``down_proj``."""

    def __init__(self, E: int, I: int, precision):
        self.gate_proj = Linear(E, I, False, precision=precision)
        self.up_proj = Linear(E, I, False, precision=precision)
        self.down_proj = Linear(I, E, False, precision=precision)


class SparseMoe(iron.Graph):
    """Ling's experts (``mlp``): the router (``gate``) and its ``expert_bias``, the ``experts`` and
    the ``shared_experts``; Ming's ``image_gate`` and ``audio_gate`` are read and left (a text
    row takes ``gate``). On the device MoERouteGroups and MoEExperts (module docstring)."""

    def __init__(self, c: BailingConfig, index: int):
        E, I, N = c.hidden_size, c.moe_intermediate_size, c.num_experts
        self.index, self.hidden, self.inter, self.n = index, E, I, N
        self.first = c.first_k_dense_replace  # the first MoE layer: experts.bin holds them from it
        self.scale = float(c.routed_scaling_factor)
        self.groups, self.group_top = c.n_group, c.topk_group
        self.precision = c.precision
        for name in ("gate", "image_gate", "audio_gate"):
            g = iron.Graph()
            g.weight = iron.param(N, E)
            g.expert_bias = iron.param(N, dtype=np.float32)
            setattr(self, name, g)
        self.experts = [_Expert(E, I, c.precision) for _ in range(N)]
        S = I * c.num_shared_experts
        self.shared_experts = iron.Graph()
        for name, shape in (("gate_proj", (S, E)), ("up_proj", (S, E)), ("down_proj", (E, S))):
            setattr(self.shared_experts, name, Linear(shape[1], shape[0], False, precision=c.precision))

    def load_state_dict(self, tree, *, path: str = "") -> None:
        super().load_state_dict(tree, path=path)
        E, I, N = self.hidden, self.inter, self.n
        sh = self.shared_experts
        tables = [iron_moe_ops.gu_table(np.asarray(ex.gate_proj.weight, np.float32),
                                         np.asarray(ex.up_proj.weight, np.float32)) for ex in self.experts]
        tables.append(iron_moe_ops.gu_table(np.asarray(sh.gate_proj.weight, np.float32),
                                             np.asarray(sh.up_proj.weight, np.float32)))
        gu_t = iron_moe.quantize_experts(tables)
        del tables
        downs = [np.asarray(ex.down_proj.weight, np.float32) for ex in self.experts]
        downs.append(np.asarray(sh.down_proj.weight, np.float32))
        dn_t = iron_moe.quantize_experts(downs)
        del downs
        self.gu_bytes = gu_t.nbytes // (N + 1)
        self.down_bytes = dn_t.nbytes // (N + 1)
        self.gu_rows, self.down_rows = gu_t.shape[0] // (N + 1), dn_t.shape[0] // (N + 1)
        P = self.places = POOL["places"] or N
        if POOL.get("shared"):  # every expert and the shared one in experts.bin; one set of tables
            gb, db = gu_t.reshape(-1).view(np.uint8), dn_t.reshape(-1).view(np.uint8)
            self.write_pool(gb, db)
            if not SHARED_TABLES:
                t = iron.Graph()
                t.gu = iron.param(np.zeros((P * self.gu_rows,) + gu_t.shape[1:], gu_t.dtype))
                t.down = iron.param(np.zeros((P * self.down_rows,) + dn_t.shape[1:], dn_t.dtype))
                SHARED_TABLES.update(tables=t, layer=self.index)
            self.tables = SHARED_TABLES["tables"]
        elif P < N:  # the places zeros (bonsaiai fills them), then the shared expert; every expert's in experts.bin
            gb, db = gu_t.reshape(-1).view(np.uint8), dn_t.reshape(-1).view(np.uint8)
            self.write_pool(gb[: N * self.gu_bytes], db[: N * self.down_bytes])
            g = np.zeros(((P + 1) * self.gu_bytes,), np.uint8)
            g[P * self.gu_bytes :] = gb[N * self.gu_bytes :]
            d = np.zeros(((P + 1) * self.down_bytes,), np.uint8)
            d[P * self.down_bytes :] = db[N * self.down_bytes :]
            gu_t, dn_t = g.reshape(-1, gu_t.shape[-1]), d.reshape(-1, dn_t.shape[-1])
        elif P != N:
            raise SystemExit(f"--expert-places {P}: more places than the {N} experts")
        if not POOL.get("shared"):
            self.tables = iron.Graph()
            self.tables.gu = iron.param(gu_t)
            self.tables.down = iron.param(dn_t)
        # the text router's logits, padded to a whole column block (ROUTER_ROWS), then with images
        # the image router's
        rows = -(-N // 64) * 64
        if rows != ROUTER_ROWS:
            raise SystemExit(f"{N} experts: the router's rows are {ROUTER_ROWS}")
        router = np.zeros((2 * rows if IMAGES["on"] else rows, E), bfloat16)
        router[:N] = np.asarray(self.gate.weight)
        self._image_bias = None
        if IMAGES["on"]:
            router[rows : rows + N] = np.asarray(self.image_gate.weight)
            self._image_bias = np.asarray(self.image_gate.expert_bias, np.float32).copy()
        self.router = iron.param(router)
        self._bias = np.asarray(self.gate.expert_bias, np.float32).copy()
        # B's scratchpad image (written once the lowering has placed its words, program_rows),
        # then the expert bias as bf16
        prog = np.zeros(4 * SLOTS + N // 2, np.int32)
        prog[4 * SLOTS :] = self._bias.astype(bfloat16).view(np.int32)
        self.program = iron.param(prog)
        self.gate = self.image_gate = self.audio_gate = self.experts = self.shared_experts = None

    def write_pool(self, gu, dn):
        """The layer's every expert's tables into experts.bin, the MoE layers in order."""
        out = Path(POOL["out"])
        out.mkdir(parents=True, exist_ok=True)
        f = out / "experts.bin"
        if not POOL["layers"] and f.exists():
            f.unlink()  # an earlier export's
        layer = gu.size + dn.size
        offset = (self.index - self.first) * layer
        with open(f, "r+b" if f.exists() else "w+b") as fh:
            fh.seek(offset)
            fh.write(np.ascontiguousarray(gu).tobytes())
            fh.write(np.ascontiguousarray(dn).tobytes())
        POOL["layers"][self.index] = dict(offset=offset, gu_bytes=int(self.gu_bytes), dn_bytes=int(self.down_bytes))

    def body(self, hn, h, call):
        if call.prompt:
            return self.prompt_body(hn, h, call)
        E, I = self.hidden, self.inter
        Route = route_operator()
        logits = F.linear(hn, self.router, precision=self.precision)
        n = ROUTER_ROWS  # the text router's (a decode step is no image's)
        if self.router.shape[0] > n:
            logits = Copy.step(logits.reshape(self.router.shape[0])[0:n])
        w, image = Route.step(logits.reshape(n), self.program, n=n, experts=self.n, groups=self.groups,
                              group_top=self.group_top, scale=self.scale, picked=self.index)
        call.feedback.append((self.index, image.name))
        iron.on_host(lambda: None)  # command B: the experts, at the offsets the image holds
        e = call.experts[self.index]
        EX = iron_moe_ops.experts_operator()
        y = EX.step(self.tables.gu, self.tables.down, hn.reshape(E), w, h.reshape(E), grows=self.tables.gu.shape[0],
                    drows=self.tables.down.shape[0], K=E, NE=I, N=E, picked=self.index,
                    **{f"e{i}": e[i] * self.gu_bytes for i in range(len(e))},
                    **{f"d{i}": e[i] * self.down_bytes for i in range(len(e))})
        iron.on_host(lambda: None)
        A = (TOP + 1) * I
        return y[A : A + E].reshape(1, E)

    def gather_body(self, call):
        """A prompt chunk's experts, GATHER_SLOTS slots a pass: slot j is SLOT_ROWS rows of
        ``moe.gx`` that the host filled with the rows of one expert, ``mg<j>`` (bonsaiai's
        moe_gather; the shared expert's place for a slot of the shared expert), and its output
        the same rows of ``moe.gy`` (LFM2-MoE's gathered form, iron_moe_slots)."""
        import iron_q4

        moe, E, I, R = call.moe, self.hidden, self.inter, SLOT_ROWS
        DG, DD = iron_moe_slots.dequant_at(True), iron_moe_slots.dequant_at(False)
        linear = iron_q4._BASE.get("linear", F.linear)  # IRON's own, on the bf16 weights
        P = Precision.MEDIUM
        es = call.mslots
        xs = [moe.gx[j * R : (j + 1) * R] for j in range(len(es))]
        wg, wu = ([DG.step(self.tables.gu, fmt="q4", K=E, parity=p, blocks=self.gu_rows // 2, trows=self.tables.gu.shape[0],
                           at=e * self.gu_bytes) for e in es] for p in (0, 1))
        g = [linear(x, w, precision=P) for x, w in zip(xs, wg)]
        u = [linear(x, w, precision=P) for x, w in zip(xs, wu)]
        g = [F.silu(v) for v in g]
        a = [v * w for v, w in zip(g, u)]
        wd = [DD.step(self.tables.down, fmt="q4", K=I, blocks=self.down_rows, trows=self.tables.down.shape[0],
                      at=e * self.down_bytes) for e in es]
        y = [linear(v, w, precision=P) for v, w in zip(a, wd)]
        # a Copy into the slot's rows: the GEMM writing the state's view hung the next chunk
        # (LFM2-MoE's)
        for j, v in enumerate(y):
            Copy.step(v, moe.gy[j * R : (j + 1) * R])

    def prompt_body(self, hn, h, call):
        """A prompt chunk's experts gathered into slots (gather_body), the host routing the rows,
        filling the slots and adding each row's experts' rows, weighted, and the shared
        expert's to the residual (bonsaiai's moe_gather and moe_gather_combine). What the host reads
        is copied into states first (IRON's arena does not count a host step's reads as uses)."""
        moe, (C, E) = call.moe, hn.shape
        Copy.step(h, moe.h)
        Copy.step(hn, moe.x)
        Copy.step(F.linear(hn, self.router, precision=self.precision), moe.logits)
        iron.on_host(MoEGatherHost(self, C), moe.logits, moe.x, writes=(moe.gx,))
        self.gather_body(call)
        iron.on_host(MoECombineHost(self, C), moe.logits, moe.h, moe.x, moe.gy, writes=(moe.out,))
        return moe.out[: call.rows]


class MoEStates:
    """A prompt chunk's states of the experts (one set: the layers run in turn): the residual, the
    normed rows, the router's logits and the layer's output (the host's); a pass's slots, their
    rows in and out."""

    def __init__(self, C: int, E: int, experts: int):
        rows = -(-experts // 64) * 64 * (2 if IMAGES["on"] else 1)
        self.h = iron.state((C, E), bfloat16, name="moe_h")
        self.x = iron.state((C, E), bfloat16, name="moe_x")
        self.logits = iron.state((C, rows), bfloat16, name="moe_logits")
        self.out = iron.state((C, E), bfloat16, name="moe_out")
        self.gx = iron.state((GATHER_SLOTS * SLOT_ROWS, E), bfloat16, name="moe_gx")
        self.gy = iron.state((GATHER_SLOTS * SLOT_ROWS, E), bfloat16, name="moe_gy")


def _bonsaiai_route(moe: SparseMoe, C: int) -> dict:
    """The routing a host step of moe's layer takes (bonsaiai's sigmoid router with groups)."""
    return dict(layer=moe.index, experts=moe.n, top=TOP, tokens=C, score="sigmoid",
                bias=iron_moe_slots.bias16(moe._bias), scale=float(moe.scale), groups=int(moe.groups),
                group_top=int(moe.group_top), eps=EPS,
                **(dict(image_bias=iron_moe_slots.bias16(moe._image_bias), image_at=ROUTER_ROWS) if moe._image_bias is not None else {}),
                **(dict(shared_expert=True) if POOL.get("shared") else dict(shared=int(moe.places))))


class MoEGatherHost:
    """The host step ahead of the gathered command (bonsaiai's moe_gather): the host routes each row
    from the logits, gives each expert the rows that chose it in slots of ``slot_rows`` rows (an
    expert of more rows further slots) and the shared expert (its place ``shared``) every row,
    and runs the command once for every ``slots`` slots. Called (IRON's reference), it does
    nothing."""

    def __init__(self, moe: SparseMoe, C: int):
        self.bonsaiai = dict(kind="moe_gather", slots=GATHER_SLOTS, slot_rows=SLOT_ROWS, slot_values=GATHER_VALUES,
                          **_bonsaiai_route(moe, C))

    def __call__(self, *args):
        pass


class MoECombineHost:
    """The host step after the gathered command (bonsaiai's moe_gather_combine): out = h + the shared
    expert's row + the sum over each row's chosen experts of weight x the expert's row, summed
    in float32 (the shared expert first, then in the order chosen).

    Called, it is IRON's reference: each row's experts from the tables themselves, in float32."""

    def __init__(self, moe: SparseMoe, C: int):
        self.moe, self.C = moe, C
        self.bonsaiai = dict(kind="moe_gather_combine", **_bonsaiai_route(moe, C))

    def __call__(self, logits, h, x, gy, out):
        import iron_q4

        m, C = self.moe, self.C
        if m.places < m.n:
            raise SystemExit("the reference of Ling's prompt reads every expert's tables: no --expert-places")
        E, I = m.hidden, m.inter
        lg, xv = np.asarray(logits, np.float32), np.asarray(x, np.float32)
        res = np.asarray(h, np.float32).copy()
        routes = [route_reference(lg[t], self.bonsaiai["bias"], m.n, m.groups, m.group_top, TOP, m.scale)
                  for t in range(C)]
        gu, down = np.asarray(m.gu, np.uint8).reshape(-1), np.asarray(m.down, np.uint8).reshape(-1)

        def expert(e, xs):
            t = iron_q4.dequantize(gu[e * m.gu_bytes : (e + 1) * m.gu_bytes], 2 * I, E)
            t = t.reshape(I // iron_q4.CB, 2, iron_q4.CB, E)
            a = iron_moe_ops.silu(xs @ t[:, 0].reshape(I, E).T) * (xs @ t[:, 1].reshape(I, E).T)
            d = iron_q4.dequantize(down[e * m.down_bytes : (e + 1) * m.down_bytes], E, I)
            return (a.astype(np.float32) @ d.T).astype(bfloat16).astype(np.float32)

        res += expert(m.n, xv)  # the shared expert: the tables' last
        rows: dict[int, list] = {}
        for t, (ids, _) in enumerate(routes):
            for k, e in enumerate(ids):
                rows.setdefault(int(e), []).append((t, k))
        ys = np.zeros((C, TOP, E), np.float32)
        for e, picks in rows.items():
            for (t_, k), v in zip(picks, expert(e, xv[[t_ for t_, _ in picks]])):
                ys[t_, k] = v
        for t, (_, w) in enumerate(routes):
            for k in range(TOP):
                res[t] += float(w[k]) * ys[t, k]
        out[:] = res.astype(bfloat16)


class BailingLayer(DecoderLayer):
    """Layer ``i``: attention, then a SwiGLU MLP or the experts, pre-normed."""

    def __init__(self, c: BailingConfig, i: int):
        super().__init__(c, i, BailingAttention(c, i))
        if c.moe(i):
            self.mlp = SparseMoe(c, i)

    def body(self, x, call):
        h = x + self.mix(self.input_layernorm(x), call)
        if isinstance(self.mlp, SparseMoe):
            return self.mlp(self.post_attention_layernorm(h), h, call)
        return h + self.mlp(self.post_attention_layernorm(h))


class Bailing(CausalLM):
    """Ling on ``config``'s shape and a checkpoint's ``weights`` (tools/amd/ming_ling_checkpoint.py's
    folder of Ming's language model).

    Its body takes a scratchpad value per MoE layer and chosen expert (``e<layer>_<i>``), which no
    host gives: command B's scratchpad is in the feedback argument, where the layer's
    MoERouteGroups writes them (``program_rows``)."""

    config = BailingConfig
    layer_class = BailingLayer
    bonsaiai_name = "Bailing"
    # applied in turn (a name moves once a mapping: IRON's renamed), the first taking Ming's
    # BailingMM2's own prefix off
    renames_in_turn = (
        {"model.model": "model", "model.lm_head": "lm_head"},
        {"word_embeddings": "embed_tokens", "attention.dense": "self_attn.o_proj", "attention": "self_attn"},
    )

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        if getattr(cls, "_values_made", None) is not None:
            return super().from_checkpoint(path, **kwargs)
        from iron.lm.checkpoint import weights_file

        c = cls.default_config(weights_file(path))
        layers = [i for i in range(c.num_hidden_layers) if c.moe(i)]
        return moe_class(cls, layers).from_checkpoint(path, **kwargs)

    def __init__(self, config: BailingConfig, weights):
        from iron.lm import checkpoint as ck

        for renames in self.renames_in_turn:
            weights = ck.renamed(weights, renames)
        # the language model's alone: the shards hold Ming's vision tower and its projection too
        held = isinstance(weights, (ck._Module, ck._Layers))
        weights = ck.nest({p: v for p, v in ck.leaves(weights) if p.startswith(("model.", "lm_head."))},
                          weights._path if held else "", weights._file if held else ck._FILE)
        super().__init__(config, weights)
        c = config
        self.host_embed = False
        if HEAD["headless"]:
            self.lm_head = Linear(c.hidden_size, HEADLESS_ROWS, False, precision=c.precision)
            self.lm_head.weight = iron.param(np.zeros((HEADLESS_ROWS, c.hidden_size), bfloat16))
        for i in HIDDEN:
            if not 0 < i <= c.num_hidden_layers:
                raise SystemExit(f"hidden state {i}: of 1 .. {c.num_hidden_layers}")
        self.hidden = {i: iron.state((c.prefill_chunk, c.hidden_size), bfloat16, name=HIDDEN_NAME.format(i))
                       for i in HIDDEN}
        self.rope_rows = iron.state((c.prefill_chunk, c.rope_width), bfloat16, name=ROPE_ROWS) if IMAGES["on"] else None
        if QUANT:
            self.quantize(QUANT)
            self.embed_on_host()

    def layer(self, call, i, w, x):
        y = w(x, call)
        if call.prompt and i + 1 in self.hidden and i + 1 < self.config.num_hidden_layers:
            Copy.step(y, self.hidden[i + 1][: y.shape[0]])
        return y

    def forward(self, x, call):
        c = self.config
        if not call.prompt or c.num_hidden_layers not in self.hidden:
            return super().forward(x, call)
        # CausalLM.forward, the final norm's rows written out (the last hidden state)
        call.embeddings = x
        for rope in (layer.rope for layer in self.layers):
            if rope is not None and rope not in call.ropes:
                if self.rope_rows is not None:  # the host's (IMAGES)
                    r = Copy.step(self.rope_rows[0 : c.prefill_chunk][: call.rows])
                    call.ropes[rope] = (r, r)
                else:
                    call.ropes[rope] = rope.rows(call)
        x = self.positions(x, call)
        for i, weights in enumerate(self.layers):
            x = self.layer(call, i, weights, x)
        last = self.hidden[c.num_hidden_layers]
        Copy.step(self.model.norm(x), last[: x.shape[0]])
        x = Copy.step(x[call.rows - 1]).reshape(1, c.hidden_size)
        return self.draw(self.head(x), call)

    def draw(self, logits, call):
        # No draw on the device: its commands end at host steps, and bonsaiai draws from the
        # logits anyway (as LFM2-MoE's).
        return logits, iron.carry(token=call.token + 0, position=call.position + 1)

    def record(self, **shapes):
        if not shapes or not hasattr(self, "_fed"):  # the decode step's (a prompt chunk feeds none)
            self._fed = []
        recording = super().record(**shapes)
        if not shapes:
            recording.feedback.extend(name for _, name in self._fed)
        return recording

    def moe_body(self, values, **standard):
        experts = {l: [values[f"e{l}_{i}"] for i in range(TOP)] for l in self._moe_layers}
        import iron.lm.causal as causal

        made = causal.Call

        def call(**kw):
            c = made(**kw)
            c.experts, c.feedback = experts, self._fed
            if c.prompt:
                c.moe = self._moe_states()
                c.mslots = [values[n] for n in GATHER_VALUES]
            return c

        causal.Call = call
        try:
            return self.plain_body(**standard)
        finally:
            causal.Call = made

    def plain_body(self, ids=None, **values):
        if ids is not None and self.host_embed:
            # a version's input must be read, and no table is left to gather from (iron_hostple)
            Copy.step(ids, dtype=np.int32)
        return CausalLM.body(self, ids, **values)

    def _moe_states(self) -> MoEStates:
        if getattr(self, "_moe", None) is None:
            c = self.config
            self._moe = MoEStates(c.prefill_chunk, c.hidden_size, c.num_experts)
        return self._moe

    def bonsaiai_experts_pool(self):
        """The manifest's experts_pool where the MoE layers' tables have fewer places than experts
        (install(places=...)): experts.bin and, by layer, its tables' buffers and place there (the
        dense first layers name none)."""
        if not POOL["layers"]:
            return None
        c = self.config
        moe = [l for l in range(c.num_hidden_layers) if c.moe(l)]
        if sorted(POOL["layers"]) != moe:
            raise SystemExit(f"experts.bin holds layers {sorted(POOL['layers'])} of {moe}")
        none = dict(gu="", dn="", offset=0, gu_bytes=0, dn_bytes=0)
        if POOL.get("shared"):  # every layer the one set of tables (named where first held)
            t = SHARED_TABLES["layer"]
            return dict(file="experts.bin", experts=int(c.num_experts) + 1, places=int(POOL["places"]), shared_places=True,
                        layers=[dict(gu=f"model.layers.{t}.mlp.tables.gu", dn=f"model.layers.{t}.mlp.tables.down",
                                     **POOL["layers"][l]) if l in POOL["layers"] else none for l in range(c.num_hidden_layers)])
        return dict(file="experts.bin", experts=int(c.num_experts), places=int(POOL["places"]),
                    layers=[dict(gu=f"model.layers.{l}.mlp.tables.gu", dn=f"model.layers.{l}.mlp.tables.down",
                                 **POOL["layers"][l]) if l in POOL["layers"] else none for l in range(c.num_hidden_layers)])

    def program_rows(self, kernels) -> list:
        """Fill each MoE layer's MoERouteGroups program from the decode step's commands
        (as LFM2-MoE's did, for TOP experts)."""
        images = dict(self._fed)
        fed = []
        for layer in self.layers:
            m = layer.mlp
            if not isinstance(m, SparseMoe):
                continue
            l = m.index
            found = [(k, kern["parameters"]) for k, kern in enumerate(kernels)
                     if any((p.get("form") or {}).get("value", "").startswith(f"e{l}_") for p in kern["parameters"])]
            if len(found) != 1:
                raise SystemExit(f"layer {l}: {len(found)} commands read its experts' offsets")
            k, words = found[0]
            prog = np.zeros((SLOTS, 4), np.int32)
            prog[:, 0] = -1
            for p in words:
                f = p.get("form")
                if not f or not f["value"].startswith(f"e{l}_"):
                    raise SystemExit(f"layer {l}: command {k} reads {p['name']}, which no routing gives")
                plain = (f["down"], f["mul"], f["add"], f["post"], f["lo"], f["hi"], f["mod"]) == (0, 1, 0, 0, None, None, None)
                if not plain or p["index"] >= SLOTS:
                    raise SystemExit(f"layer {l}: {p['name']} at {p['index']} is {f}, not id * scale + bias")
                prog[p["index"]] = (int(f["value"].split("_")[1]), f["scale"], f["bias"],
                                    2 if p["kind"] == "core" else 0)
            np.asarray(m.program).reshape(-1)[: prog.size] = prog.reshape(-1)  # the bias after
            fed.append(dict(command=k, buffer=images[l], words=len(words)))
        return fed

    def quantize(self, fmts: dict) -> None:
        """Put the loaded projections in ``fmts``' formats (``install``); the experts are q4nx."""
        import iron_q4

        def q(holder, fmt):
            if fmt != "bf16":
                holder.weight = iron_q4.q_param(np.asarray(holder.weight, np.float32), fmt)

        for layer in self.layers:
            a = layer.self_attn
            q(a.qkv, fmts["attn"])
            q(a.o_proj, fmts.get("attn_o") or fmts["attn"])
            if isinstance(layer.mlp, SparseMoe):
                continue
            mlp = layer.mlp
            if fmts["mlp"] != "bf16":
                iron_q4.install_glu()
                mlp.gu = iron_q4.glu_param(np.asarray(mlp.gate_proj.weight, np.float32),
                                           np.asarray(mlp.up_proj.weight, np.float32), fmts["mlp"])
                mlp.gate_proj = mlp.up_proj = None
                q(mlp.down_proj, fmts["mlp"])
        if not HEAD["headless"]:
            q(self.lm_head, fmts["head"])

    def embed_on_host(self) -> None:
        """The token embeddings to the host (iron_hostple's embed.bin)."""
        import iron_hostple

        c, m = self.config, self.model
        embed = np.asarray(m.embed_tokens.weight).astype(bfloat16)
        iron_hostple._TABLES.setdefault(id(self), {})[iron_hostple.EMBED] = embed
        m.embed_tokens.weight = iron.param(np.zeros((1, c.hidden_size), bfloat16))  # no longer read
        self.embed_rows = iron.state((c.prefill_chunk, c.hidden_size), bfloat16, name=iron_hostple.EMBED)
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


def moe_class(base, layers: list):
    """``base`` whose body takes the TOP experts of each MoE layer of ``layers`` as scratchpad
    values, then a prompt chunk's slots' experts (as LFM2-MoE's moe_class did)."""
    from iron import Carried, Scratchpad

    names = [f"e{l}_{i}" for l in layers for i in range(TOP)] + GATHER_VALUES
    params = ", ".join(f"{n}: Scratchpad[np.int32] = np.int32(0)" for n in names)
    src = (
        "def body(self, ids=None, *, token: Carried[np.int32], position: Carried[np.int32], "
        "start: Scratchpad[np.int32] = np.int32(0), rows: Scratchpad[np.int32] = np.int32(1), "
        f"rope_start: Scratchpad[np.int32] = np.int32(0), {params}):\n"
        "    values = dict(" + ", ".join(f"{n}={n}" for n in names) + ")\n"
        "    return self.moe_body(values, ids=ids, token=token, position=position, start=start, "
        "rows=rows, rope_start=rope_start)\n"
    )
    ns = dict(Carried=Carried, Scratchpad=Scratchpad, np=np)
    exec(src, ns)
    return type(base.__name__, (base,), dict(body=ns["body"], _values_made=frozenset(names),
                                             _moe_layers=tuple(layers)))


if __name__ == "__main__":
    lm.main(Bailing)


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
    ap.add_argument("--mlp", choices=("q4", "q6", "q8"), default="q4",
                    help="with --q4, the MLP: q4nx, or q6 (6.5 bits a weight), q8")
    ap.add_argument("--head", choices=("q4", "q6", "q8", "bf16"), default="q4",
                    help="with --q4, the head")
    ap.add_argument("--expert-places", type=int, default=None, metavar="N",
                    help="with --q4, N places of an expert's tables a layer (8 to its 256; iron_bailing.POOL), the experts in experts.bin "
                         "and copied into a place when chosen (bonsaiai's pool.go)")
    ap.add_argument("--images", action="store_true",
                    help="with --shared-places: the prompt takes an image's rows (Ming's edits: the image router, "
                         "RoPE rows from the host): iron_bailing.IMAGES")
    ap.add_argument("--shared-places", action="store_true",
                    help="every MoE layer's places one set of tables (a prompt-only text encoder: no decode "
                         "step; --expert-places from 4): iron_bailing.SHARED_TABLES")
    ap.add_argument("--attn-o", choices=("q8", "q4", "bf16"), default=None,
                    help="with --q4: o_proj's format where not --attn's")


def bonsaiai_model(a, name: str):
    if a.expert_places is not None and not a.q4:
        raise SystemExit("--expert-places: with --q4")
    if (a.shared_places or a.attn_o) and not a.q4:
        raise SystemExit("--shared-places, --attn-o: with --q4")
    if a.images and not a.shared_places:
        raise SystemExit("--images: with --shared-places")
    if a.q4:
        install(attn=a.attn, mlp=a.mlp, head=a.head, places=a.expert_places or 0, out=a.out,
                shared_places=a.shared_places, attn_o=a.attn_o, images=a.images)
    models = {"Bailing": Bailing}
    if name not in models:
        raise SystemExit(f"{__name__} makes Bailing, not {name}")
    return models[name]
