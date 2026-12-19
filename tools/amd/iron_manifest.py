"""How a version IRON compiled is described for bonsaiai, and the files beside it: the manifest of a
full ELF's version (version_manifest) or of a version packaged as an xclbin per step
(steps_manifest), the host steps bonsaiai runs, the arena's weight banks (write_banks), and the
checks of the scratchpad words and the step streams (write_words, write_steps).

The language models' exports (iron_export_lm.py) and the graph exports (iron_graph.py) both write
with it. It names no model: what a model's export holds beyond these (its towers, its host
tables) is its module's (iron_export_lm.py's hooks), so that a change for one model changes the
keys of no other's exports (amdtools.LMHash, ScriptHash).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iron_export import _carried, _form, _place  # noqa: E402


def _params_by_command(path) -> dict:
    """The parameters each command reads, from the lowering's params.txt: by command
    name, the parameter names (each command has a scratchpad of its own)."""
    if path is None:
        return {}
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    i = 0
    nparams = int(lines[i][0])
    i += 1 + nparams
    njoint = int(lines[i][0])
    i += 1 + njoint
    ncommands = int(lines[i][0])
    i += 1
    out = {}
    for _ in range(ncommands):
        name, count, *names = lines[i]
        assert int(count) == len(names), lines[i]
        out[name] = names
        i += 1
    return out


def _encoders(compiled, place=None) -> list:
    """The host-side encoders of the version's inputs: the embedding gathers of the prompt's
    token ids (IRON's GatherRows.control_words)."""
    seq = compiled.sequence
    out = []
    for name, held in compiled.recording.encoders.items():
        start = 0
        for e in held:
            op = getattr(e.encode, "__self__", None)
            if op is None or type(op).__name__ not in ("Gather", "GatherRows") or not hasattr(op, "template"):
                raise SystemExit(f"input {name}: encoder {e.encode} is not a row gather")
            template, slots = op.template
            from iron.common.image.step import BufferRef

            kind, offset, length = (place or _place)(seq, BufferRef(e.buffer))
            out.append(dict(
                input=name, start_word=start, words=int(e.words), table=e.buffer,
                table_argument=kind, table_offset=offset,
                rows=int(op.rows), table_rows=int(op.table_rows),
                stride=int(op.row * np.dtype(op.dtype).itemsize), pad_bytes=int(op.pad_bytes),
                template=np.asarray(template, np.uint32), slots=[int(s) for s in slots],
                bound=None if e.bound is None else _form(e.bound),
            ))
            start += int(e.words)
    return out


def _derived(compiled) -> dict:
    """By symbol, the operator and the derived value a word without a closed form is, with
    the Affine forms of the extents the operator's derivation reads (IRON's _words)."""
    rec = compiled.recording
    out, seen = {}, set()
    for b in rec.bindings:
        if id(b.op) in seen or b.member.bounds is None:
            continue
        seen.add(id(b.op))
        op = b.op.resolved()
        counts = {e.member.name: e.expression for e in rec.bindings if e.op is b.op and e.member.bounds is not None}
        for name in sorted(op._per_call_derived() - op.bound_values.keys()):
            out.setdefault(op.value(name).symbol, (op, name, counts))
    return out


MHA_CONSTANTS = ("B_q", "B_kv", "num_pipelines", "packed", "causal", "window", "seq_len", "kv_len", "seq_pad", "num_heads", "num_KV_heads")


def _derived_entry(w, derived: dict, version: str) -> dict:
    """A word with no closed form: an MHA derivation by its constants and extents, or else a
    table over a prompt chunk's rows (the words of the row counts)."""
    op, name, counts = derived[w.symbol]
    # IRON's MHA or a subclass that keeps its per-call words (iron_mha.ImageMHA,
    # iron_joinedkv.JoinedKVMHA: its K and V one array, the same words)
    if type(op).__name__ in ("MHA", "ImageMHA", "JoinedKVMHA"):
        const = {}
        for k in MHA_CONSTANTS:
            v = getattr(op, k)
            const[k] = None if v is None else (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
        return dict(derived=dict(op="MHA", name=name, const=const, extents={k: _form(e) for k, e in counts.items()}))
    if version != "prompt":
        raise SystemExit(f"word {w.symbol} ({type(op).__name__}.{name}) has no form")
    C, L = _CONFIG["prefill_chunk"], _CONFIG["max_seq_len"]

    def at(start, rows):
        return int(w(dict(token=0, position=start + rows - 1, start=start, rows=rows, rope_start=start)))

    for s in (1, 100, L - C):
        for r in (1, 7, C):
            if at(s, r) != at(0, r):
                raise SystemExit(f"word {w.symbol} ({type(op).__name__}.{name}) follows more than a chunk's rows")
    return dict(table=dict(value="rows", lo=1, values=[at(0, r) for r in range(1, C + 1)]))


_CONFIG = {}


# The scratchpad words of a tower's version looked up by its input's values instead of a form: by
# the tower's input name, a function of the compiled version that gives the version's grid (the
# words for each size the tower runs at). The model's module gives them (bonsaiai_grids:
# iron_gemma4's vision and audio towers, iron_lfm3audio's encoder); in this order, the first
# whose input the version takes.
GRIDS: dict = {}


def _word_entry(w, derived: dict, version: str) -> dict:
    """How a word follows from the call's values: an Affine form, a linear one, or a
    derivation (_derived_entry)."""
    if w.form is not None:
        return dict(form=_form(w.form))
    if w.linear is not None:
        # ceil(v * ratio + offset), both fractions
        lin = w.linear
        return dict(linear=dict(value=lin.value, num=lin.ratio.numerator, den=lin.ratio.denominator,
                                off_num=lin.offset.numerator, off_den=lin.offset.denominator))
    return _derived_entry(w, derived, version)


def _version_kind(compiled) -> str:
    names = {h.name for h in compiled.recording.inputs}
    return "prompt" if names & {"ids", "placed"} else "tower" if names else "decode"


def _addresses(compiled, place=None) -> list:
    """Per-call values computed from a buffer's device address (a gather of rows the graph
    computed, not an input): base_lo and base_hi of the table's address."""
    from iron.common.image.step import BufferRef

    rec, seq = compiled.recording, compiled.sequence
    addresses = []
    for name, (buffer, address_words, member) in rec.addresses.items():
        op = getattr(address_words, "__self__", None)
        if op is None or not hasattr(op, "low_bits") or member not in ("base_lo", "base_hi"):
            raise SystemExit(f"address value {name}: {address_words} {member} is not known")
        kind, offset, length = (place or _place)(seq, BufferRef(buffer))
        addresses.append(dict(name=name, buffer=buffer, argument=kind, offset=offset, low_bits=int(op.low_bits), member=member))
    return addresses


def _place_steps(seq, ref):
    """_place for an xclbin per step (IRON's PerStepCallable): a resident (a weight, a cache)
    is in the arena's banks as in a full ELF, but a transient is in a pool of the version's
    own, whose offsets start again from zero: its banks are the arguments pool, pool_1..."""
    from iron.common.image.allocator import BANK

    kind, offset, length = ref.place(seq.layout)
    if kind != "scratch":
        return kind, int(offset), int(length)
    if ref.root in seq.residents:
        return _place(seq, ref)
    k = offset // BANK
    if length and (offset + length - 1) // BANK != k:
        raise SystemExit(f"transient {ref.root} crosses a bank of the pool")
    return ("pool" if k == 0 else f"pool_{k}"), int(offset - k * BANK), int(length)


def _pool_arguments(seq) -> list:
    """The pool's banks an xclbin per step keeps its transients in, as (kind, bytes)."""
    from iron.common.image.allocator import BANK
    from iron.common.image.step import BufferRef

    size = 0
    for root, (kind, offset, length) in seq.layout.items():
        if kind == "scratch" and root not in seq.residents:
            size = max(size, offset + length)
    return [("pool" if k == 0 else f"pool_{k}", min(BANK, size - k * BANK)) for k in range((size + BANK - 1) // BANK)]


def _io(compiled, place=None) -> dict:
    """The version's buffers, arguments, values, carried values, outputs, inputs and encoders,
    which a full ELF and an xclbin per step describe alike (place: _place_steps for the
    latter)."""
    from iron.common.image.step import BufferRef

    place = place or _place
    rec, seq = compiled.recording, compiled.sequence
    outputs = []
    for h in rec.returned:
        kind, offset, length = place(seq, h.ref())
        outputs.append(dict(name=h.name, shape=[int(d) for d in h.shape], dtype=str(np.dtype(seq.buffer_dtype(h.ref()))),
                            argument=kind, offset=offset, bytes=length))
    inputs = []
    for h in rec.inputs:
        kind, offset, length = place(seq, h.ref())
        inputs.append(dict(name=h.name, shape=[int(d) for d in h.shape], dtype=str(np.dtype(h.dtype)),
                           argument=kind, offset=offset, bytes=length))
    buffers = {}
    for root in seq.layout:
        kind, offset, length = place(seq, BufferRef(root))
        buffers[root] = dict(argument=kind, offset=offset, bytes=length, dtype=str(np.dtype(seq.buffer_dtype(BufferRef(root)))))
    return dict(
        buffers=buffers,
        arguments=[dict(index=i, kind=k, bytes=int(n)) for i, (k, n) in enumerate(
            list(seq.buffer_sizes.arguments().items()) + (_pool_arguments(seq) if place is _place_steps else []))],
        values=[v.name for v in rec.values],
        # An xclbin per step carries nothing on the device: every value is a dispatch-time
        # scalar the host gives each call.
        carried=_carried(compiled) if compiled.artifacts.full_elf else None,
        outputs=outputs,
        inputs=inputs,
        encoders=_encoders(compiled, place),
        addresses=_addresses(compiled, place),
        plan=compiled.plan.report(rec.name),
    )


def version_manifest(compiled, elf_name: str) -> dict:
    """The manifest of a version packaged as one full ELF (NPU2)."""
    from iron.common.image.callable import FullELFCallable
    from iron.common.image.compose import Composition

    art = compiled.artifacts
    seq = compiled.sequence
    commands = [
        f"{FullELFCallable.device_name}:{Composition.sequence_name(k)}"
        for k in range(len(seq.packaging.commands) + 1)
    ]
    words = {w.symbol: w for w in compiled.words}
    derived = _derived(compiled)
    missing = []
    inputs = {h.name for h in compiled.recording.inputs}
    grid = next((g(compiled) for name, g in GRIDS.items() if name in inputs), None)
    version = _version_kind(compiled)
    table = {}
    for p in art.parameter_table:
        w = words.get(p.name)
        if w is None:
            raise SystemExit(f"parameter {p.name} is no word of the version")
        entry = dict(name=p.name, index=int(p.index), dtype=p.dtype, kind=p.kind)
        if grid is not None and p.name in grid["values"]:
            entry["grid"] = True  # looked up in the version's grid
        else:
            try:
                entry.update(_word_entry(w, derived, version))
            except SystemExit as e:
                op, dname, counts = derived[w.symbol]
                missing.append(f"{type(op).__name__}.{dname} from {sorted(counts)}: {e}")
                continue
        table[p.name] = entry
    if missing:
        raise SystemExit("words without a form:\n  " + "\n  ".join(sorted(set(missing))))
    members = _params_by_command(art.params)
    kernels = []
    for name in commands:
        names = members.get(name, list(table) if len(commands) == 1 else [])
        kernels.append(dict(name=name, parameters=[table[n] for n in names]))
    m = _io(compiled)
    m.update(elf=elf_name, kernels=kernels, grid=grid)
    return m


def write_banks(versions, banks: dict, out: Path) -> dict:
    """Write each arena bank holding weights, the weights at their offsets."""
    images = {}
    seen = set()
    for v in versions.values():
        seq = v.sequence
        for key, (tensor, handle) in v.recording.weights.items():
            # Every version's weights: a version may hold its own copy of one, at a place of
            # its own, under a name another version gives a different weight.
            kind, offset, length = _place(seq, handle.ref())
            if kind not in banks:
                raise SystemExit(f"weight {handle.name} is in {kind}, not an arena bank")
            if kind not in images:
                images[kind] = np.lib.format.open_memmap(out / f"bank_{kind}.npy.tmp", mode="w+", dtype=np.uint8, shape=(banks[kind],))
            b = np.ascontiguousarray(np.asarray(tensor).astype(np.dtype(seq.buffer_dtype(handle.ref())))).view(np.uint8).reshape(-1)
            if b.size > length:
                raise SystemExit(f"weight {handle.name}: {b.size} bytes in a buffer of {length}")
            if b.size > (64 << 20) and not b.any():
                continue  # zeros (the image starts as zeros): gpt-oss's places, which bonsaiai fills
            images[kind][offset : offset + b.size] = b
    names = {}
    for kind, img in images.items():
        img.flush()
        name = f"bank_{kind}.bin"
        # The raw bytes, without the .npy header; runs of zeros left as holes (gpt-oss's places
        # for experts that bonsaiai fills, GPTOSS_EXPERT_PLACES: gigabytes)
        with open(out / name, "wb") as f:
            step = 16 << 20
            for at in range(0, img.size, step):
                chunk = img[at : at + step]
                if chunk.any():
                    f.seek(at)
                    f.write(memoryview(chunk))
            f.truncate(img.size)
        del img
        (out / f"bank_{kind}.npy.tmp").unlink()
        names[kind] = name
    return names
