"""Tables of token rows the host keeps instead of the device holding them: a model's token
embeddings (its head in 4 bits no longer gives them in bf16), Gemma 4's per-layer table
(iron_gemma4ple). Every byte of the arena is pinned host memory, yet a call reads one row a token.

A model's install puts a table in _TABLES (by id of the model, by the name of the device buffer
the host writes the call's rows into: EMBED, embed_rows of (prefill_chunk, hidden_size)), and
write() stores each beside the export and returns the manifest's host_tables
(iron_export_lm.export). bonsaiai's iron.Model fills the buffer before each call. A table is
embed.bin, a row of one layer, its bf16 bytes as they are, unless the module that makes it says
otherwise in WRITERS (iron_gemma4ple's ple.bin). No model's own way is here: every language model's
module imports this one, and a change to it changes the keys of all their exports
(amdtools.LMHash).
"""

import numpy as np

EMBED = "bonsaiai_embed_rows"
# A prompt chunk's commands end where their scratchpad words would pass IRON's limit (32).
# Each of IRON's gathers took words of its own, so the chunk was 15 commands for E2B; without
# them it is 7, one of them 3.7 s at position 3072, near amdxdna's cutoff (tdr_timeout_ms
# 2000, about 4 s without progress), and their control code no longer fits the 64 MiB device
# heap beside the decode step's. A lower limit splits them again (a version with no input,
# the decode step, stays one command). install's words sets another (iron_gemma4.Gemma4Tail's).
SCRATCHPAD_WORDS = 24

# The tables by id of their model, by buffer: IRON takes no array attribute that is not a weight.
_TABLES: dict[int, dict[str, np.ndarray]] = {}
# How write() stores a table, by its buffer, where not embed.bin: (its file, a function of the
# text model's config giving the layers of a row, a function (rows, layers, path) that writes the
# file and gives the manifest entry's other fields).
WRITERS: dict = {}


def text_model(model):
    """The causal text model of model (a multimodal model's text)."""
    return model.text if hasattr(model, "towers") else model


def write(model, buffers: dict, out) -> list:
    """Write the host tables (embed.bin, and those of WRITERS: ple.bin) and return the manifest's
    host_tables (empty when the model's install put none)."""
    text = text_model(model)
    tables = _TABLES.get(id(text))
    if not tables:
        return []
    c = text.config
    out_tables = []
    for state, rows in tables.items():
        names = [n for n in buffers if n == state or n.endswith("." + state)]
        if len(names) != 1:
            raise SystemExit(f"host tables: the decode step holds {names} for {state}")
        fn, layers_of, store = WRITERS.get(state, ("embed.bin", None, None))
        layers = layers_of(c) if layers_of else 1
        entry = dict(
            buffer=names[0], file=fn, rows=int(rows.shape[0]),
            # A table row is layers parts of part_bytes; the buffer holds, by layer, slots rows of
            # part_bytes: part l of the call's row r goes to slot r of layer l.
            layers=layers, part_bytes=int(rows.shape[1]) * 2 // layers, slots=int(c.prefill_chunk),
        )
        if store:
            entry.update(store(rows, layers, out / fn))
        else:
            np.ascontiguousarray(rows).view(np.uint8).tofile(out / fn)
        out_tables.append(entry)
    return out_tables
