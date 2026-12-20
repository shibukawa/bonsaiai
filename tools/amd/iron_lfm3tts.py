"""LFM3-Audio's text model for speaking (bonsaiai-audio tts) on IRON's shared decoder (``iron.lm``).

``python iron_lfm3tts.py CHECKPOINT OUT --q4`` (iron_export_lm.py with this module's model, the
MLP and the head in q8: main) exports LFM3-Audio-2B's text model (``lfm.`` of the checkpoint, no
audio encoder) as ``Lfm3`` does, with two differences for internal/speech:

- the final norm's output, the hidden state the depthformer reads, is written to the state
  ``bonsaiai_hidden`` (1, hidden) before the head, both in a prompt chunk (its last row) and in a
  decode step; the host reads it after each call
- the token embeddings are the host's (``--q4``: iron_hostple's ``bonsaiai_embed_rows``), so the
  host writes the row a decode step reads: a token's, or after an audio frame the sum of its
  codes' feedback rows, which is no token's

The head stays (its logits are not read when speaking): the decode step's version is the
shared decoder's.

``Lfm3OmniTts`` is LFM3-Omni-2B's text model the same way (``text_config`` of its checkpoint,
``model.language_model``): the export of LFM3-Omni-2B-TTS (iron_lfm3speech.py picks the class by
the checkpoint's model_type).
"""

import dataclasses

import iron
from iron.lm import subtree
from iron_lfm3 import Lfm3, Lfm3Config
from ml_dtypes import bfloat16

HIDDEN = "bonsaiai_hidden"


@dataclasses.dataclass(frozen=True)
class Lfm3TtsConfig(Lfm3Config):
    """``Lfm3Config`` under ``lfm`` (LFM3-Audio's config.json)."""

    json_prefix = "lfm."


class Lfm3Tts(Lfm3):
    """LFM3-Audio's text model, its final hidden state out in ``bonsaiai_hidden``."""

    config = Lfm3TtsConfig

    def __init__(self, config: Lfm3TtsConfig, weights):
        # the released checkpoint names the text model lfm.model
        super().__init__(config, weights.lfm)
        self.hidden = iron.state((1, config.hidden_size), bfloat16, name=HIDDEN)

    def head(self, x):
        h = self.model.norm(x)
        self.hidden[0:1] = h
        return self.lm_head(h)


@dataclasses.dataclass(frozen=True)
class Lfm3OmniTtsConfig(Lfm3Config):
    """``Lfm3Config`` under ``text_config`` (LFM3-Omni's config.json)."""

    json_prefix = "text_config."


class Lfm3OmniTts(Lfm3Tts):
    """LFM3-Omni's text model, its final hidden state out in ``bonsaiai_hidden``."""

    config = Lfm3OmniTtsConfig

    def __init__(self, config: Lfm3OmniTtsConfig, weights):
        Lfm3.__init__(self, config, subtree(weights, model=weights.model.language_model))
        self.hidden = iron.state((1, config.hidden_size), bfloat16, name=HIDDEN)


MODELS = {"Lfm3Tts": Lfm3Tts, "Lfm3OmniTts": Lfm3OmniTts}


def bonsaiai_arguments(ap, name: str) -> None:
    import iron_lfm3

    iron_lfm3.q4_arguments(ap)


def bonsaiai_model(a, name: str):
    """iron_export_lm.py's hook: LFM3's installs with its MLP and head in q8 (8.5 bits a weight:
    Apple's speech is spoiled by 4 bits)."""
    import iron_lfm3

    if name not in MODELS:
        raise SystemExit(f"{__name__} makes {', '.join(MODELS)}, not {name}")
    if a.q4:
        iron_lfm3.install_q4(attn=a.attn, conv=a.conv, mlp="q8", head="q8")
    return MODELS[name]


def main(argv=None) -> int:
    """iron_export_lm.py iron_lfm3tts:Lfm3Tts CHECKPOINT OUT --q4 ...: this module's model (its
    hooks above), Lfm3OmniTts for an LFM3-Omni checkpoint (model_type lfm3_omni)."""
    import json
    import sys
    from pathlib import Path

    import iron_export_lm

    args = list(sys.argv[1:] if argv is None else argv)
    name = "Lfm3Tts"
    if args and json.loads((Path(args[0]) / "config.json").read_text()).get("model_type") == "lfm3_omni":
        name = "Lfm3OmniTts"
    return iron_export_lm.main([f"iron_lfm3tts:{name}", *args])


if __name__ == "__main__":
    import sys

    sys.exit(main())
