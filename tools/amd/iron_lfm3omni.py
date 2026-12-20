"""LFM3-Omni (Liquid AI's LFM3-Omni-2B) on IRON: LFM3 with LFM3-VL's vision tower and LFM3-Audio's audio encoder.

An application of amd/IRON kept in bonsaiai, exported by ``iron_export_lm.py iron_lfm3omni:Lfm3Omni``: images
and audio in, text out; with ``--speech-hidden`` the final norm's output in ``bonsaiai_hidden``
(iron_lfm3.SPEECH) for the speech, whose depth decoder and codec are LFM3-Omni-2B-TTS's export
(iron_lfm3speech.py). The text model is ``iron_lfm3.Lfm3``
under ``text_config``, the vision tower ``iron_lfm3vl.VisionTower`` under ``vision_config`` and
the audio encoder ``iron_lfm3audio.AudioTower`` under ``audio_encoder_config`` (its LFM2 stack
under ``audio_encoder_config.text_config``). The checkpoint names its parts as transformers'
modules do (``model.language_model``, ``model.vision_tower``, ``model.audio_encoder``...).
An image's and a clip's placeholders are between ``<|vision_start|>`` and ``<|vision_end|>``.
"""

import dataclasses
from pathlib import Path

from iron import lm
from iron.lm import Multimodal, subtree

from iron_lfm3 import Lfm3, Lfm3Config
from iron_lfm3audio import AudioConfig, AudioTower, _token
from iron_lfm3vl import VisionConfig, VisionTower


@dataclasses.dataclass(frozen=True)
class OmniAudioConfig(AudioConfig):
    """``AudioConfig`` read from LFM3-Omni's ``audio_encoder_config``."""

    json_prefix = "audio_encoder_config."

    mels: int = dataclasses.field(metadata={"json": "num_mel_bins"})
    conv_channels: int = dataclasses.field(metadata={"json": "conv_channels"})
    sliding_window: int = dataclasses.field(metadata={"json": "sliding_window"})
    hidden_size: int = dataclasses.field(metadata={"json": "text_config.hidden_size"})
    ff: int = dataclasses.field(metadata={"json": "text_config.intermediate_size"})
    num_hidden_layers: int = dataclasses.field(metadata={"json": "text_config.num_hidden_layers"})
    num_attention_heads: int = dataclasses.field(metadata={"json": "text_config.num_attention_heads"})
    num_key_value_heads: int = dataclasses.field(metadata={"json": "text_config.num_key_value_heads"})
    layer_types: tuple[str, ...] = dataclasses.field(metadata={"json": "text_config.layer_types", "convert": tuple})
    rope_theta: float = dataclasses.field(default=1e6, metadata={"json": "text_config.rope_parameters.rope_theta"})
    conv_L_cache: int = dataclasses.field(default=3, metadata={"json": "text_config.conv_L_cache"})
    auto_ff: bool = dataclasses.field(default=False, metadata={"json": "text_config.block_auto_adjust_ff_dim"})
    ff_multiplier: float | None = dataclasses.field(default=None, metadata={"json": "text_config.block_ffn_dim_multiplier"})
    ff_multiple_of: int = dataclasses.field(default=256, metadata={"json": "text_config.block_multiple_of"})
    eps: float = dataclasses.field(default=1e-5, kw_only=True, metadata={"json": "text_config.norm_eps"})
    text_dim: int = dataclasses.field(default=2048, kw_only=True, metadata={"json": "/text_config.hidden_size"})


class OmniAudioTower(AudioTower):
    """``AudioTower`` at the names of transformers' modules, as LFM3-Omni's checkpoint holds them."""

    names = dict(
        layers="audio_encoder.lfm.layers.",
        downsample="audio_encoder.downsample.",
        norm="audio_encoder.lfm.embedding_norm.",
        projector=dict(layer_norm="audio_projector.layer_norm.", linear_1="audio_projector.linear_1.",
                       linear_2="audio_projector.linear_2."),
    )


@dataclasses.dataclass(frozen=True)
class Lfm3OmniConfig(Lfm3Config):
    """``Lfm3Config`` under ``text_config``, the placeholders and markers, and both towers' shapes."""

    json_prefix = "text_config."

    image_token_id: int = dataclasses.field(default=125030, kw_only=True, metadata={"json": "/image_token_id"})
    audio_token_id: int = dataclasses.field(default=125031, kw_only=True, metadata={"json": "/audio_token_id"})
    vision_start_token_id: int = lm.not_json(125009, kw_only=True)
    vision_end_token_id: int = lm.not_json(125010, kw_only=True)
    vision: VisionConfig | None = lm.not_json(None, kw_only=True)
    audio: OmniAudioConfig | None = lm.not_json(None, kw_only=True)

    @classmethod
    def from_checkpoint(cls, path) -> "Lfm3OmniConfig":
        path = Path(path)
        d = path if path.is_dir() else path.parent
        text = super().from_checkpoint(path)
        return dataclasses.replace(
            text,
            vision=VisionConfig.from_checkpoint(path),
            audio=OmniAudioConfig.from_checkpoint(path),
            vision_start_token_id=_token(d, "<|vision_start|>"),
            vision_end_token_id=_token(d, "<|vision_end|>"),
        )


class Lfm3Omni(Multimodal):
    """LFM3-Omni with images and audio in: ``Lfm3`` with both towers, their soft tokens at their placeholders."""

    config = Lfm3OmniConfig
    bonsaiai_kind = "lfm3omni"  # the multimodal manifest iron_export_lm.py writes

    def __init__(self, config: Lfm3OmniConfig, weights):
        assert config.vision is not None and config.audio is not None
        self.config, self.weights = config, weights
        towers = {
            config.image_token_id: VisionTower(config.vision, weights.model),
            config.audio_token_id: OmniAudioTower(config.audio, weights.model),
        }
        text = Lfm3(config, subtree(weights, model=weights.model.language_model))
        super().__init__(text, towers)

    @property
    def bonsaiai_logit_parts(self):
        return getattr(self.text, "bonsaiai_logit_parts", 0)

    @property
    def bonsaiai_no_step_barrier(self):
        return getattr(self.text, "bonsaiai_no_step_barrier", False)


def multimodal(model):
    """iron_export_lm.py's bonsaiai_multimodal of LFM3-Omni (and d1-Omni's, iron_d1.D1Omni):
    LFM3-VL's vision tower and LFM3-Audio's encoder, each run between the vision markers."""
    mc = model.config
    v, au = mc.vision, mc.audio
    it, at = int(mc.image_token_id), int(mc.audio_token_id)
    start, end = int(mc.vision_start_token_id), int(mc.vision_end_token_id)
    mm = dict(
        kind="lfm3omni",
        image_token_id=it, audio_token_id=at,
        boi_token_id=start, eoi_token_id=end, boa_token_id=start, eoa_token_id=end,
        placeholders=[int(t) for t in model.at],
        vision=dict(width=int(v.width), height=int(v.height), patch_size=int(v.patch_size),
                    image_tokens=int(v.tokens), patches=int(v.patches), patch_dim=int(v.patch_dim)),
        audio=dict(sample_rate=16000, hop=160, frame=400, max_frames=int(au.max_frames), mels=int(au.mels),
                   max_tokens=int(au.max_tokens), max_samples=int(au.max_frames) * 160),
        tower_values={str(t): [f"{model.tower_inputs[t]}_{x}" for x in model.tower_values[t]] for t in model.towers},
    )
    return mm, model.text, type(model.text).__name__ + "Omni"


def grids(model) -> dict:
    import iron_lfm3audio

    return iron_lfm3audio.grids(model)


Lfm3Omni.bonsaiai_multimodal = multimodal
Lfm3Omni.bonsaiai_grids = grids


# --- iron_export_lm.py's hooks (its module protocol: docs in iron_export_lm.py) --------------
# What its models' exports take beyond a CausalLM's is here, not in iron_export_lm.py, which
# every language model's export reads: a change to them changes the keys of this module's exports
# alone (amdtools.LMHash).


def bonsaiai_arguments(ap, name: str) -> None:
    import iron_lfm3

    iron_lfm3.q4_arguments(ap)


def bonsaiai_model(a, name: str):
    import iron_lfm3

    if a.q4:
        iron_lfm3.install_q4(attn=a.attn, conv=a.conv, joined=a.joined_kv, speech=a.speech_hidden)
    models = {"Lfm3Omni": Lfm3Omni}
    if name not in models:
        raise SystemExit(f"{__name__} makes Lfm3Omni, not {name}")
    return models[name]
