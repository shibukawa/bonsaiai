"""Reference activations of a Cohere Transcribe 2 model (cohere_asr_v2), for checking its conversion.

    python ref_cohere_asr.py MODEL_DIR AUDIO.wav OUT_PREFIX [--language ja] [--tokens 64] [--frames N]

MODEL_DIR holds config.json, processor_config.json, the tokenizer and model.safetensors
(CohereAsrV2ForConditionalGeneration). AUDIO is a 16 kHz mono 16 bit WAV of up to 30 seconds
(the feature extractor's fast path: no chunks). Runs on the CPU in float32 with the feature
extractor's dither off (it adds seeded noise; Features does not) and writes, little endian and
row major, in bonsaiai-dev check's layout (tools/ref/ref_logits.py):

    OUT_PREFIX.enc.x.bin       float32 (1, frames, mel bins)  the log mel frames, time major: the
                               encoder program's input (frames: the features', or --frames, zero
                               after the clip as for a batch padded after it)
    OUT_PREFIX.enc.mask.bin    float32 (frames)            1 for the clip's frames, 0 after them
    OUT_PREFIX.enc.pmask.bin   float32 (positions)         1 for the clip's positions
    OUT_PREFIX.enc.ids.bin     int32 (positions)           0 .. positions-1 (no tokens)
    OUT_PREFIX.enc.hidden.bin  float32 (layers + 1, positions, hidden): the hidden state entering
                               block 0 (after the subsampler), then each block's output (before
                               the final norm)
    OUT_PREFIX.enc.logits.bin  float32 (positions, hidden) the last hidden state
    OUT_PREFIX.enc.json
    OUT_PREFIX.cross.*         the cross program's run: x the last hidden state, logits the keys
                               and values (2 x decoder layers x heads, positions, head_dim)
    OUT_PREFIX.samples.bin     float32                     the clip's samples, for the features
    OUT_PREFIX.feat.bin        float32 (feature frames, mel bins): the feature extractor's frames
    OUT_PREFIX.dec.*           the decoder's run over the prompt and the greedy transcript (when
                               --tokens > 0): ids, hidden (hidden[0] the token embeddings),
                               logits, xmask and the cross attention's keys and values of each
                               layer (OUT_PREFIX.dec.xk_N.bin, xv_N, (heads, positions, head_dim))
    OUT_PREFIX.text.txt        the transcript

Pass bonsaiai-dev check -audio-frames FRAMES (printed) for the encoder, cross and decoder.

Needs torch, transformers (with cohere_asr_v2: 5.5 or main) and numpy.
"""
import argparse
import json
import wave

import numpy as np
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration


def read_wav(path):
    with wave.open(path, "rb") as f:
        if f.getframerate() != 16000 or f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise SystemExit(f"{path}: want 16 kHz mono 16 bit PCM")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768


def save(path, a, dtype="<f4"):
    np.ascontiguousarray(a, dtype=dtype).tofile(path)


def hooks(layers):
    """Captures the input of the first layer and each layer's output."""
    hidden = []

    def first(_, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        hidden.append(x.detach()[0].clone())

    def each(_, __, out):
        hidden.append((out[0] if isinstance(out, tuple) else out).detach()[0].clone())

    hs = [layers[0].register_forward_pre_hook(first, with_kwargs=True)]
    hs += [l.register_forward_hook(each) for l in layers]
    return hidden, hs


def tokens(frames):
    for _ in range(3):
        frames = (frames + 1) // 2
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--language", default=None, help="the language, e.g. ja (default: detected, <|unklang|>)")
    ap.add_argument("--mode", default="verbatim", help="transcript_mode: verbatim or clean")
    ap.add_argument("--tokens", type=int, default=64, help="most tokens to generate (0: the encoder alone)")
    ap.add_argument("--frames", type=int, default=0, help="mel frames of the program (0: the features')")
    a = ap.parse_args()

    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(a.model)
    proc.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    ec, dc = cfg.encoder_config, cfg.decoder_config
    samples = read_wav(a.audio)
    save(a.out + ".samples.bin", samples)
    inputs = proc.apply_transcription_request(samples, language=a.language, transcript_mode=a.mode, sampling_rate=16000)
    if len(inputs["audio_chunk_index"]) != 1:
        raise SystemExit("the audio was split into chunks: give a clip of up to 30 seconds")
    feats, fmask = inputs["input_features"], inputs["attention_mask"]  # (1, T, mels), (1, T)
    save(a.out + ".feat.bin", feats[0].numpy())
    frames = a.frames or feats.shape[1]
    if frames < feats.shape[1]:
        raise SystemExit(f"--frames {frames} is under the features' {feats.shape[1]}")
    x = torch.zeros(1, frames, feats.shape[2])
    x[:, : feats.shape[1]] = feats
    mask = torch.zeros(1, frames, dtype=fmask.dtype)
    mask[:, : fmask.shape[1]] = fmask
    n = tokens(frames)

    enc = model.model.encoder
    hidden, hs = hooks(enc.layers)
    with torch.no_grad():
        eo = enc(x, attention_mask=mask)
    for h in hs:
        h.remove()
    last = eo.last_hidden_state[0]
    pmask = eo.attention_mask[0].float()
    if last.shape[0] != n:
        raise SystemExit(f"the encoder gave {last.shape[0]} positions, expected {n}")
    save(a.out + ".enc.x.bin", x[0].numpy())
    save(a.out + ".enc.mask.bin", mask[0].float().numpy())
    save(a.out + ".enc.pmask.bin", pmask.numpy())
    save(a.out + ".enc.ids.bin", np.arange(n), "<i4")
    save(a.out + ".enc.hidden.bin", torch.stack(hidden).numpy())
    save(a.out + ".enc.logits.bin", last.numpy())
    json.dump({"model_type": "cohere_asr_v2", "seq": n, "hidden_size": ec.hidden_size, "num_layers": ec.num_hidden_layers,
               "vocab_size": ec.hidden_size, "text": a.audio, "dtype": "float32", "output": "hidden"},
              open(a.out + ".enc.json", "w"), indent=1)
    print(f"frames {frames} (the clip's {int(fmask.sum())}), positions {n} (the clip's {int(pmask.sum())})")
    print("encoder: max |hidden| per block", [f"{h.abs().max():.1f}" for h in hidden])

    # the cross program: the projector, then each decoder layer's keys (after k_norm) and values
    nh, hd = dc.num_attention_heads, dc.head_dim
    with torch.no_grad():
        proj = model.model.multi_modal_projector(last[None])
        kv = []
        for l in model.model.decoder.layers:
            at = l.encoder_attn
            k = at.k_norm(at.k_proj(proj).view(1, n, nh, hd)).transpose(1, 2)[0]
            v = at.v_proj(proj).view(1, n, nh, hd).transpose(1, 2)[0]
            kv.append((k, v))
    save(a.out + ".cross.x.bin", last.numpy())
    save(a.out + ".cross.ids.bin", np.arange(n), "<i4")
    save(a.out + ".cross.hidden.bin", last[None].numpy())
    save(a.out + ".cross.logits.bin", torch.cat([t for p in kv for t in p]).numpy())
    json.dump({"model_type": "cohere_asr_v2", "seq": n, "hidden_size": ec.hidden_size, "num_layers": 0,
               "vocab_size": 2 * dc.num_hidden_layers * nh * hd, "text": a.audio, "dtype": "float32", "output": "hidden"},
              open(a.out + ".cross.json", "w"), indent=1)
    if a.tokens <= 0:
        return

    prompt = inputs["decoder_input_ids"]
    with torch.no_grad():
        out = model.generate(input_features=feats, attention_mask=fmask, decoder_input_ids=prompt,
                             max_new_tokens=a.tokens, do_sample=False, num_beams=1)
    ids = out[0]
    if ids.shape[0] <= prompt.shape[1] or not torch.equal(ids[: prompt.shape[1]], prompt[0]):
        ids = torch.cat([prompt[0], ids])
    text = proc.decode(ids, skip_special_tokens=True)
    open(a.out + ".text.txt", "w").write(text)
    print("prompt:", prompt[0].tolist())
    print("transcript:", ids.tolist(), repr(text))

    dec = model.model.decoder
    hidden, hs = hooks(dec.layers)
    with torch.no_grad():
        res = model(encoder_outputs=(last[None],), attention_mask=mask, decoder_input_ids=ids[None], use_cache=False)
    for h in hs:
        h.remove()
    with torch.no_grad():
        hidden[0] = dec.embed_tokens(ids[None])[0]
    save(a.out + ".dec.ids.bin", ids.numpy(), "<i4")
    save(a.out + ".dec.hidden.bin", torch.stack(hidden).numpy())
    save(a.out + ".dec.logits.bin", res.logits[0].numpy())
    save(a.out + ".dec.xmask.bin", pmask.numpy())
    for i, (k, v) in enumerate(kv):
        save(f"{a.out}.dec.xk_{i}.bin", k.numpy())
        save(f"{a.out}.dec.xv_{i}.bin", v.numpy())
    json.dump({"model_type": "cohere_asr_v2", "seq": len(ids), "hidden_size": dc.hidden_size, "num_layers": dc.num_hidden_layers,
               "vocab_size": dc.vocab_size, "text": text, "dtype": "float32", "output": "logits"},
              open(a.out + ".dec.json", "w"), indent=1)


if __name__ == "__main__":
    main()
