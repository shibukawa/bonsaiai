---
title: Performance
description: Reference speeds and memory of Bonsai AI Engine v0.5.1, by model and machine.
---

These are reference values as of v0.5.1, measured on the machines below from November to December 2026. Your machine's speed changes with its memory, its cooling and power settings, the length of the prompt and answer, and what else uses the NPU at the same time. They do not count the first run's download and compilation (see [First run](#first-run)). A blank cell has not been measured.

Machines: Apple M1, M2 and M3 (16 GB each); AMD Ryzen AI 9 365 (64 GB); Qualcomm Snapdragon X2 Plus (32 GB). Rows that say 16 GB or 48 GB ran as a machine of that memory (`--memory`).

The Snapdragon X2 Plus's column is the development version after v0.5.1 (2026-12-13 to 16): most models run on llama.cpp's Hexagon backend (ggml-hexagon) there, and QNN's figure of the same day is in brackets. FLUX.2 klein, FLUX.3 klein, Ming-Image and Qwen4-35B-A3B run on ggml-hexagon on machines of 32 GB and more and on QNN below (their memory, below).

The Ryzen AI 9 365's figures of 2026-12-16 (gpt-oss-20b, PLaMo 3 Translate 2B and 8B, Anima, FLUX.3 klein at 1024 × 1024, recognition, speech and sound, most of the memory) are of the development version after v0.5.1 too: the converted models downloaded from a NAS, measured with the model loaded in bonsaiaid.

## Chat

Prefill is reading the prompt; decode is writing the answer. Both in tokens a second.

### Decode

| Model | M1 | M2 / M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | about 40 | mean 64 on an M3 (48–69) | 31 | 58–59 (QNN 36) |
| Gemma 4 E2B | 24.0–24.5 | mean 47 on an M3 (33–55) | 10.8 | 35–36 (QNN 33) |
| PLaMo 3 Translate 0.8B | 38–44 | 76–83 on an M3 | 27 | 105–109 (QNN 88–89) |
| FrogNano-4B (code) | 18.1–18.5 | 21.6–25.9 on an M2, 22.9–28.7 on an M3 | 21.5–31.8 (62 on an edit, with drafts from the prompt) | 34 (QNN 25–26) |
| Qwen4-35B-A3B, 16 GB | 9.8–10.7 | 6.7–7.6 on an M3 | 5.8–6.0 | |
| Qwen4-35B-A3B, 48 GB | | | 12.7 | |
| Qwen4-35B-A3B, 32 GB | | | | 17.1–19.8 (QNN 10.7) |
| gpt-oss-20b | 8.3–11.4 | | 20.0–20.3 | 28.7 (no QNN form) |

- The M3's column (2026-12-14, FrogNano-4B's M2 aside): 150 tokens of answer to a Japanese, an English and a code request through bonsaiai-chat's defaults (thinking on, temperature 0.1), two to four rounds (PLaMo 3 Translate 0.8B: translations of a Japanese and an English paragraph, three rounds). LFM3-1.7B and Gemma 4 E2B draft with a block drafter (DFlash-style) and FrogNano-4B and Qwen4-35B-A3B with their multi-token prediction layers, so the speed changes with the answer. Measured by the test tools, greedy and without thinking, the mean over Japanese, English and code is 65 for LFM3-1.7B (52 without the drafter) and 53 for Gemma 4 E2B (35). The M3's Qwen4-35B-A3B ran with 5.6 GB of swap used by other applications.
- gpt-oss-20b on the M1 (2026-12-16): 150 tokens of answer to the M3's requests, two rounds (the definition's temperature of 0.6).
- The Ryzen AI 9 365's column (2026-12-14): bonsaiai-chat with the prompt cache off, 150 tokens of answer to a Japanese, an English and a code request (PLaMo 3 Translate 0.8B: translations of a Japanese and an English paragraph). FrogNano-4B's range is Japanese 21.5 to English 31.8. Qwen4-35B-A3B's 16 GB row ran under a memory limit of 12 GB, its experts' file out of the page cache before each run. gpt-oss-20b (2026-12-16): the same three requests at its default temperature 0.6. PLaMo 3 Translate 2B 13.0–13.1 and 8B 5.9–6.0 (2026-12-16, translations of a Japanese and an English paragraph).
- The Snapdragon X2 Plus's column: bonsaiai-chat, each backend in a bonsaiaid of its own, two rounds interleaved; LFM3-1.7B a 300 token answer (with the prompt's drafts), PLaMo 3 Translate a translation of 77 tokens. PLaMo 3 Translate 2B 33.4–33.8 (QNN 27.3–28.3) and 8B 12.4–12.6 (QNN 5.7–5.9); LFM3-VL-2B, LFM3-Audio-2B and LFM3-Omni-2B 57–61 (QNN 27–29). Qwen4-35B-A3B (2026-12-16): 200 tokens of Go code with the multi-token prediction layer's 3 drafts, the model loaded before (15.8–17.4 without them; QNN's on a 300 token answer). Its experts are 3 bit there and its first 7 layers run on the CPU: an NPU session of the Snapdragon maps 16 GB at most.

### Prefill

The prompt's length and time in brackets.

| Model | M1 | M2 / M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | about 1300 (5508 tokens, 4.2 s) | about 1800 on an M3 (1627 tokens, 0.9–1.0 s) | about 930 (1620 tokens, 1.7–1.8 s) | about 3000 (2375 tokens, 0.8 s; QNN 3.1 s) |
| Gemma 4 E2B | about 1700 (4249 tokens, 2.4–2.7 s) | about 4200 on an M3 (1664 tokens, 0.4 s) | about 1600 (1649 tokens, 1.0–1.1 s) | about 2300 (2630 tokens, 1.1–1.2 s; QNN 2.6 s) |
| PLaMo 3 Translate 0.8B | about 1900 (1686 tokens, 0.8–0.9 s) | about 3300 on an M3 (1663 tokens, 0.5 s) | about 2000 (1649 tokens, 0.8 s) | about 5500 (about 1660 tokens, 0.3 s; QNN 2.6 s) |
| FrogNano-4B | about 110 (2080 tokens, 18.7 s) | about 540 on an M2 (2041 tokens, 3.8 s), about 570 on an M3 (1576 tokens, 2.7–2.8 s) | about 1100 (1560 tokens, 1.4 s) | about 1900 (2460 tokens, 1.3 s; QNN about 390) |
| Qwen4-35B-A3B, 16 GB | about 35 (840 tokens, 24 s) | about 90 on an M3 (1588 tokens, 17.6–18.0 s) | about 38 (1572 tokens, 41–42 s) | |
| Qwen4-35B-A3B, 48 GB | | | about 210 (1572 tokens, 7.4–7.5 s) | |
| Qwen4-35B-A3B, 32 GB | | | | about 130 (2472 tokens, 18.9 s; QNN 145 s), about 210 (8000 tokens, 37 s), about 140 (24000 tokens, 2 min 56 s) |
| gpt-oss-20b | about 36 (1626 tokens, 44–47 s) | | about 150 (1528 tokens, 10.2 s) | about 720 (2313 tokens, 3.2 s) |

- The Ryzen AI 9 365's, the M3's and the M1's (PLaMo 3 Translate 0.8B and gpt-oss-20b, 2026-12-16) prompts: the first 9000 characters of the repository's README in English, with a request to summarize them (PLaMo 3 Translate 0.8B: the text alone, to translate).
- FrogNano-4B on an M1 has no program of its own for prompts (it would not fit beside the one that generates) and reads them with the generating one.
- Qwen4-35B-A3B's and gpt-oss-20b's experts run on the CPU on a Mac, so their prompts are bound by the CPU there.
- Qwen4-35B-A3B from 48 GB and FrogNano-4B run on AMD FastFlowLM's overlays on AMD (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)).

## Images

Seconds for a picture.

| Model, size | M1 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| FLUX.2 klein 4B, 512 × 512 | 16–20 | 10–11 | 11 | 5.6 (32 GB and up) |
| FLUX.2 klein 4B, 1024 × 1024 | 52 | 33–34 | 29 | 20–22 (32 GB and up); about 100–190 on QNN below 32 GB |
| FLUX.3 klein, 512 × 512 | 74 | 29 | 32 | |
| FLUX.3 klein, 1024 × 1024 | 285 | 122 | 102–103 | 63–72 (32 GB and up; QNN 414–457) |
| Ming-Image-0.2-Design, 1024 × 1024 | | | 111–113 | 92 (32 GB and up; QNN 675–678) |
| Anima-Turbo, 512 × 512 | steps 7.5 | | 9.4 | 3.6 |
| Anima-Turbo, 1024 × 1024 | 48–49 | | 31 | 19 (QNN 64–65) |
| Anima-Aesthetic, 1024 × 1024 | steps 231–237 | | 142 | 90 |

The M3's on 2026-12-14, the command from start to end (its load included, after the compilation). FLUX.2 klein on the M1 on 2026-12-17, counted as the M3's (export v9; a step 11.3 s at 1024 × 1024, 3.3 s at 512 × 512). FLUX.3 klein on the M1 and the M3 and Anima on the M1 are records of the development version of 2026-11 (FLUX.3 klein's M1 2026-11-25). Anima-Turbo's 1024 × 1024 is the steps' and the VAE's seconds, Anima's "steps" the steps' alone: both a few seconds short of the whole command.

The Ryzen AI 9 365's Anima, FLUX.3 klein at 1024 × 1024 and Ming-Image on 2026-12-16, the command from start to end with the model loaded before (the second picture and after). A step takes 0.8 s (512 × 512) and 3.3 s (1024 × 1024) with Anima-Turbo, 1.7 and 5.8 s with FLUX.3 klein, 9.5 s with Ming-Image. Anima-Aesthetic runs its DiT twice in 17 of its 25 steps (6.5 s, the others 3.3 s).

The Snapdragon X2 Plus's on 2026-12-15, the command from start to end with the model loaded before (the second picture and after; the first of a process takes 74–88 s on ggml-hexagon). On ggml-hexagon the text encoder and the DiT run there and the VAE on QNN, all held: the text 0.2 s, a step 2.9–3.5 s, the VAE 8 s. QNN loads its text encoder's programs and the VAE's second stage again for each picture: 99–109 s a picture from programs converted on the machine, 177–191 s from the QNN package. Anima, FLUX.3 klein and Ming-Image (2026-12-15) run their DiTs on ggml-hexagon the same way, the text encoder too for FLUX.3 klein; Ming-Image's Ling runs its experts on the CPU, its other parts and every VAE stay on QNN. A 3:2 picture (1248 × 832) takes 22.9 s with FLUX.2 klein and 18.0 s with Anima-Turbo (31–32 s on the Ryzen AI 9 365).

### Recognition

Seconds for a picture, the second run and after with the model loaded: the M1 and the Ryzen AI 9 365 on 2026-12-16, the Snapdragon X2 Plus on ggml-hexagon on 2026-12-14 to 15 (QNN in brackets).

| Model | M1 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|
| SigLIP 2 base, a picture's labels | 0.014 | 0.09 | 0.015 (QNN 0.021–0.026) |
| SigLIP 2 large | 0.047 | 0.21 | 0.034 (QNN 0.057–0.078) |
| Depth Anything 3 SMALL | does not run (part of its ViT is placed on the GPU) | 0.3 | 0.37–0.43 (QNN 0.49–0.53) |
| Depth Anything 3 MONO-LARGE | 0.46–0.50 | 1.0 | 0.57–0.67 (QNN 0.81–0.89) |
| MoGe-2 ViT-S | 0.43–0.45 | 2.5 | 1.40–1.55 (QNN 1.62–1.72) |
| MoGe-2 ViT-L | 1.5–1.6 | 3.4 | 1.88–1.95 (QNN 2.24–2.27) |
| EfficientSAM-Ti, a picture and a point | 0.57–0.59 | 0.73–0.77 | 0.39–0.47 (QNN 0.39–0.50) |
| EfficientSAM-S | 0.85–0.90 | 0.86–0.91 | 0.48–0.52 (QNN 0.58–0.84) |

Embedding SigLIP 2's 444 default labels takes 1.5 s with base and 3.8 s with large on the Snapdragon X2 Plus (QNN 2.1–5.0 and 6.6–7.7 s), 7.4 and 19 s on the Ryzen AI 9 365, 1.3 and 3.9 s on the M1. PLaMo-Embedding-1B searches 200 documents (docs/design's Japanese, about 20,000 characters) with 10 queries in 5.5–5.8 s on the Snapdragon X2 Plus (QNN 26.4–26.5 s), 36 s on the Ryzen AI 9 365 (0.18 s a document), 10.5 s on the M1 (documents of about 17,000 characters). MoGe-2 runs at 700 × 700 on the Ryzen AI 9 365, about half of its time in the heads.

A layer of the [layers](/bonsaiai/samples/layers/) sample (FLUX.2 klein drawing what the layer hid) takes about a minute at 1024 × 1024 on AMD; on an M3, 39 s at 512 × 512 and 89 s at 1024 × 1024.

## Speech and sound

How many times faster than real time.

| Work | M1 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| Transcription | 17 (2B), 35 (nano), 17.5 (Whisper large-v3-turbo) | 32 (2B), 62 (nano) | 8.7–8.8 (2B), 17.5–17.7 (nano), 14.3 (Whisper large-v3-turbo) | 74–83 (2B), 76–100 (nano), 66 (Whisper large-v3-turbo) |
| Music (as a stream) | 1.4 | 2.1–2.2 | 1.0 | 2.7 |
| Speech, LFM3-Audio | 1.6 | | 0.8 | 3.3–3.4 (QNN 1.8–1.9) |
| Speech, Supertonic 3 | 77–79 | | 7.5 | 20 |

- The M3's transcription: Cohere Transcribe 2.0 read 133 s of English (the README read by macOS's `say`) in 4.1–4.2 s with the 2B and 2.1–2.2 s with nano. Music: 30 s in 13–14 s (2026-12-14).
- The M1 (2026-12-16): Cohere Transcribe 2.0 read 157 s of English (the README read by `say`) in 9.3–9.5 s with the 2B and 4.5 s with nano, Whisper large-v3-turbo in 9.0 s. LFM3-Audio spoke 6.6–7.0 s in 4.1–4.4 s, Supertonic 3 6.3 s in 0.08 s.
- The Ryzen AI 9 365 (2026-12-16): Cohere Transcribe 2.0 read 47.7 s of English (read out by Supertonic 3) in 5.4–5.5 s with the 2B and 2.7 s with nano; Whisper large-v3-turbo in 3.3 s. Music runs its language model on the CPU and its decoder on the NPU: 30 s in 28–29 s. LFM3-Audio spoke 6.1 s in 7.6–8.1 s (the text model 5.2 s, the depthformer 2.2–2.6 s); Supertonic 3 47.7 s in 6.4 s. 10 s of sound effects take 3 min 11 s at 100 steps (1.9 s a step).
- Sound effects: 30 s take 3 min 7 s at 100 steps on an M3 (1.9 s a step, 2026-12-14); 10 s take 5 min 15 s at 100 steps on an M1 (3.2 s a step, 2026-12-16).
- Sound effects on the Snapdragon X2 Plus (ggml-hexagon, 2026-12-15): 10 s take 175–188 s at 100 steps (QNN 474–505 s), the prompt 4 s (QNN 35 s).
- The Snapdragon X2 Plus's transcription (ggml-hexagon, 2026-12-14): Cohere Transcribe 2.0 read 53 s of English in 0.64–0.72 s with the 2B (QNN 2.48–2.69 s) and 0.53–0.70 s with nano (QNN 1.50–1.57 s); Whisper large-v3-turbo in 0.80–0.82 s (QNN 2.14–2.19 s). LFM3-Audio spoke 7.0 s in 2.1 s (24 ms a frame against QNN's 43). Music and Supertonic 3 are QNN's.

## Memory

| Model | Apple | AMD | Snapdragon X2 Plus |
|---|---|---|---|
| LFM3-1.7B chat | 1.7 GB | 2.2 GB | 3.3 GB (QNN 7.9 GB) |
| Gemma 4 E2B chat | 2.7 GB (M1) | 4.6 GB | 4.6 GB (QNN 8.5 GB) |
| Qwen4-35B-A3B on 16 GB | 8.6 GB (M1, measured) | 7.4 GB, besides 5.5 GB of page cache of the experts read from the disk | |
| Qwen4-35B-A3B on 48 GB | | 28.4 GB | |
| Qwen4-35B-A3B on 32 GB | | | 20.9 GB on ggml-hexagon (QNN 19.3 GB) |
| gpt-oss-20b | 6.6 GB (M1) | 8.6 GiB of its 13.9 GiB on a 16 GB machine; about 15.1 GB with all of it on the NPU on a 64 GB machine (a context of 32768 from 2026-12-17: 1.7 GiB more pinned) | 15.0 GB (all of it on the NPU) |
| FLUX.2 klein 4B (16 GB of weights), 512 × 512 | 3.1 GB (M1) | 1.9 GB | |
| FLUX.2 klein 4B, 1024 × 1024, at its peak | 4.5 GB (M1) | 3.9 GB | 13.7 GB on ggml-hexagon (32 GB and up); 3.5 GB on QNN |
| FLUX.3 klein (20 GB of weights), 512 × 512 | | 2.7 GB | |
| FLUX.3 klein, 1024 × 1024 | | 4.1 GB | 14.9–15.0 GB on ggml-hexagon (32 GB and up); 3.0–4.2 GB on QNN |
| Ming-Image-0.2-Design, 1024 × 1024 | | 5.1 GB | 9.1 GB on ggml-hexagon (32 GB and up); 2.5 GB on QNN |
| Anima-Turbo, 1024 × 1024 | 4.8 GB (M1) | 1.7 GB | 6.2–6.4 GB (QNN 7.4 GB) |
| Sound effects, 10 s | 4.8 GB (M1) | 9.1 GB | 5.2 GB (QNN 3.9 GB) |
| PLaMo-Embedding-1B | | 2.2 GB | 1.2 GB (QNN 4.1 GB) |

AMD's figures of 2026-12-16 are the peak of bonsaiaid's resident memory plus the memory pinned for the NPU (the rise of `/proc/meminfo`'s Unevictable); the page cache of the weights' files is not counted (Anima and Ming-Image read weights from it again at each step). Qwen4-35B-A3B's 16 GB row ran under a memory limit of 12 GB. The Apple column is the peak of the process and the Neural Engine together (the M1's Gemma 4 E2B, gpt-oss-20b, FLUX.2 klein at 1024 × 1024 and sound effects on 2026-12-16 to 17; Anima-Turbo's a record of 2026-11). The Snapdragon X2 Plus's column is how much the system's commit charge rose (a chat's cache of 32768 positions). FLUX.2 klein's 13.7 GB on ggml-hexagon (its weights 6.8 GB, the VAE's two stages held about 2.3 GB) does not fit a 16 GB machine, so machines below 32 GB run it on QNN; so FLUX.3 klein, Ming-Image and Qwen4-35B-A3B.

Gemma 4 E2B, PLaMo-Embedding-1B and PLaMo 3 Translate 2B together take 6.3–6.7 GB on a 16 GB machine.

## Power

- The NPU does about 1 TFLOP per joule on an M3, the CPU 0.25.
- Gemma 4 E2B answers at 1.9 J a token on a Ryzen AI laptop.
- On the Ryzen AI 9 365 (the package, its idle 6–9 W included, 2026-12-16): a picture at 1024 × 1024 takes 0.56 kJ with Anima-Turbo, 1.95 kJ with FLUX.3 klein, 2.05 kJ with Ming-Image and 2.7 kJ with Anima-Aesthetic; 10 s of sound effects 3.3 kJ. gpt-oss-20b 0.9–1.2 J a token on a 150 token answer, LFM3-1.7B 0.44 J (the prompt included).
- On a Snapdragon X2 Plus (the whole machine, ggml-hexagon, QNN in brackets): LFM3-1.7B 0.36–0.40 J a token (0.48–0.49); a FLUX.2 klein picture at 1024 × 1024 0.28–0.36 kJ (2.1–2.3 kJ); 200 documents searched with PLaMo-Embedding-1B 174–188 J (542–565 J).
- Pictures at 1024 × 1024 on the Snapdragon X2 Plus: Anima-Turbo 0.27–0.29 kJ (0.61–0.72 kJ), FLUX.3 klein 0.95–1.03 kJ (5.0–7.4 kJ), Ming-Image 1.30–1.32 kJ (7.9–8.2 kJ). 10 s of sound effects 2.5–2.7 kJ (4.8–5.8 kJ). Qwen4-35B-A3B read a prompt of 2472 tokens with 0.60 kJ (4.1 kJ) and wrote a 300 token answer with 0.75 kJ (0.65 kJ: its CPU layers draw more).

## Several clients at once

On a Ryzen AI 9 365, while LFM3-1.7B generated, three transcriptions of 2.6 s of speech took 2.2 s each instead of 1.0 s, and the chat kept its 16.6 tokens/s ([bonsaiaid](/bonsaiai/architecture/bonsaiaid/)).

## First run

Done once per model and machine, then kept.

| | Mac | Snapdragon X2 Plus |
|---|---|---|
| LFM3-1.7B | a few minutes | |
| FLUX.2 klein | about 6 hours on an M1 (its 13 DiT programs and the VAE compiled on the device) | about 45 minutes, its edits about 2.5 hours more, where no package is downloaded; on ggml-hexagon (32 GB and up) nothing is compiled |
| FLUX.3 klein | about 50 minutes | about an hour; on ggml-hexagon (32 GB and up) the VAE's alone |
| Ming-Image | | about an hour; its edits about 11 hours; on ggml-hexagon the DiT is not compiled |
| Sound effects | about 13 minutes on an M1 (the download included) | about an hour and a half; on ggml-hexagon the DiT is not compiled |
| Qwen4-35B-A3B | | on ggml-hexagon (32 GB and up) nothing is compiled; the model loads in about 75 s |
| gpt-oss-20b | about 3.5 minutes on an M1 (the download included) | |

On AMD the first run downloads the converted model (12.5 GB for FLUX.2 klein), or exports it with IRON when no source has it. After `--idle` (5 minutes) without a request the AMD NPU's memory is given back, and the next request loads again in 1–2 s. On a Snapdragon machine a model compiled before starts in 12 s instead of a minute.

[NPUs](/bonsaiai/npus/) has what each NPU does well and badly.
