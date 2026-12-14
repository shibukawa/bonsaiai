---
title: Performance
description: Reference speeds and memory of Bonsai AI Engine v0.5.1, by model and machine.
---

These are reference values as of v0.5.1, measured on the machines below from November to December 2026. Your machine's speed changes with its memory, its cooling and power settings, the length of the prompt and answer, and what else uses the NPU at the same time. They do not count the first run's download and compilation (see [First run](#first-run)). A blank cell has not been measured.

Machines: Apple M1, M2 and M3 (16 GB each); AMD Ryzen AI 9 365 (64 GB); Qualcomm Snapdragon X2 Plus (32 GB). Rows that say 16 GB or 48 GB ran as a machine of that memory (`--memory`).

## Chat

Prefill is reading the prompt; decode is writing the answer. Both in tokens a second.

### Decode

| Model | M1 | M2 / M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | about 40 | 65 on an M3 (52 without the block drafter) | 31 | about 46 |
| Gemma 4 E2B | 24.0–24.5 | 53 on an M3 (35 without the block drafter) | 10.8 | 31 |
| PLaMo 3 Translate 0.8B | 38–44 | | 27 | 57–66 |
| FrogNano-4B (code) | 18.1–18.5 | 21.6–25.9 on an M2 | 21.5–31.8 (62 on an edit, with drafts from the prompt) | 22–26 |
| Qwen4-35B-A3B, 16 GB | 9.8–10.7 | | 5.8–6.0 | |
| Qwen4-35B-A3B, 48 GB | | | 12.7 | |

- The M3's numbers are the mean over Japanese, English and code. The block drafter (DFlash-style) gains most on code; short Japanese answers are a little slower with it.
- The Ryzen AI 9 365's column (2026-12-14): bonsaiai-chat with the prompt cache off, 150 tokens of answer to a Japanese, an English and a code request (PLaMo 3 Translate 0.8B: translations of a Japanese and an English paragraph). FrogNano-4B's range is Japanese 21.5 to English 31.8. Qwen4-35B-A3B's 16 GB row ran under a memory limit of 12 GB, its experts' file out of the page cache before each run.

### Prefill

The prompt's length and time in brackets.

| Model | M1 | M2 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | about 1300 (5508 tokens, 4.2 s) | | about 930 (1620 tokens, 1.7–1.8 s) | about 1100 (5508 tokens, 5.0–5.2 s) |
| Gemma 4 E2B | about 1700 (4249 tokens, 2.4–2.7 s) | | about 1600 (1649 tokens, 1.0–1.1 s) | about 1300 (4054 tokens, 3.2 s) |
| PLaMo 3 Translate 0.8B | | | about 2000 (1649 tokens, 0.8 s) | |
| FrogNano-4B | about 110 (2080 tokens, 18.7 s) | about 540 (2041 tokens, 3.8 s) | about 1100 (1560 tokens, 1.4 s) | about 390 (2512 tokens, 6.1–6.8 s) |
| Qwen4-35B-A3B, 16 GB | about 35 (840 tokens, 24 s) | | about 38 (1572 tokens, 41–42 s) | |
| Qwen4-35B-A3B, 48 GB | | | about 210 (1572 tokens, 7.4–7.5 s) | |

- The Ryzen AI 9 365's prompts: the first 9000 characters of the repository's README in English, with a request to summarize them (PLaMo 3 Translate 0.8B: the text alone, to translate).
- FrogNano-4B on an M1 has no program of its own for prompts (it would not fit beside the one that generates) and reads them with the generating one.
- Qwen4-35B-A3B's experts run on the CPU on a Mac, so its prompts are bound by the CPU there.
- Qwen4-35B-A3B from 48 GB and FrogNano-4B run on AMD FastFlowLM's overlays on AMD (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)).

## Images

Seconds for a picture.

| Model, size | M1 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|
| FLUX.2 klein 4B, 512 × 512 | 11 | 11 | |
| FLUX.2 klein 4B, 1024 × 1024 | 41 | 29 | 45 |
| FLUX.3 klein, 512 × 512 | | 32 | |
| Ming-Image-0.2-Design, 1024 × 1024 | | 113 | |

A layer of the [layers](/bonsaiai/samples/layers/) sample (FLUX.2 klein drawing what the layer hid) takes about a minute at 1024 × 1024 on AMD; on an M3, 39 s at 512 × 512 and 89 s at 1024 × 1024.

## Speech and sound

How many times faster than real time.

| Work | M1 | M3 | Snapdragon X2 Plus |
|---|---|---|---|
| Transcription | | 29–59 | 33 (Whisper, 27.7 s of English in 0.83 s) |
| Music (as a stream) | 1.4 | | 2.7 |
| Speech, LFM3-Audio | | | 3 |
| Speech, Supertonic 3 | | | 20 |

- Supertonic 3 speaks about 80 times faster than real time on the Neural Engine.
- On a Ryzen AI 9 365, 2.6 s of speech is transcribed in 1.0 s.
- Sound effects: 30 s take about 3 minutes at 100 steps on an M3.

## Memory

| Model | Apple | AMD |
|---|---|---|
| LFM3-1.7B chat | 1.7 GB | 2.2 GB |
| Qwen4-35B-A3B on 16 GB | 8.6 GB (M1, measured) | 9.1 GB (estimated) |
| gpt-oss-20b | | 6.9 GiB of its 12.2 GiB |
| FLUX.2 klein 4B (16 GB of weights), 512 × 512 | 3.1 GB (M1) | 1.9 GB |
| FLUX.2 klein 4B, 1024 × 1024, at its peak | 4.9 GB | 3.9 GB |
| FLUX.3 klein (20 GB of weights), 512 × 512 | | 2.7 GB |

Gemma 4 E2B, PLaMo-Embedding-1B and PLaMo 3 Translate 2B together take 6.3–6.7 GB on a 16 GB machine.

## Power

- The NPU does about 1 TFLOP per joule on an M3, the CPU 0.25.
- Gemma 4 E2B answers at 1.9 J a token on a Ryzen AI laptop.

## Several clients at once

On a Ryzen AI 9 365, while LFM3-1.7B generated, three transcriptions of 2.6 s of speech took 2.2 s each instead of 1.0 s, and the chat kept its 16.6 tokens/s ([bonsaiaid](/bonsaiai/architecture/bonsaiaid/)).

## First run

Done once per model and machine, then kept.

| | Mac | Snapdragon X2 Plus |
|---|---|---|
| LFM3-1.7B | a few minutes | |
| FLUX.2 klein | about 40 minutes (longer on an M1) | about 45 minutes; its edits about 2.5 hours more |
| FLUX.3 klein | about 50 minutes | about an hour |
| Ming-Image | | about an hour; its edits about 11 hours |
| Sound effects | | about an hour and a half |

On AMD the first run downloads the converted model (12.5 GB for FLUX.2 klein), or exports it with IRON when no source has it. After `--idle` (5 minutes) without a request the AMD NPU's memory is given back, and the next request loads again in 1–2 s. On a Snapdragon machine a model compiled before starts in 12 s instead of a minute.

[NPUs](/bonsaiai/npus/) has what each NPU does well and badly.
