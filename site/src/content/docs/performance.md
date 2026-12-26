---
title: Performance
description: Reference speed, memory and power of Bonsai AI Engine v0.5.2, by model and machine.
---

These are reference values as of v0.5.2, measured on the machines below from November to December 2026. Your machine's speed changes with its memory, its cooling and power settings, the length of the prompt and answer, and what else uses the NPU at the same time. They do not count the first run's download and compilation (see each model's first run). A blank cell has not been measured.

Machines: Apple M1, M2 and M3 (16 GB each); AMD Ryzen AI 9 365 (64 GB); Qualcomm Snapdragon X2 Plus (32 GB). Rows that say 16 GB or 48 GB ran as a machine of that memory (`--memory`).

On the Snapdragon X2 Plus (measured 2026-12-13 to 16) most models run on llama.cpp's Hexagon backend (ggml-hexagon), and QNN's figure of the same day is in brackets. FLUX.2 klein, FLUX.3 klein, Ming-Image and Qwen4-35B-A3B run on ggml-hexagon on machines of 32 GB and more and on QNN below (see each model's memory).

How to read each model's table:

- Speed: a chat's decode (writing the answer) and prefill (reading the prompt) in tokens a second; images and recognition in seconds a picture; speech and sound in how many times faster than real time.
- Memory: on Apple, the peak of the process and the Neural Engine together (`tools/memwatch` on the M3). On AMD the process's peak; the figures of 2026-12-16 are the peak of bonsaiaid's resident memory plus the memory pinned for the NPU (the rise of `/proc/meminfo`'s Unevictable), the page cache of the weights' files not counted (Anima and Ming-Image read weights from it again at each step). On the Snapdragon X2 Plus, how much the system's commit charge rose (a chat's cache of 32768 positions).
- Power: the whole machine's energy on the M3 and the Snapdragon X2 Plus, the package's on the Ryzen AI 9 365 (its idle 6–9 W included). The M3's is [macpow](https://github.com/k06a/macpow)'s whole-system power (SMC); it idles at 2.0 W.

## How it was measured

- Chat on the M3 (2026-12-14; FrogNano-4B's M2 the same): 150 tokens of answer to a Japanese, an English and a code request through bonsaiai-chat's defaults (thinking on, temperature 0.1), two to four rounds (PLaMo 3 Translate 0.8B: translations of a Japanese and an English paragraph, three rounds). LFM3-1.7B and Gemma 4 E2B draft with a block drafter (DFlash-style) and FrogNano-4B and Qwen4-35B-A3B with their multi-token prediction layers, so the speed changes with the answer.
- Chat on the Ryzen AI 9 365 (2026-12-14): bonsaiai-chat with the prompt cache off, 150 tokens of answer to a Japanese, an English and a code request (PLaMo 3 Translate 0.8B: translations of a Japanese and an English paragraph).
- The Ryzen AI 9 365's figures of 2026-12-16 (chat, images, recognition, speech and sound, memory, power): the converted models downloaded from a NAS, measured with the model loaded in bonsaiaid.
- Chat on the Snapdragon X2 Plus: bonsaiai-chat, each backend in a bonsaiaid of its own, two rounds interleaved.
- Prompts: on the Ryzen AI 9 365 and the M3, the first 9000 characters of the repository's README in English, with a request to summarize them (PLaMo 3 Translate 0.8B: the text alone, to translate). The prompt's length and time are in brackets.
- Chat memory and power on the M3 (2026-12-16): the prompt cache off, the README prompt above and 400 tokens of Go code without thinking (PLaMo 3 Translate: 400 tokens translating a paragraph of the README). The energy is the mean power while the Neural Engine works divided by the tokens a second; that speed and power are in brackets.
- Images on the M3 (2026-12-14): the command from start to end (its load included, after the compilation). Memory and power on 2026-12-16; the energy is the mean power while the Neural Engine works times that time.
- Recognition, speech and sound on the M3 (2026-12-16): one run in a new process after the compilation. Recognition on a 1024 × 1024 photo drawn by FLUX.2 klein; transcription of the README read in English by macOS's `say` (233.5 s); speech of two English sentences (about 15.5 s).
- Images on the Snapdragon X2 Plus (2026-12-15): the command from start to end with the model loaded before (the second picture and after; the first of a process takes 74–88 s on ggml-hexagon).

## Chat

### LFM3-1.7B

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode (tokens/s) | about 40 | | mean 64 (48–69) | 31 | 58–59 (QNN 36) |
| Prefill (tokens/s) | about 1300 (5508 tokens, 4.2 s) | | about 1800 (1627 tokens, 0.9–1.0 s) | about 930 (1620 tokens, 1.7–1.8 s) | about 3000 (2375 tokens, 0.8 s; QNN 3.1 s) |
| Memory | 1.7 GB | | 3.3 GB | 2.2 GB | 3.3 GB (QNN 7.9 GB) |
| Power | | | about 0.16 J a token (74 tokens/s, 12.0 W) | 0.44 J a token (the prompt included) | 0.36–0.40 J a token (QNN 0.48–0.49) |

- Measured on the M3 by the test tools, greedy and without thinking, the mean over Japanese, English and code is 75–79 with Liquid AI's drafter (since 2026-12-23; 64 with the one before, 51 without a drafter). The table's 64 is of the drafter before.
- The Snapdragon X2 Plus: a 300 token answer (with the prompt's drafts). LFM3-VL-2B, LFM3-Audio-2B and LFM3-Omni-2B 57–61 (QNN 27–29).
- On a Ryzen AI 9 365, while LFM3-1.7B generated, three transcriptions of 2.6 s of speech took 2.2 s each instead of 1.0 s, and the chat kept its 16.6 tokens/s ([bonsaiaid](/bonsaiai/architecture/bonsaiaid/)).
- First run: a few minutes on a Mac.

### Gemma 4 E2B

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode (tokens/s) | 24.0–24.5 | | mean 47 (33–55) | 10.8 | 35–36 (QNN 33) |
| Prefill (tokens/s) | about 1700 (4249 tokens, 2.4–2.7 s) | | about 4200 (1664 tokens, 0.4 s) | about 1600 (1649 tokens, 1.0–1.1 s) | about 2300 (2630 tokens, 1.1–1.2 s; QNN 2.6 s) |
| Memory | 2.7 GB | | 2.7 GB | 4.6 GB | 4.6 GB (QNN 8.5 GB) |
| Power | | | about 0.15 J a token (65 tokens/s, 10.1 W) | 1.9 J a token | |

- Measured on the M3 by the test tools, greedy and without thinking, the mean over Japanese, English and code is 53 (35 without the drafter).
- Gemma 4 E2B, PLaMo-Embedding-1B and PLaMo 3 Translate 2B together take 6.3–6.7 GB on a 16 GB machine.

### Gemma 4 E4B

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode (tokens/s) | | | | 13.6–13.9 | |
| Prefill (tokens/s) | | | | about 620 (1649 tokens, 2.6–2.7 s) | |
| Memory | | | | 6.0 GB | |
| Power | | | | about 1.15 J a token | |

- Ryzen AI 9 365 (2026-12-26): Google's quantization-aware release on AMD FastFlowLM's Gemma 4 overlays, a context of 32768. IRON's export (until 2026-12-25) gave 7.0 tokens/s and read the same prompt in 2.2 s.

### PLaMo 3 Translate

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| 0.8B, decode (tokens/s) | 38–44 | | 76–83 | 27 | 105–109 (QNN 88–89) |
| 0.8B, prefill (tokens/s) | about 1900 (1686 tokens, 0.8–0.9 s) | | about 3300 (1663 tokens, 0.5 s) | about 2000 (1649 tokens, 0.8 s) | about 5500 (about 1660 tokens, 0.3 s; QNN 2.6 s) |
| 0.8B, memory | | | 1.4 GB | | |
| 0.8B, power | | | about 0.08 J a token (113 tokens/s, 9.3 W) | | |
| 2B, decode (tokens/s) | | | 40 | 13.0–13.1 | 33.4–33.8 (QNN 27.3–28.3) |
| 2B, prefill (tokens/s) | | | about 760 (1676 tokens, 2.2 s) | | |
| 2B, memory | | | 3.3 GB | | |
| 2B, power | | | about 0.34 J a token (40 tokens/s, 13.6 W) | | |
| 8B, decode (tokens/s) | | | 24.5 | 5.9–6.0 | 12.4–12.6 (QNN 5.7–5.9) |
| 8B, prefill (tokens/s) | | | about 96 (1676 tokens, 17.4 s) | | |
| 8B, memory | | | 4.5 GB | | |
| 8B, power | | | about 0.63 J a token (24.5 tokens/s, 15.5 W) | | |

- The M3's 76–83 for 0.8B: translations of a Japanese and an English paragraph (2026-12-14). The speeds of 2B's and 8B's decode and power rows: 400 tokens translating a paragraph of the README (2026-12-16), where drafts from the prompt help (0.8B 113 the same way).
- The Ryzen AI 9 365's 2B and 8B: translations of a Japanese and an English paragraph (2026-12-16).
- 8B has no 128 token program for prompts on the M3 and reads them with the generating one.
- The Snapdragon X2 Plus's decode: a translation of 77 tokens.

### FrogNano-4B (code)

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode (tokens/s) | 18.1–18.5 | 21.6–25.9 | 22.9–28.7 | 21.5–31.8 (62 on an edit, with drafts from the prompt) | 34 (QNN 25–26) |
| Prefill (tokens/s) | about 110 (2080 tokens, 18.7 s) | about 540 (2041 tokens, 3.8 s) | about 570 (1576 tokens, 2.7–2.8 s) | about 1100 (1560 tokens, 1.4 s) | about 1900 (2460 tokens, 1.3 s; QNN about 390) |
| Memory | | | 6.1 GB | | |
| Power | | | about 0.51 J a token (24.8 tokens/s, 12.7 W) | | |

- On an M1 it has no program of its own for prompts (it would not fit beside the one that generates) and reads them with the generating one.
- The Ryzen AI 9 365's range is Japanese 21.5 to English 31.8. It runs on AMD FastFlowLM's overlays there (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)).

### Qwen4-35B-A3B

Its form changes with the machine's memory, so the rows are split.

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode, 16 GB | 9.8–10.7 | | 6.7–7.6 | 5.8–6.0 | |
| Decode, 32 GB | | | | | 17.1–19.8 (QNN 10.7) |
| Decode, 48 GB | | | | 12.7 | |
| Prefill, 16 GB | about 35 (840 tokens, 24 s) | | about 90 (1588 tokens, 17.6–18.0 s) | about 38 (1572 tokens, 41–42 s) | |
| Prefill, 32 GB | | | | | about 130 (2472 tokens, 18.9 s; QNN 145 s), about 210 (8000 tokens, 37 s), about 140 (24000 tokens, 2 min 56 s) |
| Prefill, 48 GB | | | | about 210 (1572 tokens, 7.4–7.5 s) | |
| Memory, 16 GB | 8.6 GB | | | 7.4 GB, besides 5.5 GB of page cache of the experts read from the disk | |
| Memory, 32 GB | | | | | 20.9 GB (QNN 19.3 GB) |
| Memory, 48 GB | | | | 28.4 GB | |
| Power, 32 GB | | | | | a prompt of 2472 tokens 0.60 kJ (QNN 4.1 kJ), a 300 token answer 0.75 kJ (QNN 0.65 kJ) |

- Its experts run on the CPU on a Mac, so its prompts are bound by the CPU there. The M3 ran with 5.6 GB of swap used by other applications.
- The Ryzen AI 9 365's 16 GB rows (its memory too) ran under a memory limit of 12 GB, its experts' file out of the page cache before each run. From 48 GB it runs on AMD FastFlowLM's overlays.
- The Snapdragon X2 Plus (2026-12-16): 200 tokens of Go code with the multi-token prediction layer's 3 drafts, the model loaded before (15.8–17.4 without them; QNN's on a 300 token answer). Its experts are 3 bit there and its first 7 layers run on the CPU: an NPU session of the Snapdragon maps 16 GB at most. Its CPU layers are why the answer draws more than on QNN.
- First run: nothing is compiled on the Snapdragon X2 Plus's ggml-hexagon; the model loads in about 75 s.
- Long prompts on a 16 GB M1 (2026-12-18, the test tools: the repository's design documents, then tokens one at a time without drafts; the keys and values in 4 bits on the host): 8192 tokens read at about 32 tokens/s (252 s) and 8.1 tokens/s after them, 32768 tokens at about 30 (1107 s) and 6.9 after. The cache held 56 MiB and 223 MiB. Reading the host's rows in four threads (#633) took the 8192 token decode from 6.7 to 8.1; at 32768 it is the same.

### gpt-oss-20b

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Decode (tokens/s) | 8.3–11.4 | | | 20.0–20.3 | 28.7 (no QNN form) |
| Prefill (tokens/s) | about 36 (1626 tokens, 44–47 s) | | | about 150 (1528 tokens, 10.2 s) | about 720 (2313 tokens, 3.2 s) |
| Memory | 6.6 GB | | | 6.4 GiB pinned of its 12.0 GiB on a 16 GB machine (a context of 65536), 12.0 GiB with all of it on the NPU from 24 GB (131072); the process 0.8 GB more, and the host's keys and values 41 KiB a token as the conversation grows (2026-12-18) | 15.0 GB (all of it on the NPU) |
| Power | | | | 0.9–1.2 J a token (a 150 token answer) | |

- The M1 and the Ryzen AI 9 365 (2026-12-16): 150 tokens of answer to the M3's Japanese, English and code requests at the definition's temperature of 0.6 (two rounds on the M1).
- Its experts run on the CPU on a Mac, so its prompts are bound by the CPU there.
- First run: about 3.5 minutes on an M1 (the download included).
- Long prompts on a 16 GB M1 (2026-12-16 to 18, the test tools: the repository's design documents, then tokens one at a time): 4032 tokens read at about 44 tokens/s (92 s) and 11.3 tokens/s after them, 7936 tokens at 46–49 (162–173 s) and 10.8–11.1 after, 32512–32704 tokens at 33–35 (930–991 s) and 6.5–7.1 after. Its keys and values grow by 24 KiB a token (3.0 GiB at 131072, which fits a 16 GB machine).
- Held in 8 bits on the host (`BONSAIAI_DEV=kv=int8,kv.centre=1`, not the default), the cache is half (1.47 GiB at 120177 tokens) and still found a pass phrase in the middle of 120177 tokens, but each token gathers every row again: 9.2 tokens/s at 4032 tokens, 4.1 at 32512, about 0.9 at 120177 (its prompt 18.3 tokens/s, 6569 s).

## Images

### FLUX.2 klein 4B

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| 512 × 512 (s) | 16–20 | | 10–11 | 11 | 5.6 (32 GB and up) |
| 1024 × 1024 (s) | 52 | | 33–34 | 29 | 20–22 (32 GB and up); about 100–190 on QNN below 32 GB |
| Memory, 512 × 512 | 3.1 GB | | 1.4 GB | 1.9 GB | |
| Memory, 1024 × 1024, at its peak | 4.5 GB | | 3.2 GB | 3.9 GB | 13.7 GB (32 GB and up); 3.5 GB on QNN |
| Power, 512 × 512 | | | about 0.19 kJ a picture (17.0 W) | | |
| Power, 1024 × 1024 | | | about 0.61 kJ a picture (18.5 W) | | 0.28–0.36 kJ a picture (QNN 2.1–2.3 kJ) |

- 16 GB of weights.
- The M1 on 2026-12-17, counted as the M3's (export v9; a step 11.3 s at 1024 × 1024, 3.3 s at 512 × 512).
- On the Snapdragon X2 Plus's ggml-hexagon the text encoder and the DiT run there and the VAE on QNN, all held: the text 0.2 s, a step 2.9–3.5 s, the VAE 8 s. Its 13.7 GB (the weights 6.8 GB, the VAE's two stages held about 2.3 GB) does not fit a 16 GB machine, so machines below 32 GB run it on QNN. QNN loads its text encoder's programs and the VAE's second stage again for each picture: 99–109 s a picture from programs converted on the machine, 177–191 s from the QNN package. A 3:2 picture (1248 × 832) takes 22.9 s.
- A layer of the [layers](/bonsaiai/samples/layers/) sample (FLUX.2 klein drawing what the layer hid) takes about a minute at 1024 × 1024 on AMD; on an M3, 39 s at 512 × 512 and 89 s at 1024 × 1024.
- First run: about 6 hours on an M1 and 2 h 55 min on the M3 (2026-12-16), its 13 DiT programs and the VAE compiled on the device. AMD downloads the converted model (12.5 GB). Nothing is compiled on the Snapdragon X2 Plus's ggml-hexagon (32 GB and up); QNN takes about 45 minutes, its edits about 2.5 hours more, where no package is downloaded.

### FLUX.3 klein

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| 512 × 512 (s) | 74 | | 29 | 32 | |
| 1024 × 1024 (s) | 285 | | 122 | 102–103 | 63–72 (32 GB and up; QNN 414–457) |
| Memory, 512 × 512 | | | | 2.7 GB | |
| Memory, 1024 × 1024 | | | | 4.1 GB | 14.9–15.0 GB (32 GB and up); 3.0–4.2 GB on QNN |
| Power, 1024 × 1024 | | | | 1.95 kJ a picture | 0.95–1.03 kJ a picture (QNN 5.0–7.4 kJ) |

- 20 GB of weights. The text encoder and the DiT run on ggml-hexagon on the Snapdragon X2 Plus.
- The M1's and the M3's are records of the development version of 2026-11 (the M1's 2026-11-25). The Ryzen AI 9 365's 1024 × 1024 on 2026-12-16, the second picture and after with the model loaded; a step takes 1.7 s at 512 × 512 and 5.8 s at 1024 × 1024.
- First run: about 50 minutes on a Mac. About an hour on the Snapdragon X2 Plus; the VAE's alone on ggml-hexagon (32 GB and up).

### Ming-Image-0.2-Design

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| 512 × 512 (s) | 69–70 | | | | |
| 1024 × 1024 (s) | 193 | | | 111–113 | 92 (32 GB and up; QNN 675–678) |
| Memory, 1024 × 1024 | 3.5 GB | | | 5.1 GB | 9.1 GB (32 GB and up); 2.5 GB on QNN |
| Power, 1024 × 1024 | | | | 2.05 kJ a picture | 1.30–1.32 kJ a picture (QNN 7.9–8.2 kJ) |

- The M1 on 2026-12-17, the command from start to end (its load included, after the compilation): the prompt 3.9 s (Ling 3.4 s), 11 steps of 17.0 s (5.9 s at 512 × 512). The memory is the peak over both sizes.
- The Ryzen AI 9 365 on 2026-12-16, the second picture and after with the model loaded; 9.5 s a step.
- On the Snapdragon X2 Plus the DiT runs on ggml-hexagon, Ling runs its experts on the CPU, and its other parts and the VAE stay on QNN.
- First run: 8 h 39 min on the M1 (its 11 DiT groups and the VAE compiled on the device); about an hour on the Snapdragon X2 Plus, its edits about 11 hours; the DiT is not compiled on ggml-hexagon.

### Anima

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Turbo, 512 × 512 (s) | steps 7.5 | | 7.6 | 9.4 | 3.6 |
| Turbo, 1024 × 1024 (s) | 48–49 | | 32 | 31 | 19 (QNN 64–65) |
| Aesthetic, 1024 × 1024 (s) | steps 231–237 | | 156 | 142 | 90 |
| Memory, Turbo, 512 × 512 | | | 1.1 GB | | |
| Memory, Turbo, 1024 × 1024 | 4.8 GB | | 3.3 GB | 1.7 GB | 6.2–6.4 GB (QNN 7.4 GB) |
| Memory, Aesthetic, 1024 × 1024 | | | 3.2 GB | | |
| Power, Turbo, 512 × 512 | | | about 0.11 kJ a picture (15.5 W) | | |
| Power, Turbo, 1024 × 1024 | | | about 0.57 kJ a picture (17.9 W) | 0.56 kJ a picture | 0.27–0.29 kJ a picture (QNN 0.61–0.72 kJ) |
| Power, Aesthetic, 1024 × 1024 | | | about 3.3 kJ a picture (21.3 W) | 2.7 kJ a picture | |

- The M3 (2026-12-16): the command from start to end (its load included, after the compilation). Turbo at 1024 × 1024 takes 8 steps of 3.7 s; Aesthetic 25 steps of 6.2 s, its DiT run twice a step for the guidance. Aesthetic's first compilation took about 1 h 20 min on the M3.
- The M1's are records of the development version of 2026-11. Turbo's 1024 × 1024 is the steps' and the VAE's seconds, "steps" the steps' alone: both a few seconds short of the whole command.
- The Ryzen AI 9 365 on 2026-12-16, the second picture and after with the model loaded: a Turbo step takes 0.8 s (512 × 512) and 3.3 s (1024 × 1024). Aesthetic runs its DiT twice in 17 of its 25 steps (6.5 s, the others 3.3 s).
- The DiT runs on ggml-hexagon on the Snapdragon X2 Plus. A 3:2 Turbo picture (1248 × 832) takes 18.0 s (31–32 s on the Ryzen AI 9 365).

## Recognition

Seconds for a picture. The M1 and the Ryzen AI 9 365 on 2026-12-16, the second run and after with the model loaded; the Snapdragon X2 Plus on ggml-hexagon (2026-12-14 to 15; QNN in brackets).

| Model | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| SigLIP 2 base, a picture's labels | 0.014 | | 0.0073–0.0079 | 0.09 | 0.015 (QNN 0.021–0.026) |
| SigLIP 2 large | 0.047 | | 0.033–0.036 | 0.21 | 0.034 (QNN 0.057–0.078) |
| Depth Anything 3 SMALL | does not run (part of its ViT is placed on the GPU) | | 0.1 | 0.3 | 0.37–0.43 (QNN 0.49–0.53) |
| Depth Anything 3 MONO-LARGE | 0.46–0.50 | | 0.4 | 1.0 | 0.57–0.67 (QNN 0.81–0.89) |
| MoGe-2 ViT-S | 0.43–0.45 | | 0.4 | 2.5 | 1.40–1.55 (QNN 1.62–1.72) |
| MoGe-2 ViT-L | 1.5–1.6 | | 1.2 | 3.4 | 1.88–1.95 (QNN 2.24–2.27) |
| EfficientSAM-Ti, a picture and a point | 0.57–0.59 | | 0.50 | 0.73–0.77 | 0.39–0.47 (QNN 0.39–0.50) |
| EfficientSAM-S | 0.85–0.90 | | 0.75 | 0.86–0.91 | 0.48–0.52 (QNN 0.58–0.84) |

Memory (the M3, the peak of the process and the Neural Engine together): SigLIP 2 large 0.79 GB, Depth Anything 3 SMALL 0.27 GB, MONO-LARGE 0.86 GB, MoGe-2 ViT-S 0.83 GB, ViT-L 1.44 GB, EfficientSAM-Ti 0.26 GB, S 0.32 GB.

- The M3's SigLIP 2: a picture while it keeps running (Core AI); a process's first picture takes 0.032 s with base and 0.071 s with large. The M3's other figures are a process's first picture.
- Embedding SigLIP 2's 444 default labels takes 1.3 s with base and 3.9 s with large on an M1, 1.7–2.0 and 4.0–4.8 s on an M3, 7.4 and 19 s on the Ryzen AI 9 365, 1.5 and 3.8 s on the Snapdragon X2 Plus (QNN 2.1–5.0 and 6.6–7.7 s).
- MoGe-2 runs at 700 × 700 on the Ryzen AI 9 365, about half of its time in the heads.

### PLaMo-Embedding-1B

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Searching 200 documents (s) | 10.5 | | | 36 | 5.5–5.8 (QNN 26.4–26.5) |
| Memory | 1.1 GB | | | 2.2 GB | 1.2 GB (QNN 4.1 GB) |
| Power, searching 200 documents | | | | | 174–188 J (QNN 542–565 J) |

- 200 documents (docs/design's Japanese, about 20,000 characters) and 10 queries; documents of about 17,000 characters on the M1. 0.18 s a document on the Ryzen AI 9 365.

## Speech and sound

How many times faster than real time.

### Transcription

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| Cohere Transcribe 2.0 2B | 17 | | 32 | 8.7–8.8 | 74–83 (QNN about 20) |
| Cohere Transcribe 2.0 nano | 35 | | 50–62 | 17.5–17.7 | 76–100 (QNN about 35) |
| Whisper large-v3-turbo | 17.5 | | 25 | 14.3 | 66 (QNN about 25) |
| Memory | | | 2B 2.6 GB, nano 1.2 GB, Whisper 1.4 GB | | |
| Power, a minute of speech | | | 2B about 28 J (14.9 W), nano about 16 J (13.7 W), Whisper about 39 J (16.6 W) | | |

- The M3 (2026-12-14) read 133 s of English (the README read by macOS's `say`) in 4.1–4.2 s with the 2B and 2.1–2.2 s with nano. On 2026-12-16 it read 233.5 s of English in 7.4 s with the 2B, 4.6 s with nano (which took the word "日本語" at the start for Japanese and wrote Japanese) and 9.2 s with Whisper large-v3-turbo.
- The Snapdragon X2 Plus (ggml-hexagon, 2026-12-14) read 53 s of English in 0.64–0.72 s with the 2B (QNN 2.48–2.69 s), 0.53–0.70 s with nano (QNN 1.50–1.57 s) and 0.80–0.82 s with Whisper large-v3-turbo (QNN 2.14–2.19 s).
- The M1 (2026-12-16) read 157 s of English (the README read by `say`) in 9.3–9.5 s with the 2B, 4.5 s with nano and 9.0 s with Whisper large-v3-turbo.
- The Ryzen AI 9 365 (2026-12-16) read 47.7 s of English (read out by Supertonic 3) in 5.4–5.5 s with the 2B, 2.7 s with nano and 3.3 s with Whisper large-v3-turbo.

### Speech

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| LFM3-Audio | 1.6 | | 1.7 | 0.8 | 3.3–3.4 (QNN 1.8–1.9) |
| Supertonic 3 | 77–79 | | 81 | 7.5 | 20 (QNN) |
| Memory | | | LFM3-Audio 2.3 GB, Supertonic 3 0.71 GB | | |
| Power | | | LFM3-Audio about 8.5 J a second of speech (14.6 W) | | |

- The M1 (2026-12-16): LFM3-Audio spoke 6.6–7.0 s in 4.1–4.4 s, Supertonic 3 6.3 s in 0.08 s.
- The Ryzen AI 9 365 (2026-12-16): LFM3-Audio spoke 6.1 s in 7.6–8.1 s (the text model 5.2 s, the depthformer 2.2–2.6 s), Supertonic 3 47.7 s in 6.4 s.
- LFM3-Audio spoke 7.0 s in 2.1 s on the Snapdragon X2 Plus (24 ms a frame against QNN's 43).
- The M3 (2026-12-16) spoke two English sentences: 15.5 s of speech in 9.0 s with LFM3-Audio (the language model 5.9 s, the depthformer 2.7 s) and 15.6 s in 0.19 s with Supertonic 3.

### Music (Magenta RealTime 2)

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| As a stream | 1.4 | | 2.1–2.2 | 1.0 | 2.7 (QNN) |
| Memory | | | 0.99 GB | | |
| Power, 30 s | | | about 0.20 kJ (14.5 W) | | |

- The M3 (2026-12-14) made 30 s in 13–14 s.
- The Ryzen AI 9 365 (2026-12-16) runs the language model on the CPU and the decoder on the NPU: 30 s in 28–29 s.

### Sound effects

| | M1 | M2 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|---|
| 100 steps | 10 s in 5 min 15 s (3.2 s a step) | | 30 s in 3 min 7 s (1.9 s a step), 10 s in 3 min 3 s (1.8 s a step) | 10 s in 3 min 11 s (1.9 s a step) | 10 s in 175–188 s (QNN 474–505 s); the prompt 4 s (QNN 35 s) |
| Memory, 10 s | 4.8 GB | | 2.9 GB | 9.1 GB | 5.2 GB (QNN 3.9 GB) |
| Power, 10 s | | | about 3.4 kJ (18.5 W) | 3.3 kJ | 2.5–2.7 kJ (QNN 4.8–5.8 kJ) |

- The M3's 30 s on 2026-12-14 and 10 s on 2026-12-16; the M1 and the Ryzen AI 9 365 on 2026-12-16; the Snapdragon X2 Plus on ggml-hexagon on 2026-12-15.
- First run: about 13 minutes on an M1 (the download included); about an hour and a half on the Snapdragon X2 Plus, where the DiT is not compiled on ggml-hexagon.

## By machine

- The NPU does about 1 TFLOP per joule on an M3, the CPU 0.25.
- On AMD the first run downloads the converted model, or exports it with IRON when no source has it. After `--idle` (5 minutes) without a request the AMD NPU's memory is given back, and the next request loads again in 1–2 s.
- On a Snapdragon machine a model compiled before starts in 12 s instead of a minute.

[NPUs](/bonsaiai/npus/) has what each NPU does well and badly.
