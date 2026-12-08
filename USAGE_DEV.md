# Developer commands (bonsaiai-dev)

[日本語](USAGE_DEV.ja.md)

Commands to check that things work, measure, and convert and check models.

## Check report

It checks whether BonsaiAI runs on the NPU at hand and writes the result as Markdown that can be pasted as is. The test models are embedded in the program, so it runs from anywhere in the repository.

```bash
go run ./cmd/bonsaiai-dev report -o report.md
```

- For each device found, it compiles the models for that backend in strict mode, compares the results with fp32 references and measures the run time
- It also shows how loading the Level Zero loader went, which tells why an Intel NPU is not found
- `-json report.json` writes JSON too. `-n` sets the number of measurement runs, `-power low` and the like the power policy, and `-cache DIR` the compile cache
- On AMD, `-xclbin final.xclbin -insts insts.bin` runs a design built from mlir-aie's `programming_examples/basic/passthrough_dmas` and checks its output (the arguments in order: opcode, instr, ninstr, input, unused, output)
- It exits with code 2 when something fails, and 1 when no NPU is found

On macOS, `go run ./cmd/bonsaiai-dev powerbench` measures the energy of one call of a Core ML model with powermetrics. It asks for the sudo password once at the start. See [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) for details.

## Converting and checking models

`go run ./cmd/bonsaiai-dev convert` converts Hugging Face checkpoints (safetensors or GGUF) to `.mlpackage` for the Neural Engine without Python. It supports the following. The steps for porting are in `.claude/skills/port-architecture`, and how to choose source models and the Neural Engine's limits are in [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md).

- LFM3 (including judge models such as d1-2B), LFM3-VL's vision encoder, LFM3-Audio / LFM3-Omni's audio encoder and audio output
- Gemma 4 (gemma-4-E2B-it)
- Qwen3.5 (the text part of Qwen3.5-4B and others; checked on the CPU only), Qwen3 (Qwen3-0.6B and 1.7B; `bonsaiai-chat -m qwen3`)
- Qwen3.5-MoE / Qwen3.6 (`qwen3_5_moe`: Qwen3.6-35B-A3B; Core AI only, the experts on the CPU in MXFP4 from a checkpoint `bonsaiai-dev mxfp4` writes; no longer in the catalog: Qwen4-35B-A3B, `qwen4_moe`, replaced it)
- BERT style encoders, PLaMo-Embedding-1B
- PLaMo 3 (PLaMo 3 Translate 2B; checked on the CPU and OpenVINO's CPU only; `bonsaiai-chat -m plamo-3-translate-2b` translates)
- Whisper (whisper-large-v3-turbo; the audio encoder is `-arch whisper-encoder`, the cross attention keys and values `-arch whisper-cross`)

Other commands:

- `bonsaiai-dev mxfp4 -o DIR hf:Qwen/Qwen3.6-35B-A3B`: writes a Qwen3.5-MoE checkpoint whose experts are 4 bit MXFP4 (17 GB of the release's 64 GB of bf16 experts), reading the release a layer at a time with Range requests, so the 72 GB are never on the disk; a directory works as the source too, and a run cut off goes on where it stopped
- `bonsaiai-dev check`: runs a converted graph on the CPU in fp32 and checks it layer by layer against a reference from the Hugging Face implementation (`tools/ref/ref_logits.py`). No Mac is needed
- `bonsaiai-dev generate`: generates text with a converted causal LM (the tokenizer is Go too). Converted with `-cache N` it has a KV cache and can write long texts (LFM3-1.7B on an M3 with a cache of 1024: 20.6 ms a token)
- `bonsaiai-dev formats`: compares the accuracy and speed of each weight format (int8, int4-g128, int4) on the NPU

## Measuring the NPU (probe)

`go run ./cmd/bonsaiai-dev probe` measures the NPU with models it generates. It builds in Go a model of the same shape as an LLM generating one token, and first measures the speed of each format (fp16, int8, lut4, int4 on Apple; fp16, int8, int4 on Intel) with 0.5B and 1B weights (`bench`). Then it grows the model and narrows down by bisection where it falls off the NPU, loads several models just under that point at once, and checks whether the limit is per model or in total (`limit`). It needs no Python, no model files and no root, and runs without cloning with the one line below. The results are written to `npuprobe-<machine>-<time>.md`.

```bash
go run github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev@latest probe
```

With `bench` or `limit` it does only one of them. To also measure the energy per token on Apple, use `go run ./cmd/bonsaiai-dev powerbench -decode 8,16 -gpu` (it needs sudo). The steps for each machine, how to read the results and the results so far are in [PROBE.md](PROBE.md).

To try it on a Windows machine without Go, take along an executable built on a machine with Go.

```bash
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -o bonsaiai-dev.exe ./cmd/bonsaiai-dev
```

## Measuring the coding agent (agentbench)

`bonsaiai-dev agentbench` has `bonsaiai-chat agent` solve practice exercises of Exercism (MIT license) and scores them. It is for comparing the agent on the same problems before and after a change to its loop or its prompt. It needs a model and an NPU and takes from tens of minutes to hours, so it is not part of `go test`. The method follows the evaluation of [parmanu](https://github.com/dadwritestech/parmanu).

```sh
go build -o bonsaiai-chat ./cmd/bonsaiai-chat          # of the checkout to measure
go run ./cmd/bonsaiai-dev agentbench fetch             # the Go and Python tracks at pinned commits (agentbench/tracks)
go run ./cmd/bonsaiai-dev agentbench verify            # check the problems without a model
go run ./cmd/bonsaiai-dev agentbench run -m gemma-4-E2B-it --chat ./bonsaiai-chat
go run ./cmd/bonsaiai-dev agentbench report
```

- There are 130 problems, fixed in `cmd/bonsaiai-dev/agentbench/problems.txt`: for each of Go and Python, the 60 easiest (`easy`) and 5 that are in Aider's polyglot benchmark (`polyglot`). The polyglot ones were chosen there as problems the largest models solve 5 to 50 % of, and are here as a ceiling
- A fixed split divides them into a dev split (`dev`, a third of each language's problems of each tier, 44 in all) and 86 that are not tuned on (`heldout`). `run` takes `dev` by default; `--split heldout` is for once, when the dev numbers are final. `list` shows the problems and their split
- `verify` checks for each problem that its tests fail on the stub and pass on the track's example solution. On a machine where a problem does not pass because of another version of the language, that problem cannot be measured with (all 130 pass with Go 1.27 and Python 3.15)
- The agent works in a copy of the exercise without the example solution and the instructions. The task is the exercise's instructions with the closing words of Aider's benchmark, and the test command is in `AGENTS.md`. Scoring moves only the solution files from the agent's copy into a fresh copy and runs the tests there, so tests or build files the agent changed do not affect the result
- `--config` chooses how the agent runs: `check` (the default) gives the test command to `--check`, `plain` has the four tools alone and no check (`--no-check`: the agent finds one for the directory otherwise), and `tool` adds the tool `check` for the model to register the command (`--no-check` too). Flags of `bonsaiai-chat agent` are added as `--agent-arg=--no-think` (they are not in a result's key, so use another `--out` for other flags)
- A result is one line for a problem, added to `agentbench/results.jsonl`. Problems that have a result for the model and the config are skipped, so a run that was stopped goes on where it stopped; removing a line, or `--rerun`, runs a problem again. Each problem's files stay in `agentbench/work/CONFIG/MODEL/LANG/NAME` (the agent's copy `repo`, its output `agent.log`, its requests `dump`, the copy that was scored `score`)
- A problem has `--wall-min` minutes (10 by default); after them the agent is stopped and what it has written is scored
- `report` prints two tables by model and config. The first has the problems solved (with a 95 % Wilson interval), the count by tier, the answers that said the work was done while the tests failed (false claims), and the runs that changed a test file. The second has the mean time, rounds and tokens generated, the most tokens the conversation reached, and the runs in which old results were folded, the answer was cut or the conversation did not fit, the task ended in a loop or at the limit of rounds, the time ran out, the answer was empty, an answer was sent back while the check failed, and the task ended with the check still failing (which the agent reports with exit status 1)
- `rescore` reads the results again from the files that were kept and scores them again, without running the model. It is for a change on the side of the runner, such as how it reads whether an answer says the work is done
- The agent runs with `--yes`. On Linux its commands are confined to the working directory (Landlock); on macOS and Windows there are only the guards that refuse commands that change files outside it

## Diagnostics

```bash
go run ./cmd/bonsaiai-dev info -model internal/fixtures/coreml/linear_relu_fp16.mlpackage
```
