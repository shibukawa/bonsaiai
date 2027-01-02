// Package dev reads the developers' switches: experiments, measurements and traces, none of them a
// setting of the user's. They are items of one variable, separated by commas:
//
//	BONSAIAI_DEV=moe.time,moe.prefetch=0,ailower.trace
//
// An item is a key (on) or KEY=VALUE; a key's group goes before a dot (moe., iron., coreai.).
// Keys lists them all, with what they do; an item of a key it does not know is told once on
// standard error. The variable is read at each call, so that a test's t.Setenv takes.
//
// They change what a process does for the one who set them: bonsaiaid does not take a client's
// (docs/design/bonsaiaid.md), and a run with them is a run of the developer's own process
// (BONSAIAI_DAEMON=off).
package dev

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Env is the variable.
const Env = "BONSAIAI_DEV"

// Keys are the keys an item may have, with what each does.
var Keys = map[string]string{
	// conversions
	"recipes":            "read the recipes (model-recipes.yaml) on a reader of AMD's or Apple's NPU too, which reads none (its runs take the exports models.yaml pins: chat.runsRecipes)",
	"norecipe":           "tell each read of the recipes (model-recipes.yaml) with where it is: a run of pinned exports should read none (docs/design/self-contained-exports.md)",
	"rewrite":            "OP:WAY[+OP:WAY]: this Mac's programs write OP so, over model-recipes.yaml's rewrite (sin:series, sin:native), in an export of their name (recipe.RewritesFor)",
	"ailower.cut":        "N: ailower lowers only the first N operations, the last one's value the output",
	"ailower.divide":     "lowers x / c as a divide (not times 1 / c), which Core AI's Neural Engine miscomputes (docs/handoff-coreai-vision.md 3)",
	"ailower.notes":      "writes ailower's notes of each operation lowered",
	"ailower.trace":      "traces ailower's lowering",
	"ov.device":          "DEVICE: the OpenVINO device (NPU, CPU, GPU)",
	"ov.precision":       "PRECISION: OpenVINO's inference precision hint",
	"prepare.compilelog": "0 or off: a prepare does not read the Neural Engine compiler's log (log stream) for the functions of a program it has compiled",
	"coreai.debug":       "tells why a prebuilt program's record was not written and why a cached program was compiled again",
	"coreai.units":       "cpu: runs Core AI's programs on its CPU, off the Neural Engine (to tell a lowering's errors from the Neural Engine's)",
	"coreml.units":       "cpu or gpu: loads Core ML's models there instead of the Neural Engine (bonsaiai-dev powerbench's baselines)",
	"coreai.dump":        "DIR: writes every call's outputs to DIR (a folder a call), to compare two runs",
	"coreml.trace":       "traces Core ML's graph calls",
	"qnn.perf":           "burst, poll, burst-nopoll, high, balanced or powersaver: the Hexagon NPU's performance vote, over the power policy's (internal/qnn.Perf)",
	"chain.attnfirst":    "off: on the HTP, a chain's attention programs load after its parts, not before them (the parts then fill the NPU's first process domain and the attention goes into another)",
	"chain.borrowhead":   "off: a program that reads prompts holds its own head, not running the step program's on its last row (internal/llm/chain borrowedHead)",
	"qnn.live":           "set: show the registrations of shared memory with the HTP and the bytes allocated, as they change (internal/backend/qnn)",
	"qnn.reserve":        "MB: the room held for the cache's chunks in the NPU's process domain of the step program's attention while the prompt's programs load (chain.Reserve; 512, 0 for none)",
	"qnn.renew":          "off: keep the HTP backend (its process domain) after the last device and graph closed, instead of making a new one for the next load (internal/backend/qnn)",
	"qnn.enumfree":       "off: keep the HTP backend (its process domain) that finding the devices (Enumerate) made, instead of closing it when no device or graph uses it (internal/backend/qnn)",
	"qnn.shared":         "0: the QNN backend copies every input and output in and out of each call (client buffers) instead of sharing their memory with the HTP (rpcmem)",
	"ai.linger":          "SECONDS: how long bonsaiaid keeps a model after its last client before it unloads it (300; 0 at once)",
	"qnn.poll":           "US: the longest the host polls the Hexagon NPU's RPC for a call's end with qnn.perf=poll, the default vote, in µs (4000)",
	"qnn.opt":            "N: the HTP compiler's optimization level for the graphs QNN builds (3, the default, the most; 0 the driver's own; the compile cache keeps each level's)",
	"timing":             "writes each graph's run time (submit and wait), its arguments' bytes and the time between runs, every 5 seconds, on any backend; IRON's graphs (internal/llm/iron.Graph) a run a command, with their loading, weight reads and copies as asides",
	// bonsaiaid's engine
	"engine.pprof":         "FILE: bonsaiaid's engine writes a CPU profile of its first engine.pprof.seconds (60) to FILE (go tool pprof): the host's time of a run, which timing shows between the graphs' runs",
	"engine.pprof.seconds": "SECONDS: how long engine.pprof profiles (60)",
	// decoding
	"kv":                  "f16, int8 or int4: the format a model split at its attention (llm.Paged: Qwen4's, gpt-oss's) holds its long caches in on the host, over models.yaml's kv (decode.Session.SetKVFormat)",
	"kv.centre":           "1: the keys of the caches a model holds on the host in int8 or int4 (kv) less each channel's mean over the first 128 positions, added back when read",
	"kv.keys":             "f16, int8 or int4: the keys of the caches a model holds on the host (kv) in a format of their own, the values in kv's",
	"idx.gather":          "0: a token's attention that an indexer narrows (llm.Indexed: Qwen4's) reads the whole cache masked, not its chosen positions gathered into one call",
	"mtp.drafts":          "N: the multi-token prediction's drafts a step",
	"mtp.scan.top":        "N: the clusters of the vocabulary the scan of a multi-token prediction layer's hidden state reads (DraftScan; its index's own, a sixth of them)",
	"mtp.units":           "cpu, gpu or ne: the units the multi-token prediction layer's programs run on (Core AI), over the machine's choice",
	"mtp.trace":           "writes each check of drafts on standard error: the token before, the drafts, how many were kept and the token picked after them",
	"routed.draft":        "N: a model whose experts the host runs checks N-1 drafts a call, over its recipe's apple.convert routed_draft (Qwen4-35B-A3B: 2, with its multi-token prediction layer's drafts unless --mtp off; 1 for the programs of a token a call), in exports of this machine's own, not the pinned ones",
	"dflash":              "0: no drafts from the model's block drafter (its recipe's apple.convert drafter: Gemma 4 E2B's DFlash2, LFM3-1.7B's Lottolabs'), the prompt's lookup alone; the programs then do not output its features (taps)",
	"dflash.dump":         "DIR: the block drafter writes every few blocks' inputs and outputs there, for tools/ref/ref_dflash2.py and tools/ref/ref_lfm3dflash.py",
	"dflash.prompt":       "rows: the programs that read prompts give the block drafter every row's features (Gemma 4's computes every row up to the last tap, not the caches alone: slower prompts); else its context starts with the rows the program that generates reads",
	"dflash.catchup":      "N: the most rows of the context the block drafter reads before a block, the last of those pending (128)",
	"dflash.gate":         "0: the block drafter's drafts at every chance, even where its checks advance fewer tokens than they cost",
	"mtp.draftscan":       "0: Core AI's qwen35-mtp scores a part of the vocabulary on the Neural Engine (dv2) in place of its hidden state scored on the CPU over all of it (DraftScan)",
	"store.kvq":           "4, 5 or 6: the prompt store keeps its rows in that many bits a value (not exact; 0, the default, as they are)",
	"iron.drafts":         "0 runs IRON's chat models without drafts",
	"flm.drafts":          "0 runs the models on FastFlowLM's Qwen3.5 overlays without drafts",
	"flm.prompt":          "0 runs a Nemotron-H's prompts on FastFlowLM's Qwen4 decode overlay as decode steps (not in passes on its prefill overlay)",
	"flm.drafter":         "DIR: the DFlash2 drafter (an export's draft/, or vllm/Qwen3.5-4B-DFlash2's release) for a model on FastFlowLM's Qwen3.5 overlays whose export has none; 0: none, even the export's",
	"ggml":                "DIR: on a Snapdragon, a chat model from a folder of model.gguf and tokenizer.json on ggml's graphs BonsaiAI builds (ggml's Hexagon backend, BONSAIAI_GGML_LIB's libraries), in place of its QNN programs",
	"ggml.context":        "N: the positions the cache of a model on ggml's graphs holds (32768)",
	"ggml.device":         "NAME: ggml's device a model on ggml's graphs runs on (HTP0; CPU for comparing)",
	"ggml.trace":          "on: each call of FLUX.2 klein's graphs on ggml logged, its time and the scheduler's splits",
	"ggml.retokenize":     "on: bonsaiai-dev models package's ggml-hexagon packages made from the version before theirs (here or in the sources), its tokenizer as its binary file, the rest as it is",
	"ggml.f16rows":        "N: a call of a model on ggml's decoder graphs of 5 to N rows asks its matrix products for f32 accumulation, ggml-hexagon's FP16 HMX kernels, not W8A8 (32; 0 for none)",
	"ggml.draftgrow":      "N: a check of the prompt's drafts on ggml's models reads N rows, ggml.checkrows after one that kept all its drafts, N again after one that did not (8, 2 built with -tags llamacpp35500; 0 or 1: always ggml.checkrows)",
	"ggml.checkrows":      "N: the most tokens a check of drafts of a model on ggml's decoder graphs reads (2 to 32; 32, gpt-oss and Qwen4 4)",
	"ggml.drafts":         "0: a model on ggml's graphs generates without checking drafts",
	"ggml.mtp":            "1: a model on ggml's graphs drafts with its multi-token prediction layer too (off: from the prompt alone)",
	"ggml.mtp.drafts":     "N: the multi-token prediction layer's drafts a check of a model on ggml's graphs reads (1 to 3, 1)",
	"amd.target":          "amd-xdna1 or amd-xdna2: the process takes its AMD NPU for that generation (cache.AMDTarget, read once at its start), to run another generation's choice of exports, their download and loading on this machine",
	"iron.lookup.cost":    "R: what a check of the prompt lookup's drafts costs on IRON, in decode steps (1.8): a check is made when the tokens it is expected to bring are more",
	"iron.lookup.trace":   "PATH: writes IRON's choice of checking the prompt lookup's drafts, a line a call (tools/amd/probes/draft_analyze.py)",
	"iron.sync":           "waits for each IRON command",
	"iron.flm":            "0: an IRON export with AMD FastFlowLM's decode files (Qwen4 from 48 GB) runs its own decode version, not the overlay",
	"iron.flm.prompt":     "0: such an export's prompts run on its own prompt version, not FastFlowLM's prefill overlay",
	"iron.flm.rows":       "N: the tokens of a pass on FastFlowLM's prefill overlay at most (4 prompt chunks: 1024)",
	"iron.flm.passes":     "N: the passes on FastFlowLM's prefill overlay that run at once (2; 1: one after another)",
	"iron.flm.split":      "N: the tokens from which a prompt's part goes as two passes at once on FastFlowLM's prefill overlay (640)",
	"iron.guess":          "N: an IRON export with places (Qwen4) guesses N of the next layer's experts and copies them in early (8; 0 none)",
	"iron.mtp":            "0: an IRON export's multi-token prediction layer (Qwen4 --mtp) drafts nothing, the prompt's drafts alone",
	"iron.mtp.min":        "P: an IRON MTP draft is checked only when the layer gives it probability P or more (0)",
	"iron.union":          "PATH: writes each IRON check's MoE layer's experts of its rows together, a line a layer (layer, experts, choices)",
	"iron.barrier":        "1 or 0: a step barrier in IRON's runs over the manifest's choice (for measuring)",
	"iron.kv":             "bf16, int8 or int4: how the host keeps Qwen4's sparse attention keys and values, over the machine memory's choice",
	"iron.gptoss.kv":      "int8 (the default), bf16, int4, k8v4 or device: the host copy of the keys and values gpt-oss's decode attention on the host reads (an export with --host-attn); device reads the device's cache in place",
	"iron.gptoss.threads": "the goroutines gpt-oss's int8 decode attention on the host runs on (default: GOMAXPROCS)",
	"iron.timing":         "times IRON's commands",
	"iron.moe.check":      "checks IRON's experts' results against the CPU's",
	"iron.moe.direct":     "1 or 0: IRON's banks read the experts straight from the file or not (by the memory when not set)",
	"cpu.f16":             "rounds the CPU interpreter's values to fp16, to find a program's overflows on the NPU",
	"klein.decode":        "FLUX.2 klein decodes --noise as final latents (a check of the VAE alone)",
	"sfx.frames":          "N: MOSS-SoundEffect denoises over the window of N frames (1500 or 3000) when the export has it and it holds the sound (sfx.LengthFor; to compare windows)",
	// mixtures of experts
	"moe.time":             "the experts' times",
	"moe.prefetch":         "N of the next layer's guessed experts brought in (0: none)",
	"moe.usage":            "PATH: writes the experts a run used (tools/moeusage)",
	"moe.trace":            "PATH: writes the experts each token ran (tools/moeusage/place.py)",
	"moe.pack":             "PATH: runs a host's experts from this pack (bonsaiai-dev lowbit's) in place of the model's",
	"moe.stats":            "PATH: adds the importance of the experts' columns to PATH (bonsaiai-dev lowbit -stats), every row run on the CPU",
	"moe.pipe":             "N: steps of a batch of a routed part's experts run on the CPU while the Neural Engine goes on in a prompt (4; 0: all after the part, the Neural Engine waiting)",
	"moe.wire":             "0: a host's experts not wired whatever the memory (for measuring)",
	"moe.i8mm":             "off: a host's experts in a lowbit format multiply many rows four vectors at a time (lowbit.Rows4), not decoded once for SMMLA",
	"moe.physical":         "GB: a host's experts placed as on a machine of this much memory (for measuring a smaller machine's on a larger)",
	"moe.prefault":         "wait: a host's experts wired with every page in before the first run (for measuring)",
	"moe.prefill":          "0 or cpu: keeps a host's multi-row prefill experts on the CPU instead of offloading hot ones to the Neural Engine",
	"moe.prefill-min-rows": "N: minimum rows an expert takes in a prefill batch to run on the Neural Engine (24)",
	"moe.min-ratio":        "R: skips trailing routed experts whose weight is below R times the top expert's",
	"moe.nocache":          "N (default 2, 0 disables): reads cold experts with layer usage <= N via F_NOCACHE (darwin)",
	"moe.swap":             "N: up to N of a row's lowest chosen experts not in memory go for one in memory of the next ones within moe.swap-margin (chain.near; 0: none)",
	"moe.swap-look":        "N: how many experts after the chosen moe.swap looks at (4)",
	"moe.swap-margin":      "F: how much lower an expert's key (score and bias) moe.swap may take than the one it replaces (0.05)",
	"moe.swap-rows":        "N: moe.swap in calls of at most N rows (1: generation alone)",
	"moe.parallel-shared":  "1: splits Qwen3.5/3.6 shared experts into standalone NPU parts overlapping CPU routed experts",
	"mxfp4.bench":          "LAYERS: the layers TestTokenTime times; cache or wake: runs that benchmark (internal/mxfp4's tests)",
	"mxfp4.workers":        "N: cap mxfp4 worker goroutines (e.g. P-core count to exclude E-core wake latency)",
	"mxfp4.prewake":        "US: wake mxfp4 workers US microseconds before an ANE part feeding MoE finishes (0 disables)",
	"mxfp4.spin":           "US: an idle worker of the host's experts polls this long for the next run before it sleeps (0)",
}

var warned sync.Map

// Get is the value of key's item, and whether there is one (the last when several).
func Get(key string) (string, bool) {
	var v string
	found := false
	for _, it := range strings.Split(os.Getenv(Env), ",") {
		it = strings.TrimSpace(it)
		if it == "" {
			continue
		}
		k, val, _ := strings.Cut(it, "=")
		k = strings.TrimSpace(k)
		if _, known := Keys[k]; !known {
			if _, done := warned.LoadOrStore(k, true); !done {
				fmt.Fprintf(os.Stderr, "%s: %q is not a key bonsaiai knows (internal/dev.Keys)\n", Env, k)
			}
			continue
		}
		if k == key {
			v, found = strings.TrimSpace(val), true
		}
	}
	return v, found
}

// Value is the value of key's item, "" when there is none.
func Value(key string) string {
	v, _ := Get(key)
	return v
}

// On is whether key's item is there with no value or a value other than 0, off, false and no.
func On(key string) bool {
	v, ok := Get(key)
	return ok && !Off(v)
}

// IsOff is whether key's item is there with the value 0, off, false or no.
func IsOff(key string) bool {
	v, ok := Get(key)
	return ok && v != "" && Off(v)
}

// Off is whether v is 0, off, false or no.
func Off(v string) bool {
	return slices.Contains([]string{"0", "off", "false", "no"}, strings.ToLower(v))
}

// Int is key's value as an integer, def when there is none or it is not one.
func Int(key string, def int) int {
	if n, err := strconv.Atoi(Value(key)); err == nil {
		return n
	}
	return def
}
