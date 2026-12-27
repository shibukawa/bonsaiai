package chat

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// A model's block drafter is named by its recipe (model-recipes.yaml's apple.convert):
//
//	drafter: OWNER/NAME@COMMIT   the drafter's repository (config.json, model.safetensors, and
//	                             Lottolabs' draft_vocab.json)
//	drafter_head: TENSOR         the target's output layer the drafter scores with, when not its
//	                             own name of it (Gemma 4's model.language_model.embed_tokens.weight)
//	drafter_vocab: all           a DFlash2 drafter's output layer over the whole vocabulary, not the
//	                             rows draftVocab keeps (Gemma 4: they keep 22 %, not its code)
//
// With drafts (Setup.Draft) and no multi-token prediction layer, the model's programs then
// output the features the drafter reads (the Arch param taps, named -taps…) and the drafter is
// converted into an export of its own beside them (convertDrafter).

// drafterPlan is the drafter a chat plan converts: its repository and config, the target's
// output layer it reads, and its export.
type drafterPlan struct {
	repo   string
	spec   *dflashSpec
	head   string
	all    bool
	out    string  // the export, NAME.coreai
	p      program // its record and slot
	config string  // the drafter's config.json, fetched
}

// planDrafter is the drafter the run s of the model (architecture a) converts into pdir for
// backend, nil for none: none without drafts, with the multi-token prediction layer's, with
// BONSAIAI_DEV=dflash=0, or for a recipe that names none.
func planDrafter(ctx context.Context, s Setup, a *llm.Arch, backend, mtp, pdir string) (*drafterPlan, error) {
	if backend != llm.BackendCoreAI || s.Draft <= 1 || s.MTP == MTPOff || mtp != "" || devenv.IsOff("dflash") {
		return nil, nil
	}
	repo := cmp.Or(s.Drafter, RecipeValue(s.Name, s.Repo, backend, "drafter"))
	if repo == "" {
		return nil, nil
	}
	if !hasParam(a, "taps") {
		return nil, fmt.Errorf("chat: %s's recipe names a drafter (%s), but %s's programs cannot give it the model's features (no param taps)", s.Name, repo, a.Name)
	}
	base, rev, _ := strings.Cut(repo, "@")
	if len(rev) < 8 {
		return nil, fmt.Errorf("chat: %s's drafter %s is not pinned to a commit (OWNER/NAME@COMMIT)", s.Name, repo)
	}
	config, err := fetch(ctx, repo, "config.json", s.Log)
	if err != nil {
		return nil, fmt.Errorf("chat: %s's drafter (%s): %w", s.Name, base, err)
	}
	spec, err := loadDFlashConfig(config)
	if err != nil {
		return nil, err
	}
	d := &drafterPlan{repo: repo, spec: spec, config: config, head: RecipeValue(s.Name, s.Repo, backend, "drafter_head"),
		all: RecipeValue(s.Name, s.Repo, backend, "drafter_vocab") == "all"}
	vocab := "dv"
	switch {
	case spec.a4 != nil:
		// its own clusters' tokens (on the host) and the target's positions it sees
		vocab = fmt.Sprintf("c%d-k%d", spec.a4.Centroids, assistCache)
	case spec.d2 != nil && d.all:
		vocab = "vall"
	case spec.d2 != nil:
		vocab = draftVocabRule
	}
	format := "lut8"
	if spec.a4 != nil {
		format = "fp16" // convertAssistant
	}
	name := fmt.Sprintf("%s%s-%s-%s-%s", spec.arch().Name, spec.arch().Rev(), format, rev[:8], vocab)
	d.out = filepath.Join(pdir, name+programExt(backend))
	d.p = program{backend: backend, arch: spec.arch().Name, format: format,
		record: map[string]any{"drafter": repo, "taps": spec.tapsParam(), "drafter_head": d.head, "drafter_vocab": vocab}}
	return d, nil
}

// bytes is about what the drafter's program holds on the Neural Engine: its weights in lut8 and
// its output layer in lut6 over rows of the vocabulary (Gemma 4 E2B's 262144: 0.47 GiB measured,
// this 0.45; LFM3-1.7B's 65536: 0.24 and 0.24).
func (s *dflashSpec) bytes(rows int) int64 {
	if a := s.a4; a != nil {
		// lut8 weights: pre_projection, the layers' queries, outputs and MLPs, post_projection and
		// the centroids (its embedding table is the host's)
		d, c := int64(a.Text.HiddenSize), &a.Text
		n := d*int64(2*a.BackboneHidden) + d*int64(a.BackboneHidden) + d*int64(a.Centroids)
		for _, lt := range c.LayerTypes {
			n += 2*d*int64(c.NumHeads*c.HeadDimOf(lt)) + 3*d*int64(c.IntermediateSize)
		}
		return n
	}
	h := int64(s.hidden())
	var q, kv, ffn int64
	if s.l3 != nil {
		q, kv, ffn = int64(s.l3.NumHeads*s.l3.HeadDim), int64(s.l3.NumKVHeads*s.l3.HeadDim), int64(s.l3.IntermediateSize)
	} else {
		q, kv, ffn = int64(s.d2.NumHeads*s.d2.HeadDim), int64(s.d2.NumKVHeads*s.d2.HeadDim), int64(s.d2.IntermediateSize)
	}
	layer := 2*h*q + 2*h*kv + 3*h*ffn
	return int64(s.layers())*layer + int64(s.features())*h + int64(rows)*h*3/4
}

// rows is the rows of the target's output layer the drafter's program has, of a target of
// vocab tokens.
func (d *drafterPlan) rows(vocab int) int {
	switch {
	case d.spec.l3 != nil:
		return d.spec.l3.DraftVocab
	case d.all:
		return vocab
	}
	return vocab / 4 // draftVocab's (dv2): Gemma 4's 57312 of 262144, Qwen4's 74272 of 248320
}

// dflashPromptRows reports whether the programs that read prompts give the drafter every row's
// features: a model whose later layers write no cache (Gemma 4's) then has a program of the last
// row's logits, which computes every row up to the last tap, not one that writes the caches
// alone. Only with BONSAIAI_DEV=dflash.prompt=rows: a prompt of 2020 tokens took Gemma 4 E2B
// 1.31-1.37 s against 0.37-0.42, and its drafter's context starts as well with the rows the
// program that generates reads (41.7 tokens/s after it, 26.8 with every row's features).
func dflashPromptRows(d *drafterPlan) bool {
	return d != nil && devenv.Value("dflash.prompt") == "rows"
}

// convertDrafter writes the drafter's export d.out (from a source when one has it, else
// converted here from the drafter's checkpoint with the target's output layer, of the target's
// checkpoint weights, of architecture a, and tokenizer tok) and returns its program: model.aimodel, beside it the
// drafter's config.json (drafterConfigFile), the rows of the target's output layer the program has
// (draft-vocab.json) and a DFlash2 drafter's selector (selectorFile).
func convertDrafter(ctx context.Context, d *drafterPlan, a *llm.Arch, weights, tok string, checkpoint func() (string, error), log io.Writer) (string, error) {
	out, done := d.out, doneFile(d.out)
	converted(ctx, out) // from the shared layers when one has it
	if p, ok := cache.ReadDone(done); ok {
		return p, nil
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	if llm.Starting != nil {
		llm.Starting(ctx, out)
	}
	unlock, err := cache.Lock(ctx, out, filepath.Base(out), log)
	if err != nil {
		return "", err
	}
	defer unlock()
	if p, ok := cache.ReadDone(done); ok {
		return p, nil
	}
	files := []string{"model.safetensors"}
	if d.spec.l3 != nil {
		files = append(files, "draft_vocab.json")
	}
	got := map[string]string{"config.json": d.config}
	for _, f := range files {
		if got[f], err = fetch(ctx, d.repo, f, log); err != nil {
			return "", fmt.Errorf("chat: the drafter %s: %w", d.repo, err)
		}
	}
	if _, err := checkpoint(); err != nil {
		return "", err
	}
	tk, err := tokenizer.Load(tok)
	if err != nil {
		return "", err
	}
	target, err := llm.OpenWeights(weights, a)
	if err != nil {
		return "", err
	}
	defer target.Close()
	if err := freshDir(out); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converting %s for %s (the block drafter %s, lut8); this takes a minute or two\n", filepath.Base(out), targetName(llm.BackendCoreAI), d.repo)
	path, err := convertDrafterProgram(out, got, target, d.head, d.all, tk, log)
	if err != nil {
		return "", err
	}
	if err := recordBuild(out, d.p); err != nil {
		return "", err
	}
	if err := cache.WriteDone(done, path); err != nil {
		return "", err
	}
	shareExport(ctx, out, false)
	return path, nil
}

// convertDrafterProgram converts the drafter of files (config.json, model.safetensors, and
// Lottolabs' draft_vocab.json) into the export dir out: its program (model.aimodel) with the
// target's output layer, head of target (its tied embedding table, "" for the drafter's own name
// of it) over a part of tok's vocabulary (draft-vocab.json: a DFlash2 drafter's the rows
// draftVocab keeps, or every row when all; Lottolabs' its draft_vocab.json), the drafter's
// config.json and a DFlash2 drafter's selector. The weights in lut8, the output layer in lut6 a
// row scale.
func convertDrafterProgram(out string, files map[string]string, target llm.Weights, head string, all bool, tok *tokenizer.Tokenizer, log io.Writer) (string, error) {
	raw, err := os.ReadFile(files["config.json"])
	if err != nil {
		return "", err
	}
	s, err := parseDFlashConfig(raw)
	if err != nil {
		return "", err
	}
	own, err := llm.OpenWeights(files["model.safetensors"], s.arch())
	if err != nil {
		return "", err
	}
	defer own.Close()
	if s.a4 != nil {
		return convertAssistant(out, files, raw, s, own, log)
	}
	if s.d2 != nil {
		// a Liquid AI drafter's tensors under the names the program reads (dflash2.LiquidWeights)
		own = s.d2.LiquidWeights(own)
	}
	var ids []int32
	if s.l3 != nil {
		b, err := os.ReadFile(files["draft_vocab.json"])
		if err != nil {
			return "", fmt.Errorf("chat: the drafter's vocabulary: %w", err)
		}
		if err := json.Unmarshal(b, &ids); err != nil {
			return "", fmt.Errorf("chat: draft_vocab.json: %w", err)
		}
		n := tok.VocabSize()
		for _, id := range ids {
			if id < 0 || int(id) >= n {
				return "", fmt.Errorf("chat: draft_vocab.json has %d, outside the vocabulary of %d", id, n)
			}
		}
		if len(ids) != s.l3.DraftVocab {
			return "", fmt.Errorf("chat: draft_vocab.json has %d tokens, config.json says %d", len(ids), s.l3.DraftVocab)
		}
		s.l3.VocabSize = n
		if head != "" {
			s.l3.Head = head
		}
		head = s.l3.Head
	} else {
		if head != "" {
			s.d2.Head = head
		}
		head = s.d2.Head
		if !all {
			if ids = draftVocab(tok); ids == nil {
				return "", fmt.Errorf("chat: no part of the vocabulary for the drafter's output layer")
			}
		}
	}
	if ids != nil {
		if err := writeDraftVocab(out, ids); err != nil {
			return "", err
		}
	}
	if err := os.WriteFile(filepath.Join(out, drafterConfigFile), raw, 0o644); err != nil {
		return "", err
	}
	if s.d2 != nil {
		if err := writeSelector(filepath.Join(out, selectorFile), files["model.safetensors"]); err != nil {
			return "", err
		}
	}
	opts := llm.Options{Backend: llm.BackendCoreAI, Seq: s.block(), Cache: s.ring(), Format: "lut8", Quant: "kmeans-minmax", Group: 16,
		FormatFor: []string{head + "=lut6r"}, HeadRows: ids}
	return llm.Convert(s.arch(), s.model(), mergedWeights{own, target}, filepath.Join(out, "model.aimodel"), "none", 0, opts, log)
}

// writeSelector copies a DFlash2 drafter's candidate selector (its two codebooks) out of its
// checkpoint ckpt into path, which the host maps (dflash2.OpenSelector).
func writeSelector(path, ckpt string) error {
	f, err := safetensors.Open(ckpt)
	if err != nil {
		return err
	}
	defer f.Close()
	var ts []safetensors.Out
	for _, name := range []string{"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"} {
		r, t, err := f.Section(name)
		if err != nil {
			return fmt.Errorf("chat: the drafter's checkpoint: %w", err)
		}
		ts = append(ts, safetensors.Out{Name: name, DType: t.DType, Shape: t.Shape, Size: r.Size(), Data: r})
	}
	return safetensors.Write(path, ts, nil)
}

// mergedWeights reads each tensor from the first of its checkpoints that has it.
type mergedWeights []llm.Weights

func (m mergedWeights) Get(name string) ([]float32, []int, error) {
	var first error
	for _, w := range m {
		v, s, err := w.Get(name)
		if err == nil {
			return v, s, nil
		}
		first = cmpErr(first, err)
	}
	return nil, nil, first
}

func (m mergedWeights) Rows(name string, begin, end int) ([]float32, error) {
	var first error
	for _, w := range m {
		v, err := w.Rows(name, begin, end)
		if err == nil {
			return v, nil
		}
		first = cmpErr(first, err)
	}
	return nil, first
}

func (m mergedWeights) Source() string { return m[0].Source() }
func (m mergedWeights) Close() error   { return nil }

// convertAssistant writes a Gemma 4 MTP assistant's export into out (assist.go): its config.json
// (drafterConfigFile), assistantFile (its embedding table and its clusters' tokens, from its
// checkpoint) and the program of a step over the target's last assistCache positions, in fp16:
// its weights are 12 M values (24 MB), and lut8's tables put a step's outputs 9-12 % off PyTorch's
// (fp16 0.4-0.9 %, gemma4's TestAssistantAgainstTorch).
func convertAssistant(out string, files map[string]string, raw []byte, s *dflashSpec, own llm.Weights, log io.Writer) (string, error) {
	if err := os.WriteFile(filepath.Join(out, drafterConfigFile), raw, 0o644); err != nil {
		return "", err
	}
	f, err := safetensors.Open(files["model.safetensors"])
	if err != nil {
		return "", err
	}
	defer f.Close()
	var ts []safetensors.Out
	for _, name := range []string{s.a4.Embedding(), "masked_embedding.token_ordering"} {
		r, t, err := f.Section(name)
		if err != nil {
			return "", fmt.Errorf("chat: the assistant's checkpoint: %w", err)
		}
		ts = append(ts, safetensors.Out{Name: name, DType: t.DType, Shape: t.Shape, Size: r.Size(), Data: r})
	}
	if err := safetensors.Write(filepath.Join(out, assistantFile), ts, nil); err != nil {
		return "", err
	}
	opts := llm.Options{Backend: llm.BackendCoreAI, Seq: 1, Cache: assistCache, Format: "fp16"}
	return llm.Convert(s.arch(), s.model(), own, filepath.Join(out, "model.aimodel"), "none", 0, opts, log)
}
