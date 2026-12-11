package modelimport

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Verdict is what Inspect found of a repository.
type Verdict string

const (
	// Definition: a definition is enough (models new).
	Definition Verdict = "definition"
	// NeedsCode: its structure, its config, its tensors or its tokenizer need code.
	NeedsCode Verdict = "needs-code"
	// Differs: its chat template or its special tokens are not those of the model it extends.
	Differs Verdict = "differs"
)

// ExitCode is the exit status of bonsaiai-dev models inspect for v.
func (v Verdict) ExitCode() int {
	switch v {
	case NeedsCode:
		return 2
	case Differs:
		return 3
	}
	return 0
}

// Check is one thing Inspect or Verify checked.
type Check struct {
	What   string `json:"what"`
	OK     bool   `json:"ok"`
	Skip   bool   `json:"skipped,omitempty"`
	Result string `json:"result"`
}

// Like is a model of the definitions of the same structure, and why it is like the repository's.
type Like struct {
	Model string   `json:"model"`
	Score int      `json:"score"`
	Why   []string `json:"why"`
}

// Report is what Inspect found.
type Report struct {
	Ref  Ref  `json:"ref"`
	Info Info `json:"info"`
	// Arch is the structure, Hidden and Layers its width and layers.
	Arch    string  `json:"arch,omitempty"`
	Hidden  int     `json:"hidden,omitempty"`
	Layers  int     `json:"layers,omitempty"`
	Checks  []Check `json:"checks"`
	Verdict Verdict `json:"verdict"`
	// Code is what to do when it needs code.
	Code string `json:"code,omitempty"`
	// Like are the models of the same structure, the likest first; Base the one the checks
	// compare with (Options.Extends, else Like's first).
	Like []Like `json:"like,omitempty"`
	Base string `json:"base,omitempty"`
	// Files are the checkpoint's files, Params their parameters.
	Files  []RepoFile `json:"files,omitempty"`
	Params int64      `json:"params,omitempty"`
	// BaseParams are Base's parameters (0: not read); Memory and Bytes Base's scaled by
	// Params over them.
	BaseParams int64             `json:"base_params,omitempty"`
	Memory     catalog.PerVendor `json:"memory,omitempty"`
	Bytes      catalog.PerVendor `json:"bytes,omitempty"`
}

// Options are what Inspect compares with.
type Options struct {
	// Extends is the model to compare with, "" (or auto) for the likest.
	Extends string
	// Log gets what is being read.
	Log io.Writer
}

func (r *Report) add(what string, ok bool, format string, args ...any) {
	r.Checks = append(r.Checks, Check{What: what, OK: ok, Result: fmt.Sprintf(format, args...)})
}

func (r *Report) skip(what, why string) {
	r.Checks = append(r.Checks, Check{What: what, OK: true, Skip: true, Result: why})
}

func (r *Report) needsCode(what string) {
	if r.Verdict != NeedsCode {
		r.Verdict, r.Code = NeedsCode, what
	}
}

// Inspect reads what a repository's small files and its checkpoint's headers say (no weights):
// whether bonsaiai runs it by a definition alone, and the models of the definitions it is like.
func Inspect(ctx context.Context, h *Hub, ref Ref, o Options) (*Report, error) {
	logf := func(format string, args ...any) {
		if o.Log != nil {
			fmt.Fprintf(o.Log, format+"\n", args...)
		}
	}
	logf("reading %s", ref)
	info, err := h.Info(ctx, ref)
	if err != nil {
		return nil, err
	}
	r := &Report{Ref: ref, Info: info, Verdict: Definition}
	me := h.view(ref.Repo, info.Commit)

	arch, model, err := me.structure(ctx)
	switch {
	case me.archErr != nil:
		r.add("structure", false, "%v", me.archErr)
		r.needsCode("a structure bonsaiai does not run: port it (the port-architecture skill), or bring its programs as files")
		return r, nil
	case me.configErr != nil:
		r.Arch = arch.Name
		r.add("structure", true, "%s", arch.Name)
		r.add("config", false, "%v", err)
		r.needsCode("a setting of " + arch.Name + " bonsaiai does not take: add it (the port-architecture skill)")
		return r, nil
	}
	r.Arch, r.Hidden, r.Layers = arch.Name, model.Hidden(), model.Layers()
	r.add("structure", true, "%s (%d layers, %d wide)", arch.Name, r.Layers, r.Hidden)
	r.add("config", true, "no setting bonsaiai does not take")

	// the tensors, by the checkpoint's headers
	files, err := h.checkpointFiles(ctx, info)
	if err != nil {
		r.add("tensors", false, "%v", err)
		r.needsCode("a checkpoint bonsaiai does not read")
	} else {
		w, err := h.headers(ctx, info, files)
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			rf, _ := info.File(f)
			r.Files = append(r.Files, rf)
		}
		r.Params = w.params(model.Tensors())
		missing, unused, mismatched, _ := llm.Inventory(model, w)
		ok := len(missing) == 0 && len(mismatched) == 0
		detail := fmt.Sprintf("the headers: %d missing, %d mismatched, %d unused", len(missing), len(mismatched), len(unused))
		if !ok {
			detail += ": " + strings.Join(append(head(missing, 3), head(mismatched, 3)...), "; ")
			r.needsCode("tensors " + arch.Name + " does not read as they are (another layout of the checkpoint, or a part of the structure not ported)")
		}
		r.add("tensors", ok, "%s", detail)
		if rp, is := model.(llm.Repacked); is && ok {
			r.add("checkpoint", true, "%s", rp.Unpacked())
		}
	}

	tok, err := me.tokenizer(ctx)
	if err != nil {
		r.add("tokenizer", false, "%v", err)
		r.needsCode("a tokenizer bonsaiai does not read: add it (internal/tokenizer)")
	} else if bad := roundTrip(tok); len(bad) > 0 {
		r.add("tokenizer", false, "%s, vocabulary %d: %d of %d texts do not decode back (%q)", me.tokFile, tok.VocabSize(), len(bad), len(texts), cut(bad[0], 40))
		r.needsCode("a tokenizer bonsaiai reads otherwise than it is meant (internal/tokenizer)")
	} else {
		r.add("tokenizer", true, "%s, vocabulary %d, every text decodes back", me.tokFile, tok.VocabSize())
	}

	// the models of the same structure
	logf("comparing with the models of %s", arch.Name)
	cands := sameStructure(ctx, h, arch.Name)
	for _, c := range cands {
		r.Like = append(r.Like, likeness(ctx, r, me, c))
	}
	slices.SortStableFunc(r.Like, func(a, b Like) int { return cmp.Or(b.Score-a.Score, strings.Compare(a.Model, b.Model)) })

	r.Base = o.Extends
	if r.Base == "auto" || r.Base == "" {
		r.Base = ""
		if len(r.Like) > 0 {
			r.Base = r.Like[0].Model
		}
	} else if i := slices.IndexFunc(cands, func(c chat.Model) bool { return c.Name == r.Base }); i < 0 {
		if _, ok := chat.Lookup(r.Base); !ok {
			return nil, fmt.Errorf("no model %s in the definitions", r.Base)
		}
		return nil, fmt.Errorf("%s is not of the structure %s", r.Base, arch.Name)
	}
	if r.Base == "" {
		r.skip("chat template", "no model of "+arch.Name+" to compare with")
		r.skip("special tokens", "no model of "+arch.Name+" to compare with")
		return r, nil
	}
	base, _ := chat.Lookup(r.Base)
	bv := h.view(base.Repo, base.Revision)
	compareWith(ctx, r, me, bv, r.Base)
	if r.Verdict == Definition && slices.ContainsFunc(r.Checks, func(c Check) bool { return !c.OK }) {
		r.Verdict = Differs
	}
	estimate(ctx, h, r, base)
	return r, nil
}

// compareWith checks the chat template and the special tokens of me against base's.
func compareWith(ctx context.Context, r *Report, me, base *view, name string) {
	if d := templateDifference(me.chatTemplate(ctx), base.chatTemplate(ctx)); d != "" {
		r.add("chat template", false, "not %s's: %s", name, d)
	} else if me.chatTemplate(ctx) == "" {
		r.add("chat template", true, "none, as %s", name)
	} else {
		r.add("chat template", true, "the same as %s's", name)
	}
	if d := specialDifference(me.specialTokens(ctx), base.specialTokens(ctx)); d != "" {
		r.add("special tokens", false, "not %s's: %s", name, d)
	} else {
		r.add("special tokens", true, "the same ids as %s's (%d)", name, len(me.specialTokens(ctx)))
	}
}

// sameStructure are the models of the definitions from Hugging Face whose config.json is of
// arch, read a few at a time.
func sameStructure(ctx context.Context, h *Hub, arch string) []chat.Model {
	var all []chat.Model
	for _, m := range chat.Catalog {
		if m.Repo != "" && (m.Arch == "" || m.Arch == arch) {
			all = append(all, m)
		}
	}
	same := make([]bool, len(all))
	var wg sync.WaitGroup
	sem := make(chan struct{}, 8)
	for i, m := range all {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			a, _, err := h.view(m.Repo, m.Revision).structure(ctx)
			same[i] = err == nil && a.Name == arch
		}()
	}
	wg.Wait()
	var out []chat.Model
	for i, m := range all {
		if same[i] {
			out = append(out, m)
		}
	}
	return out
}

// likeness scores how like the repository c is: base_model naming its repository, the same
// tokenizer, the same chat template, the same width and layers, the same owner.
func likeness(ctx context.Context, r *Report, me *view, c chat.Model) Like {
	l := Like{Model: c.Name}
	add := func(n int, why string) { l.Score += n; l.Why = append(l.Why, why) }
	if slices.ContainsFunc(r.Info.BaseModels, func(b string) bool { return strings.EqualFold(strings.TrimPrefix(b, "hf:"), c.Repo) }) {
		add(100, "base_model is its repository")
	}
	cv := me.hub.view(c.Repo, c.Revision)
	if t, err := me.tokenizer(ctx); err == nil {
		if ct, err := cv.tokenizer(ctx); err == nil && idsDigest(t) == idsDigest(ct) {
			add(30, "the same tokenizer")
		}
	}
	if tpl := me.chatTemplate(ctx); tpl != "" && tpl == cv.chatTemplate(ctx) {
		add(20, "the same chat template")
	}
	if _, m, err := cv.structure(ctx); err == nil {
		if m.Hidden() == r.Hidden && m.Layers() == r.Layers {
			add(10, "the same size")
		}
	}
	if o, _, _ := strings.Cut(c.Repo, "/"); strings.EqualFold(o, r.Ref.Owner()) {
		add(5, "the same owner")
	}
	return l
}

// estimate scales base's memory and bytes by the parameters.
func estimate(ctx context.Context, h *Hub, r *Report, base chat.Model) {
	if r.Params == 0 {
		return
	}
	_, bm, err := h.view(base.Repo, base.Revision).structure(ctx)
	if err != nil {
		return
	}
	info, err := h.Info(ctx, Ref{Repo: base.Repo, Rev: base.Revision})
	if err != nil {
		return
	}
	files, err := h.checkpointFiles(ctx, info)
	if err != nil {
		return
	}
	w, err := h.headers(ctx, info, files)
	if err != nil || w.params(bm.Tensors()) == 0 {
		return
	}
	r.BaseParams = w.params(bm.Tensors())
	ratio := float64(r.Params) / float64(r.BaseParams)
	scale := func(p catalog.PerVendor, round float64) catalog.PerVendor {
		if len(p) == 0 {
			return nil
		}
		out := catalog.PerVendor{}
		for k, v := range p {
			out[k] = float64(int64(v*ratio/round+0.5)) * round
		}
		return out
	}
	r.Memory, r.Bytes = scale(base.MemoryBy, 0.1), scale(base.BytesBy, 1e7)
}

// SimilarSize reports whether the parameters are within 5% of Base's.
func (r *Report) SimilarSize() bool {
	if r.BaseParams == 0 {
		return true
	}
	d := float64(r.Params-r.BaseParams) / float64(r.BaseParams)
	return d > -0.05 && d < 0.05
}

func head(s []string, n int) []string {
	if len(s) > n {
		return append(slices.Clone(s[:n]), fmt.Sprintf("and %d more", len(s)-n))
	}
	return s
}

// Print writes the report as bonsaiai-dev models inspect shows it.
func (r *Report) Print(w io.Writer) {
	fmt.Fprintf(w, "%s @ %s", r.Ref.Repo, short(r.Info.Commit))
	if r.Info.License != "" {
		fmt.Fprintf(w, " (license: %s)", r.Info.License)
	}
	if r.Info.Gated {
		fmt.Fprint(w, " gated")
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w)
	printChecks(w, r.Checks)
	switch r.Verdict {
	case Definition:
		fmt.Fprintln(w, "  → a definition is enough")
	case NeedsCode:
		fmt.Fprintf(w, "  → code is needed: %s\n", r.Code)
	case Differs:
		fmt.Fprintf(w, "  → not as %s: its chat template or special tokens differ (above); bonsaiai writes the chat format of the structure (chat.TemplateFor)\n", r.Base)
	}
	if len(r.Like) > 0 {
		fmt.Fprintln(w, "\nmodels like it")
		for i, l := range r.Like {
			if i == 5 {
				fmt.Fprintf(w, "  and %d more\n", len(r.Like)-5)
				break
			}
			why := strings.Join(l.Why, ", ")
			if why == "" {
				why = "the same structure"
			}
			fmt.Fprintf(w, "  %d. %-28s %s\n", i+1, l.Model, why)
		}
	}
	if r.Params > 0 {
		fmt.Fprintf(w, "\nsize: %.2fB parameters", float64(r.Params)/1e9)
		if r.BaseParams > 0 {
			fmt.Fprintf(w, " (%s: %.2fB)", r.Base, float64(r.BaseParams)/1e9)
			if !r.SimilarSize() && len(r.Memory) > 0 {
				fmt.Fprintf(w, "; estimated memory %s", vendors(r.Memory, "%.1f GB"))
			}
		}
		fmt.Fprintln(w)
	}
	switch {
	case r.Verdict == Definition && r.Base != "":
		fmt.Fprintf(w, "\nnext:  bonsaiai-dev models new %s --extends %s\n", r.Ref, r.Base)
	case r.Verdict == Definition:
		fmt.Fprintf(w, "\nno model of %s in the definitions to extend: write its entry by hand (kind, from: docs/model-table.md)\n", r.Arch)
	}
}

func printChecks(w io.Writer, checks []Check) {
	for _, c := range checks {
		mark := "✓"
		switch {
		case c.Skip:
			mark = "-"
		case !c.OK:
			mark = "✗"
		}
		fmt.Fprintf(w, "  %s %-15s %s\n", mark, c.What, c.Result)
	}
}

func vendors(p catalog.PerVendor, format string) string {
	if v, ok := p[""]; ok && len(p) == 1 {
		return fmt.Sprintf(format, v)
	}
	var out []string
	for _, k := range slices.Sorted(func(yield func(string) bool) {
		for k := range p {
			if !yield(k) {
				return
			}
		}
	}) {
		out = append(out, k+" "+fmt.Sprintf(format, p[k]))
	}
	return strings.Join(out, ", ")
}

func short(commit string) string { return commit[:min(len(commit), 7)] }
