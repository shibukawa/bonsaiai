package chat

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// chatProg is a program of a chat model Prepare converts for each cache: its tokens per call,
// its parts (0: as many as the target's size takes), the most layers of a Core AI part (0: as
// its weights allow), and whether it computes the logits after the last token alone or only
// writes the caches.
type chatProg struct {
	seq, parts, maxLayers int
	lastRow, kvOnly       bool
}

// tierProgs are the programs of one cache: each one's file without its extension, function name
// (Core AI) and settings, and the export of them together (Core AI, base.coreai).
type tierProgs struct {
	outs, names []string
	ps          []program
	base        string
}

// chipLimits are what a chip's Neural Engine takes less of, which change the programs Prepare
// converts: the most weights it holds before it slows down (neuralEngineHold, 0 for no limit),
// and whether it runs whole programs slower than those split at their attention (wholeSlower).
type chipLimits struct {
	hold      int64
	wholeSlow bool
}

// limitsHere are this machine's chipLimits.
func limitsHere() chipLimits { return chipLimits{hold: neuralEngineHold(), wholeSlow: wholeSlower()} }

// chatPlan is what Prepare converts of a chat model, as a build computes it from the setup, the
// recipe (model-recipes.yaml: format, quant, format_for, mtp_format) and the chip's limits: the
// programs of each cache and their exports, and the multi-token prediction layer's. Only the
// build path computes it (buildChat); a run of pinned exports reads them instead (takePinned).
type chatPlan struct {
	format, quant string
	recipeFor     []string
	// codes is the directory of the codes the programs are converted with ("" for none, or
	// not here yet), codesHash their hash ("" for none)
	codes, codesHash string
	rotated          bool
	chunk, context   int
	// caches are the shorter caches (tiers) the programs are converted for besides context
	caches []int
	// one says the program that generates reads the prompts too (Setup.Prefill)
	one    bool
	hybrid bool
	tps    []tierProgs
	// all are every tier's programs, of a model split at its attention with tiers on Core AI
	// (hybrid): one export
	all tierProgs
	// mtp is the multi-token prediction layer's architecture ("" for none), mout its program
	// (or export) and p its settings
	mtp  string
	mout string
	mp   program
}

// exports are the Core AI exports of the plan's programs of the model, by their names relative
// to the programs' folder: those of the caches (one, of a model split at its attention with
// tiers; else one a cache, the longest last) and the multi-token prediction layer's ("" for none).
func (p *chatPlan) exports() (model []string, mtp string) {
	if p.hybrid {
		model = []string{filepath.Base(p.all.base) + programExt(llm.BackendCoreAI)}
	} else {
		for _, tp := range p.tps {
			model = append(model, filepath.Base(tp.base)+programExt(llm.BackendCoreAI))
		}
	}
	if p.mout != "" {
		mtp = filepath.Base(p.mout)
	}
	return model, mtp
}

// planChat computes the programs Prepare converts of the model (a, model; c's config.json and
// tokenizer) for backend into pdir on a chip of limits lim, by their names: what the programs
// are, the format always (a change of the defaults, LFM3 to lut6 and the grouped attention in
// 2026-11, must convert anew instead of loading what an earlier version wrote) and the attention
// where the architecture has the setting. It converts nothing; checkpoint is read only to tell
// whether the checkpoint has a multi-token prediction layer (mtpArch). It logs to s.Log what the
// choices leave out.
func planChat(ctx context.Context, s Setup, c Config, a *llm.Arch, model llm.Model, backend, pdir string, lim chipLimits, checkpoint func() (string, error)) (*chatPlan, error) {
	if _, routed := model.(llm.Routed); routed && s.Draft > 1 {
		// a call's experts run row by row (llm.Routed): checking 7 drafts costs 8 rows of them,
		// for the few a model accepts (LFM2-8B-A1B: 13 of 95, 2.3 tokens/s against 15)
		s.Draft = 1
	}
	p := &chatPlan{}
	// the format: the definitions' (settings), else the recipe's (apple.convert or intel.convert:
	// RecipeValue), else the architecture's, for a model of no recipe
	format := cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "format"), a.DefaultFormatFor(model, backend))
	// what the recipe's conversion takes beside the format, not in the programs' names (the
	// values are the ones the code took before them): the tables' fitting, and rules of formats
	// for some tensors ahead of those asked for (Setup.FormatFor, in the names)
	quant, recipeFor := RecipeValue(s.Name, s.Repo, backend, "quant"), RecipeList(s.Name, s.Repo, backend, "format_for")
	p.format, p.quant, p.recipeFor = format, quant, recipeFor
	kind := a.Name + a.Rev() + "-" + format
	if attn := a.Param(llm.Options{}, "attn"); attn != "" {
		kind += "-" + attn
	}
	// the codes: a directory given, or the definitions' hash of them (CodesHash), whose directory
	// is needed only to convert (CodesDir): a conversion with them is taken from the sources
	codes := s.Codes
	if s.Codes != "" || s.CodesHash != "" {
		if !strings.HasPrefix(format, "lut") {
			return nil, fmt.Errorf("chat: -codes are lookup tables, for the lutN formats, not %s", format)
		}
		h := s.CodesHash
		if s.Codes != "" {
			var err error
			if h, err = codesHash(s.Codes); err != nil {
				return nil, err
			}
		} else if d := CodesDir(s.Dir, h); exists(filepath.Join(d, "index.json")) {
			if dh, err := codesHash(d); err == nil && dh == h {
				codes = d
			}
		}
		kind += "-gptq-" + h
		p.codesHash = h
	}
	p.codes = codes
	for _, r := range s.FormatFor {
		sub, f, ok := strings.Cut(r, "=")
		if !ok || sub == "" || f == "" || strings.ContainsAny(r, "/\\ ") {
			return nil, fmt.Errorf("chat: -format-for %q is not SUBSTRING=FORMAT", r)
		}
		kind += "-" + sub + "." + f
	}
	// with drafts from the multi-token prediction layer, the programs also output their final
	// hidden states, which the layer reads: other programs, named -h
	var mtp string
	params := map[string]string{}
	if s.Draft > 1 && s.MTP != MTPOff && backend != llm.BackendIntel {
		index := func() string {
			p, err := fetch(ctx, s.Repo, "model.safetensors.index.json", s.Log)
			if err != nil {
				return ""
			}
			return p
		}
		var err error
		if mtp, err = mtpArch(c.ModelConfig, a, pdir, index, checkpoint); err != nil {
			return nil, err
		}
		if mtp != "" {
			kind += "-h"
			params["hidden-out"] = "1"
		}
	}
	p.mtp = mtp
	// with drafts, the program that checks them, of a model whose state a step replaces as a
	// whole (Qwen3.5's Gated DeltaNet), also outputs what each row adds to it, so that keeping a
	// beginning of the drafts does not run them again (llm.StateReplayer): another program,
	// named -sr
	stateRows := s.Draft > 1 && a.Param(llm.Options{}, "state-rows") != ""
	// on the Neural Engine, a model that can be rotated is (llm.Rotate) when its tables have 6
	// bits or fewer: lut6's error about halves (Qwen3.5-2B, docs/design/moe.md), while lut8's was
	// within the Neural Engine's own (0.8B and 4B: the same answers, 0 to 3.5 % faster), which
	// is not worth converting again. Other programs, named -rot, and their own tables.
	if rotatable(a, model) && (backend == llm.BackendCoreAI || backend == llm.BackendCoreML) &&
		(format == "lut6" || format == "lut4") {
		kind += "-rot"
		params[llm.RotateParam] = "1"
		p.rotated = true
	}
	chunk, context := pagedChunk(model, s.Paged, backend), s.Context
	if context <= 0 {
		context = DefaultContext
		if pm, ok := model.(llm.Paged); ok && chunk > 0 && pm.MaxContext() > 0 {
			context = pm.MaxContext()
		} else if u, ok := model.(llm.Unpaged); ok && chunk == 0 {
			context = u.UnpagedContext()
		}
	}
	if chunk > 0 {
		chunk = min(chunk, context)
		kind += fmt.Sprintf("-p%d", chunk)
	}
	p.chunk, p.context = chunk, context
	// the Neural Engine's program of one token per call is in two parts; Intel's is whole, since
	// each part is a graph its driver compiles, slowly for a large one, and no limit is known to
	// call for parts
	// the program that reads prompts computes the logits after the last token alone where the
	// architecture can (llm.Options.LastRow): the output layer is the model's widest. Split at
	// its attention, a model whose later layers write no cache (Gemma 4's shared layers) has one
	// that only writes the caches (llm.Options.KVOnly), without those layers and the output layer,
	// and the program that generates reads the last tokens of a prompt
	pre := chatProg{seq: prefillSeq, lastRow: a.LastRow && backend != llm.BackendIntel}
	if _, routed := model.(llm.Routed); routed {
		// a prompt's call reads each expert its rows chose once (experts.BuildRows), whatever
		// the rows: more rows a call, fewer reads a token
		pre.seq = pagedPrefillSeq
	}
	if chunk > 0 && backend != llm.BackendIntel {
		pre.seq = min(pagedPrefillSeq, chunk) // a call's tokens fit in a chunk
		if cw, ok := model.(llm.CacheWriters); ok && cw.CacheLayers() < model.Layers() {
			pre.lastRow, pre.kvOnly = false, true
		}
	}
	progs := []chatProg{{seq: 1, parts: 2}, pre}
	if !llm.NeuralEngine(backend) {
		progs[0].parts = 0 // as many parts as the target's size takes
	}
	if s.Draft > 1 {
		progs[0] = chatProg{seq: s.Draft}
	}
	tiers := s.Tiers
	// rings: the shorter caches are of programs split at their attention too, for a short
	// context (ringTiers), not of whole programs
	rings := false
	switch {
	case chunk > 0 && backend == llm.BackendCoreAI:
		// programs with shorter caches before the ones split at the attention with the model's
		// context: of a model whose other layers see a window, the same programs for a short
		// context, their caches shorter than the window's rings (ringTiers); of another, whole
		// programs (their caches inside), a step in fewer calls (wholeTiers)
		if slices.Contains(tiers, TierAuto) {
			if tiers = ringTiers(model); len(tiers) > 0 {
				rings = true
			} else {
				gen, _ := programBytes(model, format, false)
				tiers = wholeTiersOn(model, gen, lim.wholeSlow)
			}
		}
	case chunk > 0:
		// the cost follows the tokens used, not the cache: no shorter caches to run on
		if len(tiers) > 0 && !slices.Contains(tiers, TierAuto) && s.Log != nil {
			fmt.Fprintf(s.Log, "no cache tiers for %s: split at its attention, a step costs in proportion to the conversation, not to the context of %d\n", c.Name, context)
		}
		tiers = nil
	}
	if _, routed := model.(llm.Routed); routed {
		// the experts are a file of the export, several GiB: one export, of one cache
		tiers = nil
	}
	if slices.Contains(tiers, TierAuto) {
		tiers = autoTiers(format, backend)
		if len(tiers) == 0 && s.Log != nil {
			fmt.Fprintf(s.Log, "no shorter cache tier for %s: its programs are %s, and four of them would not stay in the Neural Engine's compile cache (-tier 4096 to have one anyway)\n", c.Name, format)
		}
	}
	var caches []int
	for _, t := range tiers {
		if t > 0 && t < context {
			caches = append(caches, t)
		}
	}
	slices.Sort(caches)
	caches = slices.Compact(caches)
	p.caches = caches
	// the programs loaded beside the model's, which the Neural Engine holds too where it holds
	// only so much (neuralEngineHold): the multi-token prediction layer's and the encoders'
	var others int64
	if lim.hold > 0 && backend != llm.BackendIntel {
		others = besideBytes(c.ModelConfig, mtp, cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "mtp_format")), backend)
	}
	shared := sharesWeights(c.Backend)
	one, why := oneProgramsHold(model, format, backend, s.Prefill, s.Draft, len(caches)+1, pre.kvOnly, shared, others, lim.hold)
	if one {
		progs = progs[:1]
		if s.Log != nil {
			fmt.Fprintf(s.Log, "one program for %s, which reads the prompts %d tokens per call too: %s (-prefill on for one of %d to read long prompts faster)\n", c.Name, s.Draft, why, pre.seq)
		}
	}
	p.one = one
	if gen, read := programBytes(model, format, pre.kvOnly); lim.hold > 0 && backend != llm.BackendIntel && s.Log != nil {
		if held := heldBytes(gen, read, len(caches)+1, one, shared) + others; held > lim.hold {
			fmt.Fprintf(s.Log, "%s's programs hold %.2f GiB on the Neural Engine, over the %.1f GiB an M1 holds before every call slows down about 12 times: expect it to be slow on this machine (a smaller -format holds less)\n", c.Name, float64(held)/(1<<30), float64(lim.hold)/(1<<30))
		}
	}
	// the programs of each cache: each one's file without its extension, function name (Core AI)
	// and settings. A model split at its attention with tiers has whole programs (their caches
	// inside) for the shorter caches: on Core AI all of them are written together, so that the
	// whole programs' parts share the weights of the split ones' in one Core AI program
	hybrid := chunk > 0 && len(caches) > 0
	p.hybrid = hybrid
	for _, cache := range append(caches, context) {
		var outs, names []string
		var ps []program
		tkind, tchunk, tprogs := kind, chunk, progs
		switch {
		case hybrid && cache < context && rings:
			// the same programs for the short context, in chunks of it at most
			tchunk = min(chunk, cache)
			tprogs = slices.Clone(progs)
			for i := range tprogs {
				tprogs[i].seq = min(tprogs[i].seq, tchunk)
			}
		case hybrid && cache < context:
			tkind, tchunk = strings.Replace(kind, fmt.Sprintf("-p%d", chunk), "", 1), 0
			tprogs = []chatProg{progs[0]}
			if len(progs) > 1 {
				tprogs = append(tprogs, chatProg{seq: min(prefillSeq, cache), lastRow: a.LastRow})
			}
			if backend == llm.BackendCoreAI {
				tprogs = slices.Clone(tprogs)
				for i := range tprogs {
					tprogs[i].maxLayers = wholeLayers(c.Name)
				}
			}
		}
		base := filepath.Join(pdir, fmt.Sprintf("%s-c%d", tkind, cache))
		for i, pr := range tprogs {
			last := ""
			switch {
			case pr.lastRow:
				last = "-last"
			case pr.kvOnly:
				last = "-kv"
			}
			pk, pp, name := tkind, params, fmt.Sprintf("q%d%s", pr.seq, last)
			if i == 0 && stateRows {
				pk, pp, name = tkind+"-sr", maps.Clone(params), "sr-"+name
				pp["state-rows"] = "1"
			}
			if hybrid {
				name = fmt.Sprintf("c%d-%s", cache, name) // the functions of all the caches together
			}
			out := filepath.Join(pdir, fmt.Sprintf("%s-c%d-q%d%s", pk, cache, pr.seq, last))
			outs, names, base = append(outs, out), append(names, name), base+"-"+name
			ps = append(ps, program{backend: backend, arch: s.Arch, format: format, quant: quant, recipeFor: recipeFor, codes: codes, tokenizer: c.Tokenizer, formatFor: s.FormatFor, params: pp, seq: pr.seq, parts: pr.parts, maxLayers: pr.maxLayers, cache: cache, paged: tchunk, lastRow: pr.lastRow, kvOnly: pr.kvOnly})
		}
		p.tps = append(p.tps, tierProgs{outs, names, ps, base})
	}
	if hybrid && backend == llm.BackendCoreAI {
		p.all.base = filepath.Join(pdir, kind)
		for _, tp := range p.tps {
			p.all.outs, p.all.ps = append(p.all.outs, tp.outs...), append(p.all.ps, tp.ps...)
			for _, n := range tp.names {
				p.all.names, p.all.base = append(p.all.names, n), p.all.base+"-"+n
			}
		}
	}
	// what the export records beyond the recipe's values (llm.Build, docs/design/self-contained-exports.md):
	// what this run chose, which a run of the pinned export reads from its manifests instead
	record := map[string]any{"format": format, "context": context, "draft": progs[0].seq, "rotate": p.rotated}
	if chunk > 0 {
		record["paged"] = chunk
	}
	if len(caches) > 0 {
		record["tiers"] = slices.Clone(caches)
	}
	if one {
		record["prefill"] = PrefillOff
	}
	if mtp != "" {
		record["mtp"] = mtp
	}
	if p.codesHash != "" {
		record["codes"] = p.codesHash
	}
	if len(s.FormatFor) > 0 {
		record["format_for"] = append(slices.Clip(recipeFor), s.FormatFor...)
	}
	if hybrid && backend == llm.BackendCoreAI {
		p.all.ps[0].record = record
	} else {
		for i := range p.tps {
			p.tps[i].ps[0].record = record
		}
	}
	if mtp != "" {
		if err := p.planMTP(s, c, backend, pdir); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// planMTP computes the program of the multi-token prediction layer (p.mtp) with a cache of the
// context: it reads the model's hidden states from where it starts, and only the last row's
// logits are drafts.
func (p *chatPlan) planMTP(s Setup, c Config, backend, pdir string) error {
	ma, mm, err := llm.LoadConfig(c.ModelConfig, p.mtp)
	if err != nil {
		return err
	}
	mformat := cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "mtp_format"), ma.DefaultFormatFor(mm, backend))
	mkind := ma.Name + ma.Rev() + "-" + mformat
	if p.chunk > 0 {
		mkind += fmt.Sprintf("-p%d", p.chunk)
	}
	// Core AI's qwen35-mtp omits lm_head from the NPU (Options.Hidden) and scores the full
	// vocabulary on CPU via DraftScan (0% OOV, 0.26-0.68 GiB less ANE memory). Set
	// BONSAIAI_DEV=mtp.draftscan=0 to fall back to the partial-vocabulary draftVocab (dv2) head.
	var rows []int32
	var hidden bool
	if backend == llm.BackendCoreAI {
		if p.mtp == "qwen35-mtp" && devenv.Value("mtp.draftscan") != "0" {
			hidden = true
			mkind += "-ds1"
		} else {
			tok, err := tokenizer.Load(c.Tokenizer)
			if err != nil {
				return err
			}
			if rows = draftVocab(tok); rows != nil {
				mkind += "-" + draftVocabRule
			}
		}
	}
	p.mout = filepath.Join(pdir, fmt.Sprintf("%s-c%d-q%d-last%s", mkind, p.context, mtpSeq, programExt(backend)))
	record := map[string]any{"format": mformat, "context": p.context}
	if p.chunk > 0 {
		record["paged"] = p.chunk
	}
	p.mp = program{backend: backend, arch: p.mtp, format: mformat, quant: p.quant, recipeFor: p.recipeFor, seq: mtpSeq, cache: p.context, paged: p.chunk, lastRow: true, hidden: hidden, headRows: rows, record: record}
	return nil
}

// buildChat converts the programs of the chat model (a, model) for backend into pdir as plan
// computes them (the build path: no export pinned for the run, slots nil or of no pin), or takes
// them from the shared layers, and sets c's Tiers, Packages, MTP and Rotated. The Core AI exports
// it converts record slots' slot (llm.Build.Slot) when the run is of the definitions' form.
func buildChat(ctx context.Context, c *Config, s Setup, a *llm.Arch, model llm.Model, backend, pdir string, slots *runSlots, checkpoint func() (string, error)) error {
	p, err := planChat(ctx, s, *c, a, model, backend, pdir, limitsHere(), checkpoint)
	if err != nil {
		return err
	}
	if slots != nil && backend == llm.BackendCoreAI {
		slots.record(p)
	}
	codes := p.codes
	if codes != "" && p.codesHash == s.CodesHash {
		// the definitions' codes, which this machine has: in the shared layers once (their
		// entry.json says they were put or came from there), so that another machine, or
		// this one after a change of what is written, converts again without them
		shareCodes(ctx, s.Dir, p.codesHash, codes)
	}
	chunk, tps, all, hybrid := p.chunk, p.tps, p.all, p.hybrid
	c.Rotated = p.rotated
	missing := false
	var first string // the first export missing, which bonsaiai-dev models fetch lists
	var noRoom error // of fetching a missing export (llm.FetchFailed)
	switch {
	case hybrid && backend == llm.BackendCoreAI:
		missing, first = !converted(ctx, all.base+programExt(backend)), all.base+programExt(backend)
		if missing {
			noRoom = llm.FetchFailed(all.base + programExt(backend))
		}
	case backend == llm.BackendCoreAI:
		for _, tp := range tps {
			if !converted(ctx, tp.base+programExt(backend)) {
				missing, first = true, tp.base+programExt(backend)
				if noRoom = llm.FetchFailed(tp.base + programExt(backend)); noRoom != nil {
					break
				}
			}
		}
	default:
		for _, tp := range tps {
			for _, out := range tp.outs {
				if !converted(ctx, out+programExt(backend)) && !missing {
					missing, first = true, out+programExt(backend)
				}
			}
		}
	}
	if noRoom != nil {
		// a source has the export, which the cache has no room for: the checkpoint to convert it
		// here would need more
		return noRoom
	}
	if missing {
		// nothing converted now (bonsaiai-dev models fetch): neither the codes nor the checkpoint
		if err := llm.MayConvert(ctx, first); err != nil {
			return err
		}
		if s.CodesHash != "" && codes == "" {
			// the codes are needed only now, to convert: from the shared layers when one has them
			if d := CodesDir(s.Dir, s.CodesHash); fetchCodes(ctx, s.Dir, s.CodesHash, d) {
				codes = d
				for ti := range tps {
					for i := range tps[ti].ps {
						tps[ti].ps[i].codes = d
					}
				}
				for i := range all.ps {
					all.ps[i].codes = d
				}
			}
		}
		if s.CodesHash != "" && codes == "" {
			return fmt.Errorf("chat: %s's programs are converted with the lookup tables %s (models.yaml's codes), which neither the sources nor %s have: --codes DIR, or a models.yaml of your own without codes", c.Name, s.CodesHash, CodesDir(s.Dir, s.CodesHash))
		}
		if _, err := checkpoint(); err != nil {
			return err
		}
	}
	if hybrid && backend == llm.BackendCoreAI {
		pkgs, err := convertShared(ctx, c.ModelConfig, c.Weights, all.base, all.names, all.ps, s.Log)
		if err != nil {
			return err
		}
		for i := range tps {
			n := len(tps[i].outs)
			tps[i].outs, pkgs = pkgs[:n], pkgs[n:] // the manifests in place of the files
		}
	}
	for ti, tp := range tps {
		outs, names, ps, base := tp.outs, tp.names, tp.ps, tp.base
		var pkgs []string
		switch {
		case hybrid && backend == llm.BackendCoreAI:
			pkgs = outs
		case backend == llm.BackendCoreAI:
			// the programs of one cache together, their parts of the same layers the functions
			// of one Core AI program: the weights once on the disk and on the Neural Engine
			if pkgs, err = convertShared(ctx, c.ModelConfig, c.Weights, base, names, ps, s.Log); err != nil {
				return err
			}
		default:
			for i, p := range ps {
				path, err := convert(ctx, c.ModelConfig, c.Weights, outs[i]+programExt(backend), p, s.Log)
				if err != nil {
					return err
				}
				pkgs = append(pkgs, path)
			}
		}
		if chunk > 0 && (!hybrid || ti == len(tps)-1) {
			for _, path := range pkgs {
				if err := finishPaged(path, a, model, backend, s.Shortest); err != nil {
					return err
				}
			}
		}
		c.Tiers = append(c.Tiers, pkgs)
	}
	c.Packages = c.Tiers[len(c.Tiers)-1]
	if p.mtp == "" {
		return nil
	}
	if !converted(ctx, p.mout) {
		if err := llm.MayConvert(ctx, p.mout); err != nil {
			return err
		}
		if _, err := checkpoint(); err != nil {
			return err
		}
	}
	path, err := convert(ctx, c.ModelConfig, c.Weights, p.mout, p.mp, s.Log)
	if err != nil {
		return err
	}
	if err := finishMTP(path, c.ModelConfig, p.mtp, backend, p.chunk > 0, s.Shortest); err != nil {
		return err
	}
	c.MTP = []string{path}
	return nil
}

// finishPaged completes the program (its manifest at path) of a model split at its attention
// with the programs without weights a conversion from before them lacks: the mass program of the
// two-level attention, the attention in the form the backend runs fastest (Core AI: a kv head at
// a time), and the attention over shorter chunks (shortestChunk) in the backend's form
// (smallerForm). A program that has them is left as it is.
func finishPaged(path string, a *llm.Arch, model llm.Model, backend string, shortest int) error {
	form, sh := cmp.Or(a.Param(llm.Options{}, "attn"), "grouped"), model.(llm.Paged).PagedShape()
	if err := llm.AddMass(path, form, sh.Scale); err != nil {
		return err
	}
	if err := llm.RefreshAttention(path, form, sh); err != nil {
		return err
	}
	return llm.AddSmaller(path, smallerForm(form, backend), sh, shortestChunk(backend, shortest))
}

// finishMTP completes the program of the multi-token prediction layer (arch mtp of config, at
// path) of a model split at its attention (paged) as finishPaged the model's: its attention over
// shorter chunks too, as the model's (without weights); over the whole chunk it took 3 of its 9 ms
// a call (Qwen3.5-4B, docs/design/llm-decoding.md).
func finishMTP(path, config, mtp, backend string, paged bool, shortest int) error {
	if !paged {
		return nil
	}
	ma, mm, err := llm.LoadConfig(config, mtp)
	if err != nil {
		return err
	}
	pm, ok := mm.(llm.Paged)
	if !ok {
		return nil
	}
	mform := cmp.Or(ma.Param(llm.Options{}, "attn"), "grouped")
	if err := llm.RefreshAttention(path, mform, pm.PagedShape()); err != nil {
		return err
	}
	return llm.AddSmaller(path, smallerForm(mform, backend), pm.PagedShape(), shortestChunk(backend, shortest))
}
