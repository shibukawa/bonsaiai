package chat

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	g4arch "github.com/shibukawa/bonsaiai/internal/llm/gemma4"
)

// The slots of a chat model's Core AI exports (Slots, docs/design/self-contained-exports.md).
//
// A chat model's exports differ by what a run computes from the definitions and the machine
// alone, which their slots say:
//
//   - chat/CHIP[/FORM]: the export of the model's programs (one export of every cache's programs,
//     or of a model not split at its attention the longest cache's, chat/CHIP[/FORM]/tierN the
//     shorter ones', shortest first). CHIP is the chip of ExportChips the machine's takes the
//     exports of (exportChip: the M1, or the M2 for the later ones), as the tiers and the programs
//     differ by the chip's limits (wholeSlower, neuralEngineHold). FORM is the form of the
//     definitions the run is (chatForms): none for the model as models.yaml gives it, "16g" for
//     its variant of 16 GB where that runs it otherwise (tier, context, prefill, format, paged,
//     codes).
//   - mtp[/FORM]: the multi-token prediction layer's export, the same on every chip.
//   - vision, audio: the encoders' of a multimodal checkpoint (encoders), the same on every chip
//     and form.
//
// An export may be of several slots: LFM3-1.7B's on an M1 is the same for its form of 8 GB and its
// variant of 16 GB (an M1 has no whole programs), and a model with no tiers the same on the M1 and
// the M2.
//
// The pins apply to a run of the definitions' settings alone (slotsOfRun): the Setup of a form, as
// bonsaiai-chat, the daemon and the ai package make it from models.yaml (context, paged, prefill,
// format, tier, codes; DefaultDraft drafts with the multi-token prediction layer, the backend's
// shortest chunk, no format_for nor codes of the user's). A run that sets one otherwise (--context,
// --tier, --prefill, --format, --draft, --mtp off, a recipe: of the user's) converts other
// programs than the pinned exports hold: it builds them as the recipe says, as before.

// DefaultDraft is the tokens a call of the program that generates checks (Setup.Draft) when the
// settings do not say: bonsaiai-chat's, the daemon's and the ai package's.
const DefaultDraft = 8

// chatForm is a form of a chat model's definition: how models.yaml runs it on the machines of
// some memory (its variants) where that differs from the smaller ones', named by the variant's
// memory ("16g"; "" for the model as it is).
type chatForm struct {
	name string
	run  Run
}

// chatForms are model m's forms on a Mac that takes chip's exports: the model as it is first,
// then each variant whose Run differs from every smaller one's, smallest first, each with the
// chip's run over it (Model.Chips). A variant that changes the memory alone is the form below it.
func chatForms(m Model, chip string) []chatForm {
	out := []chatForm{{"", m.OnChip(0, chip).Run}}
	for _, gb := range slices.Sorted(maps.Keys(m.Variants)) {
		run := m.OnChip(gb, chip).Run
		if slices.ContainsFunc(out, func(f chatForm) bool { return f.run == run }) {
			continue
		}
		out = append(out, chatForm{fmt.Sprintf("%dg", gb), run})
	}
	return out
}

// formSetup is the Setup of model m run as run says, as bonsaiai-chat, the daemon and the ai
// package make it on Core AI with no flags nor settings of the user's.
func formSetup(m Model, run Run) (Setup, error) {
	tiers, err := Tiers(cmp.Or(run.Tier, DefaultTiers))
	if err != nil {
		return Setup{}, err
	}
	return Setup{Dir: ModelDir(m), Repo: m.Source(), Arch: m.Arch, Name: m.Name, Context: run.Context, Paged: run.Paged,
		Prefill: run.Prefill, Format: run.Format, CodesHash: run.Codes, FormatFor: FormatRules(run.FormatFor), Drafter: run.Drafter,
		Draft: DefaultDraft, MTP: MTPAuto, Tiers: tiers, Backend: llm.BackendCoreAI}, nil
}

// sameRun reports whether s converts the programs of want (a formSetup): the settings that change
// the programs are the same, and s sets none of the user's beside them.
func sameRun(s, want Setup) bool {
	return s.Repo == want.Repo && s.Arch == want.Arch && s.Context == want.Context && s.Paged == want.Paged &&
		cmp.Or(s.Prefill, PrefillAuto) == cmp.Or(want.Prefill, PrefillAuto) && s.Format == want.Format &&
		slices.Equal(s.Tiers, want.Tiers) && s.CodesHash == want.CodesHash && s.Codes == "" && slices.Equal(s.FormatFor, want.FormatFor) && s.Drafter == want.Drafter &&
		s.Draft == want.Draft && cmp.Or(s.MTP, MTPAuto) == MTPAuto && s.Shortest == 0
}

// exportChip is the chip of ExportChips whose Core AI exports a Mac of chip takes: its own, else
// the last of them for a later chip (catalog.TakesExportsOf); "" for a machine of none of
// Apple's chips.
func exportChip(chip string) string { return catalog.ExportChipOf(chip) }

// FormatRules are the SUBSTRING=FORMAT rules of a definition's format_for (Run.FormatFor), nil for
// none.
func FormatRules(s string) []string {
	if s == "" {
		return nil
	}
	return strings.Split(s, ",")
}

// limitsOf are the chipLimits of chip as models.yaml chips give them,
// this machine's own (limitsHere) for its chip.
func limitsOf(chip string) chipLimits {
	if chip == chipName() {
		return limitsHere()
	}
	c := ChipLimits[chip] // models.yaml chips: no recipe read
	return chipLimits{hold: c.Hold(), wholeSlow: !c.WholePrograms()}
}

// modelSlot, tierSlot and mtpSlot are the slots of a chat model's exports on chip of form.
func modelSlot(chip, form string) string { return withForm("chat/"+chip, form) }

func tierSlot(model string, i int) string { return model + "/tier" + strconv.Itoa(i) }

// mtpSlot and drafterSlot are shared by the chips, unless the model runs otherwise on chip
// (Model.Chips): its programs, and their side programs, are then the chip's own (mtp/M1).
func mtpSlot(m Model, chip, form string) string { return withForm(chipSide(m, "mtp", chip), form) }

func drafterSlot(m Model, chip, form string) string {
	return withForm(chipSide(m, "drafter", chip), form)
}

func chipSide(m Model, slot, chip string) string {
	if _, ok := m.Chips[chip]; ok {
		return slot + "/" + chip
	}
	return slot
}

func withForm(slot, form string) string {
	if form == "" {
		return slot
	}
	return slot + "/" + form
}

// runSlots are the slots of a run of chat model m: on a Mac whose exports are chip's, in form.
type runSlots struct {
	m          Model
	chip, form string
}

// slotsOfRun are the slots of the run s of a chat model on backend, nil when the run takes no
// pinned exports: not Core AI, a model not of the definitions, a machine of no chip of Apple's,
// or settings that are none of the model's forms (the user's: sameRun).
func slotsOfRun(s Setup, backend string) *runSlots {
	if backend != llm.BackendCoreAI {
		return nil
	}
	if devenv.Value("routed.draft") != "" {
		return nil // the developer's exports, not the pinned ones (planChat)
	}
	m := modelNamed(s.Name)
	chip := exportChip(chipName())
	if m.Kind != KindChat || chip == "" {
		return nil
	}
	for _, f := range chatForms(m, chip) {
		if want, err := formSetup(m, f.run); err == nil && sameRun(s, want) {
			return &runSlots{m: m, chip: chip, form: f.name}
		}
	}
	return nil
}

// record makes the exports of plan p record the run's slots (llm.Build.Slot) when they are
// converted here.
func (r *runSlots) record(p *chatPlan) {
	main := modelSlot(r.chip, r.form)
	if p.hybrid {
		p.all.ps[0].slot = main
	} else {
		for i := range p.tps {
			if i < len(p.tps)-1 {
				p.tps[i].ps[0].slot = tierSlot(main, i+1)
			} else {
				p.tps[i].ps[0].slot = main
			}
		}
	}
	if p.mtp != "" {
		p.mp.slot = mtpSlot(r.m, r.chip, r.form)
	}
	if p.drafter != nil {
		p.drafter.p.slot = drafterSlot(r.m, r.chip, r.form)
	}
}

// takePinned takes the exports models.yaml pins for the run's slots into pdir (here, else from
// a source) and sets c's Tiers, Packages, MTP and Rotated from them: the programs their
// manifests hold (pinnedTiers), the rotation their metadata records. Neither the recipe nor the
// programs' names are read: the export of a pin is what it is, whatever the recipe says now. It
// reports false, having set nothing, when a slot the run needs has no pin or its export is in no
// source: the run then builds (buildChat). An export of the programs that output their hidden
// states for the multi-token prediction layer needs that layer's pin too, and one of the
// programs that output a block drafter's features (taps) the drafter's.
func takePinned(ctx context.Context, c *Config, s Setup, a *llm.Arch, model llm.Model, pdir string, r *runSlots) (bool, error) {
	main := modelSlot(r.chip, r.form)
	name, ok := PinnedExport(r.m, main)
	if !ok {
		return false, nil
	}
	var names []string
	for i := 1; ; i++ {
		n, ok := PinnedExport(r.m, tierSlot(main, i))
		if !ok {
			break
		}
		names = append(names, n)
	}
	names = append(names, name)
	var tiers [][]string
	for _, n := range names {
		out, err := pinnedHere(ctx, pdir, n)
		if out == "" || err != nil {
			return false, err
		}
		ts, err := pinnedTiers(out)
		if err != nil {
			return false, err
		}
		tiers = append(tiers, ts...)
	}
	last := tiers[len(tiers)-1]
	man, err := llm.ReadManifest(last[0])
	if err != nil {
		return false, err
	}
	meta, _ := llm.ReadMeta(man)
	var mtp []string
	mtpPaged := false
	if meta[llm.MetaParam+"hidden-out"] == "1" {
		n, ok := PinnedExport(r.m, mtpSlot(r.m, r.chip, r.form))
		if !ok {
			return false, nil
		}
		out, err := pinnedHere(ctx, pdir, n)
		if out == "" || err != nil {
			return false, err
		}
		path, ok := cache.ReadDone(doneFile(out))
		if !ok {
			return false, nil
		}
		mtp = []string{path}
		if mm, err := llm.ReadManifest(path); err == nil {
			mtpPaged = mm.Paged > 0
		}
	}
	// an export of the programs that output a block drafter's features (taps), or Gemma 4's final
	// hidden state for its MTP assistant (hidden-out), needs the drafter's pin too
	var drafter string
	if meta[llm.MetaParam+"taps"] != "" || a != nil && a.Name == g4arch.Arch.Name && meta[llm.MetaParam+"hidden-out"] == "1" {
		n, ok := PinnedExport(r.m, drafterSlot(r.m, r.chip, r.form))
		if !ok {
			return false, nil
		}
		out, err := pinnedHere(ctx, pdir, n)
		if out == "" || err != nil {
			return false, err
		}
		path, ok := cache.ReadDone(doneFile(out))
		if !ok {
			return false, nil
		}
		drafter = path
	}
	rotated := meta[llm.MetaParam+llm.RotateParam] == "1"
	if b, err := llm.ReadBuildOf(filepath.Dir(last[0])); err == nil {
		if v, ok := b.Convert["rotate"].(bool); ok {
			rotated = v
		}
	}
	if man.Paged > 0 {
		for _, path := range last {
			if err := finishPaged(path, a, model, llm.BackendCoreAI, s.Shortest); err != nil {
				return false, err
			}
		}
	}
	if len(mtp) > 0 {
		var arch string // the layer's architecture, as its program records it
		if mm, err := llm.ReadManifest(mtp[0]); err == nil {
			if mmeta, err := llm.ReadMeta(mm); err == nil {
				arch = mmeta[llm.MetaArch]
			}
		}
		if err := finishMTP(mtp[0], c.ModelConfig, arch, llm.BackendCoreAI, mtpPaged, s.Shortest); err != nil {
			return false, err
		}
	}
	c.Tiers, c.Packages, c.MTP, c.Drafter, c.Rotated = tiers, last, mtp, drafter, rotated
	if s.Log != nil {
		fmt.Fprintf(s.Log, "%s: the exports models.yaml pins for %s (%s)\n", c.Name, main, strings.Join(names, ", "))
	}
	return true, nil
}

// pinnedHere is the pinned export name in pdir, here or taken from a source: "" when no source
// has it (the run builds), or the error of a source that has it and the cache no room for it.
func pinnedHere(ctx context.Context, pdir, name string) (string, error) {
	if strings.Contains(name, "/") {
		return "", nil // a folder of an export: not a chat model's
	}
	out := filepath.Join(pdir, name)
	if converted(ctx, out) {
		return out, nil
	}
	return "", llm.FetchFailed(out)
}

// chatProgram matches a program's name in a Core AI export of a chat model (convertShared's
// names): [cCACHE-][sr-]qSEQ[-last|-kv], the cache's when the export holds several.
var chatProgram = regexp.MustCompile(`^(?:c([0-9]+)-)?(?:sr-)?q([0-9]+)(?:-last|-kv)?$`)

// pinnedTiers are the programs of a chat model's Core AI export (their manifests NAME.parts.json)
// by cache, the shortest first, each cache's in the order Config.Tiers takes them: the one that
// generates (its fewest tokens per call) first, then the one that reads prompts, when there is
// one. What the export holds decides, not what a build would convert now.
func pinnedTiers(export string) ([][]string, error) {
	paths, err := filepath.Glob(filepath.Join(export, "*.parts.json"))
	if err != nil {
		return nil, err
	}
	type prog struct {
		cache, seq int
		path       string
	}
	var progs []prog
	for _, p := range paths {
		name := strings.TrimSuffix(filepath.Base(p), ".parts.json")
		m := chatProgram.FindStringSubmatch(name)
		if m == nil {
			continue // the manifest of the export's parts (model.parts.json), not a program
		}
		cache, _ := strconv.Atoi(m[1])
		seq, _ := strconv.Atoi(m[2])
		progs = append(progs, prog{cache, seq, p})
	}
	if len(progs) == 0 {
		return nil, fmt.Errorf("chat: %s holds no programs of a chat model (NAME.parts.json)", export)
	}
	slices.SortFunc(progs, func(a, b prog) int { return cmp.Or(cmp.Compare(a.cache, b.cache), cmp.Compare(a.seq, b.seq)) })
	var out [][]string
	for i, p := range progs {
		if i == 0 || p.cache != progs[i-1].cache {
			out = append(out, nil)
		}
		out[len(out)-1] = append(out[len(out)-1], p.path)
	}
	return out, nil
}

// pinnedEncoder is the encoder's export of slot in pdir models.yaml pins for model m, when it is
// here or a source has it, else out (the one a build names).
func pinnedEncoder(ctx context.Context, m Model, slot, pdir, out string) string {
	name, ok := PinnedExport(m, slot)
	if !ok || strings.Contains(name, "/") {
		return out
	}
	if pinned := filepath.Join(pdir, name); pinned == out || converted(ctx, pinned) {
		return pinned
	}
	return out
}

func init() { RegisterSlots(KindChat, chatSlots) }

// chatSlots are the Core AI exports of chat model m by slot on a Mac of chip, as a build names
// them (planChat with the recipe) for each of the model's forms: the model's programs' (none for
// chip "", nor on a chip that does not run the model), the multi-token prediction layer's and the
// encoders'. It reads config.json (fetched when it is not here), and the checkpoint only when it
// is here: a multi-token prediction layer the config gives is taken as there otherwise (mtpArch).
func chatSlots(ctx context.Context, m Model, chip string) (map[string]string, error) {
	if m.Kind != KindChat || m.Source() == "" {
		return nil, nil
	}
	repo := m.Source()
	config, err := fetch(ctx, repo, "config.json", nil)
	if err != nil {
		return nil, nil // no config.json: no slots known
	}
	a, model, err := llm.LoadConfig(config, m.Arch)
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	for _, e := range encoders {
		if ea, _, err := llm.LoadConfig(config, e.arch); err == nil {
			out[e.slot] = encoderName(e.arch, ea.Rev(), e.value) + programExt(llm.BackendCoreAI)
		}
	}
	runs := chip != ""
	if chip != "" {
		_, hostExperts := model.(llm.HostRouted)
		if _, routed := model.(llm.Routed); routed && !hostExperts && !ChipLimits[chip].TakesGatherND() {
			runs = false // refused on the chip (Prepare)
		}
	}
	checkpoint := func() (string, error) {
		w := filepath.Join(RepoDir(repo), "model.safetensors")
		if exists(w) {
			return w, nil
		}
		return "", &llm.NotFetchedError{What: w}
	}
	c := Config{ModelConfig: config, Tokenizer: filepath.Join(RepoDir(repo), "tokenizer.json"), Name: m.Name, Backend: llm.BackendCoreAI}
	lim := limitsOf(chip)
	for _, f := range chatForms(m, exportChip(chip)) {
		s, err := formSetup(m, f.run)
		if err != nil {
			continue
		}
		p, err := planChat(ctx, s, c, a, model, llm.BackendCoreAI, ModelDir(m), lim, checkpoint)
		if err != nil {
			return nil, err
		}
		models, mtp, drafter := p.exports()
		if runs {
			main := modelSlot(chip, f.name)
			for i, n := range models {
				if i < len(models)-1 {
					out[tierSlot(main, i+1)] = n
				} else {
					out[main] = n
				}
			}
		}
		if mtp != "" {
			out[mtpSlot(m, exportChip(chip), f.name)] = mtp
		}
		if drafter != "" {
			out[drafterSlot(m, exportChip(chip), f.name)] = drafter
		}
	}
	return out, nil
}
