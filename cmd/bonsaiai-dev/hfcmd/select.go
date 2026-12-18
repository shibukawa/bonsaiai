package hfcmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/sourcescmd"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/speech"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/supertonic"
	"github.com/shibukawa/bonsaiai/internal/transcribe"
	"github.com/shibukawa/bonsaiai/internal/vision/ironcnn"
)

// The groups of a model's conversions on Hugging Face, each a row of bonsaiai-dev models hf plan and a
// target of models.yaml's hub: the exports for AMD's NPU, the Macs' (the Core AI exports with
// their prebuilt programs and the tables they read), the Core ML packages the CPU runs on
// every OS (of a model whose definitions give them a version: chat.CoreMLKinds), and the
// packages of a chat model for Qualcomm's Hexagon NPU, a group for each HTP (qnn-v81: qnnGroup).
//
// groupAMD is the exports for AMD's NPU of one generation: amd-xdna2, or amd-xdna1 when the
// selectors name it (useAMDGeneration).
var groupAMD = cache.AMDXDNA2Target

const (
	groupApple  = "apple"
	groupCoreML = "coreml"
	// groupAny is a model that runs on the CPU of every machine from what it holds as it is (a
	// static embedding: chat.Model.Static): its entries of any (the tokenizer's binary file, the
	// table of token vectors), which every machine reads at models.yaml's hub any
	groupAny = "any"
)

// qnnArchs are the architectures of the HTP the packages for Qualcomm's Hexagon NPU are made for:
// model-recipes.yaml's qualcomm.prebuild (v73, a Snapdragon X; v81, a Snapdragon X2), compiled
// offline on one machine (bonsaiai-dev models package MODEL/qnn).
func qnnArchs() []string {
	f, err := recipe.Get()
	if err != nil {
		return nil
	}
	return f.QualcommArchs()
}

// qnnGroup reports whether a group is the packages for an HTP (qnn-ARCH): the target of their
// entries, and of models.yaml's hub.
func qnnGroup(g string) bool { return strings.HasPrefix(g, cache.QNNTarget+"-") }

// ggmlGroup reports whether a group is the package for ggml's graphs on any HTP (ggml-hexagon):
// like an HTP's, the target of its hub pin, its version the model's targets.ggml-hexagon.
func ggmlGroup(g string) bool { return g == cache.GGMLHexagonTarget }

// qualcommGroup reports whether a group is a package for Qualcomm's Hexagon NPU (qnnGroup,
// ggmlGroup).
func qualcommGroup(g string) bool { return qnnGroup(g) || ggmlGroup(g) }

// found is an entry of the sources that a model's conversions have now.
type found struct {
	want  shared.Entry // as the commands look for it now
	got   shared.Entry // as it goes to Hugging Face: at want's place (released from v0-HASH: with want's version)
	raw   []byte       // entry.json as the layer holds it; nil when it is written anew (released)
	layer int          // its layer (layers())
	from  string       // its folder in the layer: want.Path, or chat.Unversioned(want)
	// tools is the tools' hash the entry was made with when it is not this bonsaiai's (an entry
	// with no version of the same recipe but for the tools, taken for a published version as
	// the commands take one at vN): what the tools changed since may change the export.
	tools string
}

// rel is the entry's folder in its model's repository: TARGET/EXPORT/VERSION.
func (f found) rel() string { return hubRel(f.want.Path) }

// hubRel is the folder in a model's repository of an entry of the sources (converted/MODEL/REST).
func hubRel(p string) string {
	parts := strings.SplitN(p, "/", 3)
	if len(parts) < 3 {
		return p
	}
	return parts[2]
}

// row is a model's group of conversions as the sources hold them now.
type row struct {
	model    chat.Model
	group    string
	entries  []found
	prebuilt []found  // the prebuilt programs of the Core AI exports (their programs checked when pushed)
	why      []string // what keeps it from going to Hugging Face, the first thing to do first
	chips    []string // apple: the architectures that have prebuilt programs
}

// layers are the layers bonsaiai-dev models hf takes conversions from: this machine's cache and the
// sources (not the bundled models' nor Hugging Face's own).
func layers() []shared.Source {
	out := []shared.Source{shared.Local()}
	for _, s := range shared.Sources() {
		if !shared.IsHub(s) && s.From != "bundle" {
			out = append(out, s)
		}
	}
	return out
}

// lookup finds want in the layers (only, when it is >= 0): at its place, else (want is of a
// published version) at its place with no version with the same key, which is the same bytes,
// else in another folder with no version of its export (held: the folders the layers hold of
// the model) of the same recipe but for the tools' hash, the newest.
func lookup(ctx context.Context, ls []shared.Source, only int, want shared.Entry, held map[string]int, loose bool) (found, bool) {
	released := want.Version > 0 && !want.Develop
	for i, s := range ls {
		if only >= 0 && i != only {
			continue
		}
		if raw, e, err := readEntry(ctx, s, want.Path); err == nil && chat.Takes(want, e) {
			return found{want: want, got: e, raw: raw, layer: i, from: want.Path}, true
		}
		if released {
			from := chat.Unversioned(want)
			if _, e, err := readEntry(ctx, s, from); err == nil && e.Key == want.Key {
				return found{want: want, got: chat.Released(want, e), layer: i, from: from}, true
			}
		}
	}
	if !released && !loose {
		return found{}, false
	}
	var best found
	ok := false
	parent := path.Dir(want.Path) + "/"
	for dir, i := range held {
		if !strings.HasPrefix(dir, parent) || strings.Contains(strings.TrimPrefix(dir, parent), "/") || !strings.HasPrefix(path.Base(dir), "v0-") {
			continue
		}
		_, e, err := readEntry(ctx, ls[i], dir)
		if err != nil || e.Kind != want.Kind || !butTools(e.Recipe, want.Recipe) {
			continue
		}
		if !ok || e.Made.After(best.got.Made) {
			// it keeps its own key and recipe (of its tools): a reader of vN takes it all the same
			best = found{want: want, got: chat.Released(want, e), layer: i, from: dir, tools: e.Recipe["tools"]}
			ok = true
		}
	}
	return best, ok
}

// lookupPinned finds the export of model m for target that models.yaml pins, in the layers (only
// that one, when it is >= 0): at the pin's folder, with the pin's digest. It goes to Hugging Face
// at that folder, its entry.json as the layer holds it.
func lookupPinned(ctx context.Context, ls []shared.Source, only int, m chat.Model, target, export string) (found, bool) {
	pin, ok := chat.PinOf(m, target, export)
	if !ok {
		return found{}, false
	}
	rel := chat.PinnedPath(m.Name, target, export, pin)
	for i, s := range ls {
		if only >= 0 && i != only {
			continue
		}
		raw, e, err := readEntry(ctx, s, rel)
		if err != nil || e.Digest() != pin.Digest || !chat.FormatTaken(e) {
			continue
		}
		want := e
		want.Path = rel
		return found{want: want, got: e, raw: raw, layer: i, from: rel}, true
	}
	return found{}, false
}

// pinnedEntries are the entries of the exports models.yaml pins for model m's target (each
// once, of whichever slots name it), the layers (only that one, when >= 0) hold; why gets those
// in no layer.
func pinnedEntries(ctx context.Context, ls []shared.Source, only int, m chat.Model, target string, why []string) ([]found, []string) {
	var out []found
	for _, export := range slices.Sorted(mapKeys(m.Pins[target])) {
		if f, ok := lookupPinned(ctx, ls, only, m, target, export); ok {
			out = append(out, f)
		} else {
			why = append(why, fmt.Sprintf("%s: the pinned %s is in no layer (bonsaiai-dev models pin)", export, m.Pins[target][export].At))
		}
	}
	return out, why
}

// butTools reports whether two recipes are the same but for the tools' hash.
func butTools(a, b map[string]string) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if w, ok := b[k]; k != "tools" && (!ok || w != v) {
			return false
		}
	}
	return true
}

// readEntry reads the entry.json at rel in s, as it is and parsed.
func readEntry(ctx context.Context, s shared.Source, rel string) ([]byte, shared.Entry, error) {
	raw, err := s.Store.Read(ctx, rel+"/"+shared.EntryFile)
	if err != nil {
		return nil, shared.Entry{}, err
	}
	var e shared.Entry
	if err := json.Unmarshal(raw, &e); err != nil {
		return nil, e, err
	}
	if e.Format != shared.EntryFormat {
		return nil, e, fmt.Errorf("%s: format %d", rel, e.Format)
	}
	return raw, e, nil
}

// amdWants are the entries of model m's exports for AMD's NPU the commands look for now, or why
// none is known.
func amdWants(ctx context.Context, m chat.Model) ([]shared.Entry, error) {
	var out []shared.Entry
	pinned := func(r map[string]string, tool, name string) error {
		if r == nil {
			return errors.New("pin its files (sha256 in models.yaml)")
		}
		out = append(out, chat.PlaceEntry(chat.ExportKind(tool), m, cache.AMDTarget, name, r))
		return nil
	}
	switch {
	case len(m.AMDExport) > 0:
		for _, f := range sourcescmd.AMDForms(m) {
			r := chat.ExportRecipe(ctx, f, chat.AMDScript(f), f.AMDExport)
			if r == nil {
				return nil, errors.New("the commit of its files is not known")
			}
			out = append(out, chat.PlaceEntry("iron-lm", f, cache.AMDTarget, filepath.Base(chat.AMDExportDir(f)), r))
		}
		return out, nil
	case m.Kind == chat.KindTranscribe:
		return out, pinned(transcribe.AMDRecipe(m), transcribe.AMDToolOf(m), transcribe.AMDExportName(m.Name))
	case m.Kind == chat.KindSpeech && supertonic.IsModel(m):
		return out, pinned(chat.PinnedRecipe(m, supertonic.AMDTool, supertonic.AMDExportVersion), supertonic.AMDTool, supertonic.AMDExportName(m.Name))
	case m.Kind == chat.KindSpeech:
		return out, pinned(speech.AMDRecipe(m), speech.AMDTool, speech.AMDExportName(m.Name))
	}
	if tool, version, ok := sourcescmd.FirstRunExport(m); ok {
		return out, pinned(chat.PinnedRecipe(m, tool, version), tool, filepath.Base(ironcnn.Dir(m.Name)))
	}
	return nil, errors.New("bonsaiai-dev models hf does not know its export for AMD's NPU yet")
}

// amdImported is the entry the commands take in place of want, of model m, when no layer has
// want: the export made by hand under the same name (chat.ImportKind), as the speech and
// transcription models' PrepareAMD look for it (chat.SharedExportOr's others). false for the
// models whose commands look for none.
func amdImported(m chat.Model, want shared.Entry) (shared.Entry, bool) {
	if m.Kind != chat.KindTranscribe && m.Kind != chat.KindSpeech {
		return shared.Entry{}, false
	}
	name := path.Base(path.Dir(want.Path))
	return chat.PlaceEntry(chat.ImportKind, m, cache.AMDTarget, name, chat.ImportedRecipe(m, cache.AMDTarget, name)), true
}

// listed are the entries the layers hold of model m, by target: each entry's folder
// (converted/MODEL/TARGET/.../VERSION) and the layer of the first that holds it.
func listed(ctx context.Context, ls []shared.Source, only int, m chat.Model) map[string]map[string]int {
	out := map[string]map[string]int{}
	prefix := "converted/" + m.Name + "/"
	for i, s := range ls {
		if only >= 0 && i != only {
			continue
		}
		keys, err := s.Store.List(ctx, prefix)
		if err != nil {
			continue
		}
		for _, k := range keys {
			dir, ok := strings.CutSuffix(k, "/"+shared.EntryFile)
			if !ok {
				continue
			}
			target, _, _ := strings.Cut(strings.TrimPrefix(dir, prefix), "/")
			if out[target] == nil {
				out[target] = map[string]int{}
			}
			if _, ok := out[target][dir]; !ok {
				out[target][dir] = i
			}
		}
	}
	return out
}

// exportOf is the export's name of an entry's folder converted/MODEL/TARGET/EXPORT.../VERSION.
func exportOf(dir string) string {
	parts := strings.Split(dir, "/")
	if len(parts) < 5 {
		return ""
	}
	return strings.Join(parts[3:len(parts)-1], "/")
}

// rows are model m's groups as the layers (only that one, when >= 0) hold them.
// loose takes, for a version not written yet too, an entry of the same recipe but for the tools
// (bonsaiai-dev models hf sizes: its size).
func rows(ctx context.Context, ls []shared.Source, only int, m chat.Model, loose bool) []*row {
	var common []string
	if !chat.HubCommitPinned(m) {
		common = append(common, fmt.Sprintf("pin from (hf:%s@COMMIT)", m.Repo))
	}
	if m.Develop {
		common = append(common, "drop develop: true")
	}
	if m.Static() {
		return []*row{anyRow(ctx, ls, only, m, common)}
	}
	amd := &row{model: m, group: groupAMD, why: slices.Clone(common)}
	apple := &row{model: m, group: groupApple, why: slices.Clone(common)}
	var out []*row
	// AMD's: none for a model that runs on the CPU beside AMD's NPU (models.yaml device: {amd:
	// cpu}: swift-f0, PP-OCR, RTMDet-tiny and -s, its Core ML packages, the coreml row) and pins
	// no export for it; a recipe of the NPU's (RTMDet's, shared with RTMDet-m) is for --device npu
	if len(m.Pins[cache.AMDTarget]) > 0 || m.DeviceFor("amd") != "cpu" {
		out = append(out, amd)
	}
	if m.Targets[chat.CoreAITarget] > 0 || m.Targets[chat.CoreMLTarget] == 0 {
		// (none for a model whose Macs run its Core ML packages: apple.target coreml)
		out = append(out, apple)
	}
	var coreml *row
	if m.Targets[chat.CoreMLTarget] > 0 {
		coreml = &row{model: m, group: groupCoreML, why: slices.Clone(common)}
		out = append(out, coreml)
	}
	pinnedAMD := len(m.Pins[cache.AMDTarget]) > 0
	if pinnedAMD {
		// the exports models.yaml pins: their folders and digests, whatever the commit and tools
		amd.why = nil
		for _, export := range slices.Sorted(mapKeys(m.Pins[cache.AMDTarget])) {
			if f, ok := lookupPinned(ctx, ls, only, m, cache.AMDTarget, export); ok {
				amd.entries = append(amd.entries, f)
			} else {
				pin := m.Pins[cache.AMDTarget][export]
				amd.why = append(amd.why, fmt.Sprintf("%s: the pinned %s is in no layer (bonsaiai-dev models pin)", export, pin.At))
			}
		}
	}
	// Qualcomm's Hexagon NPU: a group for each HTP, of a model whose recipe gives its packages a
	// version (models.NAME.qualcomm.version)
	var qnn []*row
	if m.Targets[cache.QNNTarget] > 0 {
		for _, a := range qnnArchs() {
			r := &row{model: m, group: cache.QNNTarget + "-" + a, why: slices.Clone(common)}
			qnn = append(qnn, r)
			out = append(out, r)
		}
	}
	// ggml's graphs on the HTP: one package for every generation, of a model whose recipe runs it
	// there (models.NAME.qualcomm.ggml)
	var ggml *row
	if m.Targets[cache.GGMLHexagonTarget] > 0 {
		ggml = &row{model: m, group: cache.GGMLHexagonTarget, why: slices.Clone(common)}
		out = append(out, ggml)
	}
	if len(common) > 0 && !loose {
		return out // the keys need the commit: no lookups
	}
	held := listed(ctx, ls, only, m)
	if ggml != nil {
		at := fmt.Sprintf("v%d", m.Targets[cache.GGMLHexagonTarget])
		// the package (export chat) at the model's version, and those quantized again from it
		// (chat-NAME, qualcomm.ggml.requant) at theirs
		want := map[string]string{"chat": at}
		if g := chat.GGMLRecipeOf(m); g != nil {
			for n, q := range g.Requant {
				want["chat-"+n] = fmt.Sprintf("v%d", q.Version)
			}
		}
		for _, dir := range slices.Sorted(mapKeys(held[ggml.group])) {
			if v, ok := want[path.Base(path.Dir(dir))]; !ok || path.Base(dir) != v {
				continue
			}
			raw, e, err := readEntry(ctx, ls[held[ggml.group][dir]], dir)
			if err != nil || e.Kind != chat.GGMLPackKind || e.Develop {
				continue
			}
			want := e
			want.Path = dir
			ggml.entries = append(ggml.entries, found{want: want, got: e, raw: raw, layer: held[ggml.group][dir], from: dir})
		}
		if len(ggml.entries) == 0 {
			ggml.why = append(ggml.why, fmt.Sprintf("bonsaiai-dev models package %s/%s: its package goes in the sources as %s", m.Name, ggml.group, at))
		}
	}

	// the packages for an HTP at the model's version (vN): what the commands take now, since
	// a change of what makes them raises it (TestQualcommVersions). Each holds what a run reads
	// (the contexts, the tables, config.json, the tokenizer): no other entry goes with it
	for _, r := range qnn {
		at := fmt.Sprintf("v%d", m.Targets[cache.QNNTarget])
		for _, dir := range slices.Sorted(mapKeys(held[r.group])) {
			if path.Base(dir) != at {
				continue
			}
			raw, e, err := readEntry(ctx, ls[held[r.group][dir]], dir)
			if err != nil || e.Kind != chat.QNNPrebuiltKind || e.Develop {
				continue
			}
			want := e
			want.Path = dir
			r.entries = append(r.entries, found{want: want, got: e, raw: raw, layer: held[r.group][dir], from: dir})
		}
		if len(r.entries) == 0 {
			r.why = append(r.why, fmt.Sprintf("bonsaiai-dev models package %s/%s (on Windows): its packages go in the sources as %s", m.Name, r.group, at))
		}
	}

	// AMD: the exports the commands look for
	if pinnedAMD {
		// above
	} else if m.Targets[cache.AMDTarget] == 0 {
		amd.why = append(amd.why, "write models."+m.Name+".amd.version in model-recipes.yaml")
	}
	wants, err := amdWants(ctx, m)
	switch {
	case pinnedAMD:
	case err != nil:
		amd.why = append(amd.why, err.Error())
	default:
		for _, w := range wants {
			f, ok := lookup(ctx, ls, only, w, held[cache.AMDTarget], loose)
			if imp, can := amdImported(m, w); !ok && can {
				f, ok = lookup(ctx, ls, only, imp, held[cache.AMDTarget], loose)
			}
			if ok {
				amd.entries = append(amd.entries, f)
			} else {
				amd.why = append(amd.why, fmt.Sprintf("make %s (bonsaiai-dev models package %s, or its command on AMD's NPU)", path.Base(path.Dir(w.Path)), m.Name))
			}
		}
	}

	// the Macs: the Core AI exports the sources hold that are what this bonsaiai makes now
	if m.Targets[chat.CoreAITarget] == 0 {
		apple.why = append(apple.why, "write targets.coreai.version")
	}
	exports := map[string]bool{}
	for dir := range held[chat.CoreAITarget] {
		if e := exportOf(dir); e != "" {
			exports[e] = true
		}
	}
	pinnedApple := len(m.Pins[chat.CoreAITarget]) > 0
	if pinnedApple {
		// the exports models.yaml pins by their slots: their folders and digests (a pinned
		// model's recipe place is v0-HASH, what a Mac makes beside them)
		apple.entries, apple.why = pinnedEntries(ctx, ls, only, m, chat.CoreAITarget, apple.why)
		exports = nil
	}
	for _, e := range slices.Sorted(func(yield func(string) bool) {
		for k := range exports {
			if !yield(k) {
				return
			}
		}
	}) {
		want, ok := chat.CoreAIWant(ctx, m, e)
		if !ok {
			continue
		}
		// only at its version: the sources keep Core AI exports of names this bonsaiai makes no
		// more under keys it still makes (Anima's of each size beside the one of every size), so
		// what a Mac took or made as the version is what goes (docs/prebuilt.md 4.1)
		if want.Version == 0 || want.Develop {
			continue
		}
		if f, ok := lookup(ctx, ls, only, want, nil, false); ok && f.from == want.Path {
			apple.entries = append(apple.entries, f)
		}
	}
	if len(apple.entries) == 0 && m.Targets[chat.CoreAITarget] > 0 && !pinnedApple {
		apple.why = append(apple.why, fmt.Sprintf("bonsaiai-dev models package %s/coreai (on any machine): its Core AI exports go in the sources as v%d", m.Name, m.Targets[chat.CoreAITarget]))
	}
	// their prebuilt programs: checked against the export's programs when pushed
	names := map[string]bool{}
	for _, f := range apple.entries {
		names[exportOf(f.want.Path)] = true
	}
	chips := map[string]bool{}
	for target, dirs := range held {
		if !strings.HasPrefix(target, chat.CoreAITarget+"-") {
			continue
		}
		for _, dir := range slices.Sorted(mapKeys(dirs)) {
			raw, e, err := readEntry(ctx, ls[dirs[dir]], dir)
			if err != nil {
				continue
			}
			export, arch, ok := chat.IsPrebuilt(e)
			if !ok || !names[export] {
				continue
			}
			want := chat.PrebuiltWant(m, export, arch, e.Recipe["programs"])
			if want.Path != dir || want.Key != e.Key {
				continue
			}
			apple.prebuilt = append(apple.prebuilt, found{want: want, got: e, raw: raw, layer: dirs[dir], from: dir})
			chips[arch] = true
		}
	}
	apple.chips = slices.Sorted(mapKeys(chips))

	// the tables: the Core AI exports' (an export for AMD's NPU holds its own)
	var tables []found
	seen := map[string]bool{}
	for _, dir := range slices.Sorted(mapKeys(held["any"])) {
		_, e, err := readEntry(ctx, ls[held["any"][dir]], dir)
		if err != nil {
			continue
		}
		want, ok := chat.TablesWant(ctx, m, e)
		if !ok || seen[want.Path] {
			continue
		}
		if f, ok := lookup(ctx, ls, only, want, held["any"], loose); ok {
			seen[want.Path] = true
			tables = append(tables, f)
		}
	}
	// what the host reads beside them: the pack of the experts the CPU runs (gpt-oss's, Qwen3.6's
	// of its derived checkpoint) and the tokenizer's binary file, so that a Mac runs the model
	// from these entries without its checkpoint (Qwen3.6's release: 72 GB)
	derived, packed := false, false
	var ngram []found // the n-gram table (Qwen4's): both NPUs' runs read it
	for _, dir := range slices.Sorted(mapKeys(held["any"])) {
		_, e, err := readEntry(ctx, ls[held["any"][dir]], dir)
		if err != nil {
			continue
		}
		derived = derived || e.Kind == chat.DerivedKind
		want, ok := chat.HostWant(ctx, m, e)
		if !ok || seen[want.Path] {
			continue
		}
		if f, ok := lookup(ctx, ls, only, want, held["any"], loose); ok {
			seen[want.Path] = true
			if want.Kind == chat.NGramKind {
				ngram = append(ngram, f)
				continue
			}
			tables = append(tables, f)
			packed = packed || want.Kind == chat.ExpertsKind
		}
	}
	if len(chat.ContextTables(m)) > 0 {
		for _, r := range []*row{amd, apple} {
			switch {
			case len(r.entries) == 0:
			case len(ngram) == 0:
				r.why = append(r.why, fmt.Sprintf("bonsaiai models prepare %s on a machine that writes back to a source: its n-gram table (any/ngram) goes in the sources", m.Name))
			default:
				r.entries = append(r.entries, ngram...)
			}
		}
	}
	if derived && !packed && len(apple.entries) > 0 {
		// without it a Mac derives the checkpoint from the release (Qwen3.6: 72 GB read)
		apple.why = append(apple.why, fmt.Sprintf("bonsaiai-dev models package %s/coreai: the pack of its experts (from its derived checkpoint) goes in the sources", m.Name))
	}
	if len(apple.entries) > 0 {
		apple.entries = append(apple.entries, tables...)
	}

	// the CPU's Core ML packages the sources hold at their version (what this bonsaiai makes now)
	if coreml != nil && len(m.Pins[chat.CoreMLTarget]) > 0 {
		coreml.entries, coreml.why = pinnedEntries(ctx, ls, only, m, chat.CoreMLTarget, coreml.why)
	} else if coreml != nil {
		for _, dir := range slices.Sorted(mapKeys(held[chat.CoreMLTarget])) {
			e := exportOf(dir)
			if e == "" {
				continue
			}
			want, ok := chat.CoreMLWant(ctx, m, e)
			if !ok || want.Version == 0 || want.Develop || want.Path != dir {
				continue
			}
			if f, ok := lookup(ctx, ls, only, want, nil, false); ok && f.from == want.Path {
				coreml.entries = append(coreml.entries, f)
			}
		}
		if len(coreml.entries) == 0 {
			coreml.why = append(coreml.why, fmt.Sprintf("bonsaiai-dev models package %s/coreml (on any machine): its Core ML packages go in the sources as v%d", m.Name, m.Targets[chat.CoreMLTarget]))
		}
	}
	return out
}

func mapKeys[V any](m map[string]V) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// layerLabel is the layers a row's entries come from: 1, 0+1, or - for none.
func (r *row) layerLabel() string {
	set := map[int]bool{}
	for _, f := range r.entries {
		set[f.layer] = true
	}
	if len(set) == 0 {
		return "-"
	}
	var ns []int
	for n := range set {
		ns = append(ns, n)
	}
	sort.Ints(ns)
	var s []string
	for _, n := range ns {
		s = append(s, fmt.Sprint(n))
	}
	return strings.Join(s, "+")
}

// bytes is the size of what goes to Hugging Face of the row: the entries' files (unpacked, stage).
func (r *row) bytes() int64 {
	var n int64
	for _, f := range slices.Concat(r.entries, r.prebuilt) {
		n += f.got.Bytes()
	}
	return n
}

// anyRow is the row of model m that runs on the CPU from what it holds (groupAny): the entries of
// any the layers hold that are what this bonsaiai takes now (chat.HostWant: the tokenizer's binary
// file, the table of token vectors).
func anyRow(ctx context.Context, ls []shared.Source, only int, m chat.Model, common []string) *row {
	r := &row{model: m, group: groupAny, why: slices.Clone(common)}
	held := listed(ctx, ls, only, m)
	seen := map[string]bool{}
	kinds := map[string]bool{}
	for _, dir := range slices.Sorted(mapKeys(held["any"])) {
		_, e, err := readEntry(ctx, ls[held["any"][dir]], dir)
		if err != nil {
			continue
		}
		want, ok := chat.HostWant(ctx, m, e)
		if !ok || seen[want.Path] {
			continue
		}
		if f, ok := lookup(ctx, ls, only, want, held["any"], false); ok {
			seen[want.Path] = true
			kinds[want.Kind] = true
			r.entries = append(r.entries, f)
		}
	}
	if !kinds[chat.StaticKind] {
		r.why = append(r.why, fmt.Sprintf("bonsaiai models prepare %s on a machine that writes back to a source: its table of token vectors goes in the sources", m.Name))
	}
	return r
}
