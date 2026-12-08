package flux2klein

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// This file holds FLUX.2 klein on Qualcomm's Hexagon NPU, which the Core AI versions do not hash
// (model-recipes.yaml apple.code). The export is Core ML packages that internal/qnn/qnnlower lowers
// as they load, converted on the machine from the checkpoint (model-recipes.yaml qualcomm.convert).
//
// The Hexagon NPU's graphs cannot share a weight (QnnTensor_createContextTensor is NOT_SUPPORTED),
// so that a DiT a size, or a function a size and edit as on Core AI, would hold the 3.9 GB of the
// DiT's weights again for each. The DiT's programs take a fixed number of image rows instead
// (mil.Dit's Fixed, as Anima's dit_rows): the picture's patches and its references', then zeros,
// their keys masked out of the attention. A set of them over 4096 rows draws every size of about a
// megapixel (3995 to 4096 patches) and 512 x 512; one over 8192 rows every edit whose picture and
// references hold no more patches: at a megapixel one reference of the picture's size or up to four
// of half its sides, at 512 x 512 up to four of its size. The VAE's decoder and encoder take the
// size, a program a few stages (fluxvae.VaeRange).

func init() { loaders[llm.BackendQNN] = qnnLoader }

// QNNOptions select what ConvertQNN writes.
type QNNOptions struct {
	// TextFormat and DitFormat are the weight formats of Qwen3-4B and of the DiT (int8, fp16).
	TextFormat, DitFormat string
	// TextGroup, DoubleGroup and SingleGroup are Qwen3's layers and the DiT's blocks a program
	// holds at most.
	TextGroup, DoubleGroup, SingleGroup int
	// QChunk is the queries the DiT's attention scores at a time (the heads together).
	QChunk int
	// DitRows are the image rows of the DiT's sets of programs, ascending: each size and edit runs
	// the fewest that hold its patches.
	DitRows []int
	// VaeOpt, when not 0, is the HTP compiler's optimization level of the VAE's programs (the
	// others take the device's): at 3 the decoder's first five stages at 1024 x 1024 took 22
	// minutes to compile, and every size has its own.
	VaeOpt int
	// VaeSplit and EncSplit are the stages at which the decoder's and the encoder's programs
	// begin past the first (empty: one program of all of them).
	VaeSplit, EncSplit []int
	// Sizes are the picture sizes the export draws, the first its default.
	Sizes [][2]int
	// Only, when not empty, writes these parts alone (text, ctx, doubles, singles, vae, encoder,
	// files).
	Only map[string]bool
}

// FromQualcommRecipe fills what o leaves out from model name's recipe (model-recipes.yaml
// qualcomm.convert): text_format, dit_format, text_group, double_group, single_group, qchunk,
// dit_rows, vae_split and enc_split.
func (o *QNNOptions) FromQualcommRecipe(name string) error {
	c, by, err := chat.QualcommConvert(name)
	if err != nil {
		return fmt.Errorf("flux2klein: %w", err)
	}
	for key, p := range map[string]*int{"text_group": &o.TextGroup, "double_group": &o.DoubleGroup, "single_group": &o.SingleGroup, "qchunk": &o.QChunk} {
		if *p <= 0 {
			if *p, err = c.Int(by, key); err != nil {
				return fmt.Errorf("flux2klein: %w", err)
			}
		}
	}
	for key, p := range map[string]*string{"text_format": &o.TextFormat, "dit_format": &o.DitFormat} {
		if *p == "" {
			if *p, err = c.String(by, key); err != nil {
				return fmt.Errorf("flux2klein: %w", err)
			}
		}
	}
	if _, ok := c["vae_opt"]; ok && o.VaeOpt <= 0 {
		if o.VaeOpt, err = c.Int(by, "vae_opt"); err != nil {
			return fmt.Errorf("flux2klein: %w", err)
		}
	}
	for key, p := range map[string]*[]int{"dit_rows": &o.DitRows, "vae_split": &o.VaeSplit, "enc_split": &o.EncSplit} {
		if _, ok := c[key]; ok && *p == nil {
			if *p, err = c.Ints(by, key); err != nil {
				return fmt.Errorf("flux2klein: %w", err)
			}
		}
	}
	return nil
}

// QNNExportName is the directory PrepareQNN writes the export of name and o into: what changes
// the programs is in it.
func QNNExportName(name string, o QNNOptions) string {
	rows := make([]string, len(o.DitRows))
	for i, r := range o.DitRows {
		rows[i] = fmt.Sprint(r)
	}
	ints := func(xs []int) string {
		s := make([]string, len(xs))
		for i, x := range xs {
			s[i] = fmt.Sprint(x)
		}
		return strings.Join(s, "_")
	}
	opt := ""
	if o.VaeOpt > 0 {
		opt = fmt.Sprintf("-o%d", o.VaeOpt)
	}
	return fmt.Sprintf("%s-%s-r%s-%s-%s-g%d_%d_%d-q%d-v%s-e%s%s-v%d.%s", strings.ToLower(name), aspect.Tag(o.Sizes), strings.Join(rows, "_"),
		o.TextFormat, o.DitFormat, o.TextGroup, o.DoubleGroup, o.SingleGroup, o.QChunk, ints(o.VaeSplit), ints(o.EncSplit), opt, ExportVersion, llm.BackendQNN)
}

// QNNEdits are the references (the picture's sides over each, sorted) of every edit at pictures
// of w x h whose patches and references' the largest of rows holds: up to MaxReferences, each of
// the picture's size or (where its patches halve) of half its sides.
func QNNEdits(w, h int, rows []int) [][]int {
	gh, gw := h/16, w/16
	n := gh * gw
	most := rows[len(rows)-1]
	var out [][]int
	for full := 0; full <= MaxReferences; full++ {
		for half := 0; full+half <= MaxReferences; half++ {
			if full+half == 0 || half > 0 && (gh%2 != 0 || gw%2 != 0) {
				continue
			}
			if n+full*n+half*(gh/2)*(gw/2) > most {
				continue
			}
			var divs []int
			for range full {
				divs = append(divs, 1)
			}
			for range half {
				divs = append(divs, 2)
			}
			out = append(out, divs)
		}
	}
	return out
}

// rowsFor is the fewest of rows (ascending) that hold n image rows, 0 when none does.
func rowsFor(rows []int, n int) int {
	for _, r := range rows {
		if r >= n {
			return r
		}
	}
	return 0
}

// cuts are the programs [from, to) of n stages split at split.
func cuts(split []int, n int) ([][2]int, error) {
	at := append(append([]int{0}, split...), n)
	var out [][2]int
	for i := 0; i+1 < len(at); i++ {
		if at[i] >= at[i+1] {
			return nil, fmt.Errorf("flux2klein: split %v is not increasing stages under %d", split, n)
		}
		out = append(out, [2]int{at[i], at[i+1]})
	}
	return out, nil
}

// ConvertQNN writes an export of the FLUX.2 klein repository root for Qualcomm's Hexagon NPU into
// out: the programs (Core ML packages), text/, TimeFile, model.json and manifest.json (of
// ProgramKind, backend qnn: every size's DiT the set of its rows, every size's edits whose rows a
// set holds).
func ConvertQNN(root, out string, o QNNOptions, log io.Writer) (err error) {
	if o.TextGroup <= 0 || o.DoubleGroup <= 0 || o.SingleGroup <= 0 || o.TextFormat == "" || o.DitFormat == "" || o.QChunk <= 0 || len(o.DitRows) == 0 {
		return fmt.Errorf("flux2klein: no programs' groups, formats, qchunk or dit_rows (FromQualcommRecipe: model-recipes.yaml qualcomm.convert)")
	}
	if !slices.IsSorted(o.DitRows) {
		return fmt.Errorf("flux2klein: dit_rows %v is not ascending", o.DitRows)
	}
	if len(o.Sizes) == 0 {
		return errors.New("flux2klein: no sizes")
	}
	if log == nil {
		log = io.Discard
	}
	dc, err := mil.ReadDit(root, o.Sizes[0][0], o.Sizes[0][1])
	if err != nil {
		return err
	}
	tc, err := mil.ReadText(root)
	if err != nil {
		return err
	}
	vc, err := mil.ReadVae(root)
	if err != nil {
		return err
	}
	w, err := mil.OpenWeights(root, dc)
	if err != nil {
		return err
	}
	defer w.Close()
	if err := os.MkdirAll(filepath.Join(out, "text"), 0o755); err != nil {
		return err
	}
	jobs := console.NewJobs(log)
	ext := llm.ProgramExt(llm.BackendQNN)
	write := func(kind string, p *mil.Part, format string) string {
		name := p.Name + ext
		if len(o.Only) > 0 && !o.Only[kind] {
			return name
		}
		var describe func(*mlpackage.Package)
		if (kind == "vae" || kind == "encoder") && o.VaeOpt > 0 {
			describe = func(pkg *mlpackage.Package) { pkg.Metadata[qnnlower.MetaOptimization] = fmt.Sprint(o.VaeOpt) }
		}
		jobs.Add(name, func() (string, error) {
			if _, err := llm.WritePart(filepath.Join(out, name), p, w, llm.Options{Backend: llm.BackendQNN, Format: format}, describe); err != nil {
				return "", fmt.Errorf("flux2klein: %s: %w", p.Name, err)
			}
			return format, nil
		})
		return name
	}
	m := &ProgramManifest{Backend: llm.BackendQNN, Version: ExportVersion,
		Formats:    map[string]string{"text": o.TextFormat, "dit": o.DitFormat, "vae": "fp16"},
		EmbedScale: 1.0 / mil.TextScale,
		Dit: Config{Width: dc.Width, Height: dc.Height, TextRows: dc.TextRows, Hidden: dc.Hidden, HeadDim: dc.HeadDim, Latent: dc.Latent,
			Text: tc.Hidden, Axes: dc.Axes, Theta: dc.Theta, Doubles: dc.Doubles, Singles: dc.Singles,
			DoubleGroup: o.DoubleGroup, SingleGroup: o.SingleGroup},
		Text: TextConfig{Rows: dc.TextRows, Hidden: tc.Hidden, Heads: tc.Heads, HeadDim: tc.HeadDim, Theta: tc.Theta}}
	m.Vocab = tc.Vocab
	for _, gr := range mil.TextGroups(o.TextGroup) {
		name := write("text", mil.TextGroup(tc, gr[0], gr[1]), o.TextFormat)
		tap := -1
		for i, t := range mil.TextTaps {
			if gr[0]+gr[1] == t {
				tap = i
			}
		}
		m.TextGroups = append(m.TextGroups, TextProgram{Name: name, Tap: tap})
	}
	m.Ctx = write("ctx", mil.Ctx(dc), "fp16")
	// the rows each size and each of its edits run
	used := map[int]bool{}
	sizeRows := make([]int, len(o.Sizes))
	editRows := make([][]int, len(o.Sizes))
	edits := make([][][]int, len(o.Sizes))
	for i, sz := range o.Sizes {
		c, err := mil.ReadDit(root, sz[0], sz[1])
		if err != nil {
			return err
		}
		if sizeRows[i] = rowsFor(o.DitRows, c.Tokens()); sizeRows[i] == 0 {
			return fmt.Errorf("flux2klein: %dx%d has more patches (%d) than dit_rows %v hold", sz[0], sz[1], c.Tokens(), o.DitRows)
		}
		used[sizeRows[i]] = true
		for _, divs := range QNNEdits(sz[0], sz[1], o.DitRows) {
			c.Refs = divs
			r := rowsFor(o.DitRows, c.ImageRows())
			edits[i], editRows[i] = append(edits[i], divs), append(editRows[i], r)
			used[r] = true
		}
	}
	// the DiT's groups of each set of rows
	type set struct{ doubles, singles []Group }
	sets := map[int]set{}
	for _, r := range o.DitRows {
		if !used[r] {
			continue
		}
		c := dc
		c.Fixed, c.QChunk = r, min(o.QChunk, r+dc.TextRows)
		var s set
		for _, gr := range mil.Groups(dc.Doubles, o.DoubleGroup) {
			s.doubles = append(s.doubles, Group{write("doubles", mil.Doubles(c, gr[0], gr[1]), o.DitFormat), gr[0], gr[1]})
		}
		for _, gr := range mil.Groups(dc.Singles, o.SingleGroup) {
			s.singles = append(s.singles, Group{write("singles", mil.Singles(c, gr[0], gr[1]), o.DitFormat), gr[0], gr[1]})
		}
		sets[r] = s
	}
	// the VAE's decoder of each size, and its encoder of each size a reference is drawn at
	encoders := map[[2]int][]string{}
	encoder := func(ew, eh int) ([]string, error) {
		if names, ok := encoders[[2]int{ew, eh}]; ok {
			return names, nil
		}
		cs, err := cuts(o.EncSplit, len(mil.VaeEncStages(vc, ew, eh)))
		if err != nil {
			return nil, err
		}
		var names []string
		for _, ct := range cs {
			p := mil.VaeEncRange(vc, ew, eh, ct[0], ct[1])
			p.Name = fmt.Sprintf("%s_%dx%d", p.Name, ew, eh)
			names = append(names, write("encoder", p, "fp16"))
		}
		encoders[[2]int{ew, eh}] = names
		return names, nil
	}
	for i, sz := range o.Sizes {
		s := sets[sizeRows[i]]
		sp := SizeParts{Width: sz[0], Height: sz[1], Doubles: s.doubles, Singles: s.singles}
		cs, err := cuts(o.VaeSplit, len(mil.VaeStages(vc, sz[0], sz[1])))
		if err != nil {
			return err
		}
		for _, ct := range cs {
			p := mil.VaeRange(vc, sz[0], sz[1], ct[0], ct[1])
			p.Name = fmt.Sprintf("%s_%dx%d", p.Name, sz[0], sz[1])
			sp.Vae = append(sp.Vae, write("vae", p, "fp16"))
		}
		m.Sizes = append(m.Sizes, sp)
		if i == 0 {
			m.Doubles, m.Singles, m.Vae = sp.Doubles, sp.Singles, sp.Vae
		}
		ed := EditSize{Width: sz[0], Height: sz[1], Encoders: map[int][]string{}}
		for j, divs := range edits[i] {
			es := sets[editRows[i][j]]
			ed.Steps = append(ed.Steps, EditStep{Refs: divs, Doubles: es.doubles, Singles: es.singles})
			for _, d := range divs {
				if _, ok := ed.Encoders[d]; ok {
					continue
				}
				if ed.Encoders[d], err = encoder(sz[0]/d, sz[1]/d); err != nil {
					return err
				}
			}
		}
		if len(ed.Steps) > 0 {
			m.Edits = append(m.Edits, ed)
		}
	}
	if m.BNMean, m.BNStd, err = bnStats(w, vc, dc.Latent); err != nil {
		return err
	}
	if len(o.Only) == 0 || o.Only["files"] {
		if err := writeTextFiles(root, out, w, tc); err != nil {
			return err
		}
		if err := writeTimeFile(filepath.Join(out, TimeFile), w); err != nil {
			return err
		}
	}
	// a job takes up to about 1.5 GB (a group of the DiT's blocks read as float32)
	if err := jobs.Run(2 << 30); err != nil {
		return err
	}
	if err := writeModel(root, out); err != nil {
		return err
	}
	return writeProgramManifest(out, m)
}

// QNNSetup is what PrepareQNN makes ready.
type QNNSetup struct {
	// Dir holds the exports; the checkpoint is the repository's files (chat.RepoDir).
	Dir string
	// Repo is the Hugging Face repository; Name names the export and is the model whose recipe
	// gives what the options leave out.
	Repo, Name string
	QNNOptions
	Log io.Writer
}

// PrepareQNN makes FLUX.2 klein ready in s.Dir for Qualcomm's Hexagon NPU: it downloads the
// checkpoint files that are missing, converts the export unless it is here (NAME.done, written
// last, says it is whole) and returns its directory. The programs compile as they first load.
func PrepareQNN(ctx context.Context, s QNNSetup) (string, error) {
	log := s.Log
	if log == nil {
		log = io.Discard
	}
	o := s.QNNOptions
	o.Only = nil
	if err := o.FromQualcommRecipe(s.Name); err != nil {
		return "", err
	}
	out := filepath.Join(s.Dir, QNNExportName(s.Name, o))
	if llm.ExportDone(out + ".done") {
		return out, nil
	}
	if err := fetchCheckpoint(ctx, s.Name, out, log); err != nil {
		return "", err
	}
	if err := os.RemoveAll(out); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converting %s (Qwen3 %s, DiT %s over %v rows): a few minutes; the first load then compiles the programs for the NPU\n",
		filepath.Base(out), o.TextFormat, o.DitFormat, o.DitRows)
	t0 := time.Now()
	if err := ConvertQNN(chat.RepoDir(s.Repo), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	debug.FreeOSMemory()
	if err := cache.WriteDone(out+".done", out); err != nil {
		return "", err
	}
	return out, nil
}

// qnnLoader is the loader of an export of ConvertQNN. A context takes about a second to make
// whatever is in it (where Core AI loads a program from its cache in 20 ms), and a picture at
// 1024 x 1024 loaded 41 s of programs against 25 s of running them (a Snapdragon X2 Plus,
// 2026-12-06). So the DiT's groups and the VAE's decoder are held once loaded, until the engine
// closes (the DiT's groups of the other set of rows when a step of another set loads), and they
// start loading in the background as the text encoder's first program loads: they are then
// ready, or nearly, when the steps begin. The DiT's programs over fixed rows run through
// rowsProgram. The text encoder's programs are not held (3.6 GB at int8, read once a prompt).
func qnnLoader(e *progEngine) (runner.OpenFunc, func() error, error) {
	l := newHeldLoader(e)
	return l.open, l.release, nil
}

func newHeldLoader(e *progEngine) *heldLoader {
	l := &heldLoader{e: e, held: map[string]*heldEntry{}}
	l.closed = sync.NewCond(&l.mu)
	return l
}

// waitClosed waits for the programs dropped to be closed (the HTP's memory).
func (l *heldLoader) waitClosed() {
	l.mu.Lock()
	for l.closing > 0 {
		l.closed.Wait()
	}
	l.mu.Unlock()
}

// heldLoader holds the DiT's and the decoder's programs of an engine.
type heldLoader struct {
	e    *progEngine
	mu   sync.Mutex
	held map[string]*heldEntry
	// closing is the batches of programs dropped being closed in the background; closed
	// (on mu) is told when one is done
	closing int
	closed  *sync.Cond
	// opener, when set, opens the programs in place of runner.Open (tests)
	opener runner.OpenFunc
	// decoding says a program of the decoder was asked for since the last prompt: the steps are
	// done, and a load in the background stops
	decoding bool
	// refs are the references encoded since the last picture (the picture's sides over each, by
	// the encoder's first program asked for): the prompt's steps are those of their edit
	refs []int
}

// heldEntry is a held program, loaded once done is closed.
type heldEntry struct {
	done chan struct{}
	p    runner.Program
	err  error
}

// holds reports whether the loader holds the program name: the DiT's groups and the VAE's decoder.
func holds(name string) bool {
	b := filepath.Base(name)
	return strings.HasPrefix(b, "dit_") || strings.HasPrefix(b, "vae_s")
}

// rowsOf is the set of rows a DiT's group is over ("_r4096" in its name), "" for another program.
func rowsOf(name string) string {
	b := strings.TrimSuffix(filepath.Base(name), filepath.Ext(name))
	if i := strings.LastIndex(b, "_r"); i >= 0 && strings.HasPrefix(b, "dit_") {
		return b[i+2:]
	}
	return ""
}

func (l *heldLoader) open(ctx context.Context, name string) (runner.Program, error) {
	if !holds(name) {
		if div := l.refDiv(name); div > 0 {
			l.mu.Lock()
			l.refs = append(l.refs, div)
			l.mu.Unlock()
		}
		if len(l.e.m.TextGroups) > 0 && name == l.e.m.TextGroups[0].Name {
			// the steps' and the decoder's programs of the pictures' size, as the prompt is read
			// (the first of the decoder's: the DiT's groups and the decoder's second program did not
			// fit the HTP together, QnnContext_createFromBinary MEM_ALLOC)
			doubles, singles := l.e.m.Doubles, l.e.m.Singles
			l.mu.Lock()
			refs := l.refs
			l.mu.Unlock()
			if len(refs) > 0 && l.e.edit != nil {
				if st, ok := l.e.edit.Step(refs); ok {
					doubles, singles = st.Doubles, st.Singles
				}
			}
			var names []string
			for _, g := range append(append([]Group(nil), doubles...), singles...) {
				names = append(names, g.Name)
			}
			if len(l.e.m.Vae) > 0 {
				names = append(names, l.e.m.Vae[0])
			}
			l.drop(func(n string) bool { return rowsOf(n) == "" })
			l.mu.Lock()
			l.decoding = false
			l.mu.Unlock()
			go l.prefetch(context.WithoutCancel(ctx), names)
		}
		return l.load(ctx, name)
	}
	if r := rowsOf(name); r != "" {
		l.drop(func(n string) bool { x := rowsOf(n); return x != "" && x != r })
	} else {
		// a stage of the decoder: the DiT's groups and the other stages go (the steps are done),
		// in the background while a stage held already runs (closing the DiT's eight contexts took
		// 7.6 s); a program loaded next waits for them (entry)
		l.mu.Lock()
		_, ok := l.held[name]
		l.decoding, l.refs = true, nil
		l.mu.Unlock()
		l.dropAsync(func(n string) bool { return n != name }, ok)
	}
	h := l.entry(ctx, name)
	if h.err != nil {
		return nil, h.err
	}
	return heldProgram{h.p}, nil
}

// entry is the held program name, loaded here unless it is (or is being) loaded. A load waits
// for the programs dropped to be closed (the HTP's memory) before it is registered, so that no
// drop waits for it meanwhile.
func (l *heldLoader) entry(ctx context.Context, name string) *heldEntry {
	return l.entryUnless(ctx, name, false)
}

// entryUnless is entry, or nil for a load in the background (background) once the decoder's
// programs are asked for.
func (l *heldLoader) entryUnless(ctx context.Context, name string, background bool) *heldEntry {
	l.mu.Lock()
	h, ok := l.held[name]
	l.mu.Unlock()
	if !ok {
		l.waitClosed()
		l.mu.Lock()
		if background && l.decoding {
			l.mu.Unlock()
			return nil
		}
		if h, ok = l.held[name]; !ok {
			h = &heldEntry{done: make(chan struct{})}
			l.held[name] = h
		}
		l.mu.Unlock()
	}
	if ok {
		<-h.done
		return h
	}
	h.p, h.err = l.load(ctx, name)
	close(h.done)
	if h.err != nil {
		l.mu.Lock()
		if l.held[name] == h {
			delete(l.held, name) // tried again by the next open
		}
		l.mu.Unlock()
	}
	return h
}

// prefetch loads names in turn, those not held yet, unless a program of the decoder has been
// asked for meanwhile (the steps are done).
func (l *heldLoader) prefetch(ctx context.Context, names []string) {
	for _, name := range names {
		t0 := time.Now()
		h := l.entryUnless(ctx, name, true)
		if h == nil {
			return
		}
		if h.err == nil {
			l.e.logf("  loaded %s in the background (%.1f s)", filepath.Base(name), time.Since(t0).Seconds())
		}
	}
}

// drop closes the held programs whose names drop says, waiting for those being loaded.
func (l *heldLoader) drop(drop func(name string) bool) { l.dropAsync(drop, false) }

// dropAsync is drop, in the background with async (closing waits for it).
func (l *heldLoader) dropAsync(drop func(name string) bool, async bool) {
	l.mu.Lock()
	var hs []*heldEntry
	for name, h := range l.held {
		if drop(name) {
			hs = append(hs, h)
			delete(l.held, name)
		}
	}
	if len(hs) == 0 {
		l.mu.Unlock()
		return
	}
	l.closing++
	l.mu.Unlock()
	closeAll := func() {
		defer func() {
			l.mu.Lock()
			l.closing--
			l.closed.Broadcast()
			l.mu.Unlock()
		}()
		for _, h := range hs {
			<-h.done
			if h.p != nil {
				h.p.Close()
			}
		}
	}
	if async {
		go closeAll()
		return
	}
	closeAll()
}

// refDiv is the picture's sides over a reference's whose encoder's first program name is
// (vae_enc_s0_..._WxH), 0 for another program.
func (l *heldLoader) refDiv(name string) int {
	b := strings.TrimSuffix(filepath.Base(name), filepath.Ext(name))
	if !strings.HasPrefix(b, "vae_enc_s0_") {
		return 0
	}
	var w, h int
	if _, err := fmt.Sscanf(b[strings.LastIndex(b, "_")+1:], "%dx%d", &w, &h); err != nil || w <= 0 {
		return 0
	}
	return l.e.m.Dit.Width / w
}

// load opens a program on the NPU alone, through rowsProgram when it is over fixed rows.
func (l *heldLoader) load(ctx context.Context, name string) (runner.Program, error) {
	e := l.e
	if l.opener != nil {
		return l.opener(ctx, name)
	}
	p, err := runner.Open(ctx, e.dev, e.path(name))
	if err == nil && e.dev != nil && !p.OnNPU() {
		p.Close()
		p, err = nil, fmt.Errorf("%s does not run on the NPU alone", filepath.Base(name))
	}
	if err == nil {
		if _, ok := p.Inputs()["mask"]; ok {
			var r *rowsProgram
			if r, err = newRowsProgram(p, e); err != nil {
				p.Close()
				p, err = nil, fmt.Errorf("%s: %w", filepath.Base(name), err)
			} else {
				p = r
			}
		}
	}
	return p, err
}

// release closes every held program, waiting for those being loaded.
func (l *heldLoader) release() error {
	l.waitClosed()
	l.mu.Lock()
	held := l.held
	l.held = map[string]*heldEntry{}
	l.mu.Unlock()
	var err error
	for _, h := range held {
		<-h.done
		if h.p != nil {
			err = errors.Join(err, h.p.Close())
		}
	}
	return err
}

// heldProgram is a program the loader holds: closing it leaves it loaded.
type heldProgram struct{ runner.Program }

func (heldProgram) Close() error { return nil }

// rowsProgram runs a group of the DiT's blocks over fixed rows (mil.Dit's Fixed) on the inputs
// of the picture's rows as progEngine.velocities gives them: the image stream's rows (the
// picture's patches, then the references') and the text's, the rotary tables of those. It puts
// zeros past the image's rows, their keys masked out, and gives the residual streams over the
// fixed rows (the next group takes them as they are), or from the last group the picture's
// patches' velocity alone.
type rowsProgram struct {
	runner.Program
	e                   *progEngine
	rows, text, headDim int // the fixed image rows, the text's, the rotary tables' width
	latent, hidden      int
	first, last         bool // x is the patches (and ctx an input); y is the patches' velocity
}

func newRowsProgram(p runner.Program, e *progEngine) (*rowsProgram, error) {
	in := p.Inputs()
	cs, x, y := in["cos"], in["x"], p.Output()
	c := e.m.Dit
	if len(cs) != 4 || len(x) != 3 || len(y) != 3 || cs[1] <= c.TextRows {
		return nil, fmt.Errorf("not a group of the DiT over fixed rows (cos %v, x %v, y %v)", cs, x, y)
	}
	_, first := in["ctx"]
	r := &rowsProgram{Program: p, e: e, rows: cs[1] - c.TextRows, text: c.TextRows, headDim: cs[3], latent: c.Latent, hidden: c.Hidden,
		first: first, last: y[2] == c.Latent}
	return r, nil
}

// pad is v of n image rows and the text's rows, each width values, over the fixed rows: zeros
// past the n.
func (r *rowsProgram) pad(v []float32, n, width int) []float32 {
	out := make([]float32, (r.rows+r.text)*width)
	copy(out, v[:n*width])
	copy(out[r.rows*width:], v[n*width:])
	return out
}

func (r *rowsProgram) Run(ctx context.Context, in map[string][]float32) ([]float32, error) {
	cos := in["cos"]
	n := len(cos)/r.headDim - r.text // the image stream's rows
	if n <= 0 || n > r.rows {
		return nil, fmt.Errorf("flux2klein: %d image rows for a program of %d", n, r.rows)
	}
	out := make(map[string][]float32, len(in)+1)
	for k, v := range in {
		out[k] = v
	}
	out["cos"], out["sin"] = r.pad(cos, n, r.headDim), r.pad(in["sin"], n, r.headDim)
	mask := make([]float32, r.rows+r.text)
	for i := n; i < r.rows; i++ {
		mask[i] = -1e4
	}
	out["mask"] = mask
	x := in["x"]
	switch {
	case r.first:
		if len(x) != n*r.latent {
			return nil, fmt.Errorf("flux2klein: %d values of patches for %d rows", len(x), n)
		}
		px := make([]float32, r.rows*r.latent)
		copy(px, x)
		out["x"] = px
	case len(x) == (n+r.text)*r.hidden && n < r.rows:
		out["x"] = r.pad(x, n, r.hidden)
	case len(x) != (r.rows+r.text)*r.hidden:
		return nil, fmt.Errorf("flux2klein: %d values of the residual streams for %d rows", len(x), n)
	}
	y, err := r.Program.Run(ctx, out)
	if err != nil || !r.last {
		return y, err
	}
	return y[:r.e.m.Dit.Tokens()*r.latent], nil
}
