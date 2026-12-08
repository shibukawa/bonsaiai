package chat

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chatwire"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// DefaultEmbedSeqs are the sequence lengths PrepareEmbedder converts the embedding model for: a
// text runs on the shortest that holds it, padded, since the cost follows the length.
var DefaultEmbedSeqs = []int{128, 1024}

// QueryPrefix is the instruction PLaMo-Embedding puts before a search query (encode_query). Its
// tokens are read but left out of the mean.
const QueryPrefix = "次の文章に対して、関連する文章を検索してください: "

// EmbedSetup says where the embedding model is and how to get it.
type EmbedSetup struct {
	Dir  string // holds config.json, tokenizer.model, model.safetensors and the converted programs
	Repo string // Hugging Face repository the missing checkpoint files come from
	Name string // what the API calls the model, "" for the repository's name
	Seqs []int  // sequence lengths of the programs
	// Backend picks the device as Setup.Backend does.
	Backend string
	Log     io.Writer
}

// PrepareEmbedder makes the embedding model ready in Dir like Prepare: it downloads the missing
// checkpoint files and converts one program per sequence length that is missing. It returns the
// EmbedConfig that loads them.
func PrepareEmbedder(ctx context.Context, s EmbedSetup) (EmbedConfig, error) {
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return EmbedConfig{}, err
	}
	backend, err := llm.NativeFormat(ctx, s.Backend)
	if err != nil {
		return EmbedConfig{}, err
	}
	pdir, err := programDir(s.Dir, backend)
	if err != nil {
		return EmbedConfig{}, err
	}
	for _, f := range []string{"config.json", "tokenizer.model"} {
		if _, err := fetch(ctx, s.Repo, f, s.Log); err != nil {
			return EmbedConfig{}, err
		}
	}
	src := RepoDir(s.Repo)
	c := EmbedConfig{ModelConfig: filepath.Join(src, "config.json"), Weights: filepath.Join(src, "model.safetensors"), Name: cmp.Or(s.Name, repoName(s.Repo)), Backend: cmp.Or(s.Backend, llm.DeviceBackend(""), backend)}
	a, model, err := llm.LoadConfig(c.ModelConfig, "")
	if err != nil {
		return EmbedConfig{}, err
	}
	// the checkpoint is downloaded only to write a program or the tables from it (tables.go)
	checkpoint := sync.OnceValues(func() (string, error) {
		return FetchWeights(ctx, s.Repo, s.Log)
	})
	if backend == llm.BackendCoreAI {
		// the export models.yaml pins for the slot embed, its programs as it holds them
		pkgs, err := pinnedEmbed(ctx, s, pdir)
		if err != nil {
			return EmbedConfig{}, err
		}
		c.Packages = pkgs
	}
	if c.Packages == nil {
		if err := buildEmbedder(ctx, &c, s, a, model, backend, pdir, checkpoint); err != nil {
			return EmbedConfig{}, err
		}
	}
	shareOnce(pdir, s.Log)
	if c.Weights, err = writeTables(ctx, s.Dir, a, model, checkpoint, s.Log, false); err != nil {
		return EmbedConfig{}, err
	}
	return c, nil
}

// EmbedSlot is the slot of the Core AI export of an embedding model's programs (Slots): its
// programs of DefaultEmbedSeqs, the lengths the definitions run it with.
const EmbedSlot = "embed"

// pinnedEmbed are the programs (their manifests) of the export models.yaml pins for the slot
// embed of s's model, by their sequence lengths, when s is of DefaultEmbedSeqs and a source has
// the export; nil else (the run builds, buildEmbedder).
func pinnedEmbed(ctx context.Context, s EmbedSetup, pdir string) ([]string, error) {
	m := modelNamed(s.Name)
	if m.Kind != KindEmbed || !slices.Equal(s.Seqs, DefaultEmbedSeqs) {
		return nil, nil
	}
	name, ok := PinnedExport(m, EmbedSlot)
	if !ok {
		return nil, nil
	}
	out, err := pinnedHere(ctx, pdir, name)
	if out == "" || err != nil {
		return nil, err
	}
	return seqPrograms(out)
}

// seqPrograms are the programs of a Core AI export of one per sequence length (their manifests
// sSEQ.parts.json), the shortest first: what the export holds.
func seqPrograms(export string) ([]string, error) {
	paths, err := filepath.Glob(filepath.Join(export, "s*.parts.json"))
	if err != nil {
		return nil, err
	}
	seq := func(p string) int {
		n, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(filepath.Base(p), "s"), ".parts.json"))
		return n
	}
	paths = slices.DeleteFunc(paths, func(p string) bool { return seq(p) <= 0 })
	if len(paths) == 0 {
		return nil, fmt.Errorf("chat: %s holds no programs of sequence lengths (sSEQ.parts.json)", export)
	}
	slices.SortFunc(paths, func(a, b string) int { return seq(a) - seq(b) })
	return paths, nil
}

// buildEmbedder converts the embedding model's programs for s.Seqs into pdir as the recipe says
// (its format and quant), or takes them from the shared layers, and sets c's Packages.
func buildEmbedder(ctx context.Context, c *EmbedConfig, s EmbedSetup, a *llm.Arch, model llm.Model, backend, pdir string, checkpoint func() (string, error)) error {
	var err error
	// the format is in the name, so that a program of an earlier default (lut4 before lut8) is
	// converted again rather than loaded
	format := cmp.Or(RecipeValue(s.Name, s.Repo, backend, "format"), a.DefaultFormatFor(model, backend))
	var outs, names []string
	var ps []program
	missing := false
	base := filepath.Join(pdir, fmt.Sprintf("embed%s-%s", a.Rev(), format))
	for _, seq := range s.Seqs {
		out := filepath.Join(pdir, fmt.Sprintf("embed%s-%s-s%d", a.Rev(), format, seq))
		if backend != llm.BackendCoreAI { // Core AI's are checked by their export below
			missing = missing || !converted(ctx, out+programExt(backend))
		}
		name := fmt.Sprintf("s%d", seq)
		outs, names, base = append(outs, out), append(names, name), base+"-"+name
		ps = append(ps, program{backend: backend, seq: seq, format: format, quant: RecipeValue(s.Name, s.Repo, backend, "quant")})
	}
	if len(ps) > 0 && slices.Equal(s.Seqs, DefaultEmbedSeqs) {
		ps[0].record, ps[0].slot = map[string]any{"format": format, "seqs": slices.Clone(s.Seqs)}, EmbedSlot
	}
	if backend == llm.BackendCoreAI {
		missing = !converted(ctx, base+programExt(backend))
	}
	if missing {
		// nothing converted now (bonsaiai-dev models fetch): no checkpoint either
		if err := llm.MayConvert(ctx, base+programExt(backend)); err != nil {
			return err
		}
		if _, err := checkpoint(); err != nil {
			return err
		}
	}
	if backend == llm.BackendCoreAI {
		// the lengths as the functions of one Core AI program, the weights once
		if c.Packages, err = convertShared(ctx, c.ModelConfig, c.Weights, base, names, ps, s.Log); err != nil {
			return err
		}
		return nil
	}
	for i, p := range ps {
		path, err := convert(ctx, c.ModelConfig, c.Weights, outs[i]+programExt(backend), p, s.Log)
		if err != nil {
			return err
		}
		c.Packages = append(c.Packages, path)
	}
	return nil
}

func init() {
	// the Core AI export of an embedding model by slot: its programs of DefaultEmbedSeqs, as a
	// build names it (buildEmbedder)
	RegisterSlots(KindEmbed, func(ctx context.Context, m Model, chip string) (map[string]string, error) {
		config, err := fetch(ctx, m.Source(), "config.json", nil)
		if err != nil {
			return nil, nil
		}
		a, model, err := llm.LoadConfig(config, "")
		if err != nil {
			return nil, nil // not an architecture PrepareEmbedder converts
		}
		format := cmp.Or(RecipeValue(m.Name, m.Source(), llm.BackendCoreAI, "format"), a.DefaultFormatFor(model, llm.BackendCoreAI))
		name := fmt.Sprintf("embed%s-%s", a.Rev(), format)
		for _, seq := range DefaultEmbedSeqs {
			name += fmt.Sprintf("-s%d", seq)
		}
		return map[string]string{EmbedSlot: name + programExt(llm.BackendCoreAI)}, nil
	})
}

// EmbedConfig says where the embedding model is.
type EmbedConfig struct {
	// Packages are the model converted by bonsaiai-dev convert (an .mlpackage or an out.parts.json),
	// each with another sequence length (-seq).
	Packages []string
	// ModelConfig is config.json, Weights the checkpoint the token embeddings are read from,
	// Tokenizer tokenizer.model (default: next to config.json).
	ModelConfig, Weights, Tokenizer string
	// CacheDir is the compile cache ("" for none).
	CacheDir string
	// Log receives what loading does (nil for none).
	Log io.Writer
	// Name is the model's name in the API (default: the first package's).
	Name string
	// Backend picks the device as Config.Backend does.
	Backend string
}

// Embedder turns texts into sentence embeddings with PLaMo-Embedding, one text at a time: the
// last hidden state of the text's tokens, averaged and scaled to length 1, so that the dot
// product of two embeddings is their cosine similarity.
type Embedder struct {
	Tok  *tokenizer.SentencePiece
	Name string // the model's name

	dev    *bonsaiai.Device
	chains []*chain.Chain
	w      llm.Weights
	model  llm.Model
	bos    int32
	prefix []int32 // QueryPrefix's tokens alone

	mu     sync.Mutex
	closed bool        // by Close
	progs  []embedProg // shortest first
	amd    *amdEmbed   // an export for AMD's NPU instead of programs (LoadEmbedderAMD)
}

type embedProg struct {
	seq int
	p   decode.Program
}

// LoadEmbedder loads the embedding model.
func LoadEmbedder(ctx context.Context, c EmbedConfig) (*Embedder, error) {
	if len(c.Packages) == 0 {
		return nil, errors.New("chat: no embedding package")
	}
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	a, model, err := llm.LoadConfig(c.ModelConfig, "")
	if err != nil {
		return nil, err
	}
	if a.Name != "plamo-bi" {
		return nil, fmt.Errorf("chat: %s is not an embedding model bonsaiai-chat runs (only PLaMo-Embedding)", a.Title)
	}
	if c.Tokenizer == "" {
		c.Tokenizer = filepath.Join(filepath.Dir(c.ModelConfig), "tokenizer.model")
	}
	tok, err := tokenizer.LoadSentencePiece(c.Tokenizer)
	if err != nil {
		return nil, err
	}
	e, err := newEmbedder(tok, model)
	if err != nil {
		return nil, err
	}
	e.Name = c.Name
	if e.Name == "" {
		e.Name = programName(c.Packages[0])
	}
	if e.w, err = llm.OpenWeights(c.Weights, a); err != nil {
		return nil, err
	}
	if e.dev, _, err = llm.OpenDevice(ctx, c.Backend, c.CacheDir); err != nil {
		e.Close()
		return nil, err
	}
	logf("loading %s onto %s: %d programs, up to a minute or two (%s)", e.Name, llm.DeviceName(e.dev), len(c.Packages), compileNote(e.dev))
	for i, pkg := range c.Packages {
		bar := console.NewLoadBar(c.Log, fmt.Sprintf("  [%d/%d] %s", i+1, len(c.Packages), filepath.Base(pkg)), llm.ProgramBytes(pkg))
		ch, err := chain.Open(ctx, e.dev, pkg)
		if err != nil {
			bar.Failed("failed")
			e.Close()
			return nil, err
		}
		e.chains = append(e.chains, ch)
		where := "all on the NPU"
		if !ch.OnNPU() {
			where = "NOT all on the NPU"
		}
		parts := "1 part"
		if n := len(ch.Parts()); n > 1 {
			parts = fmt.Sprintf("%d parts", n)
		}
		bar.Done(fmt.Sprintf("%s, %s, %s", console.Duration(bar.Elapsed()), parts, where))
		if err := e.add(ch.Program(context.WithoutCancel(ctx))); err != nil {
			e.Close()
			return nil, fmt.Errorf("chat: %s: %w", pkg, err)
		}
	}
	logf("ready: embeddings of %d dimensions, up to %d tokens", e.Dim(), e.MaxTokens())
	pruneCache(c.CacheDir, logf) // after loading, which marks this model's entries used
	return e, nil
}

func newEmbedder(tok *tokenizer.SentencePiece, model llm.Model) (*Embedder, error) {
	bos, ok := tok.ID("<|startoftext|>")
	if !ok {
		return nil, errors.New("chat: the tokenizer has no <|startoftext|>")
	}
	return &Embedder{Tok: tok, model: model, bos: bos, prefix: tok.Encode(QueryPrefix)}, nil
}

// add checks a program (x (1, seq, hidden) and mask (1, seq) to y (1, seq, hidden)) and adds it.
func (e *Embedder) add(p decode.Program) error {
	d := e.model.Hidden()
	x, mask, y := p.InShape["x"], p.InShape["mask"], p.OutShape["y"]
	if len(x) != 3 || x[0] != 1 || x[2] != d {
		return fmt.Errorf("no input x (1, seq, %d)", d)
	}
	seq := x[1]
	if !slices.Equal(mask, []int{1, seq}) {
		return fmt.Errorf("no input mask (1, %d)", seq)
	}
	if !slices.Equal(y, []int{1, seq, d}) {
		return fmt.Errorf("no output y (1, %d, %d): not converted as an encoder", seq, d)
	}
	for _, o := range e.progs {
		if o.seq == seq {
			return fmt.Errorf("a program of %d tokens is there already", seq)
		}
	}
	e.progs = append(e.progs, embedProg{seq, p})
	slices.SortFunc(e.progs, func(a, b embedProg) int { return a.seq - b.seq })
	return nil
}

// Close releases the model. It waits for the text being embedded, and the texts after it fail
// with ErrClosed.
func (e *Embedder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.closed = true
	if e.amd != nil {
		e.amd.close()
		e.amd = nil
	}
	for i := len(e.chains) - 1; i >= 0; i-- {
		e.chains[i].Close()
	}
	e.chains = nil
	if e.dev != nil {
		e.dev.Close()
		e.dev = nil
	}
	if e.w != nil {
		e.w.Close()
		e.w = nil
	}
	return nil
}

// Dim is the length of an embedding.
func (e *Embedder) Dim() int { return e.model.Hidden() }

// MaxTokens is the most tokens a text can have, with the BOS and a query's instruction.
func (e *Embedder) MaxTokens() int {
	if e.amd != nil {
		return e.amd.maxTokens()
	}
	return e.progs[len(e.progs)-1].seq
}

// Tokens returns the tokens the model reads for a text, and how many of them at the start are
// left out of the mean: the BOS, and for a query the instruction QueryPrefix. A document is
// what is searched, and also any text that is not a search query. The instruction and the text
// are tokenized together (PLaMo-Embedding's encode_query), and the instruction's last token may
// take the text's first (its closing space and an English word: " capital"): only the tokens the
// instruction has alone at the start are left out, the joined one is the text's.
func (e *Embedder) Tokens(text string, query bool) (ids []int32, skip int) {
	if query {
		joint := e.Tok.Encode(QueryPrefix + text)
		n := 0
		for n < len(joint) && n < len(e.prefix) && joint[n] == e.prefix[n] {
			n++
		}
		return append([]int32{e.bos}, joint...), 1 + n
	}
	return append([]int32{e.bos}, e.Tok.Encode(text)...), 1
}

// Embedding is the embedding of one text.
type Embedding struct {
	Vector    []float32 // length 1
	Tokens    int       // tokens read, with the BOS and a query's instruction
	Truncated bool      // the text was cut to MaxTokens
	Time      time.Duration
}

var (
	// ErrTooLong is returned for a text over MaxTokens when it is not to be truncated.
	ErrTooLong = chatwire.ErrTooLong
	// ErrEmpty is returned for a text with no tokens of its own.
	ErrEmpty = chatwire.ErrEmpty
)

// Embed returns the embedding of text, as a search query or as a document (see Tokens). A text
// over MaxTokens is cut there when truncate is set, and an error otherwise.
func (e *Embedder) Embed(ctx context.Context, text string, query, truncate bool) (Embedding, error) {
	ids, skip := e.Tokens(text, query)
	var r Embedding
	if n := e.MaxTokens(); len(ids) > n {
		if !truncate {
			return r, fmt.Errorf("%w: %d tokens, at most %d", ErrTooLong, len(ids), n)
		}
		ids, r.Truncated = ids[:n], true
	}
	if len(ids) <= skip {
		return r, ErrEmpty
	}
	if err := ctx.Err(); err != nil {
		return r, err
	}
	t0 := time.Now()
	v, err := e.run(ids, skip)
	r.Vector, r.Tokens, r.Time = v, len(ids), time.Since(t0)
	return r, err
}

// run reads ids on the shortest program that holds them, padded and masked, and returns the
// mean of the last hidden state over ids[skip:], scaled to length 1.
func (e *Embedder) run(ids []int32, skip int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrClosed
	}
	if e.amd != nil {
		return e.amd.run(context.Background(), ids, skip, e.Dim())
	}
	i := slices.IndexFunc(e.progs, func(p embedProg) bool { return p.seq >= len(ids) })
	if i < 0 {
		return nil, fmt.Errorf("%w: %d tokens, at most %d", ErrTooLong, len(ids), e.MaxTokens())
	}
	p, seq, d := e.progs[i].p, e.progs[i].seq, e.Dim()
	x, err := llm.Embed(e.w, e.model, ids)
	if err != nil {
		return nil, err
	}
	x = append(x, make([]float32, (seq-len(ids))*d)...)
	mask := make([]float32, seq)
	for j := range ids {
		mask[j] = 1
	}
	bonsaiai.EncodeF16(p.In["x"], x)
	bonsaiai.EncodeF16(p.In["mask"], mask)
	if err := p.Run(); err != nil {
		return nil, err
	}
	y := make([]float32, len(ids)*d)
	bonsaiai.DecodeF16(y, p.Out["y"][:2*len(y)])
	return meanPool(y, d, skip), nil
}

// meanPool averages the rows of h (rows x d) from skip on and scales the mean to length 1.
func meanPool(h []float32, d, skip int) []float32 {
	sum := make([]float64, d)
	n := len(h)/d - skip
	for r := skip; r < len(h)/d; r++ {
		for j, v := range h[r*d : (r+1)*d] {
			sum[j] += float64(v)
		}
	}
	var norm float64
	for j := range sum {
		sum[j] /= float64(n)
		norm += sum[j] * sum[j]
	}
	norm = math.Sqrt(norm)
	out := make([]float32, d)
	for j, v := range sum {
		if norm > 0 {
			out[j] = float32(v / norm)
		}
	}
	return out
}

// Cosine is the cosine similarity of two embeddings (chatwire.Cosine).
func Cosine(a, b []float32) float64 { return chatwire.Cosine(a, b) }
