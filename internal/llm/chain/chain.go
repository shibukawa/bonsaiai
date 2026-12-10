// Package chain runs a model written in parts (bonsaiai-dev convert's out.parts.json) as one model: it
// loads every part, a package of its own, and binds the output buffer of each part as the input x
// of the next, so that nothing is copied between them. An input named like an output of an
// earlier part is bound to that output (Gemma 4's per-layer inputs and shared keys and values);
// other inputs (such as an encoder's mask) are one buffer bound to every part that takes them.
//
// A model converted with several KV cache lengths (tiers) is loaded one tier at a time: the
// shortest first, since a step costs in proportion to the cache's length, and the next when the
// sequence outgrows it (Grow), its state carried over by the caller (decode.Session.Migrate). The
// next tier can be loaded in the background ahead of time (Preload).
//
// A model split at its attention (llm.Paged, the manifest's Paged and Attention) runs in stages,
// the parts between two attention layers, with the program without weights that attends over a
// chunk of the cache loaded beside them (decode.Program.RunPart and Attn): the session holds that
// cache in buffers of the device (decode.Attention.NewBuf).
package chain

import (
	"context"
	"errors"
	"fmt"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// Part is one loaded part.
type Part struct {
	llm.PartRecord
	Placement bonsaiai.PlacementReport
	Cached    bool // compiled from the device's cache

	g     *bonsaiai.Graph
	req   *bonsaiai.Request
	emaNs int64 // smoothed NPU execution duration (ns) for pre-waking CPU MoE workers
	// the part's buffers that a stage of a model split at its attention syncs around it
	ins, outs []*bonsaiai.Buffer
	head      *borrowedHead // run as another chain's last part (Share), with no graph of its own
}

// tier is one loaded set of parts with its buffers.
type tier struct {
	parts             []*Part
	inputs, outputs   map[string]*bonsaiai.Buffer
	inShape, outShape map[string][]int
	passed            map[string]bool // outputs bound as inputs of a later part
	out               *bonsaiai.Buffer
	bufs              []*bonsaiai.Buffer
	loadTime          time.Duration

	// of a model split at its attention
	stages  [][]*Part // the parts between two attention layers
	attend  []int     // the layer attended after each stage but the last
	attn    *attention
	smaller []*attention // over shorter chunks, shortest first (llm.Manifest.Smaller)
	paged   int          // the chunk length
	context int          // the longest sequence (the manifest's Cache)
	kvOnly  bool         // the parts write the caches and output no logits (llm.Manifest.KVOnly)

	// of a model cut at its mixture of experts layers (llm.Manifest.Experts)
	moe     *moe
	moeAt   map[*Part]int // the layer whose experts run after each part that has them
	ownsMoE bool          // false for a chain made by Share, whose experts are the other's
}

// attention is the loaded program without weights that attends over one chunk of the cache.
type attention struct {
	g          *bonsaiai.Graph
	req        *bonsaiai.Request
	k, v, mask int // the arguments bound per call
	q, o, m, l *bonsaiai.Buffer
	sink       *bonsaiai.Buffer // the heads' sinks, of a program that takes them (paged.BuildSingleSink)
	bufs       []*bonsaiai.Buffer
	dev        *bonsaiai.Device
	placement  bonsaiai.PlacementReport
	mass       *mass // the two-level attention's, nil when the manifest has none
	chunk      int   // of a shorter chunk's (llm.Manifest.Smaller); 0 for the manifest's Paged
	// family is the tier's attention programs, over every chunk length: a buffer for one of
	// them is allocated as its input of that size (newBuf)
	family []*attention
}

// newBuf allocates a buffer of n bytes for the attention programs of the tier: as the input of
// that size of one of them, its keys and values (a chunk of the cache) before its mask, which
// the backend may run without copying it (bonsaiai.Graph.AllocInput: with Core AI a chunk of 8192
// of LFM3-1.7B, 16 MiB of keys and values, was copied in 0.56 of the call's 2.07 ms on an M1),
// else of the device. A buffer bound to an input of another shape of its size is copied as one
// of the device's (a mask of 128 rows over 4096 keys is as large as LFM3-1.7B's 1024 keys).
func (a *attention) newBuf(n int) (*bonsaiai.Buffer, error) {
	family := append([]*attention{a}, a.family...)
	for _, f := range family {
		if f.g.Args()[f.k].Bytes == n {
			return f.g.AllocInput(f.k)
		}
	}
	for _, f := range family {
		if f.g.Args()[f.mask].Bytes == n {
			return f.g.AllocInput(f.mask)
		}
	}
	return a.dev.AllocBuffer(n)
}

// mass is the loaded program without weights that weighs a chunk of bucket summaries for the
// two-level attention (decode.Sparse).
type mass struct {
	g         *bonsaiai.Graph
	req       *bonsaiai.Request
	k, mask   int
	q, r, w   *bonsaiai.Buffer
	bufs      []*bonsaiai.Buffer
	placement bonsaiai.PlacementReport
}

// Chain is a loaded model in parts.
type Chain struct {
	dev   *bonsaiai.Device
	units string // GraphSource.Units of every part
	gr    bonsaiai.GraphRunner
	tiers []llm.Tier
	index int   // the tier loaded
	cur   *tier // never nil after Open

	sharing bool              // made by Share: its cache buffers belong to another chain, so it cannot grow
	borrow  *Chain            // the chain Share made it from, whose head its last part may run (borrowedHead)
	meta    map[string]string // the parts' metadata (llm.ReadMeta), nil when unread

	mu    sync.Mutex
	pre   *preload // the next tier being loaded in the background, or nil
	ahead []*tier  // tiers after the loaded one that LoadAll has loaded, in order
}

type preload struct {
	done chan struct{}
	t    *tier
	err  error
}

// Open loads the model at path on dev: a manifest of parts (out.parts.json), whose first tier is
// loaded when it has several, or a single package.
func Open(ctx context.Context, dev *bonsaiai.Device, path string) (_ *Chain, err error) {
	defer console.Loading(path)()
	bar := loadBar(ctx, path)
	defer func() { bar(err) }()
	man, err := llm.ReadManifest(path)
	if err != nil {
		return nil, err
	}
	return open(ctx, dev, man, nil, nil, Options{})
}

// Options are how OpenWith loads a model.
type Options struct {
	// Units are the units every part runs on (bonsaiai.GraphSource.Units: "gpu", "cpu"; "" the
	// Neural Engine).
	Units string
	// Experts says which of the experts the host runs stay wired when they do not all fit
	// (experts.Placement).
	Experts experts.Placement
	// ExpertsPack, when set, is the pack of experts (experts.WritePack's, or bonsaiai-dev lowbit's)
	// the host runs in place of the one the manifest names: for comparing packs of a model.
	ExpertsPack string

	borrow *Chain // Share's: the chain whose head the last part may run
}

// OpenWith is Open with o.
func OpenWith(ctx context.Context, dev *bonsaiai.Device, path string, o Options) (_ *Chain, err error) {
	defer console.Loading(path)()
	bar := loadBar(ctx, path)
	defer func() { bar(err) }()
	man, err := llm.ReadManifest(path)
	if err != nil {
		return nil, err
	}
	return open(ctx, dev, man, nil, nil, o)
}

// OpenOn is Open with every part run on the units given (bonsaiai.GraphSource.Units: "gpu", "cpu";
// "" the Neural Engine).
func OpenOn(ctx context.Context, dev *bonsaiai.Device, path, units string) (_ *Chain, err error) {
	defer console.Loading(path)()
	bar := loadBar(ctx, path)
	defer func() { bar(err) }()
	man, err := llm.ReadManifest(path)
	if err != nil {
		return nil, err
	}
	return open(ctx, dev, man, nil, nil, Options{Units: units})
}

// Share loads the model at path like Open, but binds its KV cache inputs (kv_*, win_*, st_*: llm.CacheInput) to the
// buffers of the same inputs of c's loaded tier, so that both chains continue one sequence
// (decode.Session.Add): the same model converted with another number of tokens per call. The
// buffers stay c's; close the new chain before c, and do not Grow either chain while they share.
func (c *Chain) Share(ctx context.Context, dev *bonsaiai.Device, path string) (_ *Chain, err error) {
	defer console.Loading(path)()
	bar := loadBar(ctx, path)
	defer func() { bar(err) }()
	man, err := llm.ReadManifest(path)
	if err != nil {
		return nil, err
	}
	shared := map[string]*bonsaiai.Buffer{}
	for name, b := range c.cur.inputs {
		if llm.CacheInput(name) {
			shared[name] = b
		}
	}
	return open(ctx, dev, man, shared, c.cur.moe, Options{borrow: c})
}

// open loads the model of man; shared are cache buffers of another chain (Share) and sharedMoE
// its experts, nil for none.
func open(ctx context.Context, dev *bonsaiai.Device, man *llm.Manifest, shared map[string]*bonsaiai.Buffer, sharedMoE *moe, o Options) (*Chain, error) {
	units := o.Units
	gr, err := dev.Graph()
	if err != nil {
		return nil, err
	}
	c := &Chain{dev: dev, gr: gr, tiers: man.Tiered(), sharing: shared != nil, units: units, borrow: o.borrow}
	c.meta, _ = llm.ReadMeta(man) // conversions from before the metadata have none
	// On the HTP the attention programs load before the parts: a context goes into the first of
	// the NPU's process domains with room, and the attention programs loaded after Qwen4-35B-A3B's
	// 51 parts went into another, which a call then crossed into and back (about 3 ms a crossing:
	// 10 attention calls a token 24 to 48 ms, 1.8 ms when they had landed beside the parts)
	var pre *attnSet
	if man.Paged > 0 && dev.Info().Backend == "qnn" && !devenv.IsOff("chain.attnfirst") {
		if pre, err = loadAttnSet(ctx, c, man); err != nil {
			return nil, err
		}
	}
	if c.cur, err = c.load(ctx, c.tiers[0].Parts, shared); err != nil {
		pre.close()
		return nil, err
	}
	if man.Paged > 0 {
		if err := c.cur.loadPaged(ctx, c, man, pre); err != nil {
			c.cur.close()
			return nil, err
		}
	}
	if p, ok := experts.DebugOpt("pack"); ok && p != "" {
		o.ExpertsPack = p // BONSAIAI_DEV's moe.pack=FILE, over the model's
	}
	if man.Experts != nil && o.ExpertsPack != "" {
		if man.Experts.Host == nil {
			c.cur.close()
			return nil, fmt.Errorf("chain: %s's experts are not the host's, which a pack replaces", o.ExpertsPack)
		}
		rec, host := *man.Experts, *man.Experts.Host
		host.Checkpoint, rec.Host = o.ExpertsPack, &host
		m := *man
		m.Experts = &rec
		man = &m
	}
	if man.Experts != nil {
		if err := c.cur.loadExperts(ctx, c, man, sharedMoE, o.Experts); err != nil {
			c.cur.close()
			return nil, err
		}
	}
	return c, nil
}

// loadExperts loads the experts of a model cut at its mixture of experts layers, or takes
// another chain's (Share), and finds the parts they run after.
func (t *tier) loadExperts(ctx context.Context, c *Chain, man *llm.Manifest, shared *moe, p experts.Placement) error {
	if len(man.Tiers) > 0 {
		return fmt.Errorf("chain: a model cut at its mixture of experts layers has no tiers")
	}
	if shared != nil {
		t.moe = shared
	} else {
		m, err := loadMoE(ctx, c, man.Experts, p)
		if err != nil {
			return err
		}
		t.moe, t.ownsMoE = m, true
	}
	var err error
	t.moeAt, err = t.moeHooks()
	return err
}

// loadPaged loads the attention program of a model split at its attention and groups the parts
// into the stages between the attention layers: a stage ends with a part that outputs attn_q_N.
// attnSet is the attention programs of a model split at its attention, loaded (loadAttnSet):
// the one over the manifest's chunks, those over shorter chunks, and the mass program.
type attnSet struct {
	attn    *attention
	smaller []*attention
	mass    *mass
}

func (a *attnSet) close() {
	if a == nil {
		return
	}
	if a.attn != nil {
		if a.attn.mass == nil && a.mass != nil {
			a.mass.close()
		}
		a.attn.close()
	} else if a.mass != nil {
		a.mass.close()
	}
	for _, s := range a.smaller {
		s.close()
	}
}

// loadAttnSet loads the attention programs of man (loadPaged's).
func loadAttnSet(ctx context.Context, c *Chain, man *llm.Manifest) (*attnSet, error) {
	if man.Attention == nil {
		return nil, fmt.Errorf("chain: a model split at its attention needs its attention program")
	}
	set := &attnSet{}
	a, err := loadAttention(ctx, c, man.Attention.Path)
	if a != nil {
		set.attn = a
	}
	if err != nil {
		set.close()
		return nil, err
	}
	smaller := man.Smaller
	if llm.HasSinks(man) {
		// the shorter chunks' programs in the model's form, which give the maximum and sum of
		// exps the session adds the heads' sinks with (llm.SinkSmallerExt); the form for a chunk
		// holding the whole sequence (paged.Single) gives neither (m 0, l 1)
		sm, err := llm.ReadSinkSmaller(man.Attention.Path)
		if err != nil {
			set.close()
			return nil, err
		}
		smaller = sm
	}
	for _, r := range smaller {
		// a shorter chunk's program the NPU does not take all of is left out: the host's
		// cache stays in the next chunk that has one (decode.Program.Smaller)
		sa, err := loadAttention(ctx, c, r.Path)
		if err == nil && !sa.placement.OnNPU() {
			err = fmt.Errorf("not all on the NPU")
		}
		if err != nil {
			if sa != nil {
				sa.close()
			}
			// told: a long prompt then runs over the longer chunks (the HTP's process domain full
			// at the load: gpt-oss-20b's shorter chunks' programs did not map)
			fmt.Fprintf(os.Stderr, "chain: the attention over chunks of %d left out: %v\n", r.Chunk(), err)
			continue
		}
		sa.chunk = r.Chunk()
		set.smaller = append(set.smaller, sa)
	}
	if man.Mass != nil {
		if set.mass, err = loadMass(ctx, c, man.Mass.Path); err != nil {
			set.close()
			return nil, err
		}
	}
	return set, nil
}

func (t *tier) loadPaged(ctx context.Context, c *Chain, man *llm.Manifest, pre *attnSet) error {
	if man.Attention == nil || man.Cache <= 0 || len(man.Tiers) > 0 {
		return fmt.Errorf("chain: a model split at its attention needs its attention program and one cache length")
	}
	t.paged, t.context, t.kvOnly = man.Paged, man.Cache, man.KVOnly
	var cur []*Part
	for i, p := range t.parts {
		cur = append(cur, p)
		layer := -1
		for _, n := range p.outNames() {
			if strings.HasPrefix(n, "attn_q_") {
				if _, err := fmt.Sscanf(n, "attn_q_%d", &layer); err != nil {
					return fmt.Errorf("chain: part %d: output %s", i, n)
				}
			}
		}
		if layer >= 0 {
			t.stages, t.attend, cur = append(t.stages, cur), append(t.attend, layer), nil
		}
	}
	if len(cur) == 0 && t.kvOnly {
		// the last part computes the keys and values of a layer whose output no cache needs:
		// the session writes them, and nothing attends for it
		t.attend = t.attend[:len(t.attend)-1]
	} else {
		if len(cur) == 0 || len(t.attend) == 0 {
			return fmt.Errorf("chain: the parts of a model split at its attention must alternate with it, ending with a part")
		}
		t.stages = append(t.stages, cur)
	}
	set := pre
	if set == nil {
		var err error
		if set, err = loadAttnSet(ctx, c, man); err != nil {
			return err
		}
	}
	t.attn, t.smaller = set.attn, set.smaller
	family := append([]*attention{t.attn}, t.smaller...)
	for _, f := range family {
		f.family = family
	}
	t.attn.mass = set.mass
	return nil
}

// loadAttention loads an attention program without weights over one chunk of the cache. On an
// error it returns what it loaded, to close.
func loadAttention(ctx context.Context, c *Chain, path string) (*attention, error) {
	a := &attention{dev: c.dev}
	var err error
	loaded := console.LoadingPart(llm.PartBytes(path))
	a.g, err = c.gr.Compile(ctx, bonsaiai.GraphSource{Path: path, Units: c.units})
	loaded(err == nil)
	if err != nil {
		return a, fmt.Errorf("chain: the attention program (%s): %w", path, err)
	}
	a.placement = a.g.Placement()
	if a.req, err = a.g.NewRequest(); err != nil {
		return a, err
	}
	for _, arg := range a.g.Args() {
		switch arg.Name {
		case "k":
			a.k = arg.Index
			continue
		case "v":
			a.v = arg.Index
			continue
		case "mask":
			a.mask = arg.Index
			continue
		}
		var b *bonsaiai.Buffer
		if arg.Kind == bonsaiai.ArgOutput {
			b, err = a.g.AllocOutput(arg.Index)
		} else {
			b, err = a.g.AllocInput(arg.Index)
		}
		if err != nil {
			return a, err
		}
		a.bufs = append(a.bufs, b)
		if err := a.req.Bind(arg.Index, b); err != nil {
			return a, err
		}
		switch arg.Name {
		case "q":
			a.q = b
		case "o":
			a.o = b
		case "m":
			a.m = b
		case "l":
			a.l = b
		case "sink":
			a.sink = b
		}
	}
	if a.q == nil || a.o == nil || a.m == nil || a.l == nil {
		return a, fmt.Errorf("chain: the attention program does not have q, o, m and l")
	}
	return a, nil
}

// loadMass loads the mass program of the two-level attention.
func loadMass(ctx context.Context, c *Chain, path string) (*mass, error) {
	ms := &mass{}
	var err error
	loaded := console.LoadingPart(llm.PartBytes(path))
	ms.g, err = c.gr.Compile(ctx, bonsaiai.GraphSource{Path: path, Units: c.units})
	loaded(err == nil)
	if err != nil {
		return nil, fmt.Errorf("chain: the mass program (%s): %w", path, err)
	}
	ms.placement = ms.g.Placement()
	if ms.req, err = ms.g.NewRequest(); err != nil {
		return nil, err
	}
	for _, arg := range ms.g.Args() {
		switch arg.Name {
		case "k":
			ms.k = arg.Index
			continue
		case "mask":
			ms.mask = arg.Index
			continue
		}
		var b *bonsaiai.Buffer
		if arg.Kind == bonsaiai.ArgOutput {
			b, err = ms.g.AllocOutput(arg.Index)
		} else {
			b, err = ms.g.AllocInput(arg.Index)
		}
		if err != nil {
			return nil, err
		}
		ms.bufs = append(ms.bufs, b)
		if err := ms.req.Bind(arg.Index, b); err != nil {
			return nil, err
		}
		switch arg.Name {
		case "q":
			ms.q = b
		case "r":
			ms.r = b
		case "w":
			ms.w = b
		}
	}
	if ms.q == nil || ms.r == nil || ms.w == nil {
		return nil, fmt.Errorf("chain: the mass program does not have q, r and w")
	}
	return ms, nil
}

// program is the attention as decode takes it, run under ctx (that of the tier's program, not
// the load's: bonsaiai-chat cancels the context it loads under once the model is up).
func (a *attention) program(ctx context.Context, chunk int) *decode.Attention {
	var sink []byte
	if a.sink != nil {
		sink = a.sink.Bytes()
	}
	return &decode.Attention{
		Chunk: chunk,
		Q:     a.q.Bytes(), O: a.o.Bytes(), M: a.m.Bytes(), L: a.l.Bytes(), Sink: sink,
		NewBuf: func(n int) (decode.Buf, error) { return a.newBuf(n) },
		Run: func(k, v, mask decode.Buf) error {
			for _, x := range []struct {
				i int
				b decode.Buf
			}{{a.k, k}, {a.v, v}, {a.mask, mask}} {
				hb, ok := x.b.(*bonsaiai.Buffer)
				if !ok {
					return fmt.Errorf("chain: a chunk not allocated by the attention program")
				}
				hb.SyncToDevice(0, hb.Size())
				if err := a.req.Bind(x.i, hb); err != nil {
					return err
				}
			}
			a.q.SyncToDevice(0, a.q.Size())
			if a.sink != nil {
				a.sink.SyncToDevice(0, a.sink.Size())
			}
			if err := a.req.Run(ctx); err != nil {
				return err
			}
			for _, b := range []*bonsaiai.Buffer{a.o, a.m, a.l} {
				b.SyncFromDevice(0, b.Size())
			}
			return nil
		},
		Mass: a.mass.program(ctx),
	}
}

// program is the mass program as decode takes it, nil for none.
func (ms *mass) program(ctx context.Context) *decode.Mass {
	if ms == nil {
		return nil
	}
	return &decode.Mass{
		Q: ms.q.Bytes(), R: ms.r.Bytes(), W: ms.w.Bytes(),
		Run: func(k, mask decode.Buf) error {
			for _, x := range []struct {
				i int
				b decode.Buf
			}{{ms.k, k}, {ms.mask, mask}} {
				hb, ok := x.b.(*bonsaiai.Buffer)
				if !ok {
					return fmt.Errorf("chain: a chunk not allocated by the attention program")
				}
				hb.SyncToDevice(0, hb.Size())
				if err := ms.req.Bind(x.i, hb); err != nil {
					return err
				}
			}
			ms.q.SyncToDevice(0, ms.q.Size())
			ms.r.SyncToDevice(0, ms.r.Size())
			if err := ms.req.Run(ctx); err != nil {
				return err
			}
			ms.w.SyncFromDevice(0, ms.w.Size())
			return nil
		},
	}
}

func (ms *mass) close() {
	if ms == nil {
		return
	}
	if ms.req != nil {
		ms.req.Close()
	}
	if ms.g != nil {
		ms.g.Close()
	}
	for _, b := range ms.bufs {
		b.Close()
	}
}

func (a *attention) close() {
	a.mass.close()
	if a.req != nil {
		a.req.Close()
	}
	if a.g != nil {
		a.g.Close()
	}
	for _, b := range a.bufs {
		b.Close()
	}
}

// load compiles and binds one tier's parts. Inputs named in shared are bound to those buffers
// instead of new ones, and are not owned.
func (c *Chain) load(ctx context.Context, list []llm.PartRecord, shared map[string]*bonsaiai.Buffer) (*tier, error) {
	start := time.Now()
	t := &tier{inputs: map[string]*bonsaiai.Buffer{}, outputs: map[string]*bonsaiai.Buffer{}, inShape: map[string][]int{}, outShape: map[string][]int{}, passed: map[string]bool{}}
	var err error
	for i, lp := range list {
		if i == len(list)-1 && i > 0 {
			hp, err := c.borrowHead(t, lp, i)
			if err != nil {
				t.close()
				return nil, err
			}
			if hp != nil {
				t.parts = append(t.parts, hp)
				t.out = hp.outs[0]
				continue
			}
		}
		p := &Part{PartRecord: lp}
		// the load's bar goes by the parts loaded and the time of the ones before
		loaded := console.LoadingPart(llm.PartBytes(lp.Path))
		p.g, err = c.gr.Compile(ctx, bonsaiai.GraphSource{Path: lp.Path, Units: c.units})
		loaded(err == nil)
		if err != nil {
			t.close()
			return nil, fmt.Errorf("chain: part %d (%s): %w", i, lp.Path, err)
		}
		t.parts = append(t.parts, p)
		p.Placement, p.Cached = p.g.Placement(), p.g.Cached()
		if p.req, err = p.g.NewRequest(); err != nil {
			t.close()
			return nil, err
		}
		var out *bonsaiai.Buffer
		for _, a := range p.g.Args() {
			var b *bonsaiai.Buffer
			switch {
			case a.Kind == bonsaiai.ArgOutput:
				if b, err = p.g.AllocOutput(a.Index); err != nil {
					t.close()
					return nil, err
				}
				t.bufs = append(t.bufs, b)
				if a.Name == "y" {
					out = b
				} else {
					t.outputs[a.Name], t.outShape[a.Name] = b, a.Dims
				}
			case a.Name == "x" && i > 0:
				b = t.out
				if b.Size() < a.Bytes {
					t.close()
					return nil, fmt.Errorf("chain: part %d takes x of %d bytes, the part before gives %d", i, a.Bytes, b.Size())
				}
			case t.outputs[a.Name] != nil:
				b = t.outputs[a.Name]
				if b.Size() != a.Bytes {
					t.close()
					return nil, fmt.Errorf("chain: part %d takes %s of %d bytes, an earlier part outputs %d", i, a.Name, a.Bytes, b.Size())
				}
				t.passed[a.Name] = true
			default:
				if b = t.inputs[a.Name]; b == nil {
					if b = shared[a.Name]; b != nil {
						if b.Size() != a.Bytes {
							t.close()
							return nil, fmt.Errorf("chain: part %d takes %s of %d bytes, the shared buffer has %d", i, a.Name, a.Bytes, b.Size())
						}
					} else if b, err = p.g.AllocInput(a.Index); err != nil {
						// (the caches among them: where the backend can, memory it runs from
						// without a copy at each call)
						t.close()
						return nil, err
					} else {
						t.bufs = append(t.bufs, b)
					}
					t.inputs[a.Name], t.inShape[a.Name] = b, a.Dims
				}
			}
			if err := p.req.Bind(a.Index, b); err != nil {
				t.close()
				return nil, err
			}
			if a.Kind == bonsaiai.ArgOutput {
				p.outs = append(p.outs, b)
			} else {
				p.ins = append(p.ins, b)
			}
		}
		if out == nil {
			t.close()
			return nil, fmt.Errorf("chain: part %d has no output y", i)
		}
		t.out = out
	}
	t.outputs["y"] = t.out
	if lp := t.parts[len(t.parts)-1]; lp.head != nil {
		t.outShape["y"] = lp.Output.Shape
	} else {
		for _, a := range lp.g.Args() {
			if a.Kind == bonsaiai.ArgOutput && a.Name == "y" {
				t.outShape["y"] = a.Dims
			}
		}
	}
	t.loadTime = time.Since(start)
	return t, nil
}

func (t *tier) close() {
	if t.ownsMoE {
		t.moe.report()
		t.moe.close()
	}
	t.moe, t.ownsMoE = nil, false
	if t.attn != nil {
		t.attn.close()
		t.attn = nil
	}
	for _, a := range t.smaller {
		a.close()
	}
	t.smaller = nil
	for _, p := range t.parts {
		if p.req != nil {
			p.req.Close()
		}
		if p.g != nil {
			p.g.Close()
		}
	}
	for _, b := range t.bufs {
		b.Close()
	}
	t.parts, t.bufs = nil, nil
}

// canOverlapNext reports whether next is an independent NPU part (e.g. a split shared expert)
// that does not consume layer's routed expert output (moe_o_<layer>), so CPU routed experts
// can run concurrently with next on the NPU.
func (t *tier) canOverlapNext(next *Part, layer int) bool {
	if t.moe == nil || t.moe.host == nil || next == nil {
		return false
	}
	if _, hasMoE := t.moeAt[next]; hasMoE {
		return false
	}
	ob := t.inputs[fmt.Sprintf("moe_o_%d", layer)]
	if ob == nil {
		return false
	}
	return !slices.Contains(next.ins, ob)
}

// runPartNPU runs the part; when hasMoE and BONSAIAI_DEV=mxfp4.prewake=US is set,
// schedules a one-shot timer to wake CPU mxfp4 workers US microseconds before the part's
// smoothed duration elapses.
func (t *tier) runPartNPU(ctx context.Context, p *Part, hasMoE bool) error {
	if !hasMoE || t.moe == nil || t.moe.host == nil {
		return p.run(ctx)
	}
	us := mxfp4.PrewakeUS()
	if us <= 0 {
		return p.run(ctx)
	}
	leadNs := int64(us) * 1000
	var timer *time.Timer
	if p.emaNs > leadNs+100_000 {
		timer = time.AfterFunc(time.Duration(p.emaNs-leadNs), mxfp4.Wake)
	}
	start := time.Now()
	runErr := p.run(ctx)
	if timer != nil {
		timer.Stop()
	}
	dur := time.Since(start).Nanoseconds()
	if p.emaNs == 0 {
		p.emaNs = dur
	} else {
		p.emaNs = (p.emaNs*7 + dur) / 8
	}
	return runErr
}

func (t *tier) run(ctx context.Context) error {
	for i := 0; i < len(t.parts); i++ {
		p := t.parts[i]
		layer, hasMoE := t.moeAt[p]
		if err := t.runPartNPU(ctx, p, hasMoE); err != nil {
			return fmt.Errorf("chain: part %d: %w", i, err)
		}
		if hasMoE {
			if i+1 < len(t.parts) && t.canOverlapNext(t.parts[i+1], layer) {
				next := t.parts[i+1]
				i++
				expErrCh := make(chan error, 1)
				go func() { expErrCh <- t.runExperts(ctx, layer) }()
				partErr := next.run(ctx)
				expErr := <-expErrCh
				if partErr != nil {
					return fmt.Errorf("chain: part %d: %w", i, partErr)
				}
				if expErr != nil {
					return expErr
				}
			} else if err := t.runExperts(ctx, layer); err != nil {
				return err
			}
		}
	}
	if t.moe != nil {
		t.moe.Runs++
	}
	return nil
}

// program returns the tier as a decode.Program; Run syncs the buffers around the parts.
func (t *tier) program(ctx context.Context) decode.Program {
	p := decode.Program{In: map[string][]byte{}, Out: map[string][]byte{}, InShape: t.inShape, OutShape: t.outShape}
	for n, b := range t.inputs {
		p.In[n] = b.Bytes()
	}
	for n, b := range t.outputs {
		p.Out[n] = b.Bytes()
	}
	if t.attn != nil {
		p.Attend, p.Context, p.Attn, p.NoLogits = t.attend, t.context, t.attn.program(ctx, t.paged), t.kvOnly
		for _, a := range t.smaller {
			p.Smaller = append(p.Smaller, a.program(ctx, a.chunk))
		}
		p.Carry, p.StageIn = t.carry, t.stageIn
		p.RunMany = func(i, n int, step func(c int) error, ran func(c int, inputs []string, last bool) error) error {
			return t.runMany(ctx, i, n, step, ran)
		}
		p.RunPart = func(i int) error {
			stage := t.stages[i]
			for j := 0; j < len(stage); j++ {
				part := stage[j]
				for _, b := range part.ins {
					b.SyncToDevice(0, b.Size())
				}
				layer, hasMoE := t.moeAt[part]
				if err := t.runPartNPU(ctx, part, hasMoE); err != nil {
					return fmt.Errorf("chain: %s: %w", part.Path, err)
				}
				for _, b := range part.outs {
					b.SyncFromDevice(0, b.Size())
				}
				if hasMoE {
					if j+1 < len(stage) && t.canOverlapNext(stage[j+1], layer) {
						next := stage[j+1]
						j++
						expErrCh := make(chan error, 1)
						go func() { expErrCh <- t.runExperts(ctx, layer) }()
						for _, b := range next.ins {
							b.SyncToDevice(0, b.Size())
						}
						partErr := next.run(ctx)
						if partErr == nil {
							for _, b := range next.outs {
								b.SyncFromDevice(0, b.Size())
							}
						}
						expErr := <-expErrCh
						if partErr != nil {
							return fmt.Errorf("chain: %s: %w", next.Path, partErr)
						}
						if expErr != nil {
							return expErr
						}
					} else if err := t.runExperts(ctx, layer); err != nil {
						return err
					}
				}
			}
			return nil
		}
	}
	if lp := t.parts[len(t.parts)-1]; lp.head == nil && t.inputs["last"] != nil && !t.kvOnly {
		// the last part again, for another row's logits (decode.Program.RunTail): its other
		// inputs are as the step left them
		p.RunTail = func() error {
			last := t.inputs["last"]
			last.SyncToDevice(0, last.Size())
			if err := lp.run(ctx); err != nil {
				return fmt.Errorf("chain: %s: %w", lp.Path, err)
			}
			if t.out != nil {
				t.out.SyncFromDevice(0, t.out.Size())
			}
			for _, name := range lp.outNames() {
				if b := t.outputs[name]; b != nil {
					b.SyncFromDevice(0, b.Size())
				}
			}
			return nil
		}
	}
	p.Run = func() error {
		for _, b := range t.inputs {
			b.SyncToDevice(0, b.Size())
		}
		if err := t.run(ctx); err != nil {
			return err
		}
		for n, b := range t.outputs {
			if !t.passed[n] {
				b.SyncFromDevice(0, b.Size())
			}
		}
		return nil
	}
	return p
}

// runMany runs stage i for n steps, a part at a time (decode.Program.RunMany): each part for
// every step, in order, before the next part. What a part hands to the parts after it (its y,
// any other output a later part takes, its experts' output) is kept by step and put back before
// each later part runs for the step. The experts after a part then run once for all the steps'
// rows (moe.runMany), where a part for a step at a time runs them for the step's alone.
func (t *tier) runMany(ctx context.Context, i, n int, step func(c int) error, ran func(c int, inputs []string, last bool) error) (err error) {
	parts := t.stages[i]
	// by step, what the stage's parts so far hand on: the buffers and their contents
	type kept struct {
		b *bonsaiai.Buffer
		v []byte
	}
	inner := make([][]kept, n)
	keep := func(c int, b *bonsaiai.Buffer, v []byte) {
		for j := range inner[c] {
			if inner[c][j].b == b {
				inner[c][j].v = append(inner[c][j].v[:0], v...)
				return
			}
		}
		inner[c] = append(inner[c], kept{b, slices.Clone(v)})
	}
	// The experts of a routed part run on the CPU in batches of pipe steps, on a goroutine of
	// their own, while the Neural Engine goes on with the part for the next steps and then the
	// next part for the steps whose experts are done: the two take turns no longer (pipeBatch).
	pipe := pipeSteps()
	type batch struct {
		layer         int
		xs, lgs, outs [][]byte
		rows          []int
		done          chan struct{}
		err           error
	}
	var jobs chan *batch
	var worker sync.WaitGroup
	if pipe > 0 {
		jobs = make(chan *batch, 64)
		worker.Add(1)
		go func() {
			defer worker.Done()
			for b := range jobs {
				if ctx.Err() == nil {
					b.err = t.moe.runMany(ctx, b.layer, b.xs, b.lgs, b.outs, b.rows)
				} else {
					b.err = ctx.Err()
				}
				close(b.done)
			}
		}()
		defer func() {
			close(jobs)
			worker.Wait() // no batch left at the buffers after this returns
		}()
	}
	// the routed part before's experts each step waits for: its batch and output
	var pendOb *bonsaiai.Buffer
	var pendOf []*batch
	var pendOut [][]byte
	for k, part := range parts {
		last := k == len(parts)-1
		names := t.partIn(part)
		hands := t.hands(part)
		layer, routed := t.moeAt[part]
		var xb, lb, ob *bonsaiai.Buffer
		var xs, lgs, outs [][]byte
		var rows []int
		if routed {
			xb, lb = t.outputs[fmt.Sprintf("moe_x_%d", layer)], t.outputs[fmt.Sprintf("moe_logits_%d", layer)]
			ob = t.inputs[fmt.Sprintf("moe_o_%d", layer)]
		}
		var of []*batch // by step, its batch (pipe)
		var cur *batch
		for c := range n {
			if pendOf != nil {
				b := pendOf[c]
				<-b.done
				if b.err != nil {
					return b.err
				}
				keep(c, pendOb, pendOut[c])
			}
			if err := step(c); err != nil {
				return err
			}
			for _, h := range inner[c] {
				copy(h.b.Bytes(), h.v)
			}
			for _, b := range part.ins {
				b.SyncToDevice(0, b.Size())
			}
			if err := part.run(ctx); err != nil {
				return fmt.Errorf("chain: %s: %w", part.Path, err)
			}
			for _, b := range part.outs {
				b.SyncFromDevice(0, b.Size())
			}
			switch {
			case routed && last:
				// (nothing after it in the stage waits for the experts: for the step alone)
				if err := t.runExperts(ctx, layer); err != nil {
					return err
				}
			case routed && pipe > 0:
				if cur == nil {
					cur = &batch{layer: layer, done: make(chan struct{})}
				}
				o := make([]byte, ob.Size())
				cur.xs, cur.lgs = append(cur.xs, slices.Clone(xb.Bytes())), append(cur.lgs, slices.Clone(lb.Bytes()))
				cur.outs, cur.rows = append(cur.outs, o), append(cur.rows, t.stepRows(layer))
				outs, of = append(outs, o), append(of, cur)
				if len(cur.xs) == pipe || c == n-1 {
					jobs <- cur
					cur = nil
				}
			case routed:
				xs, lgs = append(xs, slices.Clone(xb.Bytes())), append(lgs, slices.Clone(lb.Bytes()))
				outs, rows = append(outs, make([]byte, ob.Size())), append(rows, t.stepRows(layer))
			}
			if err := ran(c, names, last); err != nil {
				return err
			}
			for _, b := range hands {
				keep(c, b, b.Bytes())
			}
		}
		pendOf, pendOb, pendOut = nil, nil, nil
		switch {
		case routed && !last && pipe > 0:
			pendOf, pendOb, pendOut = of, ob, outs
		case routed && !last:
			if err := t.moe.runMany(ctx, layer, xs, lgs, outs, rows); err != nil {
				return err
			}
			for c := range n {
				keep(c, ob, outs[c])
			}
		}
	}
	// (a stage's last part takes the experts before it: none left here)
	for _, b := range pendOf {
		<-b.done
		if b.err != nil {
			return b.err
		}
	}
	return nil
}

// pipeBatch is the steps of a batch of a routed part's experts that run on the CPU while the
// Neural Engine goes on (tier.runMany): 4 steps of 128 rows, the host's rows of a run
// (hostRows). BONSAIAI_DEV's moe.pipe=N over it, 0 for the experts of all the steps after the
// part, the Neural Engine waiting.
const pipeBatch = 4

func pipeSteps() int {
	if v, ok := experts.DebugOpt("pipe"); ok {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return pipeBatch
}

// partIn names the model inputs part takes.
func (t *tier) partIn(part *Part) []string {
	var names []string
	for name, b := range t.inputs {
		if slices.Contains(part.ins, b) {
			names = append(names, name)
		}
	}
	return names
}

// hands is the outputs of part that a part after it takes as an input.
func (t *tier) hands(part *Part) []*bonsaiai.Buffer {
	var out []*bonsaiai.Buffer
	after := false
	for _, p := range t.parts {
		if p == part {
			after = true
			continue
		}
		if !after {
			continue
		}
		for _, b := range p.ins {
			if slices.Contains(part.outs, b) && !slices.Contains(out, b) {
				out = append(out, b)
			}
		}
	}
	return out
}

// stageIn names the model inputs the parts of stage i take (decode.Program.StageIn).
func (t *tier) stageIn(i int) []string {
	var names []string
	for name, b := range t.inputs {
		for _, part := range t.stages[i] {
			if slices.Contains(part.ins, b) {
				names = append(names, name)
				break
			}
		}
	}
	return names
}

// carry is the inputs of the stages after stage i that hold what the stages up to it hand on
// for the step's tokens (decode.Program.Carry): an output of one of their parts (the hidden
// state y, bound as the next part's x, and any other a later part takes), the output of the
// attention after one of them, which the session writes (attn_o_N, attn_ot_N), and that of the
// experts after one of their parts (moe_o_N).
func (t *tier) carry(i int) [][]byte {
	from := map[*bonsaiai.Buffer]int{} // the stage that writes a buffer, or after which it is written
	for s, parts := range t.stages {
		for _, part := range parts {
			for _, b := range part.outs {
				from[b] = s
			}
			if layer, ok := t.moeAt[part]; ok {
				if b := t.inputs[fmt.Sprintf("moe_o_%d", layer)]; b != nil {
					from[b] = s
				}
			}
		}
	}
	for s, layer := range t.attend {
		for _, f := range []string{"attn_o_%d", "attn_ot_%d"} {
			if b := t.inputs[fmt.Sprintf(f, layer)]; b != nil {
				from[b] = s
			}
		}
	}
	var out [][]byte
	var seen []*bonsaiai.Buffer
	for _, parts := range t.stages[i+1:] {
		for _, part := range parts {
			for _, b := range part.ins {
				if s, ok := from[b]; ok && s <= i && !slices.Contains(seen, b) {
					seen = append(seen, b)
					out = append(out, b.Bytes())
				}
			}
		}
	}
	return out
}

// Meta is the metadata of the parts (llm.ReadMeta), nil for a conversion from before it.
func (c *Chain) Meta() map[string]string { return c.meta }

// Program returns the loaded tier as a decode.Program: its inputs and outputs by name (y is the
// last part's) and the parts' metadata. After Grow the program is a different one; take it again.
func (c *Chain) Program(ctx context.Context) decode.Program {
	p := c.cur.program(ctx)
	p.Meta = c.meta
	return p
}

// Input returns the buffer of a model input (x, or another input such as mask).
func (c *Chain) Input(name string) *bonsaiai.Buffer { return c.cur.inputs[name] }

// Output returns the buffer of the last part's output.
func (c *Chain) Output() *bonsaiai.Buffer { return c.cur.out }

// Parts returns the loaded parts in order.
func (c *Chain) Parts() []*Part { return c.cur.parts }

// LoadTime is how long the loaded tier took to compile and bind.
func (c *Chain) LoadTime() time.Duration { return c.cur.loadTime }

// OnNPU reports whether every loaded part, and the attention program of a model split at its
// attention (with its mass program), was verified to run on the NPU.
func (c *Chain) OnNPU() bool {
	for _, p := range c.cur.parts {
		if !p.Placement.OnNPU() {
			return false
		}
	}
	if a := c.cur.attn; a != nil && (!a.placement.OnNPU() || a.mass != nil && !a.mass.placement.OnNPU()) {
		return false
	}
	return len(c.cur.parts) > 0
}

// HasMass reports whether the model split at its attention has the mass program of the two-level
// attention (decode.Sparse).
func (c *Chain) HasMass() bool { return c.cur.attn != nil && c.cur.attn.mass != nil }

// Paged is the chunk length of a model split at its attention, 0 for another.
func (c *Chain) Paged() int { return c.cur.paged }

// Chunks is the chunk lengths a model split at its attention attends over, shortest first: those
// of the shorter chunks' programs that loaded on the NPU (llm.Manifest.Smaller), then Paged.
func (c *Chain) Chunks() []int {
	var cs []int
	for _, a := range c.cur.smaller {
		cs = append(cs, a.chunk)
	}
	if c.cur.paged > 0 {
		cs = append(cs, c.cur.paged)
	}
	return cs
}

// Run runs the parts in order.
func (c *Chain) Run(ctx context.Context) error { return c.cur.run(ctx) }

// Tiers returns the KV cache length of every tier (0 for a model without one); the loaded tier is
// Tier().
func (c *Chain) Tiers() []int {
	var out []int
	for _, t := range c.tiers {
		out = append(out, t.Cache)
	}
	return out
}

// Tier is the index of the loaded tier.
func (c *Chain) Tier() int { return c.index }

// HasNext reports whether a longer tier follows the loaded one.
func (c *Chain) HasNext() bool { return c.index+1 < len(c.tiers) }

// LoadAll loads every tier after the loaded one now, so that Grow switches at once and nothing
// loads while the model runs. Every tier is then in memory. For a process that serves many
// sequences, this is the way to use tiers: loading a tier takes 6 to 30 seconds on the M3 and
// slows the predictions running meanwhile to less than half their speed.
func (c *Chain) LoadAll(ctx context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pre != nil {
		return errors.New("chain: a tier is loading in the background")
	}
	if c.sharing {
		return errors.New("chain: a chain sharing another's cache cannot load more tiers")
	}
	for i := c.index + 1 + len(c.ahead); i < len(c.tiers); i++ {
		t, err := c.load(ctx, c.tiers[i].Parts, nil)
		if err != nil {
			return err
		}
		c.ahead = append(c.ahead, t)
	}
	return nil
}

// Preload starts loading the next tier in the background, if there is one and it is not loading
// or loaded already, so that Grow finds it ready. The load competes with the predictions running
// meanwhile (see LoadAll).
func (c *Chain) Preload(ctx context.Context) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pre != nil || len(c.ahead) > 0 || !c.HasNext() || c.sharing {
		return
	}
	pre := &preload{done: make(chan struct{})}
	c.pre = pre
	parts := c.tiers[c.index+1].Parts
	go func() {
		pre.t, pre.err = c.load(ctx, parts, nil)
		close(pre.done)
	}()
}

// Grow switches to the next tier: it waits for the preload or loads the tier now, calls migrate
// with the new tier's program so that the caller carries the state over (decode.Session.Migrate),
// then releases the old tier. It returns the time spent waiting or loading and whether the tier
// had been preloaded.
func (c *Chain) Grow(ctx context.Context, migrate func(decode.Program) error) (waited time.Duration, preloaded bool, err error) {
	if !c.HasNext() {
		return 0, false, errors.New("chain: no longer tier to grow into")
	}
	if c.sharing {
		return 0, false, errors.New("chain: a chain sharing another's cache cannot grow")
	}
	start := time.Now()
	var next *tier
	c.mu.Lock()
	if len(c.ahead) > 0 {
		next, c.ahead = c.ahead[0], c.ahead[1:]
		preloaded = true
	}
	pre := c.pre
	c.mu.Unlock()
	if next == nil {
		preloaded = pre != nil
		if !preloaded {
			c.Preload(ctx)
			c.mu.Lock()
			pre = c.pre
			c.mu.Unlock()
		}
		select {
		case <-pre.done:
		case <-ctx.Done():
			return time.Since(start), preloaded, ctx.Err()
		}
		c.mu.Lock()
		c.pre = nil
		c.mu.Unlock()
		if pre.err != nil {
			return time.Since(start), preloaded, pre.err
		}
		next = pre.t
	}
	if err := migrate(next.program(ctx)); err != nil {
		next.close()
		return time.Since(start), preloaded, err
	}
	old := c.cur
	c.cur = next
	c.index++
	old.close()
	return time.Since(start), preloaded, nil
}

// Close releases the parts and the buffers, waiting for a preload to finish first.
func (c *Chain) Close() error {
	c.mu.Lock()
	pre := c.pre
	c.pre = nil
	c.mu.Unlock()
	if pre != nil {
		<-pre.done
		if pre.t != nil {
			pre.t.close()
		}
	}
	for _, t := range c.ahead {
		t.close()
	}
	c.ahead = nil
	if c.cur != nil {
		c.cur.close()
	}
	return nil
}
