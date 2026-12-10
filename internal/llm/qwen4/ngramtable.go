package qwen4

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The n-gram table's file (NGramFile): a safetensors file of the table's rows in MXFP4, the
// row of a head (128 values: 4 blocks of 32) 68 bytes, its blocks' 4 bit values (16 bytes a
// block, the even value in the low nibble) then their scales (a byte a block, e8m0), so that a
// row is one read; and the hashing's numbers, which the reader checks against the config's.
const (
	// NGramFile is the table's file beside the model's.
	NGramFile = "ngram.safetensors"
	// NGramRowsTensor is the rows, U8 (rows, row bytes).
	NGramRowsTensor = "ngram.rows"
	ngramMultTensor = "ngram.multipliers"
	ngramSizeTensor = "ngram.sizes"
	ngramOffTensor  = "ngram.offsets"
	ngramFormat     = "mxfp4-rows"
)

// ngramPieceRows is the rows of a read: 4 MB of bf16 rows of 128.
var ngramPieceRows = 1 << 14

// rowBytes is a row's bytes of dim values: dim/2 of values and dim/32 of scales.
func rowBytes(dim int) int { return dim/2 + dim/mxfp4.Block }

// NGramTable is the n-gram embedding's table mapped from its file (OpenNGramTable): the system
// reads a row's pages as they are touched and drops them again under pressure, none read ahead,
// so it costs the page cache what the text's n-grams touch rather than the table's 10.9 GB.
type NGramTable struct {
	*NGram
	Dim  int // a head's values
	f    *safetensors.File
	rows []byte
}

// OpenNGramTable maps the table of the config's n-gram embedding from path, after checking that
// it was written for it.
func OpenNGramTable(path string, c *Config) (*NGramTable, error) {
	g, err := c.NGram()
	if err != nil {
		return nil, err
	}
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	t, err := openTable(f, g, c.NGramHeadDim())
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("qwen4: %s: %w", path, err)
	}
	return t, nil
}

func openTable(f *safetensors.File, g *NGram, dim int) (*NGramTable, error) {
	for name, want := range map[string][]int64{ngramMultTensor: g.Multipliers, ngramSizeTensor: g.Sizes, ngramOffTensor: g.Offsets} {
		got, err := readI64(f, name)
		if err != nil {
			return nil, err
		}
		if !slices.Equal(got, want) {
			return nil, fmt.Errorf("%s is %v, the config's %v", name, got, want)
		}
	}
	rt, ok := f.Lookup(NGramRowsTensor)
	if !ok {
		return nil, fmt.Errorf("no tensor %s", NGramRowsTensor)
	}
	if rt.DType != "U8" || !slices.Equal(rt.Shape, []int{int(g.TableRows), rowBytes(dim)}) {
		return nil, fmt.Errorf("%s is %s %v, want U8 [%d %d]", NGramRowsTensor, rt.DType, rt.Shape, g.TableRows, rowBytes(dim))
	}
	rows, err := f.Map(NGramRowsTensor)
	if err != nil {
		return nil, err
	}
	adviseRandom(rows)
	return &NGramTable{NGram: g, Dim: dim, f: f, rows: rows}, nil
}

func readI64(f *safetensors.File, name string) ([]int64, error) {
	t, ok := f.Lookup(name)
	if !ok || t.DType != "I64" || len(t.Shape) != 1 {
		return nil, fmt.Errorf("no I64 vector %s", name)
	}
	b, err := f.Bytes(name)
	if err != nil {
		return nil, err
	}
	v := make([]int64, len(b)/8)
	for i := range v {
		v[i] = int64(binary.LittleEndian.Uint64(b[8*i:]))
	}
	return v, nil
}

// Close unmaps the table.
func (t *NGramTable) Close() error { return t.f.Close() }

// Embed writes into dst (Heads*Dim values) the embedding of the token tok after ctx and moves
// ctx on past tok: its heads' rows (NGram.Rows), each read from the mapping. rows is a buffer of
// Heads, which the caller keeps between tokens.
func (t *NGramTable) Embed(dst []float32, ctx NGramContext, tok int64, rows []int64) {
	t.NGram.Rows(ctx, tok, rows)
	rb, nb := rowBytes(t.Dim), t.Dim/mxfp4.Block
	t.touch(rows, rb)
	for h, r := range rows {
		row := t.rows[int(r)*rb : int(r+1)*rb]
		mxfp4.Dequantize(dst[h*t.Dim:(h+1)*t.Dim], row[:nb*16], row[nb*16:])
	}
}

// touched keeps touch's reads from being compiled away.
var touched atomic.Uint32

// touch reads a byte of each of the rows at once, a goroutine each: a row not in the page cache is
// a read of its page from the disk (the rows are anywhere in the table, 10.9 GB for Qwen4-35B-A3B,
// and a token's 16 one after another took about 8 ms of a decode step on AMD's NPU), and the disk
// takes them together. With the pages in memory it costs the goroutines, a few microseconds.
func (t *NGramTable) touch(rows []int64, rb int) {
	var wg sync.WaitGroup
	wg.Add(len(rows))
	for _, r := range rows {
		go func(o int) {
			defer wg.Done()
			touched.Add(uint32(t.rows[o]) + uint32(t.rows[o+rb-1]))
		}(int(r) * rb)
	}
	wg.Wait()
}

// EmbedF16 is Embed writing little-endian fp16 (2*Heads*Dim bytes), as a program's input.
func (t *NGramTable) EmbedF16(dst []byte, ctx NGramContext, tok int64, rows []int64) {
	t.NGram.Rows(ctx, tok, rows)
	rb, nb := rowBytes(t.Dim), t.Dim/mxfp4.Block
	t.touch(rows, rb)
	for h, r := range rows {
		row := t.rows[int(r)*rb : int(r+1)*rb]
		mxfp4.DequantizeF16(dst[2*h*t.Dim:2*(h+1)*t.Dim], row[:nb*16], row[nb*16:])
	}
}

// WriteNGramTable writes the table of the n-gram embedding of the checkpoint in src into out
// (NGramFile's format): its shards (ngram_embedding.shard_N, consecutive rows of the table) read
// a piece at a time, a few pieces at once, each row encoded in MXFP4 (mxfp4.Encode) and written
// in place (writeTable), so that what it holds is the pieces in flight (about 60 MB) whatever the
// table's size, and a run cut off goes on where it stopped. The checkpoint's hashing buffers, when
// it has them, must be the config's (NGram).
func WriteNGramTable(src qwen35.Source, out string, log io.Writer) error {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	c, err := ParseConfig(raw)
	if err != nil {
		return err
	}
	g, err := c.NGram()
	if err != nil {
		return err
	}
	dim := c.NGramHeadDim()
	idx, err := src.ReadFile("model.safetensors.index.json")
	if err != nil {
		return fmt.Errorf("qwen4: the n-gram table is read through model.safetensors.index.json: %w", err)
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return fmt.Errorf("qwen4: model.safetensors.index.json: %w", err)
	}
	p := fmt.Sprintf("%slayers.%d.ple.ple_embedding.", c.Prefix, c.NGramLayer())
	shardRe := regexp.MustCompile(`^` + regexp.QuoteMeta(p) + `ngram_embedding\.shard_(\d+)\.weight$`)
	type shard struct {
		n    int
		name string
	}
	var shards []shard
	for name := range ix.WeightMap {
		if m := shardRe.FindStringSubmatch(name); m != nil {
			n, _ := strconv.Atoi(m[1])
			shards = append(shards, shard{n, name})
		}
	}
	slices.SortFunc(shards, func(a, b shard) int { return a.n - b.n })
	if len(shards) == 0 {
		return fmt.Errorf("qwen4: no %sngram_embedding.shard_N in the checkpoint", p)
	}
	for i, s := range shards {
		if s.n != i {
			return fmt.Errorf("qwen4: n-gram shard %d missing", i)
		}
	}
	headers := map[string]*header{}
	at := func(name string) (tensorAt, error) {
		file, ok := ix.WeightMap[name]
		if !ok {
			return tensorAt{}, fmt.Errorf("qwen4: no %s", name)
		}
		h := headers[file]
		if h == nil {
			if h, err = readHeader(src, file); err != nil {
				return tensorAt{}, err
			}
			headers[file] = h
		}
		t, ok := h.tensors[name]
		if !ok {
			return tensorAt{}, fmt.Errorf("qwen4: %s is not in %s", name, file)
		}
		return tensorAt{name: name, file: file, base: h.base, t: t}, nil
	}
	// the buffers, when there
	for name, want := range map[string][]int64{"layer_multipliers": g.Multipliers, "ngram_heads_vocab_sizes": g.Sizes, "ngram_heads_offsets": g.Offsets} {
		if _, ok := ix.WeightMap[p+name]; !ok {
			continue
		}
		t, err := at(p + name)
		if err != nil {
			return err
		}
		b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
		if err != nil {
			return err
		}
		if t.t.DType != "I64" || len(b) != 8*len(want) {
			return fmt.Errorf("qwen4: %s is %s %v, want I64 [%d]", t.name, t.t.DType, t.t.Shape, len(want))
		}
		for i, w := range want {
			if got := int64(binary.LittleEndian.Uint64(b[8*i:])); got != w {
				return fmt.Errorf("qwen4: %s[%d] is %d, the config's %d", t.name, i, got, w)
			}
		}
	}
	var pieces []piece
	var total int64
	pieceRows := int64(ngramPieceRows)
	for _, s := range shards {
		t, err := at(s.name)
		if err != nil {
			return err
		}
		es := dtypeSize(t.t.DType)
		if es == 0 || len(t.t.Shape) != 2 || t.t.Shape[1] != dim {
			return fmt.Errorf("qwen4: %s is %s %v, want rows of %d", t.name, t.t.DType, t.t.Shape, dim)
		}
		n := int64(t.t.Shape[0])
		for r := int64(0); r < n; r += pieceRows {
			pieces = append(pieces, piece{t: t, first: r, row: total + r, rows: int(min(pieceRows, n-r)), es: es})
		}
		total += n
	}
	if total != g.TableRows {
		return fmt.Errorf("qwen4: the n-gram shards have %d rows, the config's table %d", total, g.TableRows)
	}
	meta := map[string]string{
		"format": ngramFormat, "layer": strconv.Itoa(c.NGramLayer()), "eos_token_id": strconv.FormatInt(g.EOS, 10),
		"ngram_size": strconv.Itoa(g.Size), "heads_per_ngram": strconv.Itoa(g.PerN), "head_dim": strconv.Itoa(dim),
	}
	return writeTable(src, out, g, dim, meta, pieces, log)
}

// piece is consecutive rows of a shard, rows from row of the table.
type piece struct {
	t     tensorAt
	first int64 // in the shard
	row   int64 // in the table
	rows  int
	es    int // a value's bytes
}

// ngramWindow is the pieces read at once: a range of Hugging Face's comes at about 3 MB/s, several
// at once add up (bonsaiai-dev ngram gives each a connection of its own).
const ngramWindow = 12

// ngramSaveEvery is how often the pieces written are recorded (out.progress), after a sync.
var ngramSaveEvery = 30 * time.Second

// writeTable writes the table's file: its header and the hashing's vectors first, then the pieces
// in order, each where its rows go. The rows begin the data, on a page boundary (the header padded
// to 16 KB), so that each row's place is known before it is read: out.tmp is written in place and
// out.progress keeps how many pieces are there, so a run cut off goes on where it stopped (the
// header the same: the same checkpoint and format). The file is renamed to out when whole.
func writeTable(src qwen35.Source, out string, g *NGram, dim int, meta map[string]string, pieces []piece, log io.Writer) error {
	rb := int64(rowBytes(dim))
	rowsSize := g.TableRows * rb
	type entry struct {
		DType       string  `json:"dtype"`
		Shape       []int64 `json:"shape"`
		DataOffsets []int64 `json:"data_offsets"`
	}
	hdr := map[string]any{"__metadata__": meta, NGramRowsTensor: entry{"U8", []int64{g.TableRows, rb}, []int64{0, rowsSize}}}
	var tail []byte // the vectors after the rows
	for _, v := range []struct {
		name string
		v    []int64
	}{{ngramMultTensor, g.Multipliers}, {ngramSizeTensor, g.Sizes}, {ngramOffTensor, g.Offsets}} {
		at := rowsSize + int64(len(tail))
		for _, x := range v.v {
			tail = binary.LittleEndian.AppendUint64(tail, uint64(x))
		}
		hdr[v.name] = entry{"I64", []int64{int64(len(v.v))}, []int64{at, rowsSize + int64(len(tail))}}
	}
	raw, err := json.Marshal(hdr)
	if err != nil {
		return err
	}
	const page = 1 << 14
	base := (8 + int64(len(raw)) + page - 1) / page * page
	head := binary.LittleEndian.AppendUint64(nil, uint64(base-8))
	head = append(head, raw...)
	head = append(head, bytes.Repeat([]byte{' '}, int(base)-len(head))...)

	tmp, progress := out+".tmp", out+".progress"
	done := 0
	if b, err := os.ReadFile(progress); err == nil {
		var p struct {
			Header string `json:"header"`
			Pieces int    `json:"pieces"`
		}
		if json.Unmarshal(b, &p) == nil && p.Header == string(raw) && p.Pieces <= len(pieces) {
			if got, err := readPrefix(tmp, len(head)); err == nil && bytes.Equal(got, head) {
				done = p.Pieces
			}
		}
	}
	flags := os.O_RDWR | os.O_CREATE
	if done == 0 {
		flags |= os.O_TRUNC
		if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
			return err
		}
	}
	f, err := os.OpenFile(tmp, flags, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if done == 0 {
		if _, err := f.WriteAt(head, 0); err != nil {
			return err
		}
		if _, err := f.WriteAt(tail, base+rowsSize); err != nil {
			return err
		}
	} else if log != nil {
		fmt.Fprintf(log, "n-gram table: going on from piece %d of %d\n", done, len(pieces))
	}
	save := func(n int) error {
		if err := f.Sync(); err != nil {
			return err
		}
		b, _ := json.Marshal(map[string]any{"header": string(raw), "pieces": n})
		if err := os.WriteFile(progress+".tmp", b, 0o644); err != nil {
			return err
		}
		return os.Rename(progress+".tmp", progress)
	}
	start, lastSave, written := time.Now(), time.Now(), done
	err = fetchInOrder(pieces[done:], ngramWindow, func(p piece) ([]byte, error) { return p.encode(src, dim) }, func(i int, b []byte) error {
		p := pieces[done+i]
		if _, err := f.WriteAt(b, base+p.row*rb); err != nil {
			return err
		}
		n := done + i + 1
		written = n
		if time.Since(lastSave) > ngramSaveEvery || n == len(pieces) {
			lastSave = time.Now()
			if err := save(n); err != nil {
				return err
			}
			if log != nil {
				mbs := float64(p.row+int64(p.rows)-pieces[done].row) * float64(dim*p.es) / 1e6 / time.Since(start).Seconds()
				fmt.Fprintf(log, "n-gram table: %d of %d pieces, %.1f MB/s read\n", n, len(pieces), mbs)
			}
		}
		return nil
	})
	if err != nil {
		if written > done {
			save(written) // what is there is kept for the next run
		}
		return fmt.Errorf("qwen4: %s: %w", tmp, err)
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, out); err != nil {
		return err
	}
	os.Remove(progress)
	return nil
}

func readPrefix(path string, n int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b := make([]byte, n)
	_, err = io.ReadFull(f, b)
	return b, err
}

// fetchInOrder runs fetch on the items, window of them at once, and hands their results to use in
// the items' order; a result waits for use and holds a place of the window until then, so what is
// held is at most window results. The first error stops it.
func fetchInOrder[T any](items []T, window int, fetch func(T) ([]byte, error), use func(int, []byte) error) error {
	type result struct {
		b   []byte
		err error
	}
	results := make([]chan result, len(items))
	for i := range results {
		results[i] = make(chan result, 1)
	}
	sem := make(chan struct{}, window)
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		for i, it := range items {
			select {
			case sem <- struct{}{}:
			case <-stop:
				return
			}
			go func() {
				b, err := fetch(it)
				results[i] <- result{b, err}
			}()
		}
	}()
	for i := range items {
		r := <-results[i]
		<-sem
		if r.err != nil {
			return r.err
		}
		if err := use(i, r.b); err != nil {
			return err
		}
	}
	return nil
}

// encode reads the piece's rows and encodes them, over the CPU's cores.
func (p piece) encode(src qwen35.Source, dim int) ([]byte, error) {
	rowIn := int64(dim * p.es)
	raw, err := p.t.read(src, p.first*rowIn, int64(p.rows)*rowIn)
	if err != nil {
		return nil, err
	}
	rb, nb := rowBytes(dim), dim/mxfp4.Block
	out := make([]byte, p.rows*rb)
	workers := max(1, runtime.NumCPU()/2)
	per := (p.rows + workers - 1) / workers
	var wg sync.WaitGroup
	for w := range workers {
		lo, hi := w*per, min((w+1)*per, p.rows)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			row := make([]float32, dim)
			for i := lo; i < hi; i++ {
				decodeRow(row, raw[int64(i)*rowIn:int64(i+1)*rowIn], p.t.t.DType)
				o := out[i*rb : (i+1)*rb]
				mxfp4.Encode(o[:nb*16], o[nb*16:], row)
			}
		}()
	}
	wg.Wait()
	return out, nil
}

// header is a safetensors file's header read through a Source.
type header struct {
	base    int64 // where the data begins
	tensors map[string]stTensor
}

type stTensor struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

type tensorAt struct {
	name, file string
	base       int64
	t          stTensor
}

// read reads bytes [off, off+n) of the tensor's data.
func (t tensorAt) read(src qwen35.Source, off, n int64) ([]byte, error) {
	return src.ReadRange(t.file, t.base+t.t.Offsets[0]+off, n)
}

func readHeader(src qwen35.Source, file string) (*header, error) {
	b, err := src.ReadRange(file, 0, 8)
	if err != nil {
		return nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	if n <= 0 || n > 100<<20 {
		return nil, fmt.Errorf("qwen4: %s: a header of %d bytes", file, n)
	}
	hb, err := src.ReadRange(file, 8, n)
	if err != nil {
		return nil, err
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(bytes.TrimRight(hb, " \x00"), &all); err != nil {
		return nil, fmt.Errorf("qwen4: %s's header: %w", file, err)
	}
	h := &header{base: 8 + n, tensors: map[string]stTensor{}}
	for name, v := range all {
		if name == "__metadata__" {
			continue
		}
		var t stTensor
		if err := json.Unmarshal(v, &t); err != nil || len(t.Offsets) != 2 {
			return nil, fmt.Errorf("qwen4: %s: tensor %s: %v", file, name, err)
		}
		h.tensors[name] = t
	}
	return h, nil
}

func dtypeSize(dt string) int {
	switch dt {
	case "BF16", "F16":
		return 2
	case "F32":
		return 4
	}
	return 0
}

// decodeRow reads len(dst) values of dtype from raw.
func decodeRow(dst []float32, raw []byte, dtype string) {
	switch dtype {
	case "BF16":
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		}
	case "F16":
		vecops.F16ToF32(dst, raw[:2*len(dst)])
	case "F32":
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
	}
}

var _ llm.ContextInputs = (*Config)(nil)

// ContextInputs is the n-gram embedding's rows, the input ngram, from the table NGramFile.
func (c *Config) ContextInputs() []llm.TokenInput {
	if c.NGramLayer() < 0 {
		return nil
	}
	return []llm.TokenInput{{Input: "ngram", Table: NGramFile, Width: c.PLEEmbedDim}}
}

// OpenContextRows maps the n-gram table in dir.
func (c *Config) OpenContextRows(dir string) (llm.ContextRows, error) {
	if c.NGramLayer() < 0 {
		return noRows{}, nil
	}
	t, err := OpenNGramTable(filepath.Join(dir, NGramFile), c)
	if err != nil {
		return nil, fmt.Errorf("qwen4: the n-gram embedding's table (bonsaiai-dev ngram writes it): %w", err)
	}
	return t, nil
}

type noRows struct{}

func (noRows) Row(dst []float32, _ []int32) []float32 { return dst }
func (noRows) Close() error                           { return nil }

// Row appends the n-gram embedding of the last token of history (llm.ContextRows): its context the
// Size-1 tokens before it in history, end of text tokens before history's start.
func (t *NGramTable) Row(dst []float32, history []int32) []float32 {
	n := len(history)
	ctx := t.NewContext()
	for k := range ctx {
		if j := n - 2 - k; j >= 0 {
			ctx[k] = int64(history[j])
		}
	}
	rows := make([]int64, t.Heads())
	at := len(dst)
	dst = append(dst, make([]float32, t.Heads()*t.Dim)...)
	t.Embed(dst[at:], ctx, int64(history[n-1]), rows)
	return dst
}
