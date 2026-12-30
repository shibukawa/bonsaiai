package ggmldec

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// WriteQwen4GGUF writes Qwen4-35B-A3B's GGUF for ggml's graphs on the HTP, and the checkpoint's
// tokenizer beside it (ck's tokenizer-compat/tokenizer.json: the release's own is tiktoken's). llama.cpp's converter takes no Qwen4, so the GGUF is
// unsloth's (Apache-2.0, at Qwen4GGUFCommit), read by ranges over HTTP (49 GB, never stored
// whole): the metadata as it is (without split.*), the tensors of its Q8_0 file but the experts
// turned into Q3_K by ggml's own quantizer with unsloth's importance matrix (the HTP maps 16 GiB
// at most: the Q4_0 experts' 18.1 GB put layers on the CPU), and the n-gram table of its
// UD-Q4_K_S file (IQ4_NL, 11.5 GB, which the host reads by rows).
func WriteQwen4GGUF(ck, out string) error {
	l, err := ggml.Load("")
	if err != nil {
		return err
	}
	ctx := context.Background()
	im, err := fetchImatrix(ctx, Qwen4GGUFBase+"/imatrix_unsloth.gguf_file")
	if err != nil {
		return err
	}
	srcs := []string{Qwen4GGUFBase + "/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
		Qwen4GGUFBase + "/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"}
	exps := regexp.MustCompile(`ffn_(gate|up|down)_exps`)
	to := func(name string, typ uint32, dims []uint64) uint32 {
		if exps.MatchString(name) && typ == 8 && dims[0]%256 == 0 && len(dims) >= 2 {
			return uint32(ggml.Q3_K)
		}
		return typ
	}
	if err := mixGGUF(ctx, l, srcs, out, to, im); err != nil {
		return err
	}
	b, err := os.ReadFile(filepath.Join(ck, "tokenizer-compat", "tokenizer.json"))
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(filepath.Dir(out), "tokenizer.json"), b, 0o644)
}

// Qwen4GGUFCommit is unsloth/Qwen4-35B-A3B-GGUF's commit WriteQwen4GGUF reads.
const Qwen4GGUFCommit = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"

// Qwen4GGUFBase is the files' URL at Qwen4GGUFCommit.
var Qwen4GGUFBase = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + Qwen4GGUFCommit

// rangeGet opens bytes [from, to] of url (to < 0: to the end), retrying a few times.
func rangeGet(ctx context.Context, url string, from, to int64) (io.ReadCloser, error) {
	var last error
	for try := range 6 {
		req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
		if err != nil {
			return nil, err
		}
		if to >= 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, to))
		} else {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", from))
		}
		resp, err := http.DefaultClient.Do(req)
		if err == nil && resp.StatusCode == http.StatusPartialContent {
			return resp.Body, nil
		}
		if err == nil {
			resp.Body.Close()
			err = fmt.Errorf("%s", resp.Status)
		}
		last = err
		time.Sleep(time.Duration(try+1) * 2 * time.Second)
	}
	return nil, fmt.Errorf("ggmldec: %s: %w", url, last)
}

// ggufHeader is a GGUF's metadata entries as their bytes, its tensors and where its data starts.
type ggufHeader struct {
	url      string
	kvKeys   []string
	kvRaw    [][]byte
	tensors  []mixTensor
	dataBase uint64
}

type mixTensor struct {
	name        string
	dims        []uint64 // innermost first
	typ, otyp   uint32
	off         uint64
	src         int
	size, osize uint64
}

// recReader reads a GGUF header, keeping the bytes of what it reads.
type recReader struct {
	r   *bufio.Reader
	buf []byte
	n   uint64
	err error
}

func (r *recReader) read(n int) []byte {
	b := make([]byte, n)
	if r.err == nil {
		_, r.err = io.ReadFull(r.r, b)
	}
	r.buf = append(r.buf, b...)
	r.n += uint64(n)
	return b
}
func (r *recReader) u32() uint32 { return binary.LittleEndian.Uint32(r.read(4)) }
func (r *recReader) u64() uint64 { return binary.LittleEndian.Uint64(r.read(8)) }
func (r *recReader) str() string {
	n := r.u64()
	if n > 64<<20 {
		r.err = fmt.Errorf("a string of %d bytes", n)
		return ""
	}
	return string(r.read(int(n)))
}

var ggufFixed = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

func (r *recReader) value(t uint32) {
	if n, ok := ggufFixed[t]; ok {
		r.read(n)
		return
	}
	switch t {
	case 8:
		r.str()
	case 9:
		et := r.u32()
		n := r.u64()
		for i := uint64(0); i < n && r.err == nil; i++ {
			r.value(et)
		}
	default:
		r.err = fmt.Errorf("metadata type %d", t)
	}
}

func readGGUFHeader(ctx context.Context, i int, url string) (*ggufHeader, error) {
	body, err := rangeGet(ctx, url, 0, -1)
	if err != nil {
		return nil, err
	}
	defer body.Close()
	return parseGGUFHeader(body, i, url)
}

// parseGGUFHeader reads a GGUF's header from body (the file's i-th source, named url).
func parseGGUFHeader(body io.Reader, i int, url string) (*ggufHeader, error) {
	r := &recReader{r: bufio.NewReaderSize(body, 1<<20)}
	if string(r.read(4)) != "GGUF" {
		return nil, fmt.Errorf("ggmldec: %s is not a GGUF", url)
	}
	r.u32()
	h := &ggufHeader{url: url}
	nt, nkv := r.u64(), r.u64()
	align := uint64(32)
	for range nkv {
		r.buf = nil
		key := r.str()
		t := r.u32()
		if key == "general.alignment" {
			align = uint64(r.u32())
		} else {
			r.value(t)
		}
		h.kvKeys = append(h.kvKeys, key)
		h.kvRaw = append(h.kvRaw, append([]byte(nil), r.buf...))
	}
	for range nt {
		t := mixTensor{src: i}
		t.name = r.str()
		nd := r.u32()
		for range nd {
			t.dims = append(t.dims, r.u64())
		}
		t.typ = r.u32()
		t.off = r.u64()
		h.tensors = append(h.tensors, t)
	}
	if r.err != nil {
		return nil, fmt.Errorf("ggmldec: %s: %w", url, r.err)
	}
	h.dataBase = (r.n + align - 1) / align * align
	return h, nil
}

// mixBlocks are the elements and bytes of a block of the types a mix reads.
var mixBlocks = map[uint32][2]uint64{0: {1, 4}, 1: {1, 2}, 2: {32, 18}, 8: {32, 34}, 10: {256, 84}, 11: {256, 110},
	12: {256, 144}, 13: {256, 176}, 14: {256, 210}, 20: {32, 18}, 23: {256, 136}, 30: {1, 2}, 39: {32, 17}}

func mixSize(typ uint32, dims []uint64) (uint64, error) {
	n := uint64(1)
	for _, d := range dims {
		n *= d
	}
	b, ok := mixBlocks[typ]
	if !ok || n%b[0] != 0 {
		return 0, fmt.Errorf("ggmldec: a tensor of type %d and %d values", typ, n)
	}
	return n / b[0] * b[1], nil
}

// mixGGUF writes one GGUF of the srcs' tensors in order, with the first's metadata, each Q8_0
// tensor turned into the type to gives it (each matrix with its importance from im, by its name),
// the data read by ranges on 8 connections.
func mixGGUF(ctx context.Context, l *ggml.Lib, urls []string, out string, to func(name string, typ uint32, dims []uint64) uint32, im map[string][][]float32) error {
	const q8 = 8
	var hs []*ggufHeader
	var all []mixTensor
	for i, u := range urls {
		h, err := readGGUFHeader(ctx, i, u)
		if err != nil {
			return err
		}
		hs = append(hs, h)
		all = append(all, h.tensors...)
	}
	for i := range all {
		t := &all[i]
		var err error
		if t.size, err = mixSize(t.typ, t.dims); err != nil {
			return err
		}
		t.otyp, t.osize = t.typ, t.size
		if o := to(t.name, t.typ, t.dims); o != t.typ {
			if t.typ != q8 || len(t.dims) < 2 {
				return fmt.Errorf("ggmldec: %s: only Q8_0 matrices are turned into other types", t.name)
			}
			t.otyp = o
			if t.osize, err = mixSize(o, t.dims); err != nil {
				return err
			}
		}
	}
	f, err := os.Create(out + ".part")
	if err != nil {
		return err
	}
	defer os.Remove(out + ".part")
	w := bufio.NewWriterSize(f, 8<<20)
	var n uint64
	put := func(v any) { binary.Write(w, binary.LittleEndian, v); n += uint64(binary.Size(v)) }
	str := func(s string) { put(uint64(len(s))); w.WriteString(s); n += uint64(len(s)) }
	var kv [][]byte
	for i, k := range hs[0].kvKeys {
		if !strings.HasPrefix(k, "split.") && k != "general.alignment" {
			kv = append(kv, hs[0].kvRaw[i])
		}
	}
	w.WriteString("GGUF")
	n += 4
	put(uint32(3))
	put(uint64(len(all)))
	put(uint64(len(kv)))
	for _, b := range kv {
		w.Write(b)
		n += uint64(len(b))
	}
	const align = 32
	var off uint64
	for _, t := range all {
		str(t.name)
		put(uint32(len(t.dims)))
		for _, d := range t.dims {
			put(d)
		}
		put(t.otyp)
		put(off)
		off += (t.osize + align - 1) / align * align
	}
	pad := func() {
		for n%align != 0 {
			w.WriteByte(0)
			n++
		}
	}
	pad()

	// chunks of up to 34 << 21 bytes (whole Q8_0 blocks; whole rows of a matrix, or whole
	// matrices, for those turned into another type), fetched on
	// 8 connections, written in order
	type chunk struct {
		t       int
		from, n uint64
		last    bool
		data    chan []byte
		err     chan error
	}
	const csz, jobs = 34 << 21, 8
	var chunks []*chunk
	for i, t := range all {
		step := uint64(csz)
		if t.otyp != t.typ {
			row := t.dims[0] / 32 * 34
			mat := t.dims[1] * row
			if mat <= csz {
				step = csz / mat * mat
			} else { // rows of one matrix (a large one: the head), a divisor of it
				step = csz / row * row
				for mat%step != 0 {
					step -= row
				}
			}
		}
		for o := uint64(0); o < t.size; o += step {
			chunks = append(chunks, &chunk{t: i, from: o, n: min(step, t.size-o), last: o+step >= t.size, data: make(chan []byte, 1), err: make(chan error, 1)})
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	sem := make(chan struct{}, 2*jobs)
	next := make(chan *chunk)
	go func() {
		defer close(next)
		for _, c := range chunks {
			select {
			case sem <- struct{}{}:
			case <-ctx.Done():
				return
			}
			next <- c
		}
	}()
	work := func(c *chunk) ([]byte, error) {
		t := all[c.t]
		h := hs[t.src]
		from := int64(h.dataBase + t.off + c.from)
		buf := make([]byte, c.n)
		var err error
		for range 5 {
			var body io.ReadCloser
			if body, err = rangeGet(ctx, h.url, from, from+int64(c.n)-1); err != nil {
				return nil, err
			}
			_, err = io.ReadFull(body, buf)
			body.Close()
			if err == nil {
				break
			}
		}
		if err != nil {
			return nil, fmt.Errorf("ggmldec: %s: %w", t.name, err)
		}
		if t.otyp == t.typ {
			return buf, nil
		}
		npr := int(t.dims[0])
		row := uint64(npr / 32 * 34)
		mat := t.dims[1] * row
		rows := int(min(c.n, mat) / row) // a chunk's rows of one matrix
		vals := make([]float32, c.n/34*32)
		for b := 0; b*34 < len(buf); b++ {
			blk := buf[b*34 : b*34+34]
			d := ggml.F16ToF32(binary.LittleEndian.Uint16(blk))
			for j := range 32 {
				vals[b*32+j] = d * float32(int8(blk[2+j]))
			}
		}
		qrow := int(l.RowSize(ggml.Type(t.otyp), int64(npr)))
		parts := int(c.n / row / uint64(rows))
		o := make([]byte, parts*rows*qrow)
		for e := range parts {
			var iw []float32
			if per := im[t.name]; per != nil {
				if idx := int((c.from + uint64(e)*uint64(rows)*row) / mat); idx < len(per) {
					iw = per[idx]
				}
			}
			if _, err := l.Quantize(ggml.Type(t.otyp), vals[e*rows*npr:(e+1)*rows*npr], o[e*rows*qrow:(e+1)*rows*qrow], rows, npr, iw); err != nil {
				return nil, err
			}
		}
		return o, nil
	}
	for range jobs {
		go func() {
			for c := range next {
				b, err := work(c)
				c.data <- b
				c.err <- err
			}
		}()
	}
	for _, c := range chunks {
		var b []byte
		var err error
		select {
		case b = <-c.data:
			err = <-c.err
		case <-ctx.Done():
			return ctx.Err()
		}
		if err != nil {
			return err
		}
		if _, err := w.Write(b); err != nil {
			return err
		}
		<-sem
		n += uint64(len(b))
		if c.last {
			pad()
		}
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(out+".part", out)
}

// fetchImatrix reads an importance matrix GGUF: each tensor's values a matrix (an expert's), its
// in_sum2 over its counts (nil where a matrix was never used).
func fetchImatrix(ctx context.Context, url string) (map[string][][]float32, error) {
	body, err := rangeGet(ctx, url, 0, -1)
	if err != nil {
		return nil, err
	}
	data, err := io.ReadAll(body)
	body.Close()
	if err != nil {
		return nil, err
	}
	return readImatrix(data)
}

func readImatrix(data []byte) (map[string][][]float32, error) {
	r := &recReader{r: bufio.NewReader(strings.NewReader(string(data)))}
	if string(r.read(4)) != "GGUF" {
		return nil, errors.New("ggmldec: the importance matrix is not a GGUF")
	}
	r.u32()
	nt, nkv := r.u64(), r.u64()
	align := uint64(32)
	for range nkv {
		key := r.str()
		t := r.u32()
		if key == "general.alignment" {
			align = uint64(r.u32())
		} else {
			r.value(t)
		}
	}
	type ti struct {
		dims []uint64
		off  uint64
	}
	ts := map[string]ti{}
	for range nt {
		name := r.str()
		nd := r.u32()
		var dims []uint64
		for range nd {
			dims = append(dims, r.u64())
		}
		if typ := r.u32(); typ != 0 {
			return nil, fmt.Errorf("ggmldec: the importance matrix's %s is of type %d, not F32", name, typ)
		}
		ts[name] = ti{dims, r.u64()}
	}
	if r.err != nil {
		return nil, r.err
	}
	base := (r.n + align - 1) / align * align
	vals := func(t ti) []float32 {
		n := uint64(1)
		for _, d := range t.dims {
			n *= d
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[base+t.off+uint64(i)*4:]))
		}
		return out
	}
	im := map[string][][]float32{}
	for name, t := range ts {
		w, ok := strings.CutSuffix(name, ".in_sum2")
		if !ok {
			continue
		}
		c, ok := ts[w+".counts"]
		if !ok {
			continue
		}
		sum, counts := vals(t), vals(c)
		n := int(t.dims[0])
		per := make([][]float32, len(counts))
		for e := range counts {
			if counts[e] > 0 {
				v := make([]float32, n)
				for i := range v {
					v[i] = sum[e*n+i] / counts[e]
				}
				per[e] = v
			}
		}
		im[w] = per
	}
	return im, nil
}
