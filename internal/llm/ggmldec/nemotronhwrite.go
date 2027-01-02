package ggmldec

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// nhExperts are the routed experts; nhDense the layers' other matrices (the output layer and the
// token table stay as they are).
var (
	nhExperts = regexp.MustCompile(`^blk\.\d+\.ffn_(up|down)_exps\.weight$`)
	nhDense   = regexp.MustCompile(`^blk\.\d+\.(ssm_in|ssm_out|ffn_up_shexp|ffn_down_shexp|attn_q|attn_k|attn_v|attn_output)\.weight$`)
)

// NemotronHQuant is what WriteNemotronHGGUF turns from Q8_0: the routed experts into Experts, and
// the layers' other matrices that Dense matches (nil: none) into DenseType, the output layer into
// Output (0: Q8_0 as it is; the importance matrix has none for it). The types are of
// blocks of 32 the HTP's products take: Q4_0 or IQ4_NL (4.5 bits a weight), Q5_0 (5.5), and for the
// experts MXFP4 (4.25; the importance matrix does not weight its rounding). The K-quants' rows of
// 256 do not divide the experts' 2688 and 1856, and padding them gains nothing on the HTP (it holds
// Q3_K at 4 bits a weight: 5.4 MB an expert padded, Q4_0's 5.6).
type NemotronHQuant struct {
	Experts, DenseType, Output ggml.Type
	Dense                      *regexp.Regexp
}

// NemotronHGGUFCommit is bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF's commit
// WriteNemotronHCascade3GGUF reads; NemotronHGGUFBase its files' URL there.
const NemotronHGGUFCommit = "c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5"

var NemotronHGGUFBase = "https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/" + NemotronHGGUFCommit

// WriteNemotronHCascade3GGUF writes Nemotron-Labs-Cascade-3-30B-A3B's GGUF for ggml's graphs on the
// HTP, and the checkpoint's tokenizer beside it (ck's tokenizer.json): bartowski's Q8_0 GGUF (33.6
// GB, read by ranges over HTTP, never stored whole) with its routed experts in Q4_0 by bartowski's
// importance matrix, the rest as it is (18.9 GB; the dense matrices in 4 bits generate faster but
// lose more: docs/design/llm-nemotron.md, "Quantization").
func WriteNemotronHCascade3GGUF(ck, out string) error {
	l, err := ggml.Load("")
	if err != nil {
		return err
	}
	if err := WriteNemotronHGGUF(l, NemotronHGGUFBase+"/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf",
		NemotronHGGUFBase+"/Nemotron-Labs-Cascade-3-30B-A3B-imatrix.gguf", out, NemotronHQuant{Experts: ggml.Q4_0}); err != nil {
		return err
	}
	b, err := os.ReadFile(filepath.Join(ck, "tokenizer.json"))
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(filepath.Dir(out), "tokenizer.json"), b, 0o644)
}

// WriteNemotronHGGUF writes a nemotron_h_moe GGUF for ggml's graphs on the HTP from a Q8_0 GGUF
// (bartowski's of Nemotron-Labs-Cascade-3-30B-A3B), a file on disk or a URL (read by ranges): the
// metadata and the tensors as they are, but those q names turned by ggml's own quantizer, each
// matrix with its importance from the matrix at imatrix (a file or a URL, "" for none).
func WriteNemotronHGGUF(l *ggml.Lib, src, imatrix, out string, q NemotronHQuant) error {
	ok := func(t ggml.Type) bool { return t == ggml.Q4_0 || t == ggml.IQ4_NL || t == ggml.Q5_0 }
	if !ok(q.Experts) && q.Experts != ggml.MXFP4 || q.Dense != nil && !ok(q.DenseType) || q.Output != 0 && !ok(q.Output) {
		return fmt.Errorf("ggmldec: matrices of types %d, %d and %d (Q4_0, IQ4_NL or Q5_0; the experts MXFP4 too)", q.Experts, q.DenseType, q.Output)
	}
	ctx := context.Background()
	remote := func(p string) bool { return strings.HasPrefix(p, "https://") || strings.HasPrefix(p, "http://") }
	var im map[string][][]float32
	switch {
	case imatrix == "":
	case remote(imatrix):
		var err error
		if im, err = fetchImatrix(ctx, imatrix); err != nil {
			return err
		}
	default:
		data, err := os.ReadFile(imatrix)
		if err != nil {
			return err
		}
		if im, err = readImatrix(data); err != nil {
			return err
		}
	}
	var f io.ReaderAt
	var h *ggufHeader
	var err error
	if remote(src) {
		if h, err = readGGUFHeader(ctx, 0, src); err != nil {
			return err
		}
		f = &httpReaderAt{ctx: ctx, url: src}
	} else {
		lf, err := os.Open(src)
		if err != nil {
			return err
		}
		defer lf.Close()
		if h, err = parseGGUFHeader(lf, 0, src); err != nil {
			return err
		}
		f = lf
	}
	if !nhIsArch(h) {
		return fmt.Errorf("ggmldec: %s is not a %s GGUF", src, NemotronHArch)
	}
	const q8 = 8
	all := h.tensors
	for i := range all {
		t := &all[i]
		// the trailing dims of 1 dropped (bartowski's files give every tensor four; the readers
		// take a tensor's rank from its dims)
		for len(t.dims) > 1 && t.dims[len(t.dims)-1] == 1 {
			t.dims = t.dims[:len(t.dims)-1]
		}
		if t.size, err = mixSize(t.typ, t.dims); err != nil {
			return err
		}
		t.otyp, t.osize = t.typ, t.size
		to := ggml.Type(0)
		switch {
		case nhExperts.MatchString(t.name):
			to = q.Experts
		case q.Dense != nil && nhDense.MatchString(t.name) && q.Dense.MatchString(t.name):
			to = q.DenseType
		case t.name == "output.weight":
			to = q.Output
		}
		if to != 0 {
			if t.typ != q8 || len(t.dims) < 2 || len(t.dims) > 3 || t.dims[0]%32 != 0 {
				return fmt.Errorf("ggmldec: %s is of type %d %v, not Q8_0 matrices", t.name, t.typ, t.dims)
			}
			t.otyp = uint32(to)
			if t.osize, err = mixSize(t.otyp, t.dims); err != nil {
				return err
			}
		}
	}
	o, err := os.Create(out + ".part")
	if err != nil {
		return err
	}
	defer os.Remove(out + ".part")
	defer o.Close()
	w := bufio.NewWriterSize(o, 8<<20)
	var n uint64
	put := func(v any) { binary.Write(w, binary.LittleEndian, v); n += uint64(binary.Size(v)) }
	str := func(s string) { put(uint64(len(s))); w.WriteString(s); n += uint64(len(s)) }
	var kv [][]byte
	for i, k := range h.kvKeys {
		if k != "general.alignment" {
			kv = append(kv, h.kvRaw[i])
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
	for _, t := range all {
		buf := make([]byte, t.size)
		if _, err := f.ReadAt(buf, int64(h.dataBase+t.off)); err != nil && err != io.EOF {
			return fmt.Errorf("ggmldec: %s: %w", t.name, err)
		}
		if t.otyp != t.typ {
			if buf, err = nhRequant(l, buf, t, im[t.name]); err != nil {
				return err
			}
		}
		if _, err := w.Write(buf); err != nil {
			return err
		}
		n += uint64(len(buf))
		pad()
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if err := o.Close(); err != nil {
		return err
	}
	return os.Rename(out+".part", out)
}

// httpReaderAt reads a file's bytes over HTTP by ranges: a read of many in pieces of 32 MiB on 8
// connections.
type httpReaderAt struct {
	ctx context.Context
	url string
}

func (r *httpReaderAt) ReadAt(p []byte, off int64) (int, error) {
	const piece, jobs = 32 << 20, 8
	n := (len(p) + piece - 1) / piece
	errs := make([]error, n)
	next := make(chan int)
	var wg sync.WaitGroup
	for range min(jobs, n) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				b := p[i*piece : min(len(p), (i+1)*piece)]
				from := off + int64(i*piece)
				for try := range 5 {
					body, err := rangeGet(r.ctx, r.url, from, from+int64(len(b))-1)
					if err == nil {
						_, err = io.ReadFull(body, b)
						body.Close()
					}
					if errs[i] = err; err == nil || try == 4 {
						break
					}
				}
			}
		}()
	}
	for i := range n {
		next <- i
	}
	close(next)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return 0, fmt.Errorf("ggmldec: %s at %d: %w", r.url, off, err)
		}
	}
	return len(p), nil
}

func nhIsArch(h *ggufHeader) bool {
	for i, k := range h.kvKeys {
		if k == "general.architecture" {
			return strings.HasSuffix(string(h.kvRaw[i]), NemotronHArch)
		}
	}
	return false
}

// nhRequant turns the Q8_0 matrices buf [cols, rows] or [cols, rows, experts] into t.otyp, each
// matrix with its importance per[e] (nil: none), in pieces of up to 512 rows on the host's cores.
func nhRequant(l *ggml.Lib, buf []byte, t mixTensor, per [][]float32) ([]byte, error) {
	cols, rows, ne := int(t.dims[0]), int(t.dims[1]), 1
	if len(t.dims) == 3 {
		ne = int(t.dims[2])
	}
	ob, _ := mixSize(t.otyp, []uint64{uint64(cols)})
	inRow, outRow := cols/32*34, int(ob)
	step := min(rows, 512)
	type piece struct{ e, r, n int }
	var pieces []piece
	for e := range ne {
		for r := 0; r < rows; r += step {
			pieces = append(pieces, piece{e, r, min(step, rows-r)})
		}
	}
	res := make([]byte, ne*rows*outRow)
	errs := make([]error, len(pieces))
	var wg sync.WaitGroup
	next := make(chan int)
	for range runtime.NumCPU() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			vals := make([]float32, step*cols)
			for i := range next {
				p := pieces[i]
				at := p.e*rows + p.r // the piece's first row of all the matrices'
				src := buf[at*inRow : (at+p.n)*inRow]
				for b := 0; b*34 < len(src); b++ {
					blk := src[b*34 : b*34+34]
					d := ggml.F16ToF32(binary.LittleEndian.Uint16(blk))
					for j := range 32 {
						vals[b*32+j] = d * float32(int8(blk[2+j]))
					}
				}
				var iw []float32
				if p.e < len(per) {
					iw = per[p.e]
				}
				if iw != nil && len(iw) != cols {
					errs[i] = fmt.Errorf("ggmldec: %s's importance has %d values for rows of %d", t.name, len(iw), cols)
					continue
				}
				_, errs[i] = l.Quantize(ggml.Type(t.otyp), vals[:p.n*cols], res[at*outRow:(at+p.n)*outRow], p.n, cols, iw)
			}
		}()
	}
	for i := range pieces {
		next <- i
	}
	close(next)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return res, nil
}
