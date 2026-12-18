package ggmldec

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// mxfp4Values are e2m1's values doubled (ggml's kvalues_mxfp4): a block's scale is half its e8m0.
var mxfp4Values = [16]float32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

// dequantMXFP4 writes the values of raw's MXFP4 blocks (an e8m0 scale and 16 bytes of 32 e2m1
// values: the low halves the first 16, the high the last) into out.
func dequantMXFP4(raw []byte, out []float32) {
	for b := 0; b*17 < len(raw); b++ {
		blk := raw[b*17 : b*17+17]
		d := float32(math.Ldexp(1, int(blk[0])-128))
		o := out[b*32 : b*32+32]
		for j := range 16 {
			q := blk[1+j]
			o[j] = mxfp4Values[q&0xf] * d
			o[j+16] = mxfp4Values[q>>4] * d
		}
	}
}

// WriteGptOssSmall writes the gpt-oss GGUF src to out with its MXFP4 experts matching re turned
// into typ, a k-quant of 256 values a block: each row of 2880 values padded with zeros to 3072
// (GptOss pads the rows it multiplies to match). The HTP keeps Q2_K as it is (2.8 bits a value of
// 2880, against MXFP4's 4.25) but lays Q3_K out as large as MXFP4.
func WriteGptOssSmall(src, out string, re *regexp.Regexp, typ ggml.Type, im map[string][][]float32) error {
	l, err := ggml.Load("")
	if err != nil {
		return err
	}
	const mxfp4 = 39
	qb, ok := mixBlocks[uint32(typ)]
	if !ok || qb[0] != 256 {
		return fmt.Errorf("ggmldec: type %d is not a k-quant", typ)
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	h, err := parseGGUFHeader(in, 0, src)
	if err != nil {
		return err
	}
	all := h.tensors
	for i := range all {
		t := &all[i]
		if t.size, err = mixSize(t.typ, t.dims); err != nil {
			return err
		}
		t.otyp, t.osize = t.typ, t.size
		if re.MatchString(t.name) && t.typ == mxfp4 && len(t.dims) == 3 {
			t.otyp = uint32(typ)
			odims := append([]uint64{(t.dims[0] + 255) / 256 * 256}, t.dims[1:]...)
			if t.osize, err = mixSize(t.otyp, odims); err != nil {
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
		for i, d := range t.dims {
			if i == 0 && t.otyp != t.typ {
				d = (d + 255) / 256 * 256
			}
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
		if _, err := in.ReadAt(buf, int64(h.dataBase+t.off)); err != nil {
			return fmt.Errorf("ggmldec: %s: %w", t.name, err)
		}
		if t.otyp != t.typ {
			if buf, err = requantExperts(l, buf, t, typ, im[t.name]); err != nil {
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
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(out+".part", out)
}

// requantExperts turns a [experts, rows, k] MXFP4 tensor into typ, each row padded to a multiple
// of 256, the experts on the cores.
func requantExperts(l *ggml.Lib, raw []byte, t mixTensor, typ ggml.Type, im [][]float32) ([]byte, error) {
	k, rows, experts := int(t.dims[0]), int(t.dims[1]), int(t.dims[2])
	pk := (k + 255) / 256 * 256
	inMat := rows * (k / 32 * 17)
	outRow := int(l.RowSize(typ, int64(pk)))
	out := make([]byte, experts*rows*outRow)
	var wg sync.WaitGroup
	errs := make([]error, experts)
	sem := make(chan struct{}, runtime.NumCPU())
	for e := range experts {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			vals := make([]float32, rows*k)
			dequantMXFP4(raw[e*inMat:(e+1)*inMat], vals)
			padded := make([]float32, rows*pk)
			for r := range rows {
				copy(padded[r*pk:r*pk+k], vals[r*k:(r+1)*k])
			}
			var iw []float32
			if e < len(im) && im[e] != nil {
				iw = make([]float32, pk)
				for j := range pk {
					iw[j] = 1 // the padding's (its values are zeros)
				}
				copy(iw, im[e])
			}
			_, errs[e] = l.Quantize(typ, padded, out[e*rows*outRow:(e+1)*rows*outRow], rows, pk, iw)
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("ggmldec: %s: %w", t.name, err)
		}
	}
	return out, nil
}

// imatrixRows are the rows of a call while an importance matrix is measured: the experts'
// inputs and activations of every layer are kept out of the graph (gptOssCap), 47 MB a layer at
// 1024 rows.
const imatrixRows = 256

// GptOssImatrix measures an importance matrix of the gpt-oss GGUF at path on be: texts encoded
// by encode (each from the start of the cache, up to 30000 tokens) read in calls of imatrixRows,
// and each expert's inputs' squares summed by column, over the rows the router sent it. Up's and
// gate's are their rows' x, down's the activations; by tensor name, an expert's nil where it was
// never chosen.
func GptOssImatrix(l *ggml.Lib, be ggml.Backend, path string, texts []string, encode func(string) []int32, log io.Writer) (map[string][][]float32, error) {
	const maxTokens = 30000
	m, err := OpenGptOss(l, be, path, maxTokens+imatrixRows)
	if err != nil {
		return nil, err
	}
	defer m.Close()
	m.capture = true
	E, K := m.Cfg.Experts, m.Cfg.ExpertsUsed
	type acc struct {
		sum [][]float64
		n   []int
	}
	accs := map[string]*acc{}
	get := func(name string, width int) *acc {
		a := accs[name]
		if a == nil {
			a = &acc{sum: make([][]float64, E), n: make([]int, E)}
			for e := range E {
				a.sum[e] = make([]float64, width)
			}
			accs[name] = a
		}
		return a
	}
	idx := make([]int, E)
	for ti, text := range texts {
		m.Reset()
		toks := encode(text)
		toks = toks[:min(len(toks), maxTokens)]
		for i := 0; i < len(toks); i += imatrixRows {
			if _, err := m.Forward(toks[i:min(i+imatrixRows, len(toks))], false); err != nil {
				return nil, err
			}
			for _, cp := range m.caps {
				d, ff, n := int(cp.x.Ne[0]), int(cp.act.Ne[0]), int(cp.x.Ne[1]) // the last layer's rows: the last alone
				x := make([]float32, d*n)
				ggml.Get(m.l, cp.x, x)
				act := make([]float32, ff*K*n)
				ggml.Get(m.l, cp.act, act)
				lg := make([]float32, E*n)
				ggml.Get(m.l, cp.logits, lg)
				up := get(fmt.Sprintf("blk.%d.ffn_up_exps.weight", cp.il), d)
				down := get(fmt.Sprintf("blk.%d.ffn_down_exps.weight", cp.il), ff)
				for r := range n {
					for e := range E {
						idx[e] = e
					}
					row := lg[r*E : (r+1)*E]
					sort.Slice(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] }) // the router's top k
					for s := range K {
						e := idx[s]
						up.n[e]++
						for j, v := range x[r*d : (r+1)*d] {
							up.sum[e][j] += float64(v) * float64(v)
						}
						down.n[e]++
						for j, v := range act[(r*K+s)*ff : (r*K+s+1)*ff] {
							down.sum[e][j] += float64(v) * float64(v)
						}
					}
				}
			}
		}
		fmt.Fprintf(log, "importance matrix: text %d of %d, %d tokens\n", ti+1, len(texts), len(toks))
	}
	im := map[string][][]float32{}
	for name, a := range accs {
		per := make([][]float32, E)
		for e := range E {
			if a.n[e] == 0 {
				continue
			}
			per[e] = make([]float32, len(a.sum[e]))
			for j, v := range a.sum[e] {
				per[e][j] = float32(v / float64(a.n[e]))
			}
		}
		im[name] = per
		if strings.Contains(name, "_up_") {
			im[strings.Replace(name, "_up_", "_gate_", 1)] = per // the same rows
		}
	}
	return im, nil
}

// GptOssUserPrompt is the harmony prompt of a user's message, low reasoning, the final channel next.
func GptOssUserPrompt(msg string) string {
	return "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>" +
		"<|start|>user<|message|>" + msg + "<|end|><|start|>assistant"
}
