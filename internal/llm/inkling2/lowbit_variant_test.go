package inkling2

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// q2Layer is whether layer's experts are made Q2: BONSAIAI_INKLING2_Q2_LAYERS (A-B,C,...), all
// when it is not set.
func q2Layer(layer int) bool {
	v := os.Getenv("BONSAIAI_INKLING2_Q2_LAYERS")
	if v == "" {
		return true
	}
	for _, part := range strings.Split(v, ",") {
		var a, b int
		if n, _ := fmt.Sscanf(part, "%d-%d", &a, &b); n == 2 {
			if layer >= a && layer <= b {
				return true
			}
		} else if n, _ := fmt.Sscanf(part, "%d", &a); n == 1 && layer == a {
			return true
		}
	}
	return false
}

// readImatrix reads an imatrix GGUF's F32 tensors: name → values.
func readImatrix(t *testing.T, path string) map[string][]float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	o := 4
	u32 := func() uint32 { v := binary.LittleEndian.Uint32(b[o:]); o += 4; return v }
	u64 := func() uint64 { v := binary.LittleEndian.Uint64(b[o:]); o += 8; return v }
	str := func() string { n := int(u64()); v := string(b[o : o+n]); o += n; return v }
	size := map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	var skip func(ty uint32)
	skip = func(ty uint32) {
		switch ty {
		case 8:
			str()
		case 9:
			et, n := u32(), u64()
			for range n {
				skip(et)
			}
		default:
			o += size[ty]
		}
	}
	u32()
	nt, nkv := u64(), u64()
	align := 32
	for range nkv {
		k := str()
		ty := u32()
		if k == "general.alignment" && ty == 4 {
			align = int(u32())
			continue
		}
		skip(ty)
	}
	type info struct {
		name string
		n    int
		off  int
	}
	var infos []info
	for range nt {
		name := str()
		nd := u32()
		n := 1
		for range nd {
			n *= int(u64())
		}
		if ty := u32(); ty != 0 {
			t.Fatalf("%s: type %d, not F32", name, ty)
		}
		infos = append(infos, info{name, n, int(u64())})
	}
	data := (o + align - 1) / align * align
	out := map[string][]float32{}
	for _, in := range infos {
		v := make([]float32, in.n)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[data+in.off+4*i:]))
		}
		out[in.name] = v
	}
	return out
}

// A tool for measuring (paused work, docs/design/moe.md): BONSAIAI_INKLING2_Q2_FROM (a derived
// checkpoint) into BONSAIAI_INKLING2_Q2_TO with every
// layer's experts Q2, rounded with the importance of BONSAIAI_INKLING2_IMATRIX.
func TestScratchQ2(t *testing.T) {
	from, to, imPath := os.Getenv("BONSAIAI_INKLING2_Q2_FROM"), os.Getenv("BONSAIAI_INKLING2_Q2_TO"), os.Getenv("BONSAIAI_INKLING2_IMATRIX")
	if from == "" || to == "" {
		t.Skip()
	}
	var im map[string][]float32
	if imPath != "" {
		im = readImatrix(t, imPath)
	}
	if err := os.MkdirAll(to, 0o755); err != nil {
		t.Fatal(err)
	}
	var idx struct {
		Metadata  map[string]any    `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}
	b, _ := os.ReadFile(filepath.Join(from, "model.safetensors.index.json"))
	if err := json.Unmarshal(b, &idx); err != nil {
		t.Fatal(err)
	}
	ents, _ := os.ReadDir(from)
	for _, e := range ents {
		name := e.Name()
		if name == "model.safetensors.index.json" {
			continue
		}
		var layer int
		_, err := fmt.Sscanf(name, "model-layer-%02d.safetensors", &layer)
		if err == nil && !q2Layer(layer) {
			err = fmt.Errorf("a layer kept") // linked as it is
		}
		if err != nil {
			os.Remove(filepath.Join(to, name))
			if err := os.Symlink(filepath.Join(from, name), filepath.Join(to, name)); err != nil {
				t.Fatal(err)
			}
			continue
		}
		if _, err := os.Stat(filepath.Join(to, name)); err == nil {
			continue // done before
		}
		f, err := safetensors.Open(filepath.Join(from, name))
		if err != nil {
			t.Fatal(err)
		}
		var outs []safetensors.Out
		add := func(n, dt string, shape []int, b []byte) {
			outs = append(outs, safetensors.Out{Name: n, DType: dt, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		}
		p := layerPrefix(layer) + "mlp.experts."
		var se, sx float64
		for _, n := range f.Names() {
			tn, _ := f.Lookup(n)
			raw, err := f.Bytes(n)
			if err != nil {
				t.Fatal(err)
			}
			proj := ""
			only := os.Getenv("BONSAIAI_INKLING2_Q2_ONLY") // w13: the gate and up alone
			switch n {
			case p + gateUpValues:
				proj = "w13"
			case p + downValues:
				if only != "w13" {
					proj = "w2"
				}
			case p + gateUpScales, p + gateUpFactor:
				delete(idx.WeightMap, n)
				continue // with their values
			case p + downScales, p + downFactor:
				if only != "w13" {
					delete(idx.WeightMap, n)
					continue
				}
			}
			if proj == "" {
				add(n, tn.DType, tn.Shape, raw)
				continue
			}
			E, rows := tn.Shape[0], tn.Shape[1]
			nv := tn.DType == "U8"
			cols := tn.Shape[2]
			if nv {
				cols *= 2
			}
			sraw, _ := f.Bytes(strings.TrimSuffix(n, "_values") + "_scales")
			var fac []float32
			if nv {
				fac, err = f.Float32(strings.TrimSuffix(n, "_values") + "_factor")
				if err != nil {
					t.Fatal(err)
				}
			}
			imName := fmt.Sprintf("blk.%d.ffn_gate_up_exps.weight", layer)
			if proj == "w2" {
				imName = fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer)
			}
			sum2, counts := im[imName+".in_sum2"], im[imName+".counts"]
			if im != nil && (len(sum2) != cols*E || len(counts) != E) {
				t.Fatalf("%s: imatrix %d and %d values for %d experts of %d columns", imName, len(sum2), len(counts), E, cols)
			}
			bits := 2
			if os.Getenv("BONSAIAI_INKLING2_Q2_BITS") == "3" {
				bits = 3
			}
			w, s := make([]byte, E*rows*cols*bits/8), make([]byte, E*rows*cols/16)
			var mu sync.Mutex
			var wg sync.WaitGroup
			sem := make(chan struct{}, runtime.NumCPU())
			for e := range E {
				sem <- struct{}{}
				wg.Add(1)
				go func(e int) {
					defer func() { <-sem; wg.Done() }()
					var imp []float32
					if sum2 != nil {
						imp = make([]float32, cols)
						c := max(counts[e], 1)
						for j := range imp {
							imp[j] = sum2[e*cols+j] / c
						}
					}
					x, y := make([]float32, cols), make([]float32, cols)
					var a, bb float64
					for r := range rows {
						o := e*rows + r
						if nv {
							mxfp4.DequantizeNV(x, raw[o*cols/2:(o+1)*cols/2], sraw[o*cols/16:(o+1)*cols/16], fac[e])
						} else {
							mxfp4.DequantizeQ8(x, raw[o*cols:(o+1)*cols], sraw[o*cols/16:(o+1)*cols/16])
						}
						n := cols * bits / 8
						if bits == 3 {
							mxfp4.QuantizeQ3(w[o*n:(o+1)*n], s[o*cols/16:(o+1)*cols/16], x, imp)
							mxfp4.DequantizeQ3(y, w[o*n:(o+1)*n], s[o*cols/16:(o+1)*cols/16])
						} else {
							mxfp4.QuantizeQ2(w[o*n:(o+1)*n], s[o*cols/16:(o+1)*cols/16], x, imp)
							mxfp4.DequantizeQ2(y, w[o*n:(o+1)*n], s[o*cols/16:(o+1)*cols/16])
						}
						for j := range x {
							d := float64(y[j] - x[j])
							a, bb = a+d*d, bb+float64(x[j]*x[j])
						}
					}
					mu.Lock()
					se, sx = se+a, sx+bb
					mu.Unlock()
				}(e)
			}
			wg.Wait()
			base := strings.TrimSuffix(n, "_values")
			if bits == 3 {
				add(base+"_values", "I8", []int{E, rows, cols * 3 / 8}, w) // I8: Q3, told from Q2 (mxfp4.Q3)
			} else {
				add(base+"_values", "U8", []int{E, rows, cols / 4}, w)
			}
			add(base+"_scales", "F16", []int{E, rows, cols / 32}, s)
			idx.WeightMap[base+"_scales"] = name
		}
		f.Close()
		if err := safetensors.Write(filepath.Join(to, name), outs, map[string]string{"format": "pt"}); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: Q2, relative error %.3f", name, math.Sqrt(se/sx))
	}
	ib, _ := json.MarshalIndent(idx, "", "  ")
	if err := os.WriteFile(filepath.Join(to, "model.safetensors.index.json"), ib, 0o644); err != nil {
		t.Fatal(err)
	}
}
