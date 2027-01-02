package experts

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"runtime"
	"strconv"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// MXFP4Names are the tensors of layer's experts in the file WriteMXFP4File writes, as the host's
// record names them (HostRecord.Layers).
func MXFP4Names(layer int, bias bool) MXFP4 {
	p := strconv.Itoa(layer) + "."
	n := MXFP4{GateUpBlocks: p + "gate_up_blocks", GateUpScales: p + "gate_up_scales",
		DownBlocks: p + "down_blocks", DownScales: p + "down_scales"}
	if bias {
		n.ChoiceBias = p + "choice_bias"
	}
	return n
}

// WriteMXFP4File writes the experts of layers into one safetensors file at path in the form the
// host runs them on its CPU (Host, HostRecord): for each layer the experts' gate and up
// projections in MXFP4 with their rows interleaved (the gate's row j as row 2j, the up's as
// 2j+1), or of experts without a gate (Names.Gate nil: Nemotron-H's, ActReLU2) the up's rows
// alone, the down projection in MXFP4, and with names' Bias the layer's bias of the choice in
// F32, under MXFP4Names. get reads a checkpoint tensor as float32. A layer's experts are encoded
// over the CPU's cores as the file reaches it, so that one layer of them is in memory. It returns
// the record's layers.
//
// It is the form of the experts of a model whose parts run on an NPU that cannot be given their
// weights at run time fast enough: on a Snapdragon X2 Plus's HTP, LFM2-8B-A1B's 4 experts of a
// layer took 2.45 ms a token given as inputs (int8 weights, 16 bit activations; fp16 5.2 ms),
// against 0.37 ms on the CPU in MXFP4 (docs/design/qualcomm.md, docs/design/moe.md).
func WriteMXFP4File(path string, sh Shape, layers []int, names func(layer int) Names, get func(name string) ([]float32, error)) (map[int]MXFP4, error) {
	H, I, E := sh.Hidden, sh.Inter, sh.Experts
	if H%mxfp4.Block != 0 || I%mxfp4.Block != 0 {
		return nil, fmt.Errorf("experts: experts of %d x %d are not in blocks of %d", H, I, mxfp4.Block)
	}
	type layerData struct {
		once           sync.Once
		gw, ge, dw, de []byte
		bias           []byte
		err            error
	}
	GU := 2 * I // the rows of the first projection
	if names(layers[0]).Gate == nil {
		GU = I
	}
	data := map[int]*layerData{}
	var current *layerData // the layer encoded last: one is held at a time
	load := func(l int) (*layerData, error) {
		d := data[l]
		d.once.Do(func() {
			if current != nil && current != d {
				current.gw, current.ge, current.dw, current.de = nil, nil, nil, nil
			}
			current = d
			n := names(l)
			d.gw, d.ge = make([]byte, E*GU*H/2), make([]byte, E*GU*H/mxfp4.Block)
			d.dw, d.de = make([]byte, E*H*I/2), make([]byte, E*H*I/mxfp4.Block)
			d.err = syncx.ForEachIndexAll(context.Background(), runtime.NumCPU(), E, func(_ context.Context, e int) error {
				var gate []float32
				if GU == 2*I {
					var err error
					if gate, err = get(n.Gate(e)); err != nil {
						return err
					}
				}
				up, err := get(n.Up(e))
				if err != nil {
					return err
				}
				down, err := get(n.Down(e))
				if err != nil {
					return err
				}
				if (GU == 2*I && len(gate) != I*H) || len(up) != I*H || len(down) != H*I {
					return fmt.Errorf("experts: layer %d expert %d: projections of %d, %d and %d values, want %d", l, e, len(gate), len(up), len(down), H*I)
				}
				for j := 0; j < I && GU == I; j++ {
					o := (e*I + j) * H
					mxfp4.Encode(d.gw[o/2:(o+H)/2], d.ge[o/mxfp4.Block:(o+H)/mxfp4.Block], up[j*H:(j+1)*H])
				}
				for j := 0; j < I && GU == 2*I; j++ {
					for k, src := range [2][]float32{gate[j*H : (j+1)*H], up[j*H : (j+1)*H]} {
						o := (e*2*I + 2*j + k) * H
						mxfp4.Encode(d.gw[o/2:(o+H)/2], d.ge[o/mxfp4.Block:(o+H)/mxfp4.Block], src)
					}
				}
				for j := 0; j < H; j++ {
					o := (e*H + j) * I
					mxfp4.Encode(d.dw[o/2:(o+I)/2], d.de[o/mxfp4.Block:(o+I)/mxfp4.Block], down[j*I:(j+1)*I])
				}
				return nil
			})
			if d.err != nil || n.Bias == "" {
				return
			}
			b, err := get(n.Bias)
			if err != nil {
				d.err = err
				return
			}
			if len(b) != E {
				d.err = fmt.Errorf("experts: layer %d: a bias of %d values for %d experts", l, len(b), E)
				return
			}
			d.bias = make([]byte, 4*E)
			for e, v := range b {
				binary.LittleEndian.PutUint32(d.bias[4*e:], math.Float32bits(v))
			}
		})
		return d, d.err
	}
	lazy := func(l int, pick func(d *layerData) []byte) io.Reader {
		return &lazyReader{get: func() ([]byte, error) {
			d, err := load(l)
			if err != nil {
				return nil, err
			}
			return pick(d), nil
		}}
	}
	recs := map[int]MXFP4{}
	var outs []safetensors.Out
	for _, l := range layers {
		data[l] = &layerData{}
		bias := names(l).Bias != ""
		n := MXFP4Names(l, bias)
		recs[l] = n
		g, d := H/mxfp4.Block, I/mxfp4.Block
		outs = append(outs,
			safetensors.Out{Name: n.GateUpBlocks, DType: "U8", Shape: []int{E, GU, g, 16}, Size: int64(E * GU * H / 2), Data: lazy(l, func(d *layerData) []byte { return d.gw })},
			safetensors.Out{Name: n.GateUpScales, DType: "U8", Shape: []int{E, GU, g}, Size: int64(E * GU * g), Data: lazy(l, func(d *layerData) []byte { return d.ge })},
			safetensors.Out{Name: n.DownBlocks, DType: "U8", Shape: []int{E, H, d, 16}, Size: int64(E * H * I / 2), Data: lazy(l, func(d *layerData) []byte { return d.dw })},
			safetensors.Out{Name: n.DownScales, DType: "U8", Shape: []int{E, H, d}, Size: int64(E * H * d), Data: lazy(l, func(d *layerData) []byte { return d.de })})
		if bias {
			outs = append(outs, safetensors.Out{Name: n.ChoiceBias, DType: "F32", Shape: []int{E}, Size: int64(4 * E), Data: lazy(l, func(d *layerData) []byte { return d.bias })})
		}
	}
	meta := map[string]string{"hidden": strconv.Itoa(H), "inter": strconv.Itoa(I), "experts": strconv.Itoa(E), "format": "mxfp4"}
	return recs, safetensors.Write(path, outs, meta)
}
