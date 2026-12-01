//go:build darwin

package milpart_test

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// TestUpsampleConvVariants compares, at FLUX.2 klein VAE sizes on the Neural Engine, nearest 2x +
// 3 x 3 conv against forms of it that skip the 4x tensor: the transposed convolution with its pad
// given to conv_transpose2d_v1 (A), the same with pad 0 then a slice (D), four 2 x 2 phase
// convolutions joined by reshapes (B), and one 3 x 3 convolution of 4 x cout channels then
// pixel_shuffle (C). BONSAIAI_TEST_UPSAMPLE_VARIANTS=1 runs it (minutes of compiles).
func TestUpsampleConvVariants(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_UPSAMPLE_VARIANTS") == "" {
		t.Skip("BONSAIAI_TEST_UPSAMPLE_VARIANTS=1 runs it")
	}
	infos, err := coreai.Provider{}.Enumerate(context.Background())
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI:", err)
	}
	ctx := context.Background()
	dev, err := coreai.Provider{}.Open(ctx, types.DeviceInfo{}, backend.Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	f16 := mlpackage.Float16
	type shape struct {
		name            string
		cin, cout, H, W int
	}
	for _, sh := range []shape{
		{"s1_512c_64to128", 512, 512, 64, 64},
		{"s2_512c_128to256", 512, 512, 128, 128},
		{"s5_256c_256to512", 256, 256, 256, 256},
	} {
		rng := rand.New(rand.NewSource(3))
		cin, cout, H, W := sh.cin, sh.cout, sh.H, sh.W
		wt := make([]float32, cout*cin*9)
		for i := range wt {
			wt[i] = float32(rng.NormFloat64()) * float32(1/math.Sqrt(float64(cin*9)))
		}
		bias := make([]float32, cout)
		for i := range bias {
			bias[i] = float32(rng.NormFloat64()) * 0.1
		}
		scale := 1.0
		if v, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_UPSAMPLE_SCALE"), 64); err == nil {
			scale = v
		}
		in := make([]uint16, cin*H*W)
		for i := range in {
			in[i] = mlpackage.Float16Bits(float32(rng.NormFloat64() * scale))
		}
		var pre []float32
		if os.Getenv("BONSAIAI_TEST_UPSAMPLE_PRE") != "" {
			pre = make([]float32, cin*cin*9)
			for i := range pre {
				pre[i] = float32(rng.NormFloat64()) * float32(1/math.Sqrt(float64(cin*9)))
			}
		}
		w3 := func(o, i, ky, kx int) float32 { return wt[((o*cin+i)*3+ky)*3+kx] }

		run := func(kind string) ([]float32, time.Duration, bool) {
			dir := filepath.Join(t.TempDir(), kind+".mlpackage")
			pkg, err := mlpackage.Create(dir)
			if err != nil {
				t.Fatal(err)
			}
			b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
			x := b.Input("x", f16, 1, cin, H, W)
			bc, _ := b.F16s("bias", []int{cout}, bias)
			if pre != nil {
				pw, _ := b.F16s("pw", []int{cin, cin, 3, 3}, pre)
				x = b.NamedOp("conv", "pre", map[string]any{"x": x, "weight": pw, "strides": b.Ints(1, 1),
					"pad_type": b.Str("c", "custom"), "pad": b.Ints(1, 1, 1, 1), "dilations": b.Ints(1, 1),
					"groups": b.ScalarI32(1)}, f16, 1, cin, H, W)
			}
			conv := func(name string, x *mlpackage.Var, w *mlpackage.Var, pad []int32, co, oh, ow int, withBias bool) *mlpackage.Var {
				in := map[string]any{"x": x, "weight": w, "strides": b.Ints(1, 1), "pad_type": b.Str("c", "custom"),
					"pad": b.Ints(pad...), "dilations": b.Ints(1, 1), "groups": b.ScalarI32(1)}
				if withBias {
					in["bias"] = bc
				}
				return b.NamedOp("conv", name, in, f16, 1, co, oh, ow)
			}
			var y *mlpackage.Var
			switch kind {
			case "ref":
				u := b.Op("upsample_nearest_neighbor", map[string]any{"x": x, "scale_factor_height": b.ScalarI32(2),
					"scale_factor_width": b.ScalarI32(2)}, f16, 1, cin, 2*H, 2*W)
				w, _ := b.F16s("w", []int{cout, cin, 3, 3}, wt)
				y = conv("y", u, w, []int32{1, 1, 1, 1}, cout, 2*H, 2*W, true)
			case "A", "D":
				w, _ := b.F16s("w", []int{cin, cout, 4, 4}, milpart.FuseNearest2xConv3x3(wt, cout, cin))
				pad := []int32{1, 1, 1, 1}
				oh, ow := 2*H, 2*W
				if kind == "D" {
					pad, oh, ow = []int32{0, 0, 0, 0}, 2*H+2, 2*W+2
				}
				name := "y"
				if kind == "D" {
					name = "full"
				}
				y = b.NamedOp("conv_transpose", name, map[string]any{"x": x, "weight": w, "bias": bc,
					"strides": b.Ints(2, 2), "pad_type": b.Str("c", "custom"), "pad": b.Ints(pad...),
					"dilations": b.Ints(1, 1), "groups": b.ScalarI32(1)}, f16, 1, cout, oh, ow)
				if kind == "D" {
					bm, _ := b.Bools("c", []int{4}, []bool{true, true, false, false})
					em, _ := b.Bools("c", []int{4}, []bool{true, true, false, false})
					y = b.NamedOp("slice_by_index", "y", map[string]any{"x": y, "begin": b.Ints(0, 0, 1, 1),
						"end": b.Ints(0, 0, int32(2*H+1), int32(2*W+1)), "begin_mask": bm, "end_mask": em}, f16, 1, cout, 2*H, 2*W)
				}
			case "B":
				var rows [2]*mlpackage.Var
				for a := range 2 {
					var cols [2]*mlpackage.Var
					for c := range 2 {
						k := make([]float32, cout*cin*4)
						for o := range cout {
							for i := range cin {
								for ky := range 2 {
									for kx := range 2 {
										var s float32
										for ry := range 3 {
											for rx := range 3 {
												if phaseTap(a, ky, ry) && phaseTap(c, kx, rx) {
													s += w3(o, i, ry, rx)
												}
											}
										}
										k[((o*cin+i)*2+ky)*2+kx] = s
									}
								}
							}
						}
						w, _ := b.F16s("w", []int{cout, cin, 2, 2}, k)
						pad := []int32{int32(1 - a), int32(a), int32(1 - c), int32(c)}
						p := conv("p", x, w, pad, cout, H, W, true)
						cols[c] = b.Op("reshape", map[string]any{"x": p, "shape": b.Ints(1, int32(cout), int32(H), int32(W), 1)}, f16, 1, cout, H, W, 1)
					}
					j := b.Op("concat", map[string]any{"values": []*mlpackage.Var{cols[0], cols[1]}, "axis": b.ScalarI32(4), "interleave": b.ScalarBool(false)}, f16, 1, cout, H, W, 2)
					rows[a] = b.Op("reshape", map[string]any{"x": j, "shape": b.Ints(1, int32(cout), int32(H), 1, int32(2*W))}, f16, 1, cout, H, 1, 2*W)
				}
				j := b.Op("concat", map[string]any{"values": []*mlpackage.Var{rows[0], rows[1]}, "axis": b.ScalarI32(3), "interleave": b.ScalarBool(false)}, f16, 1, cout, H, 2, 2*W)
				y = b.NamedOp("reshape", "y", map[string]any{"x": j, "shape": b.Ints(1, int32(cout), int32(2*H), int32(2*W))}, f16, 1, cout, 2*H, 2*W)
			case "C":
				k := make([]float32, 4*cout*cin*9)
				b4 := make([]float32, 4*cout)
				for o := range cout {
					for a := range 2 {
						for c := range 2 {
							oc := o*4 + a*2 + c
							b4[oc] = bias[o]
							for i := range cin {
								for ky := range 3 {
									for kx := range 3 {
										var s float32
										for ry := range 3 {
											for rx := range 3 {
												if phaseTap3(a, ky, ry) && phaseTap3(c, kx, rx) {
													s += w3(o, i, ry, rx)
												}
											}
										}
										k[((oc*cin+i)*3+ky)*3+kx] = s
									}
								}
							}
						}
					}
				}
				w, _ := b.F16s("w", []int{4 * cout, cin, 3, 3}, k)
				bb, _ := b.F16s("b4", []int{4 * cout}, b4)
				p := b.NamedOp("conv", "p", map[string]any{"x": x, "weight": w, "bias": bb, "strides": b.Ints(1, 1),
					"pad_type": b.Str("c", "custom"), "pad": b.Ints(1, 1, 1, 1), "dilations": b.Ints(1, 1),
					"groups": b.ScalarI32(1)}, f16, 1, 4*cout, H, W)
				y = b.NamedOp("pixel_shuffle", "y", map[string]any{"x": p, "upscale_factor": b.ScalarI32(2)}, f16, 1, cout, 2*H, 2*W)
			}
			prog := b.Finish(y)
			if err := pkg.Finish(prog, 9, []mlpackage.Feature{{Name: "x", DType: f16, Shape: []int{1, cin, H, W}}},
				[]mlpackage.Feature{{Name: "y", DType: f16, Shape: []int{1, cout, 2 * H, 2 * W}}}); err != nil {
				t.Fatal(err)
			}
			g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
			if err != nil {
				t.Logf("%s %s: compile: %v", sh.name, kind, err)
				return nil, 0, false
			}
			defer g.Close()
			req, err := g.NewRequest()
			if err != nil {
				t.Fatal(err)
			}
			var out backend.Buffer
			for _, a := range g.Args() {
				buf, err := dev.AllocBuffer(a.Bytes, 0)
				if err != nil {
					t.Fatal(err)
				}
				defer buf.Close()
				req.Bind(a.Index, buf)
				if a.Kind == types.ArgInput {
					for i, v := range in {
						binary.LittleEndian.PutUint16(buf.Bytes()[2*i:], v)
					}
				} else {
					out = buf
				}
			}
			var best time.Duration
			for i := range 4 {
				t0 := time.Now()
				f, err := req.Submit()
				if err == nil {
					err = f.Wait(ctx)
				}
				if err != nil {
					t.Fatal(err)
				}
				if d := time.Since(t0); i == 0 || d < best {
					best = d
				}
			}
			ys := make([]float32, cout*4*H*W)
			for i := range ys {
				ys[i] = mlpackage.Float16Value(binary.LittleEndian.Uint16(out.Bytes()[2*i:]))
			}
			return ys, best, g.Placement().OnNPU()
		}
		ref, tRef, npu := run("ref")
		t.Logf("%s ref: %v npu=%v", sh.name, tRef, npu)
		for _, kind := range []string{"A", "D", "B", "C"} {
			ys, d, npu := run(kind)
			if ys == nil {
				continue
			}
			var se, peak float64
			rowErr := make([]float64, 2*H)
			for i, v := range ys {
				e := float64(v - ref[i])
				se += e * e
				peak = max(peak, math.Abs(float64(ref[i])))
				rowErr[(i/(2*W))%(2*H)] += e * e
			}
			bad := 0
			for _, r := range rowErr {
				if math.Sqrt(r/float64(cout*2*W)) > 0.05*peak {
					bad++
				}
			}
			psnr := 10 * math.Log10(peak*peak/(se/float64(len(ys))))
			t.Logf("%s %s: %v (%.2fx of ref) npu=%v psnr vs ref %.1f dB, rows off %d/%d", sh.name, kind, d, float64(tRef)/float64(d), npu, psnr, bad, 2*H)
		}
	}
}

// phaseTap reports whether 2 x 2 tap k of phase a reads the 3 x 3 kernel's tap r (phase 0: rows
// y-1 (w0) and y (w1+w2); phase 1: rows y (w0+w1) and y+1 (w2)).
func phaseTap(a, k, r int) bool {
	if a == 0 {
		return (k == 0 && r == 0) || (k == 1 && r >= 1)
	}
	return (k == 0 && r <= 1) || (k == 1 && r == 2)
}

// phaseTap3 is phaseTap in a 3 x 3 window centred on y: phase 0 reads window rows 0 (y-1) and 1
// (y), phase 1 rows 1 (y) and 2 (y+1).
func phaseTap3(a, k, r int) bool {
	if a == 0 {
		return (k == 0 && r == 0) || (k == 1 && r >= 1)
	}
	return (k == 1 && r <= 1) || (k == 2 && r == 2)
}
