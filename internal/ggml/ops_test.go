package ggml

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"
)

// devices opens HTP0 and the CPU device, or skips without the libraries (hexagon's).
func devices(t *testing.T) (*Lib, Backend, Backend) {
	t.Helper()
	if os.Getenv(EnvDir) == "" && os.Getenv("BONSAIAI_TEST_GGML_BUNDLE") == "" {
		t.Skipf("%s not set", EnvDir)
	}
	l, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	open := func(name string) Backend {
		d, err := l.DeviceByName(name)
		if err != nil {
			t.Fatal(err)
		}
		b, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { l.Close(b) })
		return b
	}
	return l, open("HTP0"), open("CPU")
}

// opCase builds one small graph; in registers an input with its data.
type opCase func(c *Ctx, in func(t Tensor, data any) Tensor) Tensor

// runOn builds the case on a backend and returns its output (F32).
func runOn(t *testing.T, l *Lib, b Backend, build opCase) []float32 {
	t.Helper()
	c, err := l.NewCtx(64, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Free()
	type input struct {
		t    Tensor
		data any
	}
	var ins []input
	out := build(c, func(x Tensor, data any) Tensor {
		ins = append(ins, input{c.Input(x), data})
		return x
	})
	if out.Type != F32 {
		t.Fatalf("output type %d", out.Type)
	}
	if !l.Supports(b, out) {
		t.Fatalf("the backend does not run the op of the output")
	}
	g := c.Graph(256, c.Output(out))
	buf, err := c.Alloc(b)
	if err != nil {
		t.Fatal(err)
	}
	defer l.FreeBuffer(buf)
	for _, i := range ins {
		switch d := i.data.(type) {
		case []float32:
			Set(l, i.t, d)
		case []uint16:
			Set(l, i.t, d)
		case []int32:
			Set(l, i.t, d)
		default:
			t.Fatalf("input data %T", d)
		}
	}
	if err := l.Compute(b, g); err != nil {
		t.Fatal(err)
	}
	n := out.Ne[0] * out.Ne[1] * out.Ne[2] * out.Ne[3]
	res := make([]float32, n)
	Get(l, out, res)
	return res
}

// compare runs a case on HTP0 and the CPU device and checks their relative error.
func compare(t *testing.T, name string, tol float64, build opCase) {
	t.Helper()
	l, htp, cpu := devices(t)
	h := runOn(t, l, htp, build)
	c := runOn(t, l, cpu, build)
	for i, v := range h {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("%s: HTP0 output %d is %v", name, i, v)
		}
	}
	e := relErr(h, c)
	t.Logf("%s: %d values, relative error HTP0 vs CPU %.5f", name, len(h), e)
	if e > tol {
		t.Errorf("%s: relative error %.5f over %.5f", name, e, tol)
	}
}

func randF32(r *rand.Rand, n int, s float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(r.NormFloat64() * s)
	}
	return x
}

func randF16(r *rand.Rand, n int, s float64) []uint16 {
	x := make([]uint16, n)
	for i := range x {
		x[i] = F32ToF16(float32(r.NormFloat64() * s))
	}
	return x
}

// FrogNano-4B's shapes (the GGUF's hyperparameters).
const (
	tHidden  = 2560
	tFF      = 9216
	tHeads   = 16
	tKVHeads = 4
	tHeadDim = 256
	tKHeads  = 16
	tVHeads  = 32
	tState   = 128
	tConvK   = 4
	tConvCh  = 2*tKHeads*tState + tVHeads*tState
)

func TestOpsHexagon(t *testing.T) {
	const rows = 64
	r := rand.New(rand.NewPCG(7, 8))
	t.Run("rms_norm*w", func(t *testing.T) {
		x, w := randF32(r, tHidden*rows, 1), randF32(r, tHidden, 1)
		compare(t, "rms_norm*w", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			a := in(c.New2D(F32, tHidden, rows), x)
			b := in(c.New1D(F32, tHidden), w)
			return c.Mul(c.RMSNorm(a, 1e-6), b)
		})
	})
	t.Run("swiglu", func(t *testing.T) {
		g, u := randF32(r, tFF*rows, 2), randF32(r, tFF*rows, 1)
		compare(t, "swiglu", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			return c.SwiGLU(in(c.New2D(F32, tFF, rows), g), in(c.New2D(F32, tFF, rows), u))
		})
	})
	t.Run("sigmoid softplus", func(t *testing.T) {
		a := randF32(r, tVHeads*rows, 3)
		compare(t, "sigmoid+softplus", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			x := in(c.New2D(F32, tVHeads, rows), a)
			return c.Add(c.Sigmoid(x), c.Softplus(x))
		})
	})
	t.Run("l2 norm", func(t *testing.T) {
		a := randF32(r, tState*tKHeads*rows, 1)
		compare(t, "l2 norm", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			x := in(c.New3D(F32, tState, tKHeads, rows), a)
			n := float32(tState)
			return c.Scale(c.RMSNorm(x, 1e-6/n), 1/float32(math.Sqrt(float64(n))))
		})
	})
	t.Run("ssm_conv", func(t *testing.T) {
		sx := randF32(r, (tConvK-1+rows)*tConvCh, 1)
		k := randF32(r, tConvK*tConvCh, 0.5)
		compare(t, "ssm_conv", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			x := in(c.New3D(F32, tConvK-1+rows, tConvCh, 1), sx)
			w := in(c.New2D(F32, tConvK, tConvCh), k)
			return c.SSMConv(x, w)
		})
	})
	for _, n := range []int{1, 4, rows} {
		t.Run("gated_delta_net", func(t *testing.T) {
			q, k := randF32(r, tState*tKHeads*n, 0.09), randF32(r, tState*tKHeads*n, 0.09)
			v := randF32(r, tState*tVHeads*n, 1)
			g := randF32(r, tVHeads*n, 0.3)
			for i := range g {
				g[i] = -float32(math.Abs(float64(g[i]))) // log decay, below 0
			}
			beta := make([]float32, tVHeads*n)
			for i := range beta {
				beta[i] = r.Float32()
			}
			st := randF32(r, tState*tState*tVHeads, 0.1)
			compare(t, "gated_delta_net", 0.02, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
				return c.GatedDeltaNet(
					in(c.New4D(F32, tState, tKHeads, int64(n), 1), q),
					in(c.New4D(F32, tState, tKHeads, int64(n), 1), k),
					in(c.New4D(F32, tState, tVHeads, int64(n), 1), v),
					in(c.New4D(F32, 1, tVHeads, int64(n), 1), g),
					in(c.New4D(F32, 1, tVHeads, int64(n), 1), beta),
					in(c.New4D(F32, tState, tState, tVHeads, 1), st))
			})
		})
	}
	t.Run("rope_multi", func(t *testing.T) {
		a := randF32(r, tHeadDim*tHeads*rows, 1)
		pos := make([]int32, 4*rows)
		for i := range rows {
			for s := range 3 {
				pos[s*rows+i] = int32(1000 + i)
			}
		}
		rope := &Rope{Dims: 64, Sections: [4]int32{11, 11, 10, 0}, Mode: RopeIMRoPE, CtxOrig: 262144,
			FreqBase: 1e7, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
		compare(t, "rope_multi", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
			x := in(c.New3D(F32, tHeadDim, tHeads, rows), a)
			p := in(c.New1D(I32, 4*rows), pos)
			return c.RopeMulti(x, p, rope)
		})
	})
	for _, n := range []int{1, rows} {
		t.Run("flash_attn", func(t *testing.T) {
			const kv = 512
			q := randF32(r, tHeadDim*int(n)*tHeads, 1)
			k, v := randF16(r, tHeadDim*kv*tKVHeads, 1), randF16(r, tHeadDim*kv*tKVHeads, 1)
			mask := make([]uint16, kv*n) // causal over the last n of kv positions
			for i := range n {
				for j := range kv {
					if j > kv-n+i {
						mask[i*kv+j] = 0xfc00 // -inf
					}
				}
			}
			compare(t, "flash_attn", 0.02, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
				qt := in(c.New4D(F32, tHeadDim, int64(n), tHeads, 1), q)
				kt := in(c.New4D(F16, tHeadDim, kv, tKVHeads, 1), k)
				vt := in(c.New4D(F16, tHeadDim, kv, tKVHeads, 1), v)
				mt := in(c.New4D(F16, kv, int64(n), 1, 1), mask)
				return c.FlashAttn(qt, kt, vt, mt, 1/16.0)
			})
		})
	}
}

// LFM3-1.7B's shapes and the ops FrogNano's graphs do not have.
const (
	lHidden  = 2048
	lHeads   = 16
	lKVHeads = 4
	lHeadDim = 128
	lConvL   = 7
)

func TestOpsHexagonLFM3(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	for _, rows := range []int{1, 2, 5, 64} {
		pos := make([]int32, rows)
		for i := range pos {
			pos[i] = int32(300 + i)
		}
		for _, factors := range []bool{false, true} {
			t.Run("rope_ext", func(t *testing.T) {
				a := randF32(r, lHeadDim*lHeads*rows, 1)
				ff := make([]float32, lHeadDim/2)
				for i := range ff {
					ff[i] = 1
					if i >= lHeadDim/4 {
						ff[i] = 1e30
					}
				}
				rope := &Rope{Dims: lHeadDim, Mode: RopeNeoX, CtxOrig: 262144,
					FreqBase: 1e6, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
				compare(t, "rope_ext", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
					x := in(c.New3D(F32, lHeadDim, lHeads, int64(rows)), a)
					p := in(c.New1D(I32, int64(rows)), pos)
					var f Tensor
					if factors {
						f = in(c.New1D(F32, lHeadDim/2), ff)
					}
					return c.RopeExt(x, p, f, rope)
				})
			})
		}
		t.Run("gate", func(t *testing.T) {
			o, g := randF32(r, lHeadDim*lHeads*rows, 1), randF32(r, lHeads*rows, 1)
			compare(t, "gate", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
				x := in(c.New3D(F32, lHeadDim, lHeads, int64(rows)), o)
				s := c.Sigmoid(in(c.New2D(F32, lHeads, int64(rows)), g))
				return c.Mul(x, c.Reshape3D(s, 1, lHeads, int64(rows)))
			})
		})
		t.Run("short_conv", func(t *testing.T) {
			bcx, st := randF32(r, 3*lHidden*rows, 1), randF32(r, (lConvL-1)*lHidden, 1)
			k := randF32(r, lConvL*lHidden, 0.5)
			compare(t, "short_conv", 0.01, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
				n, h := int64(rows), int64(lHidden)
				x := in(c.New2D(F32, 3*h, n), bcx)
				states := in(c.New3D(F32, lConvL-1, h, 1), st)
				w := in(c.New2D(F32, lConvL, h), k)
				bg := c.View2D(x, h, n, x.Nb[1], 0)
				cg := c.View2D(x, h, n, x.Nb[1], 4*uintptr(h))
				xv := c.View2D(x, h, n, x.Nb[1], 8*uintptr(h))
				bx := c.Transpose(c.Reshape3D(c.Cont(c.Mul(bg, xv)), h, n, 1))
				conv := c.SSMConv(c.Concat(states, bx, 0), w)
				return c.Mul(cg, c.Reshape2D(conv, h, n))
			})
		})
		t.Run("flash_attn", func(t *testing.T) {
			const kv = 256
			q := randF32(r, lHeadDim*rows*lHeads, 1)
			k, v := randF16(r, lHeadDim*kv*lKVHeads, 1), randF16(r, lHeadDim*kv*lKVHeads, 1)
			mask := make([]uint16, kv*rows)
			for i := range rows {
				for j := range kv {
					if j > 100+i {
						mask[i*kv+j] = 0xfc00
					}
				}
			}
			compare(t, "flash_attn", 0.02, func(c *Ctx, in func(Tensor, any) Tensor) Tensor {
				qt := in(c.New3D(F32, lHeadDim, lHeads, int64(rows)), q)
				kt := in(c.New3D(F16, lHeadDim, lKVHeads, kv), k)
				vt := in(c.New3D(F16, lHeadDim, lKVHeads, kv), v)
				mt := in(c.New2D(F16, kv, int64(rows)), mask)
				return c.FlashAttn(c.Permute(qt, 0, 2, 1, 3), c.Permute(kt, 0, 2, 1, 3), c.Permute(vt, 0, 2, 1, 3), mt, 1/float32(math.Sqrt(lHeadDim)))
			})
		})
	}
}
