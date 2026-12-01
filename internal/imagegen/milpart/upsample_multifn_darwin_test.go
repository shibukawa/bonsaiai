//go:build darwin

package milpart_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// TestUpsampleConvMultiFunction writes nearest 2x + 3 x 3 conv and its fused transposed
// convolution (milpart.UpsampleConv2D) as programs of a function per size (llm.WriteAIFunctions,
// as the image exports are: the weights once) and compares them on the Neural Engine, function by
// function. BONSAIAI_TEST_UPSAMPLE_VARIANTS=1 runs it.
func TestUpsampleConvMultiFunction(t *testing.T) {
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
	const c = 512
	sizes := [][2]int{{64, 64}, {32, 32}, {48, 80}}
	rng := rand.New(rand.NewSource(5))
	wt := make([]float32, c*c*9)
	for i := range wt {
		wt[i] = float32(rng.NormFloat64()) * float32(1/math.Sqrt(c*9))
	}
	bias := make([]float32, c)
	for i := range bias {
		bias[i] = float32(rng.NormFloat64()) * 0.1
	}
	write := func(fused bool) string {
		var fns []llm.AIFunction
		for _, s := range sizes {
			H, W := s[0], s[1]
			p := &milpart.Part{Name: "up", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", 1, c, H, W)
				if fused {
					g.Output(g.UpsampleConv2D(x, "up.conv", wt, bias, c))
					return
				}
				u := g.Op("upsample_nearest_neighbor", map[string]any{"x": x, "scale_factor_height": g.B.ScalarI32(2),
					"scale_factor_width": g.B.ScalarI32(2)}, 1, c, 2*H, 2*W)
				g.Output(g.Conv2D(u, "up.conv", wt, bias, c, 3, 1))
			}}
			fns = append(fns, llm.AIFunction{Name: fmt.Sprintf("s%dx%d", W, H), Model: p, Options: llm.Options{Backend: llm.BackendCoreAI, Format: "fp16"}})
		}
		path := filepath.Join(t.TempDir(), fmt.Sprintf("up-%v.aimodel", fused))
		if _, err := llm.WriteAIFunctions(path, nil, fns); err != nil {
			t.Fatal(err)
		}
		return path
	}
	run := func(path, fn string, in []uint16, n int) []float32 {
		g, err := dev.Compile(ctx, types.GraphSource{Path: path + "#" + fn})
		if err != nil {
			t.Fatal(err)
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
		f, err := req.Submit()
		if err == nil {
			err = f.Wait(ctx)
		}
		if err != nil {
			t.Fatal(err)
		}
		ys := make([]float32, n)
		for i := range ys {
			ys[i] = mlpackage.Float16Value(binary.LittleEndian.Uint16(out.Bytes()[2*i:]))
		}
		return ys
	}
	ref, fused := write(false), write(true)
	for _, s := range sizes {
		H, W := s[0], s[1]
		fn := fmt.Sprintf("s%dx%d", W, H)
		in := make([]uint16, c*H*W)
		for i := range in {
			in[i] = mlpackage.Float16Bits(float32(rng.NormFloat64() * 30))
		}
		a, b := run(ref, fn, in, c*4*H*W), run(fused, fn, in, c*4*H*W)
		var se, peak float64
		rows := make([]float64, 2*H)
		for i := range a {
			e := float64(b[i] - a[i])
			se += e * e
			peak = max(peak, math.Abs(float64(a[i])))
			rows[(i/(2*W))%(2*H)] += e * e
		}
		bad := 0
		for _, r := range rows {
			if math.Sqrt(r/float64(c*2*W)) > 0.05*peak {
				bad++
			}
		}
		t.Logf("%s: fused vs unfused %.1f dB, rows off %d/%d", fn, 10*math.Log10(peak*peak/(se/float64(len(a)))), bad, 2*H)
	}
}
