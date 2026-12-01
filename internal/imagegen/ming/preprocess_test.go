package ming

import (
	"encoding/binary"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
)

func readTestF32(t *testing.T, path string) []float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skip(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// The vision tower's patches and the reference's pixels against Ming's processor's
// (ref_ming_image.py cond --image writes them).
func TestPreprocessAgainstMing(t *testing.T) {
	f, err := os.Open("/tmp/ming-img-fox1024/image.png")
	if err != nil {
		t.Skip(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	want := readTestF32(t, "/tmp/ming-edit512/pixel_values.f32")
	gh, gw := VisionGrid(1024, 1024)
	v := mil.Vision{Patch: 14, Temporal: 2, Merge: 2, GH: gh, GW: gw}
	got := VisionPixels(img, v)
	if len(got) != len(want) {
		t.Fatalf("%dx%d patches: %d values, want %d", gh, gw, len(got), len(want))
	}
	rel := func(a, b []float32) (float64, float64) {
		var num, den, mx float64
		for i := range a {
			d := float64(a[i] - b[i])
			num += d * d
			den += float64(b[i]) * float64(b[i])
			mx = max(mx, math.Abs(d))
		}
		return math.Sqrt(num / den), mx
	}
	r, mx := rel(got, want)
	t.Logf("vision pixels: rel %.5f, max %.4f", r, mx)
	if r > 0.02 {
		t.Errorf("vision pixels differ: rel %.4f", r)
	}
	wantRef := readTestF32(t, "/tmp/ming-edit512/ref_pixels.f32")
	gotRef := RefPixels(img, 512, 512)
	r, mx = rel(gotRef, wantRef)
	t.Logf("reference pixels: rel %.5f, max %.4f", r, mx)
	if r > 0.02 {
		t.Errorf("reference pixels differ: rel %.4f", r)
	}
}
