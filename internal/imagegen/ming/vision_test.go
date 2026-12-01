package ming

import (
	"context"
	"encoding/binary"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func readI32(t *testing.T, path string) []int32 {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// TestEditInputs checks an edit's text encoder inputs against Ming's own (its processor and
// get_t_scale_rope_index on a 1024 x 1024 reference and "Change the background color to light
// blue."): BONSAIAI_TEST_MING_VIT holds them (pixel_values.f32, ids.i32, pos.i32: 3 x tokens) and
// ref.png, BONSAIAI_TEST_MING_DIR Ming's mllm/.
func TestEditInputs(t *testing.T) {
	vd, md := os.Getenv("BONSAIAI_TEST_MING_VIT"), os.Getenv("BONSAIAI_TEST_MING_DIR")
	if vd == "" || md == "" {
		t.Skip("BONSAIAI_TEST_MING_VIT or BONSAIAI_TEST_MING_DIR not set")
	}
	c := vitConfig{GH: 48, GW: 48, Hidden: 1280, Heads: 16, HeadDim: 80, Depth: 32, Group: 8, PatchIn: 1176, Text: 2048, Theta: 10000}
	f, err := os.Open(filepath.Join(vd, "ref.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	want, err := readF32(filepath.Join(vd, "pixel_values.f32"))
	if err != nil {
		t.Fatal(err)
	}
	got := vitPatches(img, c)
	if len(got) != len(want) {
		t.Fatalf("%d patch values, want %d", len(got), len(want))
	}
	var worst float64
	var big int
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		worst = max(worst, d)
		if d > 0.02 { // a level of 8 bits over CLIP's std is ~0.015
			big++
		}
	}
	t.Logf("patches: max difference %.4f, %d of %d past 0.02", worst, big, len(got))
	if big > 0 {
		t.Errorf("patches: %d of %d values differ by more than 0.02", big, len(got))
	}
	tok, err := tokenizer.Load(filepath.Join(md, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	p := &Pipeline{tok: tok}
	v := &Vision{GH: 24, GW: 24}
	ids, first := p.EditTokens("Change the background color to light blue.", v)
	wantIDs := readI32(t, filepath.Join(vd, "ids.i32"))
	if !slices.Equal(ids, wantIDs) {
		t.Fatalf("ids\n got %v\nwant %v", ids, wantIDs)
	}
	pos := readI32(t, filepath.Join(vd, "pos.i32"))
	n := len(ids)
	for i, ps := range ropePositions(n, first, v) {
		for a := 0; a < 3; a++ {
			if int32(ps[a]) != pos[a*n+i] {
				t.Fatalf("token %d axis %d: position %d, want %d", i, a, ps[a], pos[a*n+i])
			}
		}
	}
}

// TestRopeRowsText: a text row's RoPE row is iron.lm's table's (one position on the three axes).
func TestRopeRowsText(t *testing.T) {
	r := ropeRows([][3]int{{7, 7, 7}})
	for f := 0; f < ropeWidth/2; f++ {
		inv := float32(1 / math.Pow(ropeTheta, float64(float32(2*f)/float32(ropeWidth))))
		a := float64(float32(7) * inv)
		if r[2*f] != float32(math.Cos(a)) || r[2*f+1] != float32(math.Sin(a)) {
			t.Fatalf("frequency %d: %v %v", f, r[2*f], r[2*f+1])
		}
	}
}

func TestVitWindows(t *testing.T) {
	c := vitConfig{GH: 16, GW: 24}
	w := vitWindows(c)
	s := slices.Clone(w)
	slices.Sort(s)
	for i := range s {
		if s[i] != i {
			t.Fatalf("windows are no permutation: %v", w)
		}
	}
	if w[0] != 0 || w[1] != 1 || w[4] != 12 || w[16] != 4 { // 12 units a row: window 1 starts at column 4
		t.Fatalf("windows %v", w[:20])
	}
}

// TestSeeImageNPU runs the vision tower of an export (BONSAIAI_TEST_MING_EXPORT, on AMD's NPU) over
// BONSAIAI_TEST_MING_VIT's ref.png against Ming's image tokens (embeds.f32: its own code in float32,
// whose bf16 run is itself 0.987 on average).
func TestSeeImageNPU(t *testing.T) {
	ed, vd := os.Getenv("BONSAIAI_TEST_MING_EXPORT"), os.Getenv("BONSAIAI_TEST_MING_VIT")
	if ed == "" || vd == "" {
		t.Skip("BONSAIAI_TEST_MING_EXPORT or BONSAIAI_TEST_MING_VIT not set")
	}
	ctx := context.Background()
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	f, err := os.Open(filepath.Join(vd, "ref.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	p := &Pipeline{dev: dev, dir: ed, parts: map[string]string{"vision": VisionDir}}
	t0 := time.Now()
	v, err := p.SeeImage(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("vision tower in %.2f s", time.Since(t0).Seconds())
	want, err := readF32(filepath.Join(vd, "embeds.f32"))
	if err != nil {
		t.Fatal(err)
	}
	if v.GH != 24 || v.GW != 24 || len(v.rows) != len(want) {
		t.Fatalf("%d x %d units, %d values; want 24 x 24, %d", v.GH, v.GW, len(v.rows), len(want))
	}
	const D = 2048
	var sum, worst float64 = 0, 1
	low := 0
	for u := 0; u < len(want)/D; u++ {
		var d float64
		for i := 0; i < D; i++ {
			d += float64(v.rows[u*D+i]) * float64(want[u*D+i])
		}
		sum += d
		worst = min(worst, d)
		if d < 0.8 {
			low++
		}
	}
	mean := sum / float64(len(want)/D)
	t.Logf("cosine: mean %.4f, worst %.3f, %d tokens below 0.8", mean, worst, low)
	if mean < 0.98 || low > 12 {
		t.Errorf("image tokens: mean cosine %.4f, %d below 0.8", mean, low)
	}
}

// TestEncodeEditNPU runs an edit's text encoding on AMD's NPU (BONSAIAI_TEST_MING_EXPORT: its
// vision/ and text/) of BONSAIAI_TEST_MING_VIT's ref.png and "Change the background color to light
// blue." against Ming's hidden states 5, 12 and 20 (BONSAIAI_TEST_MING_HID: hid_edit's hid.f32 and
// ids.i32), the image's rows and the text's apart.
func TestEncodeEditNPU(t *testing.T) {
	ed, vd, hd := os.Getenv("BONSAIAI_TEST_MING_EXPORT"), os.Getenv("BONSAIAI_TEST_MING_VIT"), os.Getenv("BONSAIAI_TEST_MING_HID")
	if ed == "" || vd == "" || hd == "" {
		t.Skip("BONSAIAI_TEST_MING_EXPORT, BONSAIAI_TEST_MING_VIT or BONSAIAI_TEST_MING_HID not set")
	}
	ctx := context.Background()
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	f, err := os.Open(filepath.Join(vd, "ref.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(ed, TextDir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	p := &Pipeline{dev: dev, dir: ed, tok: tok, parts: map[string]string{"vision": VisionDir},
		c: Config{CaptionSlot: 1024, Connector: 256, VlmDim: 3 * 2048}, Logf: t.Logf, textLogf: func(string, ...any) {}}
	v, err := p.SeeImage(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	const prompt = "Change the background color to light blue."
	ids, first := p.EditTokens(prompt, v)
	if want := readI32(t, filepath.Join(hd, "ids.i32")); !slices.Equal(ids, want) {
		t.Fatalf("ids\n got %v\nwant %v", ids, want)
	}
	cond, err := p.EncodeEdit(ctx, prompt, v)
	if err != nil {
		t.Fatal(err)
	}
	want, err := readF32(filepath.Join(hd, "hid.f32"))
	if err != nil {
		t.Fatal(err)
	}
	if len(cond.hidden) != len(want) {
		t.Fatalf("%d hidden values, want %d", len(cond.hidden), len(want))
	}
	const E = 2048
	n := v.GH * v.GW
	for j, layer := range HiddenLayers {
		for _, part := range []struct {
			name   string
			lo, hi int
		}{{"before the image", 0, first}, {"of the image", first, first + n}, {"after the image", first + n, len(ids)}} {
			var sum, worst float64 = 0, 1
			for r := part.lo; r < part.hi; r++ {
				a := cond.hidden[r*3*E+j*E : r*3*E+(j+1)*E]
				b := want[r*3*E+j*E : r*3*E+(j+1)*E]
				var ab, aa, bb float64
				for i := range a {
					ab += float64(a[i]) * float64(b[i])
					aa += float64(a[i]) * float64(a[i])
					bb += float64(b[i]) * float64(b[i])
				}
				c := ab / math.Sqrt(aa*bb+1e-30)
				sum += c
				worst = min(worst, c)
			}
			t.Logf("hidden state %d, %s (%d rows): cosine mean %.4f, worst %.3f", layer, part.name, part.hi-part.lo,
				sum/float64(part.hi-part.lo), worst)
		}
	}
}
