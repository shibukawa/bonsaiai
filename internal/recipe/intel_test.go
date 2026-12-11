package recipe

import (
	"strings"
	"testing"
)

// TestIntelConvert: the built-in recipes give Intel's NPU the values its conversions were made
// with in code (fp16 for the models of pictures and sound, Anima's fp16 both and 512 queries),
// the models like another through an anchor too; a model without one gives none.
func TestIntelConvert(t *testing.T) {
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []string{"DA3-SMALL", "DA3MONO-LARGE", "moge-2-vitl", "siglip2-large-patch16-256", "YuNet", "RTMDet-m", "RTMO-s",
		"EfficientSAM-S", "swift-f0", "basic-pitch", "PP-OCRv6-small"} {
		if got, err := f.IntelConvertOf(m).String(m, "format"); err != nil || got != "fp16" {
			t.Errorf("%s: intel.convert.format %q, %v; want fp16", m, got, err)
		}
	}
	for _, m := range []string{"Anima-Turbo", "Anima-Aesthetic"} {
		c := f.IntelConvertOf(m)
		text, _ := c.String(m, "text_format")
		dit, _ := c.String(m, "dit_format")
		q, _ := c.Int(m, "qchunk")
		if text != "fp16" || dit != "fp16" || q != 512 {
			t.Errorf("%s: intel.convert %v", m, c)
		}
		if _, ok := c["group"]; ok {
			t.Errorf("%s: a group in intel.convert (DefaultGroup's at each size)", m)
		}
	}
	if c := f.IntelConvertOf("FLUX.2-klein-4B"); len(c) != 0 { // no form for Intel's NPU
		t.Errorf("FLUX.2-klein-4B: intel.convert %v, want none", c)
	}
	if _, err := Parse("bad.yaml", []byte("version: 1\nmodels:\n  m:\n    intel:\n      convert: {format: [fp16, {x: 1}]}\n")); err == nil || !strings.Contains(err.Error(), "intel.convert") {
		t.Errorf("a convert of no values: %v", err)
	}
}
