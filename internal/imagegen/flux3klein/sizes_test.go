package flux3klein

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein/mil"
)

// models.yaml's eight Apple sizes make one export, whose DiT programs hold a function for each
// size's patches: 5 for ImageModes (the three pairs of a size and its transpose share one) and 10
// for a group of single blocks (those 5 by the two text lengths), against 8 and 16 a size each.
func TestAppleSizes(t *testing.T) {
	m, ok := chat.Lookup("flux-3-image-klein")
	if !ok {
		t.Fatal("flux-3-image-klein is not in models.yaml")
	}
	as, err := flux2klein.NPUAspects(m, "apple", "")
	if err != nil {
		t.Fatal(err)
	}
	sizes := aspect.SizesOf(as)
	if len(sizes) != 8 || sizes[0] != [2]int{1024, 1024} {
		t.Fatalf("sizes %v", sizes)
	}
	image, joint := map[string]bool{}, map[string]bool{}
	for _, sz := range sizes {
		if sz[0]%16 != 0 || sz[1]%16 != 0 {
			t.Errorf("%dx%d is no whole 16-pixel patches", sz[0], sz[1])
		}
		for _, r := range DefaultTextRows {
			c := mil.Dit{Width: sz[0], Height: sz[1], TextRows: r}
			image[mil.ImageKey(c)] = true
			joint[mil.JointKey(c)] = true
		}
	}
	if len(image) != 5 || len(joint) != 10 {
		t.Errorf("%d functions of ImageModes and %d of a group of single blocks, want 5 and 10", len(image), len(joint))
	}
	if n := ExportName(m.Name, ConvertOptions{Sizes: sizes, TextFormat: "lut8", DitFormat: "lut8"}); n != "flux-3-image-klein-"+aspect.Tag(sizes)+"-t80+160-lut8-lut8-v3.coreai" {
		t.Errorf("export name %s", n)
	}
}
