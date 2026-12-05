package engine

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/vision/depth"
	"github.com/shibukawa/bonsaiai/internal/vision/moge"
	"github.com/shibukawa/bonsaiai/internal/vision/ocr"
)

// TestOCRProgramNames: the programs PP-OCR's PreparePrograms makes, named as its Reader names
// them: the detector's at each size, the recognizer's at each width with its batch.
func TestOCRProgramNames(t *testing.T) {
	names, shapes := ocr.Shapes()
	if len(names) != len(ocr.Sizes)+len(ocr.Widths) {
		t.Fatalf("%d programs", len(names))
	}
	if got := ocr.ProgramName(names[0], "fp16", shapes[0]); got != fmt.Sprintf("det-r%d-fp16-%dx%d", ocr.Revision, ocr.Sizes[0][0], ocr.Sizes[0][1]) {
		t.Errorf("the first detector: %s", got)
	}
	// 320 columns: 16 lines fit 5120, at most 8 a call; 2560: 2
	if got := ocr.ProgramName("rec", "fp16", []int{8, 3, ocr.Height, 320}); got != fmt.Sprintf("rec-r%d-fp16-8x320x%d", ocr.Revision, ocr.Height) {
		t.Errorf("a recognizer: %s", got)
	}
	if got := ocr.ProgramName("rec", "fp16", []int{1, 3, ocr.Height, 5120}); got != fmt.Sprintf("rec-r%d-fp16-5120x%d", ocr.Revision, ocr.Height) {
		t.Errorf("a recognizer of one line: %s", got)
	}
	for i, n := range names {
		if n == "rec" && shapes[i][0] != max(1, min(ocr.Batch, ocr.Columns/shapes[i][3])) {
			t.Errorf("rec %v: batch %d", shapes[i], shapes[i][0])
		}
	}
	if got := ocrRepoDir("/m", "PaddlePaddle/PP-OCRv5_server_det@abc"); got != filepath.Join("/m", "PP-OCRv5_server_det") {
		t.Errorf("repository's directory %s", got)
	}
}

// TestDepthExportNames: depth.Prepare's and moge.Prepare's export, by the program format.
func TestDepthExportNames(t *testing.T) {
	if got := depthExport("DA3-BASE", false, llm.BackendCoreAI); got != filepath.Join(chat.ModelsDir(), "DA3-BASE", fmt.Sprintf("da3-base-v%d.coreai", depth.ExportVersion)) {
		t.Errorf("DA3: %s", got)
	}
	if got := depthExport("moge-2-vits", true, llm.BackendCoreML); got != filepath.Join(chat.ModelsDir(), "moge-2-vits", fmt.Sprintf("moge-2-vits-v%d.coreml", moge.ExportVersion)) {
		t.Errorf("MoGe-2: %s", got)
	}
	if len(depthSizes(false)) != len(depth.Sizes) || len(depthSizes(true)) != len(moge.Aspects) {
		t.Errorf("sizes %d, %d", len(depthSizes(false)), len(depthSizes(true)))
	}
}

// TestPartsDepthHere: DA3's sizes made here are its parts, each size's programs by their size,
// with config.json, which Prepare reads whatever the sizes.
func TestPartsDepthHere(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	m := chat.Model{Name: "DA3-TEST", Repo: "owner/da3-test", Family: "depth"}
	out := depthExport(m.Name, false, llm.BackendCoreAI)
	write := func(p string, n int) {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, sz := range depth.Sizes {
		d := filepath.Join(out, fmt.Sprintf("%dx%d", sz[0], sz[1]))
		write(filepath.Join(d, "vit.aimodel", "main.mlirb"), 100)
		write(filepath.Join(d, "head.aimodel", "main.mlirb"), 10)
		write(filepath.Join(d, "model.json"), 1)
		write(d+".done", 0)
	}
	write(filepath.Join(chat.RepoDir(m.Repo), "config.json"), 5)
	e := airole.PrepareEnv{Ctx: context.Background(), Model: m, Base: m, NPU: airole.NPU{Vendor: "apple", Format: llm.BackendCoreAI}}
	parts, err := partsDepth(e)
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 3*len(depth.Sizes)+1 {
		t.Fatalf("%d parts: %+v", len(parts), parts)
	}
	compile := 0
	for _, pt := range parts {
		if !pt.Here {
			t.Errorf("%s is not here", pt.Name)
		}
		if pt.Compile {
			compile++
			if !strings.HasSuffix(pt.Name, "/vit.aimodel") && !strings.HasSuffix(pt.Name, "/head.aimodel") {
				t.Errorf("a program %s", pt.Name)
			}
		}
	}
	if compile != 2*len(depth.Sizes) || parts[len(parts)-1].Name != "config.json" || !parts[len(parts)-1].Input {
		t.Errorf("%d programs, the last part %+v", compile, parts[len(parts)-1])
	}
}
