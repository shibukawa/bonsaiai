package engine

import (
	"context"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	isp "github.com/shibukawa/bonsaiai/internal/speech"
	"github.com/shibukawa/bonsaiai/internal/supertonic"
	"github.com/shibukawa/bonsaiai/internal/transcribe"
)

// TestSpeechProgramNames: the programs the parts look for are named as the Prepares name them.
func TestSpeechProgramNames(t *testing.T) {
	if got := filepath.Base(whisperExport(context.Background(), transcribe.Setup{Dir: "/m"}, 448)); got != "whisper-r0.0.0-lut8-c448.coreai" {
		t.Errorf("whisper export %s", got)
	}
	if got := filepath.Base(whisperExport(context.Background(), transcribe.Setup{Dir: "/m", Format: "fp16"}, 448)); !strings.HasPrefix(got, "whisper-r") || !strings.HasSuffix(got, "-fp16-c448.coreai") {
		t.Errorf("whisper export %s", got)
	}
	pk := whisperPackages("/m", "", 448)
	if len(pk) != 3 || !strings.HasSuffix(pk[2], "-c448-q1.mlpackage") || strings.Contains(pk[0], "-c448") {
		t.Errorf("whisper packages %v", pk)
	}
	// the recipe's, as the code had them before (2026-12-03)
	pp, err := isp.ProgramsOf("LFM3-Audio-2B-TTS", "", "coreai", 0)
	if err != nil || pp.Cache != 2048 || !slices.Equal(pp.Seqs, []int{1, 64}) {
		t.Fatalf("ProgramsOf %+v %v", pp, err)
	}
	text, depth, codec := speakPrograms("/m", "lut8", "-r2", pp, "coreai")
	if len(text) != 1 || filepath.Base(text[0]) != "tts-lfm3-r2-lut8-c2048-q1-q64.coreai" || !strings.HasSuffix(depth, "-fp16.coreai") || !strings.HasSuffix(codec, "-fp16-f64.coreai") {
		t.Errorf("Core AI %v %s %s", text, depth, codec)
	}
	text, _, codec = speakPrograms("/m", "lut8", "", pp, "")
	if len(text) != 2 || filepath.Base(text[1]) != "tts-lfm3-lut8-c2048-q64.mlpackage" || !strings.HasSuffix(codec, "-fp16-f64.mlpackage") {
		t.Errorf("Core ML %v %s", text, codec)
	}
	names := supertonic.ProgramNames("fp16")
	if len(names) != 4*len(supertonic.Sizes) || !slices.Contains(names, "supertonic3-r4-duration-t64-fp16") ||
		!slices.Contains(names, "supertonic3-r4-estimator-t64-l32-fp16") || !slices.Contains(names, "supertonic3-r4-vocoder-l32-fp16") {
		t.Errorf("supertonic programs %v", names)
	}
	if fs := supertonic.Files(); len(fs) != 6+len(supertonic.Voices) || fs[0] != "onnx/duration_predictor.onnx" {
		t.Errorf("supertonic files %v", fs)
	}
}
