package cohereasr

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// Features gives CohereAsrFeatureExtractor's frames with its dither off (testdata/mel.json, from
// tools/ref/cohere_mel_golden.py): a 0.4 second chirp with noise, 128 mel bins.
func TestFeaturesMatchTransformers(t *testing.T) {
	raw, err := os.ReadFile("testdata/mel.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Samples []float32   `json:"samples"`
		Frames  [][]float64 `json:"frames"`
		Valid   int         `json:"valid"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	const mels = 128
	got, valid := Features(g.Samples, mels)
	if valid != g.Valid || len(got) != len(g.Frames)*mels {
		t.Fatalf("%d frames of which %d the clip's, want %d of %d", len(got)/mels, valid, len(g.Frames), g.Valid)
	}
	worst := 0.0
	for f, row := range g.Frames {
		for m, want := range row {
			worst = math.Max(worst, math.Abs(float64(got[f*mels+m])-want))
		}
	}
	if worst > 1e-3 {
		t.Errorf("largest difference %g", worst)
	}
	t.Logf("largest difference %.2g", worst)
}
