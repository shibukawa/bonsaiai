package ming

import (
	"math"
	"testing"
)

// Ming's pipeline at 512 x 512 (1024 patches, 12 steps), as diffusers' scheduler gave them
// (tools/ref/ref_ming_image.py's sigmas.json).
func TestSigmas(t *testing.T) {
	want := []float64{1.0, 0.9494339227676392, 0.8941714763641357, 0.8335264921188354, 0.7666723132133484, 0.6926040053367615,
		0.6100870966911316, 0.5175887942314148, 0.413181334733963, 0.29440659284591675, 0.1580798178911209, 0, 0}
	got := Sigmas(12, 1024)
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-6 {
			t.Errorf("sigma %d = %.8f, want %.8f", i, got[i], want[i])
		}
	}
}
