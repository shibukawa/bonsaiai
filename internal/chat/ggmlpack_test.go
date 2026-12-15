package chat

import "testing"

// A recipe's memory keeps a machine of less on QNN's packages: FLUX.2 klein runs on ggml's
// graphs from 32 GB, a model without one on every machine.
func TestGGMLRecipeMemory(t *testing.T) {
	flux, ok := Lookup("FLUX.2-klein-4B")
	if !ok {
		t.Skip("no FLUX.2-klein-4B in the definitions")
	}
	esam, _ := Lookup("EfficientSAM-Ti")
	for _, c := range []struct {
		memory     string
		flux, esam bool
	}{{"16", false, true}, {"32", true, true}, {"64", true, true}} {
		t.Setenv(MemoryEnv, c.memory)
		if got := GGMLRecipeOf(flux) != nil; got != c.flux {
			t.Errorf("%s GB: FLUX.2 klein on ggml %v, want %v", c.memory, got, c.flux)
		}
		if got := GGMLRecipeOf(esam) != nil; got != c.esam {
			t.Errorf("%s GB: EfficientSAM on ggml %v, want %v", c.memory, got, c.esam)
		}
	}
}
