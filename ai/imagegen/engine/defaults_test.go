package engine

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
)

// TestAnimaDefaultsOfModels draws each Anima model of models.yaml as its settings say: Turbo
// distilled (8 Euler steps, no guidance, 1.5 with a negative prompt), Aesthetic with the guidance.
func TestAnimaDefaultsOfModels(t *testing.T) {
	for name, want := range map[string]anima.Defaults{
		"Anima-Turbo":     {Steps: 8, Guidance: 1, Sampling: anima.Sampling{Solver: "euler"}, NegativeGuidance: 1.5},
		"Anima-Aesthetic": {Steps: 25, Guidance: 4, Sampling: anima.Sampling{Solver: "dpm2m", CFGMin: 0.6, CFGMax: 1}},
	} {
		m, ok := chat.Lookup(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		d, err := animaDefaults(m)
		if err != nil || d != want {
			t.Errorf("%s: %+v, %v; want %+v", name, d, err, want)
		}
	}
}

// TestAnimaDefaults takes what the settings give and anima.BaseDefaults for the rest, and refuses
// values that are none of the setting's.
func TestAnimaDefaults(t *testing.T) {
	d, err := animaDefaults(chat.Model{Name: "x"})
	if err != nil || d != anima.BaseDefaults {
		t.Errorf("no settings: %+v, %v; want BaseDefaults", d, err)
	}
	// a file named turbo says nothing: no settings draw as a guided model
	if d, err := animaDefaults(chat.Model{Name: "x", File: "anima-turbo-v9.safetensors"}); err != nil || d != anima.BaseDefaults {
		t.Errorf("no settings (a turbo file): %+v, %v; want BaseDefaults", d, err)
	}
	d, err = animaDefaults(chat.Model{Name: "x", Settings: map[string]string{"steps": "12", "cfg-sigmas": "none"}})
	if err != nil || d.Steps != 12 || d.Guidance != 4 || d.Sampling.CFGMax != 0 || d.Sampling.Solver != "dpm2m" {
		t.Errorf("steps 12, cfg-sigmas none: %+v, %v", d, err)
	}
	for _, s := range []map[string]string{
		{"steps": "0"}, {"steps": "eight"}, {"guidance": "0.5"}, {"sampler": "ddim"},
		{"cfg-sigmas": "1,0.6"}, {"cfg-sigmas": "0.6"}, {"negative-guidance": "x"},
	} {
		if _, err := animaDefaults(chat.Model{Name: "x", Settings: s}); err == nil {
			t.Errorf("%v: no error", s)
		}
	}
}

// TestCheckpointModel finds the model of an export's checkpoint by its file, so that an export of
// Anima-Aesthetic run by its directory (like Anima-Turbo) draws as Aesthetic; an export of a file
// no model has, or of none written (older exports), draws as the model it runs as.
func TestCheckpointModel(t *testing.T) {
	turbo, _ := chat.Lookup("Anima-Turbo")
	aesthetic, _ := chat.Lookup("Anima-Aesthetic")
	for ck, want := range map[string]string{
		"":             "Anima-Turbo",
		turbo.File:     "Anima-Turbo",
		aesthetic.File: "Anima-Aesthetic",
		// a name with turbo in it says nothing: no model has the file
		"my-turbo-merge.safetensors": "Anima-Turbo",
	} {
		if got := checkpointModel(turbo, ck).Name; got != want {
			t.Errorf("%q: %s, want %s", ck, got, want)
		}
	}
}
