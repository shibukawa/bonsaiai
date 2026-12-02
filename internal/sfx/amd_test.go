package sfx

import (
	"slices"
	"testing"
)

// The text encoder's format is the recipe's unless the definitions' settings ask for one
// (text-format, in the Core AI conversion's names).
func TestWithText(t *testing.T) {
	args := []string{"/r", "{out}", "--text", "bf16"}
	for _, c := range []struct {
		text string
		want []string
	}{
		{"", args},
		{"lut8", []string{"/r", "{out}", "--text", "q8"}},
		{"int8", []string{"/r", "{out}", "--text", "q8"}},
		{"fp16", args},
	} {
		if got := withText(args, c.text); !slices.Equal(got, c.want) {
			t.Errorf("%q: %v, want %v", c.text, got, c.want)
		}
	}
	if got := withText([]string{"/r"}, "lut8"); !slices.Equal(got, []string{"/r", "--text", "q8"}) {
		t.Errorf("no --text: %v", got)
	}
	if withText(args, "lut8"); args[3] != "bf16" {
		t.Error("the recipe's args changed")
	}
}
