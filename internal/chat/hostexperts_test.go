package chat

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/inkling2"
)

// A form of the experts other than the model's default has folders of its own, named for it:
// expertsForm leaves the default (and models of one form) "", formRepo puts the form before the
// revision, so that llm's localCheckpoint finds the pack of a derived checkpoint's folder.
func TestExpertsForm(t *testing.T) {
	ink, err := inkling2.LoadConfig("../llm/inkling2/testdata/inkling-2-mini.config.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		form, want string
	}{{"", ""}, {"q8", ""}, {"nvfp4", "nvfp4"}} {
		if got := expertsForm(ink, c.form); got != c.want {
			t.Errorf("expertsForm(inkling2, %q) = %q, want %q", c.form, got, c.want)
		}
	}
	for _, c := range []struct{ repo, form, want string }{
		{"thinkingmachines/Inkling-2-Mini", "", "thinkingmachines/Inkling-2-Mini"},
		{"thinkingmachines/Inkling-2-Mini", "nvfp4", "thinkingmachines/Inkling-2-Mini+nvfp4"},
		{"o/n@abc", "nvfp4", "o/n+nvfp4@abc"},
	} {
		if got := formRepo(c.repo, c.form); got != c.want {
			t.Errorf("formRepo(%q, %q) = %q, want %q", c.repo, c.form, got, c.want)
		}
	}
}
