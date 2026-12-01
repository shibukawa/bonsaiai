package ai

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/daemon"
)

func TestBonsaiaidSourcesHint(t *testing.T) {
	base := fmt.Errorf("ai: preparing depth (DA3-BASE): %w", &NotInSourcesError{What: "504x504", Err: errors.New("504x504 is neither here nor in the sources")})
	if !errors.Is(base, ErrNotInSources) {
		t.Fatal("a NotInSourcesError is not ErrNotInSources")
	}
	builder := &daemon.Client{Server: daemon.Hello{Settings: map[string]string{"BONSAIAI_MODEL_SOURCE": "file:///nas?writeback=true"}}}
	none := &daemon.Client{Server: daemon.Hello{Files: []string{"/home/u/.config/bonsaiai/.env"}}}

	t.Setenv("BONSAIAI_MODEL_SOURCE", "file:///nas?writeback=true")
	err := bonsaiaidSourcesHint(base, none)
	if !errors.Is(err, ErrNotInSources) || !strings.Contains(err.Error(), "bonsaiai config add model-source") || !strings.Contains(err.Error(), "/home/u/.config/bonsaiai/.env") {
		t.Fatalf("no hint for a shell-only source written back to: %v", err)
	}
	for name, c := range map[string]*daemon.Client{"bonsaiaid a builder": builder, "here": nil} {
		if got := bonsaiaidSourcesHint(base, c); got != base {
			t.Errorf("%s: %v", name, got)
		}
	}
	other := errors.New("other")
	if got := bonsaiaidSourcesHint(other, none); got != other {
		t.Errorf("another error: %v", got)
	}
	t.Setenv("BONSAIAI_MODEL_SOURCE", "file:///nas")
	if got := bonsaiaidSourcesHint(base, none); got != base {
		t.Errorf("no source written back to here either: %v", got)
	}
}
