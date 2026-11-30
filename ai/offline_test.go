package ai

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/shibukawa/hwnpu/internal/daemon"
)

func TestHwnpudSourcesHint(t *testing.T) {
	base := fmt.Errorf("ai: preparing depth (DA3-BASE): %w", &NotInSourcesError{What: "504x504", Err: errors.New("504x504 is neither here nor in the sources")})
	if !errors.Is(base, ErrNotInSources) {
		t.Fatal("a NotInSourcesError is not ErrNotInSources")
	}
	builder := &daemon.Client{Server: daemon.Hello{Settings: map[string]string{"HWNPU_MODEL_SOURCE": "file:///nas?writeback=true"}}}
	none := &daemon.Client{Server: daemon.Hello{Files: []string{"/home/u/.config/hwnpu/.env"}}}

	t.Setenv("HWNPU_MODEL_SOURCE", "file:///nas?writeback=true")
	err := hwnpudSourcesHint(base, none)
	if !errors.Is(err, ErrNotInSources) || !strings.Contains(err.Error(), "hwnpu config add model-source") || !strings.Contains(err.Error(), "/home/u/.config/hwnpu/.env") {
		t.Fatalf("no hint for a shell-only source written back to: %v", err)
	}
	for name, c := range map[string]*daemon.Client{"hwnpud a builder": builder, "here": nil} {
		if got := hwnpudSourcesHint(base, c); got != base {
			t.Errorf("%s: %v", name, got)
		}
	}
	other := errors.New("other")
	if got := hwnpudSourcesHint(other, none); got != other {
		t.Errorf("another error: %v", got)
	}
	t.Setenv("HWNPU_MODEL_SOURCE", "file:///nas")
	if got := hwnpudSourcesHint(base, none); got != base {
		t.Errorf("no source written back to here either: %v", got)
	}
}
