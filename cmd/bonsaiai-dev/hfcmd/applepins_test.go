package hfcmd

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// The Apple and Core ML rows of a model whose exports models.yaml pins by their slots go with
// the pinned entries the layers hold (its recipe's place is v0-HASH, what a Mac makes beside
// them: looked for by the recipe, none went, 2026-12-04), and say which pinned one is missing.
func TestPinnedAppleRows(t *testing.T) {
	ctx := context.Background()
	share := t.TempDir()
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	t.Setenv(shared.SourceEnv, "file://"+filepath.ToSlash(share))
	t.Setenv(chat.ModelsEnv, "")
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv(shared.HubEnv, "false") // the source only: not what models.yaml pins on Hugging Face
	// the sources are taken from the environment as the definitions load
	if err := chat.LoadModels(nil, true, nil); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { chat.LoadModels(nil, false, nil) })
	m, ok := chat.Lookup("YuNet")
	if !ok || len(m.Pins[cache.CoreAITarget]) == 0 || len(m.Pins[cache.CoreMLTarget]) == 0 {
		t.Skip("YuNet's Core AI exports and Core ML packages are not pinned")
	}
	// one export of each target in the source, at its pinned folder, its pin made for these bytes
	put := func(target, export string) {
		t.Helper()
		pin := m.Pins[target][export]
		rel := chat.PinnedPath(m.Name, target, export, pin)
		dir := filepath.Join(share, filepath.FromSlash(rel))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "model.bin"), []byte(export), 0o644); err != nil {
			t.Fatal(err)
		}
		kind := chat.CoreAIKind
		if target == cache.CoreMLTarget {
			kind = chat.CoreMLKind
		}
		e, err := shared.Describe(dir, shared.Entry{Kind: kind, Scope: shared.ScopePortable, Model: m.Name, Target: target, Version: m.Targets[target], Path: rel})
		if err != nil {
			t.Fatal(err)
		}
		pin.Digest = e.Digest()
		pins := maps.Clone(m.Pins[target])
		pins[export] = pin
		m.Pins = maps.Clone(m.Pins)
		m.Pins[target] = pins
	}
	put1 := map[string]string{}
	for _, target := range []string{cache.CoreAITarget, cache.CoreMLTarget} {
		put1[target] = slices.Sorted(maps.Keys(m.Pins[target]))[0]
		put(target, put1[target])
	}
	for _, r := range rows(ctx, shared.Sources(), -1, m, false) {
		target := map[string]string{groupApple: cache.CoreAITarget, groupCoreML: cache.CoreMLTarget}[r.group]
		if target == "" {
			continue
		}
		var got []string
		for _, f := range r.entries {
			if f.got.Target == target {
				got = append(got, f.from)
			}
		}
		want := chat.PinnedPath(m.Name, target, put1[target], m.Pins[target][put1[target]])
		if len(got) != 1 || got[0] != want {
			t.Errorf("%s row: entries %v, want [%s] (why %q)", r.group, got, want, r.why)
		}
		// the other pinned ones are in no layer: told by name
		if missing := len(m.Pins[target]) - 1; len(r.why) < missing {
			t.Errorf("%s row: why %q, want the %d pinned ones missing", r.group, r.why, missing)
		}
	}
}
