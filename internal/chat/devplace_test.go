package chat

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// Puts a derived checkpoint and a pack of experts in internal/lowbit's formats made by hand
// (bonsaiai-dev mxfp4, experts.WriteLowbitPack) in the cache DEV_PLACE_CACHE as the entries a
// prepare of the model takes as here: hard linked from where they are, each with its entry, so that a
// run converts only its programs (no copy of them into the sources written back to). For trying a
// model in development on a machine short of disk:
//
//	DEV_PLACE_CACHE=DIR DEV_PLACE_MODEL=NAME DEV_PLACE_DERIVED=DIR DEV_PLACE_LOWBIT=NAME=DIR \
//	    go test -run TestDevPlace -v ./internal/chat/
func TestDevPlace(t *testing.T) {
	name, root := os.Getenv("DEV_PLACE_MODEL"), os.Getenv("DEV_PLACE_CACHE")
	if name == "" || root == "" {
		t.Skip("DEV_PLACE_CACHE and DEV_PLACE_MODEL are not set")
	}
	cache.SetRoot(root) // (TestMain gives the tests a cache of their own)
	defer cache.SetRoot("")
	ctx := context.Background()
	m := modelNamed(name)
	repo := m.Source()
	// the files hard linked (the same disk: nothing copied), which the entry lists as files
	link := func(from, to string) {
		if err := os.MkdirAll(to, 0o755); err != nil {
			t.Fatal(err)
		}
		ents, err := os.ReadDir(from)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range ents {
			if !e.Type().IsRegular() || e.Name() == shared.EntryFile {
				continue
			}
			dst := filepath.Join(to, e.Name())
			os.Remove(dst)
			if err := os.Link(filepath.Join(from, e.Name()), dst); err != nil {
				t.Fatal(err)
			}
		}
	}
	if d := os.Getenv("DEV_PLACE_DERIVED"); d != "" {
		_, model, err := llm.LoadConfig(filepath.Join(d, "config.json"), "")
		if err != nil {
			t.Fatal(err)
		}
		hd, ok := model.(llm.HostDerived)
		if !ok {
			t.Fatalf("%s is not derived", name)
		}
		out := DerivedDir(repo)
		link(d, out)
		p := sharedPlace(DerivedKind, derivedKey(ctx, hd, m, repo), out)
		if _, err := shared.Describe(out, p.entry); err != nil {
			t.Fatal(err)
		}
		t.Logf("derived: %s (%s)", out, p.entry.Key)
	}
	if v := os.Getenv("DEV_PLACE_LOWBIT"); v != "" {
		plan, dir, _ := strings.Cut(v, "=")
		s := Setup{Name: name, Repo: repo, Experts: plan}
		text, err := lowbitPlan(s)
		if err != nil {
			t.Fatal(err)
		}
		out := LowbitDir(repo, plan)
		link(dir, out)
		p := sharedPlace(LowbitKind, lowbitRecipe(ctx, m, repo, text), out)
		if _, err := shared.Describe(out, p.entry); err != nil {
			t.Fatal(err)
		}
		t.Logf("experts %s: %s (%s)", plan, out, p.entry.Key)
	}
}
