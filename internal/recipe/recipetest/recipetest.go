// Package recipetest helps the tests of a run's paths check that they read no recipe
// (docs/design/self-contained-exports.md: a run of pinned exports reads the exports alone).
package recipetest

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// NoReads runs f and fails t when f read the recipes (recipe.Get), what is told as what. The
// tests that use it do not run in parallel with others of their package that read them.
func NoReads(t testing.TB, what string, f func()) {
	t.Helper()
	before := recipe.Reads()
	f()
	if n := recipe.Reads() - before; n > 0 {
		t.Errorf("%s read the recipes %d times: a run of pinned exports reads none (BONSAIAI_DEV=norecipe tells where)", what, n)
	}
}
