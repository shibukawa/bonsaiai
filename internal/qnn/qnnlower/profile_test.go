//go:build arm64

package qnnlower_test

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestProfileProgram builds a program (BONSAIAI_TEST_QNN_PROGRAM, an .mlpackage) with a detailed
// profile, runs it and lists its events: the operations that take the time.
func TestProfileProgram(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_QNN_PROGRAM")
	if path == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAM not set")
	}
	b := backend(t)
	p, err := b.NewProfile(qnn.ProfileDetailed)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	qnnlower.FinalizeProfile = p
	m, err := qnnlower.OpenPackage(b, path)
	qnnlower.FinalizeProfile = nil
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.Run(); err != nil {
		t.Fatal(err)
	}
	q := p // the profile the graph was finalized with (BONSAIAI_TEST_QNN_PROFILE=new: another, basic)
	if os.Getenv("BONSAIAI_TEST_QNN_PROFILE") == "new" {
		if q, err = b.NewProfile(qnn.ProfileBasic); err != nil {
			t.Fatal(err)
		}
		defer q.Close()
	}
	if err := m.ExecuteProfiled(q); err != nil {
		t.Fatal(err)
	}
	evs, err := q.Events()
	if err != nil {
		t.Fatal(err)
	}
	var flat []qnn.ProfileEvent
	var walk func(es []qnn.ProfileEvent, depth int)
	walk = func(es []qnn.ProfileEvent, depth int) {
		for _, e := range es {
			if depth == 0 || len(e.SubEvents) == 0 && depth < 2 {
				t.Logf("%s%s: %d (unit %d, type %d), %d sub-events", strings.Repeat("  ", depth), e.Name, e.Value, e.Unit, e.Type, len(e.SubEvents))
			}
			if depth > 0 {
				flat = append(flat, e)
			}
			walk(e.SubEvents, depth+1)
		}
	}
	walk(evs, 0)
	// the operations by kind: the sum of their values (cycles or µs), the most first
	byKind := map[string]uint64{}
	count := map[string]int{}
	for _, e := range flat {
		k := e.Name
		if i := strings.LastIndex(k, "_"); i > 0 {
			k = k[:i]
		}
		byKind[k] += e.Value
		count[k]++
	}
	kinds := make([]string, 0, len(byKind))
	for k := range byKind {
		kinds = append(kinds, k)
	}
	slices.SortFunc(kinds, func(a, b string) int { return int(byKind[b]) - int(byKind[a]) })
	var total uint64
	for _, k := range kinds {
		total += byKind[k]
	}
	for i, k := range kinds {
		if i == 30 {
			break
		}
		t.Logf("%-40s %4d ops %12d (%.1f %%)", k, count[k], byKind[k], 100*float64(byKind[k])/float64(max(total, 1)))
	}
	_ = fmt.Sprint
}
