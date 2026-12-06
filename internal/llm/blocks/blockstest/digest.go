// Package blockstest has the test helpers the architectures built on blocks share: a digest of a
// built program and its weights, kept per option set in a golden file, so that a refactoring which
// must not change what the build writes is checked byte for byte (go test -run TestBuildDigests;
// -update-digests writes the file after a change meant to change the programs).
//
// Not under internal/llm/blocks's apple.code (model-recipes.yaml lists the directory's own files).
package blockstest

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

var update = flag.Bool("update-digests", false, "write the golden build digests")

// Digest runs build into a fresh builder and weight file and returns a digest of the program, the
// weight file and the input and output descriptions in order.
func Digest(t *testing.T, build func(b *mlpackage.Builder) (ins, outs []mlpackage.Feature, err error)) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err := build(b)
	if err != nil {
		t.Fatal(err)
	}
	var vars []*mlpackage.Var
	for _, o := range outs {
		vars = append(vars, &mlpackage.Var{Name: o.Name})
	}
	prog := b.Finish(vars...)
	if err := blobs.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := proto.MarshalOptions{Deterministic: true}.Marshal(prog)
	if err != nil {
		t.Fatal(err)
	}
	bin, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	for _, f := range append(slices.Clone(ins), outs...) {
		fmt.Fprintf(h, "%s %v %v\n", f.Name, f.DType, f.Shape)
	}
	pr, wb := sha256.Sum256(raw), sha256.Sum256(bin)
	return fmt.Sprintf("%x %x %x", pr[:8], wb[:8], h.Sum(nil)[:8])
}

// Golden compares got, digests by case name, with the golden file at path, or writes it with
// -update-digests.
func Golden(t *testing.T, path string, got map[string]string) {
	t.Helper()
	names := make([]string, 0, len(got))
	for n := range got {
		if strings.ContainsAny(n, "\t\n") {
			t.Fatalf("case name %q", n)
		}
		names = append(names, n)
	}
	slices.Sort(names)
	if *update {
		var sb strings.Builder
		sb.WriteString("# case\tprogram weights features: written by go test -run TestBuildDigests -update-digests\n")
		for _, n := range names {
			fmt.Fprintf(&sb, "%s\t%s\n", n, got[n])
		}
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (go test -run TestBuildDigests -update-digests)", err)
	}
	want := map[string]string{}
	for _, l := range strings.Split(string(raw), "\n") {
		if n, d, ok := strings.Cut(l, "\t"); ok && !strings.HasPrefix(l, "#") {
			want[n] = d
		}
	}
	for _, n := range names {
		switch w, ok := want[n]; {
		case !ok:
			t.Errorf("%s: no golden digest (-update-digests)", n)
		case w != got[n]:
			t.Errorf("%s: digest %s, golden %s", n, got[n], w)
		}
	}
	for n := range want {
		if _, ok := got[n]; !ok {
			t.Errorf("%s: golden digest of no case", n)
		}
	}
}

// PagedParts are the layer ranges [start, end) of a model of n layers split before each of the
// paged layers (llm.Options.Paged): a part from 0 to the first, between each two and from the
// last to n. A paged layer 0 gives the part of no layers [0, 0).
func PagedParts(paged []int, n int) [][2]int {
	var out [][2]int
	start := 0
	for _, p := range paged {
		if p == 0 {
			out = append(out, [2]int{0, 0})
			continue
		}
		out = append(out, [2]int{start, p})
		start = p
	}
	return append(out, [2]int{start, n})
}

// Case is a named option set of a build.
type Case struct {
	Name string
	Opts llm.Options
}

// Cases are the option sets every decoder is built with in its digest test: whole programs with
// and without a KV cache (of 8: a ring for a window shorter), the last row's logits, no head, parts
// of the layers, and the parts of the model split at its paged layers (llm.Paged), the last also
// with LastRow.
func Cases(n int, paged []int) []Case {
	cs := []Case{
		{"whole s6 lut4", llm.Options{Seq: 6}},
		{"whole s6 fp16", llm.Options{Seq: 6, Format: "fp16"}},
		{"layers 0..1 s6", llm.Options{Seq: 6, Layers: 1, Format: "fp16"}},
		{"layers 1.. s6", llm.Options{Seq: 6, Start: 1, Format: "fp16"}},
		{"cache q1", llm.Options{Seq: 1, Cache: 8}},
		{"cache q4", llm.Options{Seq: 4, Cache: 8}},
		{"cache q4 lastrow", llm.Options{Seq: 4, Cache: 8, LastRow: true}},
		{"cache q4 nohead", llm.Options{Seq: 4, Cache: 8, NoHead: true}},
		{"cache q4 short", llm.Options{Seq: 4, Cache: 2}},
		{"cache q4 layers 1..2", llm.Options{Seq: 4, Cache: 8, Start: 1, Layers: 1}},
		{"cache q4 layers 1..", llm.Options{Seq: 4, Cache: 8, Start: 1}},
		// the weight formats besides lut4 and fp16 (no head: a tiny vocabulary need not fit their groups)
		{"cache q4 nohead lut8", llm.Options{Seq: 4, Cache: 8, NoHead: true, Format: "lut8"}},
		{"cache q4 nohead int8", llm.Options{Seq: 4, Cache: 8, NoHead: true, Format: "int8"}},
		{"cache q4 nohead lut4r", llm.Options{Seq: 4, Cache: 8, NoHead: true, Format: "lut4r"}},
		// the other program formats (llm.Options.Backend) the same Build writes
		{"coreai cache q4", llm.Options{Seq: 4, Cache: 8, Backend: llm.BackendCoreAI, Format: "fp16"}},
		{"coreai cache q4 nohead lut4", llm.Options{Seq: 4, Cache: 8, NoHead: true, Backend: llm.BackendCoreAI, Format: "lut4"}},
		{"intel cache q4", llm.Options{Seq: 4, Cache: 8, Backend: llm.BackendIntel, Format: "fp16"}},
		{"intel whole s6", llm.Options{Seq: 6, Backend: llm.BackendIntel, Format: "fp16"}},
		{"qnn cache q4", llm.Options{Seq: 4, Cache: 8, Backend: llm.BackendQNN, Format: "fp16"}},
	}
	if len(paged) == 0 {
		return cs
	}
	parts := PagedParts(paged, n)
	for j, p := range parts {
		o := llm.Options{Seq: 4, Cache: 8, Paged: 4, Start: p[0], Layers: p[1] - p[0]}
		if o.Layers == 0 {
			o.Layers = llm.NoLayers
		}
		cs = append(cs, Case{fmt.Sprintf("paged q4 part %d..%d", p[0], p[1]), o})
		for _, b := range []string{llm.BackendIntel, llm.BackendQNN} {
			ob := o
			ob.Backend, ob.Format = b, "fp16"
			cs = append(cs, Case{fmt.Sprintf("%s paged q4 part %d..%d", b, p[0], p[1]), ob})
		}
		if j == len(parts)-1 {
			o.LastRow = true
			cs = append(cs, Case{fmt.Sprintf("paged q4 part %d..%d lastrow", p[0], p[1]), o})
			o.LastRow, o.Seq = false, 1
			cs = append(cs, Case{fmt.Sprintf("paged q1 part %d..%d", p[0], p[1]), o})
		}
	}
	return cs
}

// StepDigest is a digest of what step (an architecture's StepInputs or PagedStepInputs) gives
// for steps of 1 and 4 tokens at positions from the start to past each cache length given, the
// inputs by name with their values' bits.
func StepDigest(step func(pos, valid, q, cache int) map[string][]float32, caches ...int) string {
	h := sha256.New()
	for _, cache := range caches {
		for _, q := range []int{1, 4} {
			for _, pos := range []int{0, 1, 2, 3, 5, 7, 8, 11, cache - 1, cache + 3, 2*cache + 1} {
				if pos < 0 {
					continue
				}
				in := step(pos, q, q, cache)
				names := make([]string, 0, len(in))
				for n := range in {
					names = append(names, n)
				}
				slices.Sort(names)
				fmt.Fprintf(h, "pos %d q %d cache %d\n", pos, q, cache)
				for _, n := range names {
					fmt.Fprintf(h, "%s %d\n", n, len(in[n]))
					for _, v := range in[n] {
						fmt.Fprintf(h, "%x,", math.Float32bits(v))
					}
				}
			}
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:16])
}
