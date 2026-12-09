package store

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/klauspost/compress/zstd"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// countedDir is a folder store that counts what is read of it: the objects got whole, and the
// bytes of the spans.
type countedDir struct {
	Dir
	mu     sync.Mutex
	gets   []string
	spans  int
	ranged int64
	noSpan bool // spans are answered as by a server that does not serve them
}

func (c *countedDir) Get(ctx context.Context, key, dst string, bar func(done, total int64)) (int64, error) {
	c.mu.Lock()
	c.gets = append(c.gets, key)
	c.mu.Unlock()
	return c.Dir.Get(ctx, key, dst, bar)
}

func (c *countedDir) GetRange(ctx context.Context, key string, offset, n int64, dst string, bar func(done, total int64)) error {
	if c.noSpan {
		return ErrNoRange
	}
	have := spanHave(dst, n)
	c.mu.Lock()
	c.spans++
	c.ranged += n - have
	c.mu.Unlock()
	return c.Dir.GetRange(ctx, key, offset, n, dst, bar)
}

func (c *countedDir) reset() { c.gets, c.spans, c.ranged = nil, 0, 0 }

// plain is a store that serves no spans (no Ranger).
type plain struct{ Store }

// big is n bytes that do not compress, the same for the same seed.
func big(seed byte, n int) string {
	b := make([]byte, n)
	x := uint32(seed) + 1
	for i := range b {
		x = x*1664525 + 1013904223
		b[i] = byte(x >> 24)
	}
	return string(b)
}

// reuseExport is an export of a model: a manifest, two large files and a small one.
func reuseExport(t *testing.T) string {
	exp := filepath.Join(t.TempDir(), "m.coreai")
	write(t, filepath.Join(exp, "manifest.json"), `{"version":1}`)
	write(t, filepath.Join(exp, "text.aimodel", "weight.bin"), big(1, LinkLeast+100))
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(2, LinkLeast+200))
	write(t, filepath.Join(exp, "dit.aimodel", "main.hash"), "h1")
	return exp
}

// putAs puts the export exp in s as version v of model and returns its folder there.
func putAs(t *testing.T, s Source, exp, model, target string, v int) string {
	t.Helper()
	rel := EntryPath(model, target, filepath.Base(exp), VersionDir(v, false, ""))
	e := describeAt(t, exp, rel, map[string]string{"model": model, "version": fmt.Sprint(v)})
	e.Version = v
	if err := WriteEntry(exp, e); err != nil {
		t.Fatal(err)
	}
	if err := PutEntry(context.Background(), s, exp); err != nil {
		t.Fatal(err)
	}
	return rel
}

func fetchTo(t *testing.T, st Store, rel, dst string) {
	t.Helper()
	if _, err := FetchEntry(context.Background(), []Source{{Store: st}}, rel, func(Entry) bool { return true }, dst, nil); err != nil {
		t.Fatal(err)
	}
	if err := Verify(dst, true); err != nil {
		t.Fatal(err)
	}
}

func sameFile(t *testing.T, a, b string) bool {
	t.Helper()
	fa, err := os.Stat(a)
	if err != nil {
		t.Fatal(err)
	}
	fb, err := os.Stat(b)
	if err != nil {
		t.Fatal(err)
	}
	return os.SameFile(fa, fb)
}

// TestPackFrames: a pack is a frame for each file where its entry.json says, and still one tar
// in one zstd stream, as a bonsaiai before reads it.
func TestPackFrames(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	exp := reuseExport(t)
	root := t.TempDir()
	rel := putAs(t, Source{Store: Dir{Name: "far", Root: root}, Writeback: true}, exp, "m", cache.CoreAITarget, 1)
	e, err := ReadEntryAt(ctx, Source{Store: Dir{Name: "far", Root: root}}, rel)
	if err != nil || e.Pack == nil {
		t.Fatal(e, err)
	}
	pack, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel), PackFile))
	if err != nil {
		t.Fatal(err)
	}
	var end int64
	for _, f := range e.Files {
		if f.Packed == nil || f.Packed.Offset != end {
			t.Fatalf("%s: packed at %+v, want from %d", f.Path, f.Packed, end)
		}
		end += f.Packed.Size
		// its frame alone is its tar record
		zr, err := zstd.NewReader(bytes.NewReader(pack[f.Packed.Offset:end]))
		if err != nil {
			t.Fatal(err)
		}
		tr := tar.NewReader(zr)
		hd, err := tr.Next()
		if err != nil || hd.Name != f.Path || hd.Size != f.Size {
			t.Fatalf("%s: its frame holds %+v (%v)", f.Path, hd, err)
		}
		b, err := io.ReadAll(tr)
		want, _ := os.ReadFile(filepath.Join(exp, filepath.FromSlash(f.Path)))
		if err != nil || !bytes.Equal(b, want) {
			t.Fatalf("%s: %d bytes from its frame (%v)", f.Path, len(b), err)
		}
		if _, err := tr.Next(); err != io.EOF {
			t.Errorf("%s: more than the file in its frame (%v)", f.Path, err)
		}
		zr.Close()
	}
	if end >= int64(len(pack)) {
		t.Errorf("the files' frames are %d bytes of a pack of %d: no end of the tar", end, len(pack))
	}
	// the whole pack as one stream
	zr, err := zstd.NewReader(bytes.NewReader(pack))
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	tr := tar.NewReader(zr)
	n := 0
	for {
		if _, err := tr.Next(); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		n++
	}
	if n != len(e.Files) {
		t.Errorf("%d files in the pack read whole, want %d", n, len(e.Files))
	}
	// the entry here does not keep where the files were in a pack put (PutEntry writes its own)
	if e2, _ := ReadEntry(exp); e2.Files[0].Packed != nil {
		t.Error("the entry here was given the pack's spans")
	}
}

// TestHeldFiles: the files of an entry that the entries beside it here have are linked in and
// not downloaded; of a pack, the frames of the others alone are fetched.
func TestHeldFiles(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", cache.CoreAITarget, 1)
	// version 2: the dit's weights and its hash changed, the text encoder and the manifest not
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	write(t, filepath.Join(exp, "dit.aimodel", "main.hash"), "h2")
	v2 := putAs(t, far, exp, "m", cache.CoreAITarget, 2)
	e2, err := ReadEntryAt(ctx, far, v2)
	if err != nil {
		t.Fatal(err)
	}
	spanOf := func(paths ...string) (n int64) {
		for _, f := range e2.Files {
			for _, p := range paths {
				if f.Path == p {
					n += f.Packed.Size
				}
			}
		}
		return n
	}
	changed := spanOf("dit.aimodel/weight.bin", "dit.aimodel/main.hash")
	st := &countedDir{Dir: Dir{Name: "far", Root: root}}

	// nothing here: the pack whole, no spans
	here := t.TempDir()
	a := filepath.Join(here, "m-v1.coreai")
	fetchTo(t, st, v1, a)
	if st.spans != 0 || len(st.gets) != 1 || !strings.HasSuffix(st.gets[0], PackFile) {
		t.Errorf("the first fetch: %d spans, gets %v; want the pack whole", st.spans, st.gets)
	}

	// version 2 beside version 1 (another name): the changed files' frames alone
	st.reset()
	b := filepath.Join(here, "m-v2.coreai")
	var log bytes.Buffer
	if _, err := FetchEntry(ctx, []Source{{Store: st}}, v2, func(Entry) bool { return true }, b, &log); err != nil {
		t.Fatal(err)
	}
	if err := Verify(b, true); err != nil {
		t.Fatal(err)
	}
	if len(st.gets) != 0 || st.ranged != changed {
		t.Errorf("version 2 beside version 1: gets %v, %d bytes of spans; want no pack and %d", st.gets, st.ranged, changed)
	}
	if st.spans != 1 {
		t.Errorf("%d spans for two files next to each other in the pack, want 1", st.spans)
	}
	if !sameFile(t, filepath.Join(a, "text.aimodel", "weight.bin"), filepath.Join(b, "text.aimodel", "weight.bin")) {
		t.Error("the unchanged weights are not one file with version 1's")
	}
	if sameFile(t, filepath.Join(a, "manifest.json"), filepath.Join(b, "manifest.json")) {
		t.Error("a small file is a link, not a copy")
	}
	if sameFile(t, filepath.Join(a, "dit.aimodel", "weight.bin"), filepath.Join(b, "dit.aimodel", "weight.bin")) {
		t.Error("the changed weights are version 1's")
	}
	if !strings.Contains(log.String(), "are here already (m-v1.coreai)") {
		t.Errorf("the log does not say what was here: %q", log.String())
	}
	if des, _ := os.ReadDir(b); len(des) != 4 { // manifest.json, two programs, entry.json
		t.Errorf("%d names in the export, want 4 (no pack or run left)", len(des))
	}

	// version 2 over version 1 (the same name)
	st.reset()
	c := filepath.Join(t.TempDir(), "m.coreai")
	fetchTo(t, st, v1, c)
	before, _ := os.Stat(filepath.Join(c, "text.aimodel", "weight.bin"))
	st.reset()
	fetchTo(t, st, v2, c)
	after, _ := os.Stat(filepath.Join(c, "text.aimodel", "weight.bin"))
	if len(st.gets) != 0 || st.ranged != changed || !os.SameFile(before, after) {
		t.Errorf("version 2 over version 1: gets %v, %d bytes of spans (want %d), the same file %v", st.gets, st.ranged, changed, os.SameFile(before, after))
	}

	// every file here (version 3 is version 2's files): nothing is read but entry.json
	v3 := putAs(t, far, exp, "m", cache.CoreAITarget, 3)
	st.reset()
	d := filepath.Join(here, "m-v3.coreai")
	fetchTo(t, st, v3, d)
	if len(st.gets) != 0 || st.spans != 0 {
		t.Errorf("version 3 of version 2's files: gets %v, %d spans; want none", st.gets, st.spans)
	}
	if !sameFile(t, filepath.Join(b, "dit.aimodel", "weight.bin"), filepath.Join(d, "dit.aimodel", "weight.bin")) {
		t.Error("version 3's weights are not one file with version 2's")
	}

	// a file here changed since its entry.json was written is not taken, and stays as it is
	lone := t.TempDir()
	f1 := filepath.Join(lone, "m-v1.coreai")
	fetchTo(t, st, v1, f1)
	bad := big(9, LinkLeast+100)
	os.Remove(filepath.Join(f1, "text.aimodel", "weight.bin"))
	write(t, filepath.Join(f1, "text.aimodel", "weight.bin"), bad)
	st.reset()
	f2 := filepath.Join(lone, "m-v2.coreai")
	fetchTo(t, st, v2, f2)
	if got, _ := os.ReadFile(filepath.Join(f1, "text.aimodel", "weight.bin")); string(got) != bad {
		t.Error("the changed file of version 1 was written")
	}
	if sameFile(t, filepath.Join(f1, "text.aimodel", "weight.bin"), filepath.Join(f2, "text.aimodel", "weight.bin")) {
		t.Error("the changed file was taken")
	}
	if want := changed + spanOf("text.aimodel/weight.bin"); st.ranged != want {
		t.Errorf("%d bytes of spans, want %d (the changed files and the one not taken)", st.ranged, want)
	}

	// a source that serves no spans: the pack whole, the files here still linked
	for name, store := range map[string]Store{"no Ranger": plain{st}, "ErrNoRange": &countedDir{Dir: st.Dir, noSpan: true}} {
		g := filepath.Join(here, "m-"+strings.ReplaceAll(name, " ", "")+".coreai")
		fetchTo(t, store, v2, g)
		if !sameFile(t, filepath.Join(a, "text.aimodel", "weight.bin"), filepath.Join(g, "text.aimodel", "weight.bin")) {
			t.Errorf("%s: the unchanged weights are not one file with version 1's", name)
		}
	}
}

// TestHeldFilesOnePack: a pack written as one frame (before the files had frames of their own)
// is fetched whole, and the files that are here are linked all the same.
func TestHeldFilesOnePack(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", cache.CoreAITarget, 1)
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	v2 := putAs(t, far, exp, "m", cache.CoreAITarget, 2)
	onePack(t, root, v2, exp) // version 2 as a bonsaiai before put it
	st := &countedDir{Dir: Dir{Name: "far", Root: root}}
	here := t.TempDir()
	a, out := filepath.Join(here, "m-v1.coreai"), filepath.Join(here, "m-v2.coreai")
	fetchTo(t, st, v1, a)
	st.reset()
	fetchTo(t, st, v2, out)
	if st.spans != 0 || len(st.gets) != 1 {
		t.Errorf("a pack of one frame: %d spans, gets %v; want the pack whole", st.spans, st.gets)
	}
	if !sameFile(t, filepath.Join(a, "text.aimodel", "weight.bin"), filepath.Join(out, "text.aimodel", "weight.bin")) {
		t.Error("the unchanged weights are not one file with version 1's")
	}
}

// onePack writes the pack of the entry at rel in the folder source root again as a bonsaiai
// before put it: one frame, nothing in entry.json of where its files are; and a field in
// entry.json this bonsaiai does not know. exp holds the entry's files.
func onePack(t *testing.T, root, rel, exp string) Entry {
	t.Helper()
	dir := filepath.Join(root, filepath.FromSlash(rel))
	e, err := ReadEntry(dir)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	zw, _ := zstd.NewWriter(&buf)
	tw := tar.NewWriter(zw)
	for i, f := range e.Files {
		b, _ := os.ReadFile(filepath.Join(exp, filepath.FromSlash(f.Path)))
		tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: f.Path, Mode: 0o644, Size: f.Size})
		tw.Write(b)
		e.Files[i].Packed = nil
	}
	tw.Close()
	zw.Close()
	pack := filepath.Join(dir, PackFile)
	os.Remove(pack) // never written in place: it may be a link to another version's
	if err := os.WriteFile(pack, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	sum, _ := FileSHA256(pack)
	e.Pack = &File{Path: PackFile, Size: int64(buf.Len()), SHA256: sum}
	b, _ := json.Marshal(e)
	var doc map[string]json.RawMessage
	json.Unmarshal(b, &doc)
	doc["added_later"] = json.RawMessage(`"kept"`)
	b, _ = json.Marshal(doc)
	if err := os.WriteFile(filepath.Join(dir, EntryFile), b, 0o644); err != nil {
		t.Fatal(err)
	}
	return e
}

// TestRepack: a pack of one frame in a source is written again as a frame a file, its entry's
// files and digest as they were and what else its entry.json holds kept; a fetch then takes the
// changed file's frame alone.
func TestRepack(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", cache.CoreAITarget, 1)
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	v2 := putAs(t, far, exp, "m", cache.CoreAITarget, 2)
	before := onePack(t, root, v2, exp)
	if before.Framed() {
		t.Fatal("the pack of one frame is framed")
	}
	did, err := Repack(ctx, far, v2, nil)
	if err != nil || !did {
		t.Fatalf("Repack: %v %v", did, err)
	}
	after, err := ReadEntryAt(ctx, far, v2)
	if err != nil || !after.Framed() || after.Digest() != before.Digest() || after.Key != before.Key || after.Version != 2 {
		t.Fatalf("the entry after: %+v %v", after, err)
	}
	if after.Pack.Path == before.Pack.Path || after.Pack.SHA256 == before.Pack.SHA256 {
		t.Errorf("the pack after is the one of before: %+v", after.Pack)
	}
	raw, _ := os.ReadFile(filepath.Join(root, filepath.FromSlash(v2), EntryFile))
	if !bytes.Contains(raw, []byte(`"added_later": "kept"`)) {
		t.Errorf("a field of entry.json this bonsaiai does not know was dropped: %s", raw)
	}
	keys, _ := far.Store.List(ctx, v2+"/")
	if len(keys) != 2 {
		t.Errorf("the folder holds %v, want entry.json and the new pack", keys)
	}
	if did, err := Repack(ctx, far, v2, nil); err != nil || did {
		t.Errorf("Repack of a framed pack: %v %v", did, err)
	}
	// fetched: whole into an empty folder, and the changed file's frame alone beside version 1
	st := &countedDir{Dir: Dir{Name: "far", Root: root}}
	fetchTo(t, st, v2, filepath.Join(t.TempDir(), "m.coreai"))
	here := t.TempDir()
	fetchTo(t, st, v1, filepath.Join(here, "m-v1.coreai"))
	st.reset()
	fetchTo(t, st, v2, filepath.Join(here, "m-v2.coreai"))
	var want int64
	for _, f := range after.Files {
		if f.Path == "dit.aimodel/weight.bin" {
			want = f.Packed.Size
		}
	}
	if len(st.gets) != 0 || st.ranged != want {
		t.Errorf("after Repack: gets %v, %d bytes of spans; want no pack and %d", st.gets, st.ranged, want)
	}
	// a pack that is not its entry's is not written again
	v3 := putAs(t, far, exp, "m", cache.CoreAITarget, 3) // (a link to version 2's files: its own pack below)
	e3 := onePack(t, root, v3, exp)
	pack := filepath.Join(root, filepath.FromSlash(v3), PackFile)
	b, _ := os.ReadFile(pack)
	b[len(b)/2] ^= 0xff
	os.WriteFile(pack, b, 0o644)
	if did, err := Repack(ctx, far, v3, nil); err == nil || did {
		t.Errorf("Repack of a pack that changed: %v %v", did, err)
	}
	if got, err := ReadEntryAt(ctx, far, v3); err != nil || got.Pack.SHA256 != e3.Pack.SHA256 {
		t.Errorf("the entry of a pack not written again changed: %+v %v", got.Pack, err)
	}
}

// TestHeldFilesLoose: the same for an entry whose files are side by side in the source (tables).
func TestHeldFilesLoose(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", "any", 1)
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	v2 := putAs(t, far, exp, "m", "any", 2)
	st := &countedDir{Dir: Dir{Name: "far", Root: root}}
	here := t.TempDir()
	a, b := filepath.Join(here, "t-v1"), filepath.Join(here, "t-v2")
	fetchTo(t, st, v1, a)
	if len(st.gets) != 4 {
		t.Fatalf("the first fetch got %v, want its 4 files", st.gets)
	}
	st.reset()
	// what a download cut off left: half a file of the entry, and a file of another
	write(t, filepath.Join(b+".part", "dit.aimodel", "weight.bin.part"), big(3, LinkLeast+300)[:1000])
	write(t, filepath.Join(b+".part", "old", "stray.bin"), "x")
	fetchTo(t, st, v2, b)
	if len(st.gets) != 1 || !strings.HasSuffix(st.gets[0], "dit.aimodel/weight.bin") {
		t.Errorf("version 2 got %v, want the changed file alone", st.gets)
	}
	if !sameFile(t, filepath.Join(a, "text.aimodel", "weight.bin"), filepath.Join(b, "text.aimodel", "weight.bin")) {
		t.Error("the unchanged weights are not one file with version 1's")
	}
	if _, err := os.Stat(filepath.Join(b, "old")); err == nil {
		t.Error("a file of another entry, or its folder, was kept")
	}
}

// TestRunsGoOn: a run of a pack cut off goes on from what is here, and the runs of a long
// stretch of the pack are several.
func TestRunsGoOn(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", cache.CoreAITarget, 1)
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	v2 := putAs(t, far, exp, "m", cache.CoreAITarget, 2)
	e, _ := ReadEntryAt(ctx, far, v2)
	var sp Span
	for _, f := range e.Files {
		if f.Path == "dit.aimodel/weight.bin" {
			sp = *f.Packed
		}
	}
	st := &countedDir{Dir: Dir{Name: "far", Root: root}}
	here := t.TempDir()
	fetchTo(t, st, v1, filepath.Join(here, "m-v1.coreai"))
	st.reset()
	out := filepath.Join(here, "m-v2.coreai")
	pack, _ := os.ReadFile(filepath.Join(root, filepath.FromSlash(v2), PackFile))
	half := sp.Size / 2
	write(t, filepath.Join(out+".part", fmt.Sprintf("%s-%d-%d.part", packName, sp.Offset, sp.Size)), string(pack[sp.Offset:sp.Offset+half]))
	write(t, filepath.Join(out+".part", packName+"-1-2.part"), "of another fetch")
	fetchTo(t, st, v2, out)
	if st.ranged != sp.Size-half {
		t.Errorf("%d bytes of spans after a run cut off at %d of %d, want %d", st.ranged, half, sp.Size, sp.Size-half)
	}

	// runs: files next to each other are one, up to runMost; a file between that is here cuts one
	x := Entry{Pack: &File{Size: 3*runMost + 40}, Files: []File{
		{Path: "a", Packed: &Span{0, 10}}, {Path: "b", Packed: &Span{10, 10}}, {Path: "c", Packed: &Span{20, 10}},
		{Path: "d", Packed: &Span{30, runMost}}, {Path: "e", Packed: &Span{30 + runMost, runMost}}, {Path: "f", Packed: &Span{30 + 2*runMost, 10}},
	}}
	runs, ok := packRuns(x, []int{4, 0, 1, 3, 5})
	if !ok || len(runs) != 4 || runs[0].span != (Span{0, 20}) || len(runs[0].files) != 2 || runs[1].span != (Span{30, runMost}) ||
		runs[2].span != (Span{30 + runMost, runMost}) || runs[3].span != (Span{30 + 2*runMost, 10}) {
		t.Errorf("runs %+v %v", runs, ok)
	}
	x.Files[1].Packed = nil
	if _, ok := packRuns(x, []int{0, 1}); ok {
		t.Error("runs of a pack that does not say where a file is")
	}
	if _, ok := packRuns(x, []int{0, 2}); !ok {
		t.Error("no runs of the files whose places the pack says")
	}
	x.Files[2].Packed = &Span{5, 10}
	if _, ok := packRuns(x, []int{0, 2}); ok {
		t.Error("runs of files in the same bytes")
	}
	x.Files[2].Packed = &Span{3 * runMost, 100}
	if _, ok := packRuns(x, []int{2}); ok {
		t.Error("a run past the end of the pack")
	}
}

// TestGetRange: every store gives a span of an object, and goes on with one cut off.
func TestGetRange(t *testing.T) {
	ctx := context.Background()
	data := make([]byte, 1<<20+33)
	rand.Read(data)
	src := filepath.Join(t.TempDir(), "f")
	os.WriteFile(src, data, 0o644)
	_, s3 := fakeS3(t, "cache")
	dav := newDAV(t)
	for _, st := range []Store{Dir{Name: "share", Root: t.TempDir()}, s3, openDAV(t, dav)} {
		t.Run(st.String(), func(t *testing.T) {
			if err := st.Put(ctx, "a/f", src); err != nil {
				t.Fatal(err)
			}
			rg, ok := st.(Ranger)
			if !ok {
				t.Fatal("no Ranger")
			}
			dst := filepath.Join(t.TempDir(), "x", "span")
			const off, n = 1000, 500_000
			var last int64
			if err := rg.GetRange(ctx, "a/f", off, n, dst, func(done, total int64) { last = done }); err != nil {
				t.Fatal(err)
			}
			if b, _ := os.ReadFile(dst); !bytes.Equal(b, data[off:off+n]) {
				t.Fatalf("got %d bytes that are not the span", len(b))
			}
			if last != n {
				t.Errorf("the bar ended at %d, want %d", last, n)
			}
			// cut off: the part goes on, and its bytes are kept (zeros here, to see them)
			dst2 := filepath.Join(t.TempDir(), "span")
			os.WriteFile(dst2+".part", make([]byte, 1000), 0o644)
			if err := rg.GetRange(ctx, "a/f", off, n, dst2, nil); err != nil {
				t.Fatal(err)
			}
			want := append(make([]byte, 1000), data[off+1000:off+n]...)
			if b, _ := os.ReadFile(dst2); !bytes.Equal(b, want) {
				t.Error("a span cut off did not go on from its part")
			}
			// the end of the object, and past it
			if err := rg.GetRange(ctx, "a/f", int64(len(data))-10, 10, dst+"3", nil); err != nil {
				t.Errorf("the last bytes: %v", err)
			}
			if err := rg.GetRange(ctx, "a/f", int64(len(data))-10, 20, dst+"4", nil); err == nil {
				t.Error("a span past the end was given")
			}
			if err := rg.GetRange(ctx, "a/none", 0, 10, dst+"5", nil); !isNotFound(err) {
				t.Errorf("a span of none: %v", err)
			}
		})
	}
}

// TestGetRangeIgnored: a server that sends the whole file for a span is ErrNoRange, and an entry
// is then fetched by its pack whole.
func TestGetRangeIgnored(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	root := t.TempDir()
	far := Source{Store: Dir{Name: "far", Root: root}, Writeback: true}
	exp := reuseExport(t)
	v1 := putAs(t, far, exp, "m", cache.CoreAITarget, 1)
	write(t, filepath.Join(exp, "dit.aimodel", "weight.bin"), big(3, LinkLeast+300))
	v2 := putAs(t, far, exp, "m", cache.CoreAITarget, 2)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(r.URL.Path)))
		if err != nil {
			http.NotFound(w, r)
			return
		}
		w.Write(b) // the whole file, whatever Range asks
	}))
	defer srv.Close()
	t.Setenv("NETRC", filepath.Join(t.TempDir(), "none"))
	st, err := OpenWebDAV(WebDAVConfig{Name: "web", URL: srv.URL, ReadOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := st.GetRange(ctx, v2+"/"+PackFile, 10, 10, filepath.Join(t.TempDir(), "s"), nil); !errors.Is(err, ErrNoRange) {
		t.Fatalf("a span from a server that serves none: %v", err)
	}
	here := t.TempDir()
	a, b := filepath.Join(here, "m-v1.coreai"), filepath.Join(here, "m-v2.coreai")
	fetchTo(t, st, v1, a)
	fetchTo(t, st, v2, b)
	if !sameFile(t, filepath.Join(a, "text.aimodel", "weight.bin"), filepath.Join(b, "text.aimodel", "weight.bin")) {
		t.Error("the unchanged weights are not one file with version 1's")
	}
}
