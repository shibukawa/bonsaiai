package store

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// What is converted goes in a source as a folder (docs/cache-sharing-design.md 7):
//
//	converted/MODEL/TARGET/EXPORT/VERSION/FILE...
//	converted/MODEL/TARGET/EXPORT/VERSION/entry.json   written last: a folder with it is whole
//
// EXPORT is the name of the export here (Qwen3.5-0.8B.amd-npu2-q6, LFM3-1.7B.coreai). VERSION
// is vN for version N of the definitions (models.yaml's targets), vN-HASH for a model in
// development (develop: true) and v0-HASH for one with no version: HASH is the first 8 digits of
// the recipe's fingerprint (Entry.Key).

// EntryPath is the folder of an entry in a source.
func EntryPath(model, target, export, version string) string {
	return path.Join("converted", model, target, export, version)
}

// VersionDir is the VERSION of an entry: vN for a version that is published (not develop),
// else vN-HASH of its key.
func VersionDir(version int, develop bool, key string) string {
	if version > 0 && !develop {
		return fmt.Sprintf("v%d", version)
	}
	return fmt.Sprintf("v%d-%s", version, key[:min(8, len(key))])
}

// logf writes a line on log (nil for nowhere).
func logf(log io.Writer) func(string, ...any) {
	if log == nil {
		return nil
	}
	return func(format string, args ...any) { fmt.Fprintf(log, format+"\n", args...) }
}

// bar shows a download from a source on log; download says that its bytes are downloaded ones
// (console.Bar.SetBytes: a prepare's row adds them up), not those of an unpacking.
func bar(log io.Writer, what string, download bool) (*console.Bar, func(done, total int64)) {
	b := console.NewTransferBar(log, what)
	return b, func(done, total int64) {
		if download {
			b.SetBytes(done, max(total, -1))
		}
		speed := ""
		if t := b.Elapsed().Seconds(); t >= 1 && done > 0 {
			speed = fmt.Sprintf(", %.1f MB/s", float64(done)/1e6/t)
		}
		if total > 0 {
			b.Set(float64(done)/float64(total), fmt.Sprintf("%.2f / %.2f GB%s", float64(done)/1e9, float64(total)/1e9, speed))
		} else {
			b.Set(-1, fmt.Sprintf("%.2f GB%s", float64(done)/1e9, speed))
		}
	}
}

// FetchEntry looks for the entry at rel (EntryPath) in the sources, in order, that match takes,
// and makes it in dst (through dst.part, renamed when whole and checked) from the first that has
// it. It returns the index of that source; -1 and ErrNotFound when none has it.
func FetchEntry(ctx context.Context, ss []Source, rel string, match func(Entry) bool, dst string, log io.Writer) (int, error) {
	var errs []error
	for i, s := range ss {
		e, err := ReadEntryAt(ctx, s, rel)
		if errors.Is(err, ErrNotFound) {
			continue
		}
		if err == nil && !match(e) {
			continue
		}
		if err == nil {
			err = materialize(ctx, s, e, rel, dst, log)
		}
		if err == nil {
			return i, nil
		}
		errs = append(errs, fmt.Errorf("%s: %w", s, err))
		if log != nil && !errors.Is(err, ErrHubRefused) { // a refusal is said once, by the caller
			fmt.Fprintf(log, "%s: %v; looking further\n", s, err)
		}
	}
	if len(errs) > 0 {
		for _, err := range errs {
			if errors.Is(err, ErrHubRefused) {
				return -1, err // there, but not to be read here (not ErrNotFound): what to do, once
			}
		}
		return -1, errors.Join(append(errs, ErrNotFound)...)
	}
	return -1, ErrNotFound
}

// ReadEntryAt reads the entry at rel in s.
func ReadEntryAt(ctx context.Context, s Source, rel string) (Entry, error) {
	if !reachable(ctx, s) {
		return Entry{}, ErrNotFound // offline (WithOffline)
	}
	b, err := s.Store.Read(ctx, rel+"/"+EntryFile)
	if err != nil {
		return Entry{}, err
	}
	return parseEntry(b)
}

// FetchStreams is how many files of an entry are downloaded from a source at a time: over Wi-Fi
// from a NAS (UGREEN, WebDAV) one stream took 5 MB/s and four 9 MB/s (2026-11-17).
var FetchStreams = 4

// materialize makes the entry e at rel of s in dst: the files that are here already are linked
// in (prepare), the rest come from s FetchStreams at a time, a part after another (partOrder),
// into dst.part, which is renamed to dst when all are there and checked.
func materialize(ctx context.Context, s Source, e Entry, rel, dst string, log io.Writer) error {
	if e.Pack != nil {
		return materializePacked(ctx, s, e, rel, dst, log)
	}
	part := dst + ".part"
	need, err := prepare(ctx, e, dst, part, log)
	if err != nil {
		return err
	}
	if len(need) > 0 {
		if err := fetchFiles(ctx, s, e, rel, dst, need, log); err != nil {
			return err
		}
	}
	if err := WriteEntry(part, e); err != nil {
		return err
	}
	os.RemoveAll(dst)
	return os.Rename(part, dst)
}

// fetchFiles downloads into dst.part the files need (indices in e.Files) of the entry e at rel
// of s, each checked against its SHA-256.
func fetchFiles(ctx context.Context, s Source, e Entry, rel, dst string, need []int, log io.Writer) error {
	part := dst + ".part"
	wanted := make([]bool, len(e.Files))
	var total int64
	for _, i := range need {
		wanted[i] = true
		total += e.Files[i].Size
	}
	if err := cache.Room(total, dst, logf(log)); err != nil {
		return err
	}
	br, set := bar(log, fmt.Sprintf("downloading %s from %s", filepath.Base(dst), s), true)
	parts := newPartBars(log, s, e, wanted)
	var order []int
	for _, i := range partOrder(e) {
		if wanted[i] {
			order = append(order, i)
		}
	}
	var mu sync.Mutex
	got := make([]int64, len(e.Files)) // each file's bytes here
	progress := func(i int, n int64) {
		mu.Lock()
		got[i] = n
		var done int64
		for _, g := range got {
			done += g
		}
		mu.Unlock()
		set(done, total)
		parts.progress(i, n)
	}
	err := syncx.ForEachIndex(ctx, FetchStreams, len(order), func(ctx context.Context, k int) error {
		i := order[k]
		f := e.Files[i]
		p := filepath.Join(part, filepath.FromSlash(f.Path))
		if err := getChecked(ctx, s.Store, rel+"/"+f.Path, f.SHA256, p, func(n, _ int64) { progress(i, n) }); err != nil {
			return err
		}
		progress(i, f.Size)
		return nil
	})
	parts.end(err != nil)
	if err != nil {
		br.Done("failed")
		return err
	}
	br.Done(rate(total, br.Elapsed()))
	return nil
}

// partOf is the part of an entry a file of it is in: the directory at the top of its path (a
// program of an export: dit_blocks_0.aimodel), "" for a file at the top.
func partOf(file string) string {
	top, _, ok := strings.Cut(file, "/")
	if !ok {
		return ""
	}
	return top
}

// partOrder is the order an entry's files are downloaded in: a part's files together, the
// largest part first, and the largest file of each first (the files at the top as a part of
// their own). A part's bar (partBars) is then open only while its own files come: by the largest
// file of all first, each program's small files (its bonsaiai-io-*.json) would come last, all its
// rows open until the end (2026-12-01).
func partOrder(e Entry) []int {
	size := map[string]int64{}
	for _, f := range e.Files {
		size[partOf(f.Path)] += f.Size
	}
	order := make([]int, len(e.Files))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		fa, fb := e.Files[a], e.Files[b]
		pa, pb := partOf(fa.Path), partOf(fb.Path)
		if c := cmp.Compare(size[pb], size[pa]); c != 0 {
			return c
		}
		if c := cmp.Compare(pa, pb); c != 0 {
			return c
		}
		return cmp.Compare(fb.Size, fa.Size)
	})
	return order
}

// partBars are the bars of an entry's parts (partOf) while they download, for a log that shows
// bars as rows (a console.Tracker: ai.Plan.Run's row of a model has a line for each part, named
// as its Parts are: "downloading dit_blocks_0.aimodel from SOURCE" is dit_blocks_0.aimodel).
// They tell no bytes (SetBytes): the entry's own bar tells them all, and a row adds up the bytes
// of its bars, so they would count twice. On any other log there are none: a line for each
// program of an export would only fill a terminal or a log file (2026-12-01).
type partBars struct {
	log    io.Writer
	source Source
	e      Entry
	wanted []bool // the files that are downloaded, by their index in the entry

	mu    sync.Mutex
	parts map[string]*partBar // by name, started at the first bytes of the part
}

// partBar is the bar of a part and its bytes.
type partBar struct {
	bar   *console.Bar
	set   func(done, total int64)
	got   map[int]int64 // the bytes of its files here, by their index in the entry
	total int64
	ended bool
}

// newPartBars are the bars of e's parts on log, of the files of them that are downloaded
// (wanted, by their index in the entry: the others are here already); nil (none) when log is not
// a Tracker.
func newPartBars(log io.Writer, s Source, e Entry, wanted []bool) *partBars {
	if _, ok := log.(console.Tracker); !ok {
		return nil
	}
	return &partBars{log: log, source: s, e: e, wanted: wanted, parts: map[string]*partBar{}}
}

// progress tells that file i of the entry has n bytes here: its part's bar starts at its first
// call and ends when all the part's files are here.
func (p *partBars) progress(i int, n int64) {
	if p == nil {
		return
	}
	name := partOf(p.e.Files[i].Path)
	if name == "" {
		return // the entry's own bar has them
	}
	p.mu.Lock()
	pb := p.parts[name]
	if pb == nil {
		pb = &partBar{got: map[int]int64{}}
		for j, f := range p.e.Files {
			if partOf(f.Path) == name && p.wanted[j] {
				pb.total += f.Size
			}
		}
		pb.bar, pb.set = bar(p.log, fmt.Sprintf("downloading %s from %s", name, p.source), false)
		p.parts[name] = pb
	}
	if pb.ended {
		p.mu.Unlock()
		return
	}
	pb.got[i] = n
	var done int64
	for _, g := range pb.got {
		done += g
	}
	whole := done >= pb.total
	pb.ended = whole
	p.mu.Unlock()
	pb.set(done, pb.total)
	if whole {
		pb.bar.Done(rate(pb.total, pb.bar.Elapsed()))
	}
}

// end ends the bars still going: failed when the download failed.
func (p *partBars) end(failed bool) {
	if p == nil {
		return
	}
	p.mu.Lock()
	var open []*partBar
	for _, pb := range p.parts {
		if !pb.ended {
			pb.ended = true
			open = append(open, pb)
		}
	}
	p.mu.Unlock()
	for _, pb := range open {
		if failed {
			pb.bar.Done("failed")
		} else {
			pb.bar.Done(rate(pb.total, pb.bar.Elapsed()))
		}
	}
}

// PutEntry puts the entry of dir (its EntryFile, with its Path) in s: unless s has it (the same
// key, holding all it holds: HoldsMore, of the same Revision or holding more), its entry.json
// is removed first, the files put, and the
// entry.json written last, the folder marked as being written meanwhile (MarkWriting).
func PutEntry(ctx context.Context, s Source, dir string) error {
	e, err := ReadEntry(dir)
	if err != nil {
		return err
	}
	rel := e.Path
	if !SafeKey(rel) || !strings.HasPrefix(rel, "converted/") {
		return fmt.Errorf("store: %s: %s has no path in a source (converted/...)", dir, EntryFile)
	}
	unlock, err := lockWork(ctx, s.String()+"|"+rel)
	if err != nil {
		return err
	}
	defer unlock()
	put := endEarly(s, dir) // what went while it was made (StartEarly)
	if old, err := ReadEntryAt(ctx, s, rel); err == nil && old.Key == e.Key && !HoldsMore(e, old.Holds) &&
		(old.Revision == e.Revision || HoldsMore(old, e.Holds)) {
		return nil
	}
	// the folder is not whole from here until entry.json is written: marked, so that Clean
	// leaves it while this goes on
	done, err := MarkWriting(ctx, s, rel)
	if err != nil {
		return err
	}
	defer done()
	if err := s.Store.Delete(ctx, rel+"/"+EntryFile); err != nil {
		return err
	}
	// where the files are in a pack is of the pack put now, not of the one dir was fetched from
	e.Files = slices.Clone(e.Files)
	for i := range e.Files {
		e.Files[i].Packed = nil
	}
	if Packs(rel) {
		// one file (an export for AMD's NPU or of Core AI), entry.json after it: copied in the
		// source from another version of the same files (copyPack), else packed here and put
		pf, at, ok, err := copyPack(ctx, s, rel, e)
		if err != nil {
			return err
		}
		if ok {
			for i, f := range e.Files {
				e.Files[i].Packed = at[f.Path]
			}
		} else {
			var spans []Span
			if pf, spans, err = putPacked(ctx, s, rel, dir, e); err != nil {
				return err
			}
			for i := range e.Files {
				e.Files[i].Packed = &spans[i]
			}
		}
		e.Pack = &pf
		return writeEntryAt(ctx, s, rel, e)
	}
	e.Pack = nil
	// the files side by side (each a PUT and a MOVE on WebDAV), entry.json after them all
	err = syncx.ForEachIndex(ctx, PutStreams, len(e.Files), func(ctx context.Context, i int) error {
		f := e.Files[i]
		p := filepath.Join(dir, filepath.FromSlash(f.Path))
		if st, ok := put[f.Path]; ok {
			if fi, err := os.Stat(p); err == nil && stampOf(fi) == st {
				return nil // put while it was made, and not changed since
			}
		}
		return s.Store.Put(ctx, rel+"/"+f.Path, p)
	})
	if err != nil {
		return err
	}
	// what went while it was made and is not in it (a file the conversion removed)
	in := map[string]bool{}
	for _, f := range e.Files {
		in[f.Path] = true
	}
	for f := range put {
		if !in[f] {
			s.Store.Delete(ctx, rel+"/"+f)
		}
	}
	return writeEntryAt(ctx, s, rel, e)
}

// writeEntryAt writes e as the entry.json of the folder rel of s.
func writeEntryAt(ctx context.Context, s Source, rel string, e Entry) error {
	b, err := json.MarshalIndent(e, "", "  ")
	if err != nil {
		return err
	}
	return s.Store.Write(ctx, rel+"/"+EntryFile, append(b, '\n'))
}

// ListEntries lists the folders of the entries s holds (EntryPath), in order.
func ListEntries(ctx context.Context, s Source) ([]string, error) {
	if !reachable(ctx, s) {
		return nil, nil // offline (WithOffline)
	}
	keys, err := s.Store.List(ctx, "converted/")
	if err != nil {
		return nil, err
	}
	var out []string
	for _, k := range keys {
		if rel, ok := strings.CutSuffix(k, "/"+EntryFile); ok {
			out = append(out, rel)
		}
	}
	slices.Sort(out)
	return out, nil
}

// PutStreams is how many puts go to a source at a time: the files of an entry, the jobs of the
// queue.
var PutStreams = 4

// each runs f(ctx, 0..n-1), at most k at a time, and returns the first error: the rest are then
// not started, and the ctx of those running ends.
func each(parent context.Context, k, n int, f func(context.Context, int) error) error {
	return cmp.Or(syncx.ForEachIndex(parent, k, n, f), parent.Err())
}

// lockWork is the lock of one piece of work on a source (cache.Lock).
func lockWork(ctx context.Context, name string) (func(), error) {
	return cache.Lock(ctx, "store:"+name, name, nil)
}
