package store

import (
	"archive/tar"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/klauspost/compress/zstd"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// An export for AMD's NPU or of Core AI goes in a source as one file (docs/cache-sharing-design.md
// 7.10): its files as a tar compressed with zstd, PackFile, beside entry.json, which lists the
// files inside (Files) and the pack itself (Entry.Pack). One file rather than a folder of them
// (each a PUT and a MOVE on WebDAV; a Core AI export of a chat model is about a hundred), and
// smaller: AMD's programs (ELF) compress to a 60th, the weights' banks by a fifth, a Core AI
// export by a few percent. It is unpacked here into the export's directory as it is fetched; the
// directory here keeps no pack. Core AI's prebuilt programs are packed by their own
// (coreai.Bundle).
//
// Each file is a zstd frame of its own in the pack, and entry.json says where (File.Packed): the
// files of an entry that are not here yet (reuse.go) are fetched alone, by the runs of the pack
// that hold them, from a source that serves spans (Ranger).

// PackFile is the file in a source that holds a packed entry's files.
const PackFile = "files.tar.zst"

// Packs reports whether the entry at rel (EntryPath) goes in a source packed: an export for
// AMD's NPU, of Core AI, a Core ML package (cache.CoreMLTarget) or a model compiled for a
// Hexagon NPU (cache.QNNTarget-ARCH).
func Packs(rel string) bool {
	parts := strings.Split(rel, "/")
	return len(parts) >= 3 && parts[0] == "converted" && (parts[2] == cache.AMDTarget || parts[2] == cache.CoreAITarget || parts[2] == cache.CoreMLTarget ||
		strings.HasPrefix(parts[2], cache.QNNTarget+"-"))
}

// packTo writes e's files (in dir) as a tar compressed with zstd at out and returns it as a File
// of the entry (PackFile), and where each file is in it (File.Packed), in the order of e.Files.
// Each file's tar record (its header, its bytes and their padding) is a zstd frame of its own,
// and the end of the tar another: frames one after another are one zstd stream, so the pack is
// read whole as one written as a single frame is (a bonsaiai before reads it so), and a file of
// it alone by its frame (fetchRuns).
func packTo(ctx context.Context, dir string, e Entry, out string) (File, []Span, error) {
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return File{}, nil, err
	}
	f, err := os.Create(out)
	if err != nil {
		return File{}, nil, err
	}
	h := sha256.New()
	cw := &counter{w: io.MultiWriter(f, h), ctx: ctx}
	spans := make([]Span, len(e.Files))
	err = func() error {
		zw, err := zstd.NewWriter(cw, zstd.WithEncoderLevel(zstd.SpeedDefault))
		if err != nil {
			return err
		}
		tw := tar.NewWriter(zw)
		for i, x := range e.Files {
			p := filepath.Join(dir, filepath.FromSlash(x.Path))
			in, err := os.Open(p)
			if err != nil {
				zw.Close()
				return err
			}
			at := cw.n
			err = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: x.Path, Mode: 0o644, Size: x.Size})
			if err == nil {
				_, err = io.Copy(tw, in)
			}
			in.Close()
			if err == nil {
				err = tw.Flush() // the padding of the file's last block
			}
			if err != nil {
				zw.Close()
				return fmt.Errorf("store: packing %s: %w", p, err)
			}
			// the frame ends with the file's record, and the next file starts another
			if err := zw.Close(); err != nil {
				return err
			}
			spans[i] = Span{Offset: at, Size: cw.n - at}
			zw.Reset(cw)
		}
		if err := tw.Close(); err != nil {
			zw.Close()
			return err
		}
		return zw.Close()
	}()
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(out)
		return File{}, nil, err
	}
	return File{Path: PackFile, Size: cw.n, SHA256: hex.EncodeToString(h.Sum(nil))}, spans, nil
}

// Unpack writes the files of e's pack at file into dir (unpack): bonsaiai-dev models hf push,
// which puts an entry on Hugging Face as its files, not as the pack a source holds.
func Unpack(ctx context.Context, file string, e Entry, dir string) error {
	files := filesByPath(e.Files)
	return unpackFile(ctx, file, files, files, dir, nil)
}

// filesByPath are files by their paths.
func filesByPath(files []File) map[string]File {
	m := make(map[string]File, len(files))
	for _, x := range files {
		m[x.Path] = x
	}
	return m
}

// unpackFile is unpack of the file at file: a pack, or a run of one's frames.
func unpackFile(ctx context.Context, file string, want, known map[string]File, dir string, progress func(int64)) error {
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	return unpack(ctx, f, filepath.Base(file), want, known, dir, progress)
}

// unpack writes into dir the files of want that r holds: a pack, or a run of one's frames
// (packTo), named name in the errors. Each is checked against its size and SHA-256, and every
// one of want has to be there. A file of known (the entry's) that is not wanted is passed over
// (it is here already: take); one of neither is an error. progress, if any, is told the bytes
// written so far.
func unpack(ctx context.Context, r io.Reader, name string, want, known map[string]File, dir string, progress func(int64)) error {
	zr, err := zstd.NewReader(r)
	if err != nil {
		return err
	}
	defer zr.Close()
	left := make(map[string]File, len(want))
	for k, x := range want {
		left[k] = x
	}
	var done int64
	tr := tar.NewReader(zr)
	for {
		hd, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Errorf("store: %s: %w", name, err)
		}
		if hd.Typeflag == tar.TypeDir {
			continue
		}
		x, ok := left[hd.Name]
		if !ok && hd.Typeflag == tar.TypeReg {
			_, wanted := want[hd.Name] // a second file of the name is not passed over
			if _, here := known[hd.Name]; here && !wanted {
				continue // a file of the entry that is here already
			}
		}
		if !ok || hd.Typeflag != tar.TypeReg || !fs.ValidPath(hd.Name) {
			return fmt.Errorf("store: %s: %q is not a file of its %s", name, hd.Name, EntryFile)
		}
		delete(left, hd.Name)
		p := filepath.Join(dir, filepath.FromSlash(hd.Name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		// a new file, never one written over: a file of the name here may be a link to another
		// export's (take)
		if err := os.Remove(p); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		out, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return err
		}
		h := sha256.New()
		base := done
		w := &counter{w: io.MultiWriter(out, h), ctx: ctx, bar: func(n, _ int64) {
			if progress != nil {
				progress(base + n)
			}
		}}
		n, err := io.Copy(w, tr)
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
		done += n
		if n != x.Size {
			return fmt.Errorf("store: %s: %s of %d bytes, not the %d of %s", name, x.Path, n, x.Size, EntryFile)
		}
		if got := hex.EncodeToString(h.Sum(nil)); got != x.SHA256 {
			return fmt.Errorf("store: %s: %s has the SHA-256 %s, not %s", name, x.Path, got, x.SHA256)
		}
	}
	for lacking := range left {
		return fmt.Errorf("store: %s holds no %s", name, lacking)
	}
	return nil
}

// packName is where a pack fetched into part is kept until it is unpacked; the runs of a pack
// fetched alone (fetchRuns) are files that start with it.
const packName = ".pack-" + PackFile

// materializePacked is materialize for a packed entry. The files that are here already are not
// fetched (prepare). The rest come from the pack: the runs of its frames that hold them
// (fetchRuns), when the pack is written so (File.Packed) and the source serves spans (Ranger);
// else, and when nothing is here, the pack whole, downloaded into dst.part (a download cut off
// goes on) and unpacked there. dst.part is renamed to dst.
func materializePacked(ctx context.Context, s Source, e Entry, rel, dst string, log io.Writer) error {
	if !SafeKey(e.Pack.Path) || strings.Contains(e.Pack.Path, "/") || len(e.Pack.SHA256) != 64 {
		return fmt.Errorf("store: %s: a pack %q that is not a file of the entry", EntryFile, e.Pack.Path)
	}
	part := dst + ".part"
	need, err := prepare(ctx, e, dst, part, log)
	if err != nil {
		return err
	}
	known := filesByPath(e.Files)
	want := make(map[string]File, len(need))
	var bytes int64
	for _, i := range need {
		want[e.Files[i].Path] = e.Files[i]
		bytes += e.Files[i].Size
	}
	arch := filepath.Join(part, packName)
	have := false
	if fi, err := os.Stat(arch); err == nil && fi.Size() == e.Pack.Size {
		sum, err := FileSHA256(arch)
		have = err == nil && sum == e.Pack.SHA256
	}
	whole := len(need) > 0
	if rg, ok := s.Store.(Ranger); ok && whole && !have && len(need) < len(e.Files) {
		if runs, ok := packRuns(e, need); ok {
			err := fetchRuns(ctx, s, rg, e, rel, dst, runs, log)
			switch {
			case err == nil:
				whole = false
			case errors.Is(err, ErrNoRange) && ctx.Err() == nil:
				if log != nil {
					fmt.Fprintf(log, "%s: %v; downloading the whole of %s\n", s, err, e.Pack.Path)
				}
			default:
				return err
			}
		}
	}
	if whole {
		room := bytes
		if !have {
			room += e.Pack.Size
		}
		if err := cache.Room(room, dst, logf(log)); err != nil {
			return err
		}
		if !have {
			br, set := bar(log, fmt.Sprintf("downloading %s from %s", filepath.Base(dst), s), true)
			if err := getChecked(ctx, s.Store, rel+"/"+e.Pack.Path, e.Pack.SHA256, arch, set); err != nil {
				br.Done("failed")
				return err
			}
			br.Done(rate(e.Pack.Size, br.Elapsed()))
		}
		br, set := bar(log, "unpacking "+filepath.Base(dst), false)
		if err := unpackFile(ctx, arch, want, known, part, func(n int64) { set(n, bytes) }); err != nil {
			br.Done("failed")
			os.Remove(arch) // a pack that does not unpack is fetched again
			return err
		}
		br.Done(rate(bytes, br.Elapsed()))
	}
	// the pack, and what is left of the runs of a fetch cut off before
	if des, err := os.ReadDir(part); err == nil {
		for _, de := range des {
			if strings.HasPrefix(de.Name(), packName) {
				os.Remove(filepath.Join(part, de.Name()))
			}
		}
	}
	if err := WriteEntry(part, e); err != nil {
		return err
	}
	os.RemoveAll(dst)
	return os.Rename(part, dst)
}

// run is a span of a pack that holds files of its entry next to each other, and nothing else:
// the frames (File.Packed) of files, by their indices in the entry.
type run struct {
	span  Span
	files []int
}

// runMost is the size from which a run takes no further file: the runs of a long stretch of the
// pack then come side by side (FetchStreams), and what a run cut off keeps here to go on from
// is no more than this and a file.
const runMost = 256 << 20

// packRuns are the runs of e's pack that hold the files need (indices in e.Files), in the pack's
// order: files next to each other in the pack are one run, up to runMost. false when the pack
// does not say where one of them is (a pack written as one frame), or says what cannot be.
func packRuns(e Entry, need []int) ([]run, bool) {
	if e.Pack == nil || len(need) == 0 {
		return nil, false
	}
	idx := slices.Clone(need)
	for _, i := range idx {
		sp := e.Files[i].Packed
		if sp == nil || sp.Offset < 0 || sp.Size <= 0 || sp.Offset+sp.Size > e.Pack.Size {
			return nil, false
		}
	}
	slices.SortFunc(idx, func(a, b int) int { return cmp.Compare(e.Files[a].Packed.Offset, e.Files[b].Packed.Offset) })
	var runs []run
	for _, i := range idx {
		sp := *e.Files[i].Packed
		if n := len(runs); n > 0 {
			last := &runs[n-1]
			end := last.span.Offset + last.span.Size
			if sp.Offset < end {
				return nil, false // two files in the same bytes
			}
			if sp.Offset == end && last.span.Size < runMost {
				last.span.Size += sp.Size
				last.files = append(last.files, i)
				continue
			}
		}
		runs = append(runs, run{span: sp, files: []int{i}})
	}
	return runs, true
}

// fetchRuns makes in dst.part the files of the runs of e's pack at rel of s: each run is
// downloaded into dst.part (FetchStreams at a time; one cut off goes on), unpacked there, its
// files checked against the entry, and removed.
func fetchRuns(ctx context.Context, s Source, rg Ranger, e Entry, rel, dst string, runs []run, log io.Writer) error {
	part := dst + ".part"
	var fetch, bytes int64
	for _, r := range runs {
		fetch += r.span.Size
		for _, i := range r.files {
			bytes += e.Files[i].Size
		}
	}
	if err := cache.Room(fetch+bytes, dst, logf(log)); err != nil {
		return err
	}
	// the runs of another fetch (other files were here then) are not gone on from
	mine := map[string]bool{}
	name := func(r run) string { return fmt.Sprintf("%s-%d-%d", packName, r.span.Offset, r.span.Size) }
	for _, r := range runs {
		mine[name(r)], mine[name(r)+".part"] = true, true
	}
	if des, err := os.ReadDir(part); err == nil {
		for _, de := range des {
			if strings.HasPrefix(de.Name(), packName) && !mine[de.Name()] {
				os.Remove(filepath.Join(part, de.Name()))
			}
		}
	}
	br, set := bar(log, fmt.Sprintf("downloading %s from %s", filepath.Base(dst), s), true)
	var mu sync.Mutex
	got := make([]int64, len(runs))
	progress := func(k int, n int64) {
		mu.Lock()
		got[k] = n
		var done int64
		for _, g := range got {
			done += g
		}
		mu.Unlock()
		set(done, fetch)
	}
	err := syncx.ForEachIndex(ctx, FetchStreams, len(runs), func(ctx context.Context, k int) error {
		r := runs[k]
		tmp := filepath.Join(part, name(r))
		if fi, err := os.Stat(tmp); err != nil || fi.Size() != r.span.Size {
			os.Remove(tmp)
			if err := rg.GetRange(ctx, rel+"/"+e.Pack.Path, r.span.Offset, r.span.Size, tmp, func(n, _ int64) { progress(k, n) }); err != nil {
				return err
			}
		}
		progress(k, r.span.Size)
		want := make(map[string]File, len(r.files))
		for _, i := range r.files {
			want[e.Files[i].Path] = e.Files[i]
		}
		// a run holds its files alone: any other in it is not the pack the entry describes
		err := unpackFile(ctx, tmp, want, want, part, nil)
		os.Remove(tmp) // one that does not unpack is fetched again
		return err
	})
	if err != nil {
		br.Done("failed")
		return err
	}
	br.Done(rate(fetch, br.Elapsed()))
	return nil
}

// putPacked packs the files of dir (e's) into the work folder, puts the pack in s at rel, and
// removes the rest of the folder there but entry.json and the markers (the files of an entry
// put before unpacked). It returns the pack as a File of the entry, and where each of e's files
// is in it (packTo).
func putPacked(ctx context.Context, s Source, rel, dir string, e Entry) (File, []Span, error) {
	tmp := cache.Sub("work", "pack", cache.Key([]byte(s.String()), []byte(rel))+".tar.zst")
	defer os.Remove(tmp)
	pf, spans, err := packTo(ctx, dir, e, tmp)
	if err != nil {
		return File{}, nil, err
	}
	logQueue("%s: packed %.2f GB into %.2f GB", filepath.Base(dir), float64(e.Bytes())/1e9, float64(pf.Size)/1e9)
	if err := s.Store.Put(ctx, rel+"/"+pf.Path, tmp); err != nil {
		return File{}, nil, err
	}
	return pf, spans, removeAllBut(ctx, s, rel, pf.Path)
}

// removeAllBut removes the files of the folder rel of s but keep, entry.json and the markers.
func removeAllBut(ctx context.Context, s Source, rel, keep string) error {
	keys, err := s.Store.List(ctx, rel+"/")
	if err != nil {
		return err
	}
	for _, k := range keys {
		if k == rel+"/"+keep || k == rel+"/"+EntryFile || isMarker(k) {
			continue
		}
		if err := s.Store.Delete(ctx, k); err != nil {
			return err
		}
	}
	return nil
}

// Copier is a Store that copies an object to another key of its own without its bytes going
// through this machine (a WebDAV COPY, a hard link in a folder).
type Copier interface {
	Copy(ctx context.Context, from, to string) error
}

// copyPack copies into rel the pack of another version of the same export, or of another export
// of the same model and target, that holds the same files (the same Digest): a version raised
// for a change of the recipe or of the tools that left the files as they were (the IRON builds
// are byte for byte the same) is then not packed and sent again, gigabytes over Wi-Fi. It
// returns the pack as a File of the entry and where that entry says each file is in it (by its
// path; none for a pack written as one frame), and false when s cannot copy (Copier) or holds
// no such pack.
func copyPack(ctx context.Context, s Source, rel string, e Entry) (File, map[string]*Span, bool, error) {
	cp, ok := s.Store.(Copier)
	if !ok || len(e.Files) == 0 {
		return File{}, nil, false, nil
	}
	from, old, ok := samePack(ctx, s, rel, e)
	if !ok {
		return File{}, nil, false, nil
	}
	pf := *old.Pack
	if err := cp.Copy(ctx, from+"/"+pf.Path, rel+"/"+PackFile); err != nil {
		// put as it would be without it
		logQueue("%s: copying the pack of %s in %s failed (%v); packing it here", path.Base(path.Dir(rel)), from, s, err)
		return File{}, nil, false, nil
	}
	pf.Path = PackFile
	spans := make(map[string]*Span, len(old.Files))
	for _, f := range old.Files {
		spans[f.Path] = f.Packed
	}
	logQueue("%s: the same files as %s: its pack (%.2f GB) copied in %s, not sent again", path.Base(path.Dir(rel)), from, float64(pf.Size)/1e9, s)
	return pf, spans, true, removeAllBut(ctx, s, rel, PackFile)
}

// samePack finds in s an entry of the model and target of rel, other than rel, with e's files
// and a pack there of its size: its folder and the entry.
func samePack(ctx context.Context, s Source, rel string, e Entry) (string, Entry, bool) {
	parts := strings.Split(rel, "/")
	if len(parts) != 5 {
		return "", Entry{}, false
	}
	keys, err := s.Store.List(ctx, path.Join(parts[:3]...)+"/")
	if err != nil {
		return "", Entry{}, false
	}
	want := e.Digest()
	for _, k := range keys {
		dir, ok := strings.CutSuffix(k, "/"+EntryFile)
		if !ok || dir == rel || strings.Count(dir, "/") != 4 {
			continue
		}
		old, err := ReadEntryAt(ctx, s, dir)
		if err != nil || old.Pack == nil || old.Digest() != want {
			continue
		}
		p := *old.Pack
		if !SafeKey(p.Path) || strings.Contains(p.Path, "/") || len(p.SHA256) != 64 {
			continue
		}
		if n, ok, err := s.Store.Has(ctx, dir+"/"+p.Path); err != nil || !ok || n != p.Size {
			continue
		}
		return dir, old, true
	}
	return "", Entry{}, false
}

// Framed reports whether an entry's pack says where each of its files is (File.Packed), so that
// they are fetched one by one; true for an entry that is not packed.
func (e Entry) Framed() bool {
	if e.Pack == nil {
		return true
	}
	for _, f := range e.Files {
		if f.Packed == nil {
			return false
		}
	}
	return true
}

// framedPack is the name Repack gives a pack written again when the one it replaces is PackFile
// (and the reverse): the new one is put beside the old, entry.json then names it, and the old
// one goes, so that the folder holds an entry.json and the pack it names at every moment.
const framedPack = "files.frames.tar.zst"

// Repack writes again, with a frame for each file (packTo's form), the pack of the entry at rel
// of s that was put as one frame (by a bonsaiai before 2026-12-10), so that a fetch takes from it
// the files it lacks alone: the pack is downloaded, read once and written as frames (its files
// are not unpacked here, but each is checked against the entry as it passes), put beside the old
// one, and entry.json written again with the new pack and where its files are, what else it
// holds kept as it is. The entry's files, and so its Digest, do not change. It reports whether
// it did: not for an entry that is not packed or is framed already.
func Repack(ctx context.Context, s Source, rel string, log io.Writer) (bool, error) {
	raw, err := s.Store.Read(ctx, rel+"/"+EntryFile)
	if err != nil {
		return false, err
	}
	e, err := parseEntry(raw)
	if err != nil {
		return false, err
	}
	if e.Pack == nil || e.Framed() {
		return false, nil
	}
	if !SafeKey(e.Pack.Path) || strings.Contains(e.Pack.Path, "/") || len(e.Pack.SHA256) != 64 {
		return false, fmt.Errorf("store: %s: a pack %q that is not a file of the entry", EntryFile, e.Pack.Path)
	}
	unlock, err := lockWork(ctx, s.String()+"|"+rel)
	if err != nil {
		return false, err
	}
	defer unlock()
	done, err := MarkWriting(ctx, s, rel)
	if err != nil {
		return false, err
	}
	defer done()
	key := cache.Key([]byte(s.String()), []byte(rel))
	old := cache.Sub("work", "pack", key+".old.tar.zst")
	tmp := cache.Sub("work", "pack", key+".tar.zst")
	defer os.Remove(tmp)
	if err := os.MkdirAll(filepath.Dir(old), 0o755); err != nil {
		return false, err
	}
	if err := cache.Room(2*e.Pack.Size, old, logf(log)); err != nil {
		return false, err
	}
	br, set := bar(log, fmt.Sprintf("downloading %s of %s from %s", e.Pack.Path, path.Base(path.Dir(rel)), s), true)
	if err := getChecked(ctx, s.Store, rel+"/"+e.Pack.Path, e.Pack.SHA256, old, set); err != nil {
		br.Done("failed")
		return false, err
	}
	br.Done(rate(e.Pack.Size, br.Elapsed()))
	defer os.Remove(old)
	pf, at, err := framesOf(ctx, old, e, tmp)
	if err != nil {
		return false, err
	}
	pf.Path = PackFile
	if e.Pack.Path == PackFile {
		pf.Path = framedPack
	}
	if err := s.Store.Put(ctx, rel+"/"+pf.Path, tmp); err != nil {
		return false, err
	}
	// entry.json as it is, but for its files (with their places) and its pack
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return false, err
	}
	files := slices.Clone(e.Files)
	for i, f := range files {
		sp := at[f.Path]
		files[i].Packed = &sp
	}
	if doc["files"], err = json.Marshal(files); err != nil {
		return false, err
	}
	if doc["pack"], err = json.Marshal(pf); err != nil {
		return false, err
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return false, err
	}
	if err := s.Store.Write(ctx, rel+"/"+EntryFile, append(b, '\n')); err != nil {
		return false, err
	}
	return true, removeAllBut(ctx, s, rel, pf.Path)
}

// framesOf writes the pack at file (e's, of one frame or any) again at out with a frame for each
// file, as packTo does, in the order the files are in it: each file is checked against its size
// and SHA-256 in e as it passes, and every file of e, and no other, has to be there. It returns
// the new pack as a File of the entry (PackFile) and where each file is in it, by its path.
func framesOf(ctx context.Context, file string, e Entry, out string) (File, map[string]Span, error) {
	in, err := os.Open(file)
	if err != nil {
		return File{}, nil, err
	}
	defer in.Close()
	zr, err := zstd.NewReader(in)
	if err != nil {
		return File{}, nil, err
	}
	defer zr.Close()
	f, err := os.Create(out)
	if err != nil {
		return File{}, nil, err
	}
	sum := sha256.New()
	cw := &counter{w: io.MultiWriter(f, sum), ctx: ctx}
	left := filesByPath(e.Files)
	at := make(map[string]Span, len(e.Files))
	name := filepath.Base(file)
	err = func() error {
		zw, err := zstd.NewWriter(cw, zstd.WithEncoderLevel(zstd.SpeedDefault))
		if err != nil {
			return err
		}
		defer zw.Close()
		tr, tw := tar.NewReader(zr), tar.NewWriter(zw)
		for {
			hd, err := tr.Next()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return fmt.Errorf("store: %s: %w", name, err)
			}
			if hd.Typeflag == tar.TypeDir {
				continue
			}
			x, ok := left[hd.Name]
			if !ok || hd.Typeflag != tar.TypeReg {
				return fmt.Errorf("store: %s: %q is not a file of its %s", name, hd.Name, EntryFile)
			}
			delete(left, hd.Name)
			from := cw.n
			if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: x.Path, Mode: 0o644, Size: x.Size}); err != nil {
				return err
			}
			h := sha256.New()
			n, err := io.Copy(io.MultiWriter(tw, h), tr)
			if err != nil {
				return fmt.Errorf("store: %s: %s: %w", name, x.Path, err)
			}
			if got := hex.EncodeToString(h.Sum(nil)); n != x.Size || got != x.SHA256 {
				return fmt.Errorf("store: %s: %s is %d bytes of the SHA-256 %s, not the %d of %s of %s", name, x.Path, n, got, x.Size, x.SHA256, EntryFile)
			}
			if err := tw.Flush(); err != nil {
				return err
			}
			if err := zw.Close(); err != nil {
				return err
			}
			at[x.Path] = Span{Offset: from, Size: cw.n - from}
			zw.Reset(cw)
		}
		for lacking := range left {
			return fmt.Errorf("store: %s holds no %s", name, lacking)
		}
		if err := tw.Close(); err != nil {
			return err
		}
		return zw.Close()
	}()
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(out)
		return File{}, nil, err
	}
	return File{Path: PackFile, Size: cw.n, SHA256: hex.EncodeToString(sum.Sum(nil))}, at, nil
}
