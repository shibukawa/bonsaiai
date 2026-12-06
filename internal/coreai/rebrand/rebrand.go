// Package rebrand rewrites the conversions made before the rename of hwnpu to bonsaiai
// (2026-12-01) as bonsaiai makes them now, without converting them again: the names the programs
// and their packages carry are all that changed in what the conversions are (the producer of the
// bytecode, its blobs' keys, the descriptions and the metadata keys), so an export made then and
// rewritten here is the bytes of the same export made now (but the creation date of its
// metadata.json). Checked against exports made again (bonsaiai-dev models rebrand -check).
package rebrand

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/coreai/ailower"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"google.golang.org/protobuf/proto"

	"github.com/shibukawa/bonsaiai/internal/coreai/mlirbc"
	"github.com/shibukawa/bonsaiai/internal/mlspec"
)

// The old names and the new.
const (
	oldName = "hwnpu"
	newName = "bonsaiai"
)

// Old reports whether b holds the old name.
func Old(b []byte) bool { return bytes.Contains(b, []byte(oldName)) }

// rename is s with the old name made the new one.
func rename(s string) string { return strings.ReplaceAll(s, oldName, newName) }

var mlirMagic = []byte("ML\xefR")

// Section ids and the version of MLIR bytecode (mlirbc's).
const (
	secString         = 0
	secAttrType       = 2
	secAttrTypeOffset = 3
	mlirVersion       = 6
)

// MLIRB rewrites MLIR bytecode b (a Core AI program's main.mlirb): its producer, its strings
// (the blobs' keys, hwnpu_N) and the attributes of textual form (dense_resource<hwnpu_N>, their
// sizes in the offsets' section) renamed, the other sections as they are, those aligned padded
// again to their alignment of the file as mlirbc's writer pads them.
func MLIRB(b []byte) ([]byte, error) {
	if !bytes.HasPrefix(b, mlirMagic) {
		return nil, errors.New("rebrand: not MLIR bytecode")
	}
	r := &reader{b: b, off: len(mlirMagic)}
	v, err := r.varint()
	if err != nil {
		return nil, err
	}
	if v != mlirVersion {
		return nil, fmt.Errorf("rebrand: MLIR bytecode version %d, not %d", v, mlirVersion)
	}
	i := bytes.IndexByte(b[r.off:], 0)
	if i < 0 {
		return nil, errors.New("rebrand: unterminated producer")
	}
	producer := string(b[r.off : r.off+i])
	r.off += i + 1
	type section struct {
		c     byte
		data  []byte
		align uint64
	}
	var secs []section
	at, off := -1, -1
	for r.off < len(b) {
		c := b[r.off]
		r.off++
		id := c & 0x7f
		n, err := r.varint()
		if err != nil {
			return nil, err
		}
		align := uint64(1)
		if c&0x80 != 0 {
			if align, err = r.varint(); err != nil {
				return nil, err
			}
			for r.off%int(align) != 0 {
				r.off++
			}
		}
		if uint64(len(b)-r.off) < n {
			return nil, fmt.Errorf("rebrand: section %d of %d bytes past the end", id, n)
		}
		data := b[r.off : r.off+int(n)]
		r.off += int(n)
		switch id {
		case secString:
			if data, err = strings6(data); err != nil {
				return nil, err
			}
		case secAttrType:
			at = len(secs)
		case secAttrTypeOffset:
			off = len(secs)
		}
		secs = append(secs, section{c, data, align})
	}
	if at >= 0 && off >= 0 {
		if secs[at].data, secs[off].data, err = attrTypes(secs[at].data, secs[off].data); err != nil {
			return nil, err
		}
	}
	out := &enc{b: append([]byte{}, mlirMagic...)}
	out.varint(v)
	out.b = append(out.b, rename(producer)...)
	out.b = append(out.b, 0)
	for _, s := range secs {
		out.section(s.c, s.data, s.align)
	}
	return out.b, nil
}

// attrTypes are the attributes' and types' section and their offsets' with the entries of
// textual form renamed; those of a dialect's own encoding stay as they are.
func attrTypes(data, offsets []byte) ([]byte, []byte, error) {
	r := &reader{b: offsets}
	nAttrs, err := r.varint()
	if err != nil {
		return nil, nil, err
	}
	nTypes, err := r.varint()
	if err != nil {
		return nil, nil, err
	}
	at, off := &enc{}, &enc{}
	off.varint(nAttrs)
	off.varint(nTypes)
	pos := 0
	for _, total := range []uint64{nAttrs, nTypes} {
		for done := uint64(0); done < total; {
			dialect, err := r.varint()
			if err != nil {
				return nil, nil, err
			}
			n, err := r.varint()
			if err != nil {
				return nil, nil, err
			}
			off.varint(dialect)
			off.varint(n)
			for range n {
				x, err := r.varint()
				if err != nil {
					return nil, nil, err
				}
				size, custom := int(x>>1), x&1 != 0
				if len(data)-pos < size {
					return nil, nil, errors.New("rebrand: an attribute past the section's end")
				}
				e := data[pos : pos+size]
				pos += size
				if custom {
					if Old(e) {
						return nil, nil, errors.New("rebrand: the old name in an attribute of a dialect's own encoding")
					}
					at.b = append(at.b, e...)
					off.varint(x)
					continue
				}
				if size == 0 || e[size-1] != 0 {
					return nil, nil, errors.New("rebrand: an attribute of textual form without its NUL")
				}
				t := rename(string(e[:size-1]))
				at.b = append(at.b, t...)
				at.b = append(at.b, 0)
				off.varint(uint64(len(t)+1) << 1)
			}
			done += n
		}
	}
	if pos != len(data) || r.off != len(offsets) {
		return nil, nil, errors.New("rebrand: bytes after the attributes and types")
	}
	return at.b, off.b, nil
}

// strings6 is the string section data with each string renamed.
func strings6(data []byte) ([]byte, error) {
	r := &reader{b: data}
	n, err := r.varint()
	if err != nil {
		return nil, err
	}
	lens := make([]uint64, n)
	for i := int(n) - 1; i >= 0; i-- { // written last to first
		if lens[i], err = r.varint(); err != nil {
			return nil, err
		}
	}
	strs := make([]string, n)
	for i, l := range lens {
		if l == 0 || uint64(len(data)-r.off) < l {
			return nil, errors.New("rebrand: a string past the section's end")
		}
		strs[i] = rename(string(data[r.off : r.off+int(l)-1]))
		r.off += int(l)
	}
	if r.off != len(data) {
		return nil, errors.New("rebrand: bytes after the strings")
	}
	e := &enc{}
	e.varint(n)
	for i := len(strs) - 1; i >= 0; i-- {
		e.varint(uint64(len(strs[i]) + 1))
	}
	for _, s := range strs {
		e.b = append(e.b, s...)
		e.b = append(e.b, 0)
	}
	return e.b, nil
}

type reader struct {
	b   []byte
	off int
}

// varint reads MLIR bytecode's prefix varint.
func (r *reader) varint() (uint64, error) {
	if r.off >= len(r.b) {
		return 0, errors.New("rebrand: unexpected end")
	}
	c := r.b[r.off]
	r.off++
	if c&1 != 0 {
		return uint64(c >> 1), nil
	}
	if c == 0 {
		if len(r.b)-r.off < 8 {
			return 0, errors.New("rebrand: unexpected end")
		}
		v := binary.LittleEndian.Uint64(r.b[r.off:])
		r.off += 8
		return v, nil
	}
	extra := 0
	for c>>extra&1 == 0 {
		extra++
	}
	if len(r.b)-r.off < extra {
		return 0, errors.New("rebrand: unexpected end")
	}
	var buf [8]byte
	buf[0] = c
	copy(buf[1:], r.b[r.off:r.off+extra])
	r.off += extra
	return binary.LittleEndian.Uint64(buf[:]) >> (extra + 1), nil
}

type enc struct{ b []byte }

// varint writes v as mlirbc's writer does (the fewest bytes).
func (e *enc) varint(v uint64) {
	switch {
	case v < 1<<7:
		e.b = append(e.b, byte(v<<1|1))
	case v >= 1<<56:
		e.b = append(e.b, 0)
		e.b = binary.LittleEndian.AppendUint64(e.b, v)
	default:
		n := 1
		for v >= 1<<(7*(n+1)) {
			n++
		}
		x := (v<<1 | 1) << n
		for i := 0; i <= n; i++ {
			e.b = append(e.b, byte(x>>(8*i)))
		}
	}
}

// section writes a section of header byte c (its id, 0x80 when aligned), padded with 0xcb to
// align of the file.
func (e *enc) section(c byte, data []byte, align uint64) {
	e.b = append(e.b, c)
	e.varint(uint64(len(data)))
	if c&0x80 != 0 {
		e.varint(align)
		for uint64(len(e.b))%align != 0 {
			e.b = append(e.b, 0xcb)
		}
	}
	e.b = append(e.b, data...)
}

// AIModel rewrites the Core AI program at dir (.aimodel): main.mlirb and its main.hash, the
// producer of metadata.json, and bonsaiai's metadata (descriptions, keys). It reports whether
// anything changed, and main.mlirb's size before and after (the manifests' weight_bytes).
func AIModel(dir string) (changed bool, before, after int64, err error) {
	mlirb := filepath.Join(dir, "main.mlirb")
	b, err := os.ReadFile(mlirb)
	if err != nil {
		return false, 0, 0, err
	}
	before, after = int64(len(b)), int64(len(b))
	if Old(b) {
		nb, err := MLIRB(b)
		if err != nil {
			return false, 0, 0, fmt.Errorf("%s: %w", mlirb, err)
		}
		if err := write(mlirb, nb); err != nil {
			return false, 0, 0, err
		}
		h := sha256.Sum256(nb)
		if err := write(filepath.Join(dir, "main.hash"), h[:]); err != nil {
			return false, 0, 0, err
		}
		changed, after = true, int64(len(nb))
	}
	for _, name := range []string{"metadata.json", "bonsaiai-meta.json"} {
		c, err := textFile(filepath.Join(dir, name))
		if err != nil {
			return false, 0, 0, err
		}
		changed = changed || c
	}
	c, err := splitIO(dir)
	if err != nil {
		return false, 0, 0, err
	}
	return changed || c, before, after, nil
}

// splitIO writes the inputs and outputs of each function of a program of several, which an
// earlier bonsaiai kept together in its IOFile ({"Functions": {NAME: {...}}}), in a file of each
// as bonsaiai writes them now (bonsaiai-io-NAME.json: ailower.ReadFunctionIO), and removes the
// one of before.
func splitIO(dir string) (bool, error) {
	path := filepath.Join(dir, ailower.IOFile)
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var old struct{ Functions map[string]ailower.IO }
	if err := json.Unmarshal(b, &old); err != nil || len(old.Functions) == 0 {
		return false, nil // of one function, main: as it is
	}
	keep := false
	for name, io := range old.Functions {
		nb, err := json.MarshalIndent(io, "", "  ")
		if err != nil {
			return false, err
		}
		file := "bonsaiai-io-" + name + ".json"
		if name == "" || name == "main" {
			file, keep = ailower.IOFile, true // the function main's is IOFile itself
		}
		if err := write(filepath.Join(dir, file), nb); err != nil {
			return false, err
		}
	}
	if keep {
		return true, nil
	}
	return true, os.Remove(path)
}

// weightBytes sets, in the manifest at path (a chat model's NAME.parts.json, pretty JSON), the
// weight_bytes of each part whose program sizes has (by its folder) from its size before to
// after: what llm.WritePart records is the program's bytecode's size.
func weightBytes(path string, sizes map[string][2]int64) (bool, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return false, err
	}
	lines := strings.Split(string(b), "\n")
	cur, changed := "", false
	for i, l := range lines {
		t := strings.TrimSpace(l)
		if v, ok := strings.CutPrefix(t, `"path": "`); ok {
			v, _, _ = strings.Cut(v, `"`)
			v, _, _ = strings.Cut(v, "#")
			cur = filepath.Join(filepath.Dir(path), filepath.FromSlash(v))
			continue
		}
		v, ok := strings.CutPrefix(t, `"weight_bytes": `)
		if !ok {
			continue
		}
		num, comma := strings.CutSuffix(v, ",")
		sz, ok := sizes[cur]
		if !ok || num != fmt.Sprint(sz[0]) || sz[0] == sz[1] {
			continue
		}
		end := ""
		if comma {
			end = ","
		}
		lines[i] = l[:strings.Index(l, `"weight_bytes"`)] + fmt.Sprintf(`"weight_bytes": %d%s`, sz[1], end)
		changed = true
	}
	if !changed {
		return false, nil
	}
	return true, write(path, []byte(strings.Join(lines, "\n")))
}

// textFile renames the old name in the text file at path (none: nothing).
func textFile(path string) (bool, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) || err == nil && !Old(b) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, write(path, []byte(rename(string(b))))
}

// MLModel rewrites the Core ML model at path (a package's Data/com.apple.CoreML/model.mlmodel):
// its description's metadata (the description, the author's keys) renamed.
func MLModel(path string) (bool, error) {
	b, err := os.ReadFile(path)
	if err != nil || !Old(b) {
		return false, err
	}
	var m mlspec.Model
	if err := proto.Unmarshal(b, &m); err != nil {
		return false, fmt.Errorf("%s: %w", path, err)
	}
	if md := m.GetDescription().GetMetadata(); md != nil {
		md.ShortDescription = rename(md.ShortDescription)
		md.Author = rename(md.Author)
		md.License = rename(md.License)
		md.VersionString = rename(md.VersionString)
		ud := map[string]string{}
		for k, v := range md.UserDefined {
			ud[rename(k)] = rename(v)
		}
		md.UserDefined = ud
	}
	nb, err := proto.MarshalOptions{Deterministic: true}.Marshal(&m)
	if err != nil {
		return false, err
	}
	if Old(nb) {
		return false, fmt.Errorf("%s: the old name outside the description's metadata", path)
	}
	return true, write(path, nb)
}

// Dir rewrites every Core AI program and Core ML model under dir (an export, a package), and the
// text files bonsaiai writes beside them (manifests, JSON; the parts' weight_bytes of the
// programs rewritten): what changed, relative to dir.
func Dir(dir string) ([]string, error) {
	var changed, manifests []string
	sizes := map[string][2]int64{}
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		var c bool
		switch {
		case d.IsDir() && strings.EqualFold(filepath.Ext(path), ".aimodel"):
			var before, after int64
			if c, before, after, err = AIModel(path); err != nil {
				return err
			}
			sizes[path] = [2]int64{before, after}
			if c {
				changed = append(changed, rel)
			}
			return filepath.SkipDir
		case d.IsDir():
			return nil
		case d.Name() == "model.mlmodel":
			c, err = MLModel(path)
		case d.Name() == "entry.json":
			return nil // the sources' record, written by them
		case strings.HasSuffix(d.Name(), ".json"):
			manifests = append(manifests, path)
			c, err = textFile(path)
		}
		if err != nil {
			return err
		}
		if c {
			changed = append(changed, rel)
		}
		return nil
	})
	if err != nil {
		return changed, err
	}
	for _, m := range manifests {
		c, err := weightBytes(m, sizes)
		if err != nil {
			return changed, err
		}
		if rel, _ := filepath.Rel(dir, m); c && !slices.Contains(changed, rel) {
			changed = append(changed, rel)
		}
	}
	return changed, nil
}

// write writes b to path through a temporary file beside it.
func write(path string, b []byte) error {
	tmp := path + ".rebrand"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Check reports a file under dir that still holds the old name where a name is: a program's
// producer, strings and attributes of textual form (its weights' bytes may hold the letters by
// chance), and the other files bonsaiai writes (JSON, a Core ML model's description) whole. The
// weights' files are not read.
func Check(dir string) error {
	return filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || d.Name() == "entry.json" {
			return err
		}
		switch ext := strings.ToLower(filepath.Ext(p)); {
		case ext == ".bin" || ext == ".safetensors" || ext == ".tables" || ext == ".zst" || ext == ".onnxpart" || ext == ".hash":
			return nil
		case d.Name() == "main.mlirb":
			b, err := os.ReadFile(p)
			if err != nil {
				return err
			}
			f, err := mlirbc.Read(b)
			if err != nil {
				return fmt.Errorf("%s: %w", p, err)
			}
			names := append([]string{f.Producer}, f.Strings...)
			for _, e := range append(slices.Clone(f.Attrs), f.Types...) {
				if !e.Custom {
					names = append(names, string(e.Data))
				}
			}
			for _, n := range names {
				if strings.Contains(n, oldName) {
					return fmt.Errorf("%s still holds %q", p, n)
				}
			}
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if Old(b) {
			return fmt.Errorf("%s still holds the name of before the rename", p)
		}
		return nil
	})
}
