package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// Section is a reader of a tensor's raw little endian data, for copying it without converting.
func (f *File) Section(name string) (*io.SectionReader, Tensor, error) {
	t, ok := f.tensors[name]
	if !ok {
		return nil, Tensor{}, fmt.Errorf("safetensors: no tensor %q", name)
	}
	return io.NewSectionReader(f.f, f.dataBase+t.begin, t.end-t.begin), t, nil
}

// Offset is where a tensor's data begins in the file (from its start), and its tensor.
func (f *File) Offset(name string) (Tensor, int64, bool) {
	t, ok := f.tensors[name]
	if !ok {
		return Tensor{}, 0, false
	}
	return t, f.dataBase + t.begin, true
}

// Out is a tensor to write: Size bytes of raw little endian data read from Data.
type Out struct {
	Name  string
	DType string
	Shape []int
	Size  int64
	Data  io.Reader
}

// Write writes the tensors to path as one safetensors file, in their order, with metadata (nil
// for none). It writes path.tmp and renames it, so that a file cut off is never taken for whole.
func Write(path string, ts []Out, metadata map[string]string) error {
	hdr := map[string]any{}
	if len(metadata) > 0 {
		hdr["__metadata__"] = metadata
	}
	var off int64
	for _, t := range ts {
		if _, dup := hdr[t.Name]; dup || t.Name == "__metadata__" {
			return fmt.Errorf("safetensors: %s: the tensor %q twice", path, t.Name)
		}
		hdr[t.Name] = header{DType: t.DType, Shape: t.Shape, DataOffsets: []int64{off, off + t.Size}}
		off += t.Size
	}
	raw, err := json.Marshal(hdr)
	if err != nil {
		return err
	}
	// the data starts 8-byte aligned, as the reference writer pads the header with spaces
	for (8+len(raw))%8 != 0 {
		raw = append(raw, ' ')
	}
	return writeFile(path, raw, ts)
}

// PadPrefix begins the names of the tensors WriteAligned fills the gaps between the others with
// (U8, of the gap's bytes): the file stays one other readers take, whose tensors cover the data
// without holes.
const PadPrefix = "__pad__."

// WriteAligned is Write with the data of every tensor beginning at a multiple of align bytes
// from the file's start (a power of two, at least 8): the file mapped whole (mmap) has each
// tensor on its own pages, wired, read ahead and dropped page by page without its neighbours'.
// The header is padded with spaces, the gaps filled with tensors named PadPrefix+N.
func WriteAligned(path string, ts []Out, metadata map[string]string, align int64) error {
	if align < 8 || align&(align-1) != 0 {
		return fmt.Errorf("safetensors: %s: an alignment of %d bytes is not a power of two of at least 8", path, align)
	}
	// the header's size depends on the offsets, which depend on where the data begins: the data
	// begins at a multiple of align past a header written with room to spare, then padded
	build := func(base int64) ([]Out, []byte, error) {
		hdr := map[string]any{}
		if len(metadata) > 0 {
			hdr["__metadata__"] = metadata
		}
		var out []Out
		var off int64
		pads := 0
		for _, t := range ts {
			if _, dup := hdr[t.Name]; dup || t.Name == "__metadata__" {
				return nil, nil, fmt.Errorf("safetensors: %s: the tensor %q twice", path, t.Name)
			}
			if gap := (align - (base+off)%align) % align; gap > 0 && t.Size > 0 {
				name := fmt.Sprintf("%s%d", PadPrefix, pads)
				pads++
				hdr[name] = header{DType: "U8", Shape: []int{int(gap)}, DataOffsets: []int64{off, off + gap}}
				out = append(out, Out{Name: name, DType: "U8", Shape: []int{int(gap)}, Size: gap, Data: zeros{}})
				off += gap
			}
			hdr[t.Name] = header{DType: t.DType, Shape: t.Shape, DataOffsets: []int64{off, off + t.Size}}
			out = append(out, t)
			off += t.Size
		}
		raw, err := json.Marshal(hdr)
		return out, raw, err
	}
	base := align
	for {
		out, raw, err := build(base)
		if err != nil {
			return err
		}
		if int64(8+len(raw)) > base {
			base = (int64(8+len(raw)) + align - 1) / align * align
			continue
		}
		for int64(8+len(raw)) < base {
			raw = append(raw, ' ')
		}
		return writeFile(path, raw, out)
	}
}

// zeros reads zero bytes.
type zeros struct{}

func (zeros) Read(b []byte) (int, error) {
	clear(b)
	return len(b), nil
}

// writeFile writes the header raw and the tensors' data to path through path.tmp.
func writeFile(path string, raw []byte, ts []Out) error {
	tmp := path + ".tmp"
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	err = func() error {
		if err := binary.Write(f, binary.LittleEndian, uint64(len(raw))); err != nil {
			return err
		}
		if _, err := f.Write(raw); err != nil {
			return err
		}
		for _, t := range ts {
			n, err := io.Copy(f, io.LimitReader(t.Data, t.Size))
			if err != nil {
				return fmt.Errorf("%s: %w", t.Name, err)
			}
			if n != t.Size {
				return fmt.Errorf("%s: %d bytes of %d", t.Name, n, t.Size)
			}
		}
		return f.Close()
	}()
	if err != nil {
		f.Close()
		os.Remove(tmp)
		return fmt.Errorf("safetensors: %s: %w", path, err)
	}
	return os.Rename(tmp, path)
}
