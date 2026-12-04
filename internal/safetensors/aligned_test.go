package safetensors

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"
)

// WriteAligned puts every tensor's data at a multiple of the alignment from the file's start (so
// at one in the file mapped whole), reads back as written, and fills the gaps with pad tensors.
func TestWriteAligned(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a.safetensors")
	const align = 16384
	a := bytes.Repeat([]byte{1}, 1000)
	b := bytes.Repeat([]byte{2}, 20000)
	c := bytes.Repeat([]byte{3}, 7)
	ts := []Out{
		{Name: "a", DType: "U8", Shape: []int{len(a)}, Size: int64(len(a)), Data: bytes.NewReader(a)},
		{Name: "b", DType: "U8", Shape: []int{len(b)}, Size: int64(len(b)), Data: bytes.NewReader(b)},
		{Name: "c", DType: "U8", Shape: []int{len(c)}, Size: int64(len(c)), Data: bytes.NewReader(c)},
	}
	if err := WriteAligned(path, ts, map[string]string{"format": "test"}, align); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.MapFile(); err != nil {
		t.Fatal(err)
	}
	mapped := len(f.mapped) > 0 // not where there is no mmap (Windows): the data are read
	var base uintptr
	if mapped {
		base = uintptr(unsafe.Pointer(&f.mapped[0]))
	}
	for _, want := range []struct {
		name string
		data []byte
	}{{"a", a}, {"b", b}, {"c", c}} {
		tt, ok := f.Lookup(want.name)
		if !ok {
			t.Fatalf("no %s", want.name)
		}
		if off := f.dataBase + tt.begin; off%align != 0 {
			t.Errorf("%s at %d, not a multiple of %d", want.name, off, align)
		}
		m, err := f.Map(want.name)
		if err != nil {
			t.Fatal(err)
		}
		if mapped && (uintptr(unsafe.Pointer(&m[0]))-base)%align != 0 {
			t.Errorf("%s mapped off the alignment", want.name)
		}
		if !bytes.Equal(m, want.data) {
			t.Errorf("%s reads back otherwise", want.name)
		}
	}
	pads := 0
	for name := range f.tensors {
		if strings.HasPrefix(name, PadPrefix) {
			pads++
		}
	}
	if pads != 2 {
		t.Errorf("%d pad tensors, want 2 (before b and c)", pads)
	}
}
