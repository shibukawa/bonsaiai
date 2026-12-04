//go:build unix || windows

package safetensors

import (
	"fmt"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/binview"
)

// Map returns a tensor's raw data in the file mapped into memory (read only), without reading it:
// the system reads the pages as they are touched and may drop them again, so a checkpoint larger
// than what is free can be run from (gpt-oss's experts). The slice stays valid until Close.
func (f *File) Map(name string) ([]byte, error) {
	t, ok := f.tensors[name]
	if !ok {
		return nil, fmt.Errorf("safetensors: no tensor %q", name)
	}
	if err := f.MapFile(); err != nil {
		return nil, err
	}
	return f.mapped[f.dataBase+t.begin : f.dataBase+t.end : f.dataBase+t.end], nil
}

// MappedAt is the file offset of b when b is in the file's mapping (Map).
func (f *File) MappedAt(b []byte) (int64, bool) {
	if f.mapped == nil || len(b) == 0 {
		return 0, false
	}
	base := uintptr(unsafe.Pointer(unsafe.SliceData(f.mapped)))
	p := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	if p < base || p+uintptr(len(b)) > base+uintptr(len(f.mapped)) {
		return 0, false
	}
	return int64(p - base), true
}

// MapFloat32 is an F32 tensor's values in the file mapped into memory (Map), read only and valid
// until Close: neither read nor copied, for a table the host only reads. ok is false for a tensor
// of another type, or one whose values do not lie as this machine's float32 do (big-endian, or
// not 4-byte aligned in the file); the caller reads it (Float32) then.
func (f *File) MapFloat32(name string) (v []float32, ok bool, err error) {
	t, found := f.tensors[name]
	if !found {
		return nil, false, fmt.Errorf("safetensors: no tensor %q", name)
	}
	if t.DType != "F32" || !binview.NativeLE || (f.dataBase+t.begin)%4 != 0 {
		return nil, false, nil
	}
	b, err := f.Map(name)
	if err != nil {
		return nil, false, err
	}
	v, ok = binview.NativeLEView[float32](b)
	return v, ok, nil
}
