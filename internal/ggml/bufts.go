package ggml

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// A backend's extra buffer types and its threads, through its registry's procedures (as
// llama.cpp's use_extra_bufts): the CPU's repack type lays Q4_0 and Q8_0 weights out in the
// interleaved blocks its ARM kernels (i8mm) read, several times the plain layout's speed.

// BufferType is a ggml_backend_buffer_type_t.
type BufferType uintptr

type regProcs struct {
	once         sync.Once
	err          error
	devReg       func(Device) uintptr
	procAddr     func(uintptr, string) uintptr
	allocFrom    func(Context, BufferType) Buffer
	buftName     func(BufferType) string
	quantChunk   func(Type, *float32, unsafe.Pointer, int64, int64, int64, *float32) uintptr
	hostBuft     func(Device) BufferType
	backendDev   func(Backend) Device
	extraBufts   map[Device]func(Device) *uintptr
	setNThreads  map[uintptr]func(Backend, int32)
	procsByRegMu sync.Mutex
}

var procs regProcs

func (l *Lib) bindRegProcs() error {
	procs.once.Do(func() {
		base, err := dl.OpenInDir(l.Dir + "/" + libName("ggml-base"))
		if err != nil {
			procs.err = err
			return
		}
		for _, b := range []struct {
			fptr any
			name string
		}{
			{&procs.devReg, "ggml_backend_dev_backend_reg"},
			{&procs.procAddr, "ggml_backend_reg_get_proc_address"},
			{&procs.allocFrom, "ggml_backend_alloc_ctx_tensors_from_buft"},
			{&procs.buftName, "ggml_backend_buft_name"},
			{&procs.quantChunk, "ggml_quantize_chunk"},
			{&procs.hostBuft, "ggml_backend_dev_host_buffer_type"},
			{&procs.backendDev, "ggml_backend_get_device"},
		} {
			if err := base.Bind(b.fptr, b.name); err != nil {
				procs.err = fmt.Errorf("ggml: %w", err)
				return
			}
		}
		procs.extraBufts = map[Device]func(Device) *uintptr{}
		procs.setNThreads = map[uintptr]func(Backend, int32){}
	})
	return procs.err
}

// ExtraBufferTypes are the device's extra buffer types (none when its backend has none).
func (l *Lib) ExtraBufferTypes(d Device) ([]BufferType, error) {
	if err := l.bindRegProcs(); err != nil {
		return nil, err
	}
	procs.procsByRegMu.Lock()
	f, ok := procs.extraBufts[d]
	if !ok {
		p := procs.procAddr(procs.devReg(d), "ggml_backend_dev_get_extra_bufts")
		if p != 0 {
			if err := dl.BindAddr(&f, p); err != nil {
				procs.procsByRegMu.Unlock()
				return nil, err
			}
		}
		procs.extraBufts[d] = f
	}
	procs.procsByRegMu.Unlock()
	if f == nil {
		return nil, nil
	}
	arr := unsafe.Pointer(f(d)) // a null-terminated array of buffer types
	var out []BufferType
	for i := uintptr(0); arr != nil; i++ {
		b := *(*uintptr)(unsafe.Add(arr, i*unsafe.Sizeof(uintptr(0))))
		if b == 0 {
			break
		}
		out = append(out, BufferType(b))
	}
	return out, nil
}

// HostBufferType is the device's buffer type in the host's memory that the device reads and
// writes too (0 when it has none): ggml-hexagon's HTP0-HOST, which the CPU's backend reads as its
// own memory.
func (l *Lib) HostBufferType(d Device) (BufferType, error) {
	if err := l.bindRegProcs(); err != nil {
		return 0, err
	}
	return procs.hostBuft(d), nil
}

// BackendDevice is the device of backend b.
func (l *Lib) BackendDevice(b Backend) (Device, error) {
	if err := l.bindRegProcs(); err != nil {
		return 0, err
	}
	return procs.backendDev(b), nil
}

// BufferTypeName is a buffer type's name (CPU_REPACK).
func (l *Lib) BufferTypeName(b BufferType) string {
	if err := l.bindRegProcs(); err != nil {
		return ""
	}
	return procs.buftName(b)
}

// AllocIn allocates the context's tensors in a buffer of type b.
func (c *Ctx) AllocIn(b BufferType) (Buffer, error) {
	if err := c.L.bindRegProcs(); err != nil {
		return 0, err
	}
	buf := procs.allocFrom(c.C, b)
	if buf == 0 {
		return 0, errors.New("ggml: allocating tensors in a buffer type failed")
	}
	return buf, nil
}

// SetThreads sets the threads of a backend of device d that has them (the CPU's).
func (l *Lib) SetThreads(d Device, be Backend, n int) error {
	if err := l.bindRegProcs(); err != nil {
		return err
	}
	reg := procs.devReg(d)
	procs.procsByRegMu.Lock()
	f, ok := procs.setNThreads[reg]
	if !ok {
		if p := procs.procAddr(reg, "ggml_backend_set_n_threads"); p != 0 {
			if err := dl.BindAddr(&f, p); err != nil {
				procs.procsByRegMu.Unlock()
				return err
			}
		}
		procs.setNThreads[reg] = f
	}
	procs.procsByRegMu.Unlock()
	if f == nil {
		return fmt.Errorf("ggml: the backend has no threads to set")
	}
	f(be, int32(n))
	return nil
}

// Quantize writes rows of n values of src as type t into dst (ggml_quantize_chunk: the k-quants'
// own search), weighed by imatrix (n values, an importance matrix's; nil for none). It returns
// the bytes written.
func (l *Lib) Quantize(t Type, src []float32, dst []byte, rows, n int, imatrix []float32) (int, error) {
	if err := l.bindRegProcs(); err != nil {
		return 0, err
	}
	if len(src) < rows*n || len(src) == 0 || len(dst) == 0 {
		return 0, fmt.Errorf("ggml: quantizing %d rows of %d from %d values", rows, n, len(src))
	}
	var im *float32
	if imatrix != nil {
		if len(imatrix) != n {
			return 0, fmt.Errorf("ggml: an importance matrix of %d values for rows of %d", len(imatrix), n)
		}
		im = &imatrix[0]
	}
	return int(procs.quantChunk(t, &src[0], unsafe.Pointer(&dst[0]), 0, int64(rows), int64(n), im)), nil
}
