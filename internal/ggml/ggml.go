// Package ggml binds the parts of ggml (llama.cpp's tensor library) BonsaiAI builds its own graphs
// with, through purego: the host libraries ggml-base, ggml and a backend (ggml-hexagon on
// Snapdragon) at the llama.cpp commit GenieX pins, whose DSP side is GenieX's Microsoft-signed
// bundle beside them (docs/design/qualcomm-hexagon.md). No cgo: windows/arm64 passes float
// arguments in registers through purego's own trampoline.
package ggml

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// EnvDir names the folder of the host libraries (and the DSP files beside ggml-hexagon) in
// development (go run ./tools/ggml/bundle -dir DIR makes one); the installer puts them in ggml
// beside the executables, and the release's zip appends them to bonsaiaid, which extracts them
// (native.go).
const EnvDir = "BONSAIAI_GGML_LIB"

// Type is ggml's enum ggml_type.
type Type int32

// The types BonsaiAI uses (ggml.h).
const (
	F32  Type = 0
	F16  Type = 1
	Q4_0 Type = 2
	Q3_K Type = 11
	Q8_0 Type = 8
	Q6_K Type = 14
	// Q5_0 is 5.5 bits a weight in blocks of 32; IQ4_NL 4.5 as Q4_0, on a non-linear grid.
	Q5_0   Type = 6
	IQ4_NL Type = 20
	// MXFP4 is 4.25 bits a weight: blocks of 32 FP4 (E2M1) values with a power-of-two scale.
	MXFP4 Type = 39
	I32   Type = 26
	I64   Type = 27
)

// Status is ggml's enum ggml_status (0 success).
type Status int32

// TensorHeader mirrors the start of struct ggml_tensor (ggml.h at the pinned commit): its type,
// buffer, shape and strides. The rest of the struct is ggml's.
type TensorHeader struct {
	Type   Type
	_      int32
	Buffer uintptr
	Ne     [4]int64   // elements by dimension, the innermost first
	Nb     [4]uintptr // strides in bytes
}

// Tensor is a tensor of a context (memory ggml owns; nil for none).
type Tensor = *TensorHeader

// Handles of ggml's objects.
type (
	Context uintptr
	Graph   uintptr
	Backend uintptr
	Buffer  uintptr
	Device  uintptr
)

// initParams is struct ggml_init_params. At 24 bytes it is passed by reference to a copy (AAPCS64),
// so ggml_init is bound with a pointer.
type initParams struct {
	memSize   uintptr
	memBuffer uintptr
	noAlloc   bool
}

// Lib is the loaded libraries' functions.
type Lib struct {
	Dir string
	ops

	init            func(*initParams) Context
	free            func(Context)
	tensorOverhead  func() uintptr
	graphOverhead   func() uintptr
	newTensor2D     func(Context, Type, int64, int64) Tensor
	mulMat          func(Context, Tensor, Tensor) Tensor
	newGraph        func(Context) Graph
	buildForward    func(Graph, Tensor)
	devCount        func() uintptr
	devGet          func(uintptr) Device
	devName         func(Device) string
	devDescription  func(Device) string
	devInit         func(Device, uintptr) Backend
	backendName     func(Backend) string
	backendFree     func(Backend)
	allocCtxTensors func(Context, Backend) Buffer
	bufferFree      func(Buffer)
	tensorSet       func(Tensor, unsafe.Pointer, uintptr, uintptr)
	tensorGet       func(Tensor, unsafe.Pointer, uintptr, uintptr)
	graphCompute    func(Backend, Graph) Status
	synchronize     func(Backend)
}

func libName(base string) string {
	switch runtime.GOOS {
	case "windows":
		return base + ".dll"
	case "darwin":
		return "lib" + base + ".dylib"
	}
	return "lib" + base + ".so"
}

var (
	loadOnce sync.Once
	loaded   *Lib
	loadErr  error
)

// Load loads the libraries once a process, from dir, else EnvDir, else the installer's folder
// beside the executable or the zip a release appends to bonsaiaid (bundleDir).
func Load(dir string) (*Lib, error) {
	loadOnce.Do(func() {
		if dir == "" {
			dir = os.Getenv(EnvDir)
		}
		if dir == "" {
			if dir, loadErr = bundleDir(); loadErr != nil {
				return
			}
		}
		if dir == "" {
			loadErr = fmt.Errorf("ggml: no libraries (no %s folder beside this executable, none appended to this release's bonsaiaid; set %s)", InstalledDir, EnvDir)
			return
		}
		loaded, loadErr = load(dir)
	})
	return loaded, loadErr
}

func load(dir string) (*Lib, error) {
	// ggml-base first, then ggml: a backend loaded later finds them already in the process, since
	// LoadLibrary does not search the folder of the library that imports them.
	base, err := dl.OpenInDir(filepath.Join(dir, libName("ggml-base")))
	if err != nil {
		return nil, err
	}
	core, err := dl.OpenInDir(filepath.Join(dir, libName("ggml")))
	if err != nil {
		return nil, err
	}
	l := &Lib{Dir: dir}
	binds := []struct {
		lib  *dl.Library
		fptr any
		name string
	}{
		{base, &l.init, "ggml_init"},
		{base, &l.free, "ggml_free"},
		{base, &l.tensorOverhead, "ggml_tensor_overhead"},
		{base, &l.graphOverhead, "ggml_graph_overhead"},
		{base, &l.newTensor2D, "ggml_new_tensor_2d"},
		{base, &l.mulMat, "ggml_mul_mat"},
		{base, &l.newGraph, "ggml_new_graph"},
		{base, &l.buildForward, "ggml_build_forward_expand"},
		{core, &l.devCount, "ggml_backend_dev_count"},
		{core, &l.devGet, "ggml_backend_dev_get"},
		{base, &l.devName, "ggml_backend_dev_name"},
		{base, &l.devDescription, "ggml_backend_dev_description"},
		{base, &l.devInit, "ggml_backend_dev_init"},
		{base, &l.backendName, "ggml_backend_name"},
		{base, &l.backendFree, "ggml_backend_free"},
		{base, &l.allocCtxTensors, "ggml_backend_alloc_ctx_tensors"},
		{base, &l.bufferFree, "ggml_backend_buffer_free"},
		{base, &l.tensorSet, "ggml_backend_tensor_set"},
		{base, &l.tensorGet, "ggml_backend_tensor_get"},
		{base, &l.graphCompute, "ggml_backend_graph_compute"},
		{base, &l.synchronize, "ggml_backend_synchronize"},
	}
	for _, b := range binds {
		if err := b.lib.Bind(b.fptr, b.name); err != nil {
			return nil, fmt.Errorf("ggml: %w", err)
		}
	}
	if err := l.ops.bind(base); err != nil {
		return nil, err
	}
	return l, nil
}

// Devices lists the devices of every backend ggml registered. GenieX's ggml links its backends
// (Hexagon, OpenCL, CPU) rather than loading them as plugins, so they are there once it loads.
func (l *Lib) Devices() []Device {
	n := l.devCount()
	ds := make([]Device, 0, n)
	for i := range n {
		ds = append(ds, l.devGet(i))
	}
	return ds
}

// DeviceByName finds a device by its name (HTP0).
func (l *Lib) DeviceByName(name string) (Device, error) {
	for _, d := range l.Devices() {
		if l.devName(d) == name {
			return d, nil
		}
	}
	return 0, fmt.Errorf("ggml: no device %s", name)
}

// DeviceName and DeviceDescription are a device's.
func (l *Lib) DeviceName(d Device) string        { return l.devName(d) }
func (l *Lib) DeviceDescription(d Device) string { return l.devDescription(d) }

// Open starts a backend on a device.
func (l *Lib) Open(d Device) (Backend, error) {
	b := l.devInit(d, 0)
	if b == 0 {
		return 0, fmt.Errorf("ggml: device %s did not start", l.devName(d))
	}
	return b, nil
}

// BackendName is a backend's.
func (l *Lib) BackendName(b Backend) string { return l.backendName(b) }

// Close frees a backend.
func (l *Lib) Close(b Backend) { l.backendFree(b) }

// NewContext makes a context for metadata only (no_alloc): tensors' data live in backend buffers.
func (l *Lib) NewContext(tensors int, graphs int) (Context, error) {
	p := initParams{memSize: uintptr(tensors)*l.tensorOverhead() + uintptr(graphs)*l.graphOverhead(), noAlloc: true}
	c := l.init(&p)
	if c == 0 {
		return 0, errors.New("ggml: ggml_init failed")
	}
	return c, nil
}

// Free frees a context.
func (l *Lib) Free(c Context) { l.free(c) }

// NewTensor2D makes a tensor of ne0 columns (the inner dimension) and ne1 rows.
func (l *Lib) NewTensor2D(c Context, t Type, ne0, ne1 int64) Tensor {
	return l.newTensor2D(c, t, ne0, ne1)
}

// MulMat is ggml_mul_mat: a [K, N] and b [K, M] give [N, M].
func (l *Lib) MulMat(c Context, a, b Tensor) Tensor { return l.mulMat(c, a, b) }

// NewGraph makes a graph of the default size with t as its output.
func (l *Lib) NewGraph(c Context, outs ...Tensor) Graph {
	g := l.newGraph(c)
	for _, t := range outs {
		l.buildForward(g, t)
	}
	return g
}

// Alloc places a context's tensors in one buffer of the backend.
func (l *Lib) Alloc(c Context, b Backend) (Buffer, error) {
	buf := l.allocCtxTensors(c, b)
	if buf == 0 {
		return 0, errors.New("ggml: allocating tensors failed")
	}
	return buf, nil
}

// FreeBuffer frees a buffer.
func (l *Lib) FreeBuffer(b Buffer) { l.bufferFree(b) }

// Set copies data into a tensor.
func Set[T any](l *Lib, t Tensor, data []T) {
	if len(data) == 0 {
		return
	}
	l.tensorSet(t, unsafe.Pointer(&data[0]), 0, uintptr(len(data))*unsafe.Sizeof(data[0]))
	runtime.KeepAlive(data)
}

// Get copies a tensor's data out.
func Get[T any](l *Lib, t Tensor, data []T) {
	if len(data) == 0 {
		return
	}
	l.tensorGet(t, unsafe.Pointer(&data[0]), 0, uintptr(len(data))*unsafe.Sizeof(data[0]))
	runtime.KeepAlive(data)
}

// Compute runs a graph on a backend.
func (l *Lib) Compute(b Backend, g Graph) error {
	if s := l.graphCompute(b, g); s != 0 {
		return fmt.Errorf("ggml: graph compute: status %d", s)
	}
	return nil
}

// Sync waits for a backend's work.
func (l *Lib) Sync(b Backend) { l.synchronize(b) }

// GetAt copies len(data) elements out of a tensor from a byte offset.
func GetAt[T any](l *Lib, t Tensor, off uintptr, data []T) {
	if len(data) == 0 {
		return
	}
	l.tensorGet(t, unsafe.Pointer(&data[0]), off, uintptr(len(data))*unsafe.Sizeof(data[0]))
	runtime.KeepAlive(data)
}

// SetAt copies data into a tensor at a byte offset.
func SetAt[T any](l *Lib, t Tensor, off uintptr, data []T) {
	if len(data) == 0 {
		return
	}
	l.tensorSet(t, unsafe.Pointer(&data[0]), off, uintptr(len(data))*unsafe.Sizeof(data[0]))
	runtime.KeepAlive(data)
}
