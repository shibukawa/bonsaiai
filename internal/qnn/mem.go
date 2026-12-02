//go:build arm64

package qnn

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// memDescriptor is Qnn_MemDescriptor_t: the shape (numDim, dimSize, shapeConfig), the data type,
// the memory type and its info (QNN_MEM_TYPE_ION: the file descriptor).
type memDescriptor struct {
	NumDim      uint32
	_           uint32
	DimSize     *uint32
	ShapeConfig *byte
	DataType    uint32
	MemType     uint32
	FD          int32
	_           int32
	_           uintptr
}

const memTypeION = 1 // QNN_MEM_TYPE_ION

// rpcmem is the FastRPC shared memory of the NPU driver (libcdsprpc.dll beside HtpUsrDrv.dll):
// host memory the HTP maps, so that a tensor registered on it (QnnMem_register) is read and
// written in place, not copied in and out of each call as a client buffer is.
type rpcmem struct {
	alloc func(heap int32, flags uint32, size int32) unsafe.Pointer
	free  func(p unsafe.Pointer)
	toFD  func(p unsafe.Pointer) int32
}

var (
	rpcOnce sync.Once
	rpc     *rpcmem
	rpcErr  error
)

const rpcmemHeapSystem = 25 // RPCMEM_HEAP_ID_SYSTEM

// RPCMemFlags are rpcmem_alloc's flags: RPCMEM_DEFAULT_FLAGS (1, cached).
var RPCMemFlags uint32 = 1

func loadRPCMem(b *Backend) (*rpcmem, error) {
	rpcOnce.Do(func() {
		path := rpcmemLibrary(b)
		if path == "" {
			rpcErr = errors.New("qnn: no libcdsprpc.dll (shared memory) beside the NPU driver")
			return
		}
		lib, err := dl.Open(path)
		if err != nil {
			rpcErr = err
			return
		}
		r := &rpcmem{}
		var initFn func()
		for _, f := range []struct {
			p    any
			name string
		}{{&r.alloc, "rpcmem_alloc"}, {&r.free, "rpcmem_free"}, {&r.toFD, "rpcmem_to_fd"}, {&initFn, "rpcmem_init"}} {
			if err := lib.Bind(f.p, f.name); err != nil {
				rpcErr = err
				return
			}
		}
		initFn()
		rpc = r
	})
	return rpc, rpcErr
}

// Shared is a tensor's memory shared with the HTP: rpcmem registered with a context for one
// shape and data type. A tensor of the graph set to it (Tensor.SetShared) is read and written
// in place.
type Shared struct {
	c      *Context
	p      unsafe.Pointer
	size   int
	handle unsafe.Pointer
}

// NewShared allocates size bytes of shared memory and registers them with c for tensors of the
// data type and dimensions given.
func (c *Context) NewShared(dataType uint32, dims []uint32) (*Shared, error) {
	r, err := loadRPCMem(c.b)
	if err != nil {
		return nil, err
	}
	size := dataSize(dataType)
	for _, d := range dims {
		size *= int(d)
	}
	p := r.alloc(rpcmemHeapSystem, RPCMemFlags, int32(size))
	if p == nil {
		return nil, fmt.Errorf("qnn: rpcmem_alloc of %d bytes failed", size)
	}
	fd := r.toFD(p)
	if fd < 0 {
		r.free(p)
		return nil, fmt.Errorf("qnn: rpcmem_to_fd failed")
	}
	ds := append([]uint32(nil), dims...)
	desc := &memDescriptor{NumDim: uint32(len(ds)), DimSize: &ds[0], DataType: dataType, MemType: memTypeION, FD: fd}
	s := &Shared{c: c, p: p, size: size}
	err = c.b.api.check("QnnMem_register", c.b.api.memRegister(c.h, desc, 1, &s.handle))
	runtime.KeepAlive(ds)
	if err != nil {
		r.free(p)
		return nil, err
	}
	return s, nil
}

// Bytes is the memory, which the host reads and writes between the calls.
func (s *Shared) Bytes() []byte { return unsafe.Slice((*byte)(s.p), s.size) }

// Close deregisters and frees the memory.
func (s *Shared) Close() error {
	if s.p == nil {
		return nil
	}
	err := s.c.b.api.check("QnnMem_deRegister", s.c.b.api.memDeRegister(&s.handle, 1))
	rpc.free(s.p)
	s.p = nil
	return err
}

// SetShared points t at the registered memory s.
func (t *Tensor) SetShared(s *Shared) {
	t.V2.MemType = MemMemHandle
	t.V2.Data = s.handle
	t.V2.DataSize = 0
}

func dataSize(dt uint32) int {
	switch dt & 0xFF {
	case 0x08:
		return 1
	case 0x16:
		return 2
	case 0x32:
		return 4
	}
	return 2
}
