//go:build arm64 || amd64

package qnn

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// System is a loaded QnnSystem library (QnnSystem.dll / libQnnSystem.so): it reads context
// binaries without a backend.
type System struct {
	Lib     *dl.Library
	Version Version

	contextCreate        func(h *uintptr) uint64
	contextGetBinaryInfo func(h uintptr, buf unsafe.Pointer, size uint64, info *unsafe.Pointer, infoSize *uint64) uint64
	contextFree          func(h uintptr) uint64
}

// LoadSystem opens QnnSystem and binds its system interface (QnnSystemInterface.h, QAIRT 2.52).
func LoadSystem(path string) (*System, error) {
	lib, err := dl.Open(path)
	if err != nil {
		return nil, err
	}
	var getProviders func(list *unsafe.Pointer, n *uint32) uint64
	if err := lib.Bind(&getProviders, "QnnSystemInterface_getProviders"); err != nil {
		return nil, err
	}
	var list unsafe.Pointer
	var n uint32
	if h := getProviders(&list, &n); h != 0 {
		return nil, &Error{Op: "QnnSystemInterface_getProviders", Code: h & 0xFFFF}
	}
	if n == 0 || list == nil {
		return nil, errors.New("qnn: QnnSystemInterface_getProviders returned no provider")
	}
	// QnnSystemInterface_t: backendId, providerName, systemApiVersion, then the table at 32.
	p := *(*unsafe.Pointer)(list)
	s := &System{Lib: lib, Version: *(*Version)(unsafe.Add(p, 16))}
	table := unsafe.Slice((*uintptr)(unsafe.Add(p, 32)), 4)
	for i, f := range []any{&s.contextCreate, &s.contextGetBinaryInfo, nil, &s.contextFree} {
		if f == nil {
			continue
		}
		if err := dl.BindAddr(f, table[i]); err != nil {
			return nil, fmt.Errorf("qnn: system interface entry %d: %w", i, err)
		}
	}
	return s, nil
}

// TensorInfo is a graph tensor described in a context binary.
type TensorInfo struct {
	ID       uint32
	Name     string
	Type     uint32
	DataType uint32
	Dims     []uint32
}

// GraphInfo is a graph of a context binary.
type GraphInfo struct {
	Name    string
	Inputs  []TensorInfo
	Outputs []TensorInfo
}

// BinaryInfo is the table of contents of a context binary.
type BinaryInfo struct {
	Version            uint32 // QnnSystemContext_BinaryInfoVersion_t
	BackendID          uint32
	BuildID            string
	CoreAPI, Backend   Version
	SocVersion         string
	ContextBlobVersion Version
	ContextBlobSize    uint64
	SocModel           uint32 // version 3 only
	Graphs             []GraphInfo
}

// BinaryInfo reads the table of contents of a context binary.
func (s *System) BinaryInfo(bin []byte) (*BinaryInfo, error) {
	if len(bin) == 0 {
		return nil, errors.New("qnn: empty context binary")
	}
	var h uintptr
	if c := s.contextCreate(&h); c != 0 {
		return nil, &Error{Op: "QnnSystemContext_create", Code: c & 0xFFFF}
	}
	defer s.contextFree(h)
	// QnnSystemContext_getBinaryInfo may keep pointers into the buffer: read from a copy that
	// outlives the parse below.
	buf := append([]byte(nil), bin...)
	var info unsafe.Pointer
	var infoSize uint64
	if c := s.contextGetBinaryInfo(h, unsafe.Pointer(&buf[0]), uint64(len(buf)), &info, &infoSize); c != 0 {
		return nil, &Error{Op: "QnnSystemContext_getBinaryInfo", Code: c & 0xFFFF}
	}
	out, err := parseBinaryInfo(info)
	runtime.KeepAlive(buf)
	return out, err
}

func parseBinaryInfo(p unsafe.Pointer) (*BinaryInfo, error) {
	u32 := func(off uintptr) uint32 { return *(*uint32)(unsafe.Add(p, off)) }
	ptr := func(off uintptr) unsafe.Pointer { return *(*unsafe.Pointer)(unsafe.Add(p, off)) }
	ver := func(off uintptr) Version { return *(*Version)(unsafe.Add(p, off)) }
	bi := &BinaryInfo{Version: u32(0)}
	const u = 8 // the union after the version
	bi.BackendID = u32(u + 0)
	bi.BuildID = gostr((*byte)(ptr(u + 8)))
	bi.CoreAPI = ver(u + 16)
	bi.Backend = ver(u + 28)
	bi.SocVersion = gostr((*byte)(ptr(u + 40)))
	var numGraphs uint32
	var graphs unsafe.Pointer
	switch bi.Version {
	case 1, 2:
		bi.ContextBlobVersion = ver(u + 60)
		bi.ContextBlobSize = *(*uint64)(unsafe.Add(p, u+88))
		numGraphs, graphs = u32(u+112), ptr(u+120)
	case 3:
		bi.ContextBlobVersion = ver(u + 48)
		bi.ContextBlobSize = *(*uint64)(unsafe.Add(p, u+64))
		numGraphs, graphs = u32(u+88), ptr(u+96)
		bi.SocModel = u32(u + 128)
	default:
		return nil, fmt.Errorf("qnn: context binary info version %d", bi.Version)
	}
	const graphInfoSize = 88 // QnnSystemContext_GraphInfo_t holding a GraphInfoV3_t
	for i := uint32(0); i < numGraphs; i++ {
		g := unsafe.Add(graphs, uintptr(i)*graphInfoSize)
		gp := func(off uintptr) unsafe.Pointer { return *(*unsafe.Pointer)(unsafe.Add(g, 8+off)) }
		gu := func(off uintptr) uint32 { return *(*uint32)(unsafe.Add(g, 8+off)) }
		bi.Graphs = append(bi.Graphs, GraphInfo{
			Name:    gostr((*byte)(gp(0))),
			Inputs:  tensorInfos((*Tensor)(gp(16)), gu(8)),
			Outputs: tensorInfos((*Tensor)(gp(32)), gu(24)),
		})
	}
	return bi, nil
}

func tensorInfos(t *Tensor, n uint32) []TensorInfo {
	if t == nil || n == 0 {
		return nil
	}
	var out []TensorInfo
	for _, x := range unsafe.Slice(t, n) {
		ti := TensorInfo{ID: x.V2.ID, Name: gostr(x.V2.Name), Type: x.V2.Type, DataType: x.V2.DataType}
		if x.V2.Dimensions != nil {
			ti.Dims = append([]uint32(nil), unsafe.Slice(x.V2.Dimensions, x.V2.Rank)...)
		}
		out = append(out, ti)
	}
	return out
}
