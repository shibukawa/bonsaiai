//go:build arm64 || amd64

package qnn

import (
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// LibEnv names the QnnHtp front end to load (a path to QnnHtp.dll or libQnnHtp.so).
const LibEnv = "BONSAIAI_QNN_LIB"

// Backend IDs (QNN_BACKEND_ID_*).
const BackendIDHTP = 6

// Entry indices in QNN_INTERFACE_VER_TYPE (QAIRT 2.52, QnnInterface.h).
const (
	fnBackendCreate           = 1
	fnBackendGetBuildID       = 4
	fnBackendFree             = 8
	fnContextCreate           = 9
	fnContextGetBinarySize    = 11
	fnContextGetBinary        = 12
	fnContextCreateFromBinary = 13
	fnContextFree             = 14
	fnGraphCreate             = 15
	fnGraphAddNode            = 18
	fnGraphFinalize           = 19
	fnGraphRetrieve           = 20
	fnGraphExecute            = 21
	fnTensorCreateContext     = 23
	fnTensorCreateGraphTensor = 24
	fnLogCreate               = 25
	fnLogFree                 = 27
	fnProfileCreate           = 28
	fnProfileGetEvents        = 30
	fnProfileGetSubEvents     = 31
	fnProfileGetEventData     = 32
	fnProfileFree             = 34
	fnMemRegister             = 35
	fnMemDeRegister           = 36
	fnDeviceGetPlatformInfo   = 37
	fnDeviceFreePlatformInfo  = 38
	fnDeviceCreate            = 40
	fnDeviceFree              = 43
	fnErrorGetMessage         = 48
	fnContextValidateBinary   = 54
	numEntries                = 55 // the entries this package binds lie below this index
)

// interfaceHeader is the start of QnnInterface_t; the function table follows at offset 40.
type interfaceHeader struct {
	BackendID    uint32
	_            uint32
	ProviderName *byte
	APIVersion   APIVersion
}

// Error is a failed QNN call.
type Error struct {
	Op      string
	Code    uint64 // QNN_GET_ERROR_CODE of the handle
	Message string
}

func (e *Error) Error() string {
	if e.Message != "" {
		return fmt.Sprintf("qnn: %s: error %d (%s)", e.Op, e.Code, e.Message)
	}
	return fmt.Sprintf("qnn: %s: error %d", e.Op, e.Code)
}

// API is a loaded QnnHtp front end with its HTP interface bound.
type API struct {
	Lib          *dl.Library
	ProviderName string
	Version      APIVersion

	backendCreate           func(logger, config uintptr, backend *uintptr) uint64
	backendGetBuildID       func(id **byte) uint64
	backendFree             func(backend uintptr) uint64
	contextCreate           func(backend, device, config uintptr, ctx *uintptr) uint64
	contextGetBinarySize    func(ctx uintptr, size *uint64) uint64
	contextGetBinary        func(ctx uintptr, buf unsafe.Pointer, size uint64, written *uint64) uint64
	contextCreateFromBinary func(backend, device, config uintptr, buf unsafe.Pointer, size uint64, ctx *uintptr, profile uintptr) uint64
	contextValidateBinary   func(backend, device, config uintptr, buf unsafe.Pointer, size uint64) uint64
	contextFinalize         func(ctx, profile uintptr) uint64
	contextFree             func(ctx, profile uintptr) uint64
	graphCreate             func(ctx uintptr, name *byte, config **GraphConfig, graph *uintptr) uint64
	graphAddNode            func(graph uintptr, op *OpConfig) uint64
	graphFinalize           func(graph, profile, signal uintptr) uint64
	graphRetrieve           func(ctx uintptr, name *byte, graph *uintptr) uint64
	graphExecute            func(graph uintptr, in *Tensor, nIn uint32, out *Tensor, nOut uint32, profile, signal uintptr) uint64
	tensorCreateGraphTensor func(graph uintptr, t *Tensor) uint64
	tensorCreateContext     func(ctx uintptr, t *Tensor) uint64
	deviceGetPlatformInfo   func(logger uintptr, info *unsafe.Pointer) uint64
	deviceFreePlatformInfo  func(logger uintptr, info unsafe.Pointer) uint64
	deviceGetInfrastructure func(infra *unsafe.Pointer) uint64
	perfCreate              func(deviceID, coreID uint32, id *uint32) uint64
	perfSet                 func(id uint32, cfg **powerConfig) uint64
	deviceCreate            func(logger uintptr, config **deviceConfig, device *uintptr) uint64
	deviceFree              func(device uintptr) uint64
	logCreate               func(cb uintptr, level uint32, logger *uintptr) uint64
	logFree                 func(logger uintptr) uint64
	errorGetMessage         func(h uint64, msg **byte) uint64
	profileCreate           func(backend uintptr, level uint32, profile *uintptr) uint64
	profileGetEvents        func(profile uintptr, events **uint64, n *uint32) uint64
	profileGetSubEvents     func(event uint64, events **uint64, n *uint32) uint64
	profileGetEventData     func(event uint64, data *profileEventData) uint64
	profileFree             func(profile uintptr) uint64
	memRegister             func(ctx uintptr, desc *memDescriptor, n uint32, handles *unsafe.Pointer) uint64
	memDeRegister           func(handles *unsafe.Pointer, n uint32) uint64
}

// Load opens the QnnHtp front end (path, or $BONSAIAI_QNN_LIB when path is empty, or the one
// linked into the binary when neither is: Linked) and binds the HTP provider's interface.
func Load(path string) (*API, error) {
	if path == "" {
		path = os.Getenv(LibEnv)
	}
	if path == "" && linked != nil {
		return LoadAddr(linked())
	}
	if path == "" {
		return nil, fmt.Errorf("%w: set %s to QnnHtp.dll", dl.ErrNotFound, LibEnv)
	}
	lib, err := dl.Open(path)
	if err != nil {
		return nil, err
	}
	addr, err := lib.Sym("QnnInterface_getProviders")
	if err != nil {
		return nil, err
	}
	a, err := LoadAddr(addr)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	a.Lib = lib
	return a, nil
}

// LoadAddr binds the HTP provider of a QnnHtp front end already in the process, by the address
// of its QnnInterface_getProviders (a front end Load did not load: one linked in by Bao).
func LoadAddr(getProvidersAddr uintptr) (*API, error) {
	var getProviders func(list *unsafe.Pointer, n *uint32) uint64
	if err := dl.BindAddr(&getProviders, getProvidersAddr); err != nil {
		return nil, err
	}
	var list unsafe.Pointer
	var n uint32
	if h := getProviders(&list, &n); h != 0 {
		return nil, &Error{Op: "QnnInterface_getProviders", Code: h & 0xFFFF}
	}
	if n == 0 || list == nil {
		return nil, errors.New("qnn: QnnInterface_getProviders returned no provider")
	}
	for _, p := range unsafe.Slice((*unsafe.Pointer)(list), n) {
		hdr := (*interfaceHeader)(p)
		if hdr.BackendID != BackendIDHTP {
			continue
		}
		a := &API{ProviderName: gostr(hdr.ProviderName), Version: hdr.APIVersion}
		if err := a.bind(unsafe.Add(p, 40)); err != nil {
			return nil, err
		}
		return a, nil
	}
	return nil, errors.New("qnn: no HTP provider")
}

func (a *API) bind(table unsafe.Pointer) error {
	fns := []struct {
		idx int
		ptr any
	}{
		{fnBackendCreate, &a.backendCreate},
		{fnBackendGetBuildID, &a.backendGetBuildID},
		{fnBackendFree, &a.backendFree},
		{fnContextCreate, &a.contextCreate},
		{fnContextGetBinarySize, &a.contextGetBinarySize},
		{fnContextGetBinary, &a.contextGetBinary},
		{fnContextCreateFromBinary, &a.contextCreateFromBinary},
		{fnContextValidateBinary, &a.contextValidateBinary},
		{fnContextFree, &a.contextFree},
		{fnGraphCreate, &a.graphCreate},
		{fnGraphAddNode, &a.graphAddNode},
		{fnGraphFinalize, &a.graphFinalize},
		{fnGraphRetrieve, &a.graphRetrieve},
		{fnGraphExecute, &a.graphExecute},
		{fnTensorCreateGraphTensor, &a.tensorCreateGraphTensor},
		{fnTensorCreateContext, &a.tensorCreateContext},
		{fnDeviceGetPlatformInfo, &a.deviceGetPlatformInfo},
		{fnDeviceFreePlatformInfo, &a.deviceFreePlatformInfo},
		{fnDeviceInfrastructure, &a.deviceGetInfrastructure},
		{fnDeviceCreate, &a.deviceCreate},
		{fnDeviceFree, &a.deviceFree},
		{fnLogCreate, &a.logCreate},
		{fnLogFree, &a.logFree},
		{fnErrorGetMessage, &a.errorGetMessage},
		{fnProfileCreate, &a.profileCreate},
		{fnProfileGetEvents, &a.profileGetEvents},
		{fnProfileGetSubEvents, &a.profileGetSubEvents},
		{fnProfileGetEventData, &a.profileGetEventData},
		{fnProfileFree, &a.profileFree},
		{fnMemRegister, &a.memRegister},
		{fnMemDeRegister, &a.memDeRegister},
	}
	entries := unsafe.Slice((*uintptr)(table), numEntries)
	for _, f := range fns {
		if err := dl.BindAddr(f.ptr, entries[f.idx]); err != nil {
			return fmt.Errorf("qnn: interface entry %d: %w", f.idx, err)
		}
	}
	return nil
}

func (a *API) check(op string, h uint64) error {
	if h == 0 {
		return nil
	}
	e := &Error{Op: op, Code: h & 0xFFFF}
	var msg *byte
	if a.errorGetMessage != nil && a.errorGetMessage(h, &msg) == 0 {
		e.Message = gostr(msg)
	}
	return e
}

// BuildID returns the backend's build id.
func (a *API) BuildID() string {
	var id *byte
	if a.backendGetBuildID(&id) != 0 {
		return ""
	}
	return gostr(id)
}

// Log levels (QnnLog_Level_t).
const (
	LogError   = 1
	LogWarn    = 2
	LogInfo    = 3
	LogVerbose = 4
)

// Backend is an HTP backend handle.
type Backend struct {
	// Info is the platform info the device was created from.
	Info []DeviceInfo

	api     *API
	h       uintptr
	device  uintptr
	logger  uintptr
	powerID uint32 // the HTP power config id of SetPerf, 0 before
}

// NewBackend creates the HTP backend. When level is not 0, the backend logs messages up to level
// to its default stream (QnnLog_create with no callback).
//
// No Go callback: on windows/arm64 Go (1.27) enters a callback without saving the callee-saved
// F8-F15 (runtime.callbackasm1 saves only R19-R28; golang/go#82503), and QNN lost float state
// across its logger: QnnContext_createFromBinary threw "invalid hash bucket count" and
// DEBUG-level finalize failed.
func (a *API) NewBackend(level uint32) (*Backend, error) {
	b := &Backend{api: a}
	if level != 0 {
		if err := a.check("QnnLog_create", a.logCreate(0, level, &b.logger)); err != nil {
			return nil, err
		}
	}
	if err := a.check("QnnBackend_create", a.backendCreate(b.logger, 0, &b.h)); err != nil {
		b.Close()
		return nil, err
	}
	if err := b.createDevice(); err != nil {
		b.Close()
		return nil, err
	}
	return b, nil
}

// customConfigUnionAt returns the word at which QnnHtpDevice_CustomConfig_t's union lies for
// HTP API v: 2 (offset 8) when the union holds a pointer, else 1 (offset 4). From the headers
// of QAIRT 2.32 to 2.52 (HTP API 5.32 to 5.52; QAIRT 2.42's is 5.41): 5.34 held useCustomSetting
// (a void*), 5.47 and 5.48 htpExtension (a void*), and from 5.50 useDynamicPartitioning holds
// rsmHandle; the others hold 32-bit fields only.
func customConfigUnionAt(v Version) int {
	if v.Major > 5 || v.Major == 5 && (v.Minor >= 50 || v.Minor == 34 || v.Minor == 47 || v.Minor == 48) {
		return 2
	}
	return 1
}

// NewOfflineBackend makes a backend whose device is an HTP of architecture arch (QnnHtpDevice_Arch_t:
// 73, 81) and SoC soc (Qnn_SocModel_t; 0 for none) as the custom configs say, not the one
// this machine has: a front end that prepares graphs on the host (QAIRT's QnnHtp with
// QnnHtpPrepare) compiles its graphs for that HTP, to be written as binaries (Context.Binary)
// and run where it is.
func (a *API) NewOfflineBackend(arch, soc uint32) (*Backend, error) {
	b := &Backend{api: a}
	if err := a.check("QnnBackend_create", a.backendCreate(0, 0, &b.h)); err != nil {
		return nil, err
	}
	// QnnHtpDevice_CustomConfig_t: the option, then its union (QnnHtpDevice_Minimum_Arch_t:
	// deviceId, arch; or socModel), at 4 or 8 as the version says (customConfigUnionAt). Written
	// at the wrong place, QAIRT 2.41 read the arch as none and compiled for its default HTP, and
	// the SoC as 0.
	type htpDeviceConfig [6]uint32
	u := customConfigUnionAt(a.Version.Backend)
	arc := &htpDeviceConfig{}
	arc[0], arc[u], arc[u+1] = 1, 0, arch
	custom := []*htpDeviceConfig{arc}
	if soc != 0 {
		c := &htpDeviceConfig{}
		c[0], c[u] = 0, soc
		custom = append(custom, c)
	}
	var cfgs []*deviceConfig
	for _, c := range custom {
		cfgs = append(cfgs, &deviceConfig{Option: 0, Info: unsafe.Pointer(c)})
	}
	cfgs = append(cfgs, nil)
	err := a.check("QnnDevice_create", a.deviceCreate(0, &cfgs[0], &b.device))
	runtime.KeepAlive(custom)
	runtime.KeepAlive(cfgs)
	if err != nil {
		b.Close()
		return nil, err
	}
	b.Info = []DeviceInfo{{Arch: arch, SocModel: soc}}
	return b, nil
}

// Close frees the backend and its logger.
func (b *Backend) Close() error {
	var err error
	if b.device != 0 {
		b.api.deviceFree(b.device)
		b.device = 0
	}
	if b.h != 0 {
		err = b.api.check("QnnBackend_free", b.api.backendFree(b.h))
		b.h = 0
	}
	if b.logger != 0 {
		b.api.logFree(b.logger)
		b.logger = 0
	}
	return err
}

// Context is a QNN context.
type Context struct {
	b    *Backend
	h    uintptr
	keep []any // what the context tensors point to until their graphs finalize
}

// NewContext creates an empty context for building graphs.
func (b *Backend) NewContext() (*Context, error) {
	c := &Context{b: b}
	if err := b.api.check("QnnContext_create", b.api.contextCreate(b.h, b.device, 0, &c.h)); err != nil {
		return nil, err
	}
	return c, nil
}

// ValidateBinary checks that a saved context binary can run on this backend.
func (b *Backend) ValidateBinary(bin []byte) error {
	if len(bin) == 0 {
		return errors.New("qnn: empty context binary")
	}
	err := b.api.check("QnnContext_validateBinary",
		b.api.contextValidateBinary(b.h, b.device, 0, unsafe.Pointer(&bin[0]), uint64(len(bin))))
	runtime.KeepAlive(bin)
	return err
}

// LoadContext creates a context from a saved binary.
func (b *Backend) LoadContext(bin []byte) (*Context, error) {
	if len(bin) == 0 {
		return nil, errors.New("qnn: empty context binary")
	}
	c := &Context{b: b}
	err := b.api.check("QnnContext_createFromBinary",
		b.api.contextCreateFromBinary(b.h, b.device, 0, unsafe.Pointer(&bin[0]), uint64(len(bin)), &c.h, 0))
	runtime.KeepAlive(bin)
	if err != nil {
		return nil, err
	}
	return c, nil
}

// LoadContextProfiled is LoadContext reporting to the profile p what the read back took.
func (b *Backend) LoadContextProfiled(bin []byte, p *Profile) (*Context, error) {
	c := &Context{b: b}
	err := b.api.check("QnnContext_createFromBinary",
		b.api.contextCreateFromBinary(b.h, b.device, 0, unsafe.Pointer(&bin[0]), uint64(len(bin)), &c.h, p.h))
	runtime.KeepAlive(bin)
	if err != nil {
		return nil, err
	}
	return c, nil
}

// Binary serializes the context with its finalized graphs.
func (c *Context) Binary() ([]byte, error) {
	api := c.b.api
	var size uint64
	if err := api.check("QnnContext_getBinarySize", api.contextGetBinarySize(c.h, &size)); err != nil {
		return nil, err
	}
	if size == 0 {
		return nil, errors.New("qnn: context binary size 0")
	}
	buf := make([]byte, size)
	var written uint64
	if err := api.check("QnnContext_getBinary", api.contextGetBinary(c.h, unsafe.Pointer(&buf[0]), size, &written)); err != nil {
		return nil, err
	}
	if written != size {
		return nil, fmt.Errorf("qnn: context binary: wrote %d of %d bytes", written, size)
	}
	return buf[:written], nil
}

// Close frees the context.
func (c *Context) Close() error {
	if c.h == 0 {
		return nil
	}
	err := c.b.api.check("QnnContext_free", c.b.api.contextFree(c.h, 0))
	c.h = 0
	return err
}

// Graph is a graph in a context.
type Graph struct {
	c    *Context
	h    uintptr
	keep []any // C strings, dimensions and static data the graph's tensors point to until finalize
}

// NewGraph creates a graph. htp holds HTP custom configs (may be empty).
func (c *Context) NewGraph(name string, htp ...HTPGraphConfig) (*Graph, error) {
	g := &Graph{c: c}
	n := cstr(name)
	var cfgs []*GraphConfig
	for i := range htp {
		hc := htp[i]
		cfgs = append(cfgs, &GraphConfig{Option: 0, Custom: unsafe.Pointer(&hc)})
		g.keep = append(g.keep, &hc)
	}
	var cfgp **GraphConfig
	if len(cfgs) > 0 {
		cfgs = append(cfgs, nil)
		cfgp = &cfgs[0]
	}
	err := c.b.api.check("QnnGraph_create", c.b.api.graphCreate(c.h, &n[0], cfgp, &g.h))
	runtime.KeepAlive(cfgs)
	runtime.KeepAlive(g.keep)
	if err != nil {
		return nil, err
	}
	return g, nil
}

// Retrieve finds a graph of a context loaded from a binary.
func (c *Context) Retrieve(name string) (*Graph, error) {
	g := &Graph{c: c}
	n := cstr(name)
	if err := c.b.api.check("QnnGraph_retrieve", c.b.api.graphRetrieve(c.h, &n[0], &g.h)); err != nil {
		return nil, err
	}
	return g, nil
}

// Tensor creates a graph tensor and returns it with its assigned id.
func (g *Graph) Tensor(s TensorSpec) (*Tensor, error) {
	t, keep := newTensor(s)
	g.keep = append(g.keep, keep...)
	if err := g.c.b.api.check("QnnTensor_createGraphTensor("+s.Name+")", g.c.b.api.tensorCreateGraphTensor(g.h, t)); err != nil {
		return nil, err
	}
	return t, nil
}

// Tensor creates a context tensor (a static one: a weight every graph of the context may read)
// and returns it with its assigned id.
func (c *Context) Tensor(s TensorSpec) (*Tensor, error) {
	t, keep := newTensor(s)
	c.keep = append(c.keep, keep...)
	if err := c.b.api.check("QnnTensor_createContextTensor("+s.Name+")", c.b.api.tensorCreateContext(c.h, t)); err != nil {
		return nil, err
	}
	return t, nil
}

// Node adds an op of the qti.aisw package.
func (g *Graph) Node(name, typ string, params []Param, in, out []*Tensor) error {
	nm, pkg, ty := cstr(name), cstr("qti.aisw"), cstr(typ)
	ins := make([]Tensor, len(in))
	for i, t := range in {
		ins[i] = *t
	}
	outs := make([]Tensor, len(out))
	for i, t := range out {
		outs[i] = *t
	}
	op := &OpConfig{Version: opConfigVersion1, Name: &nm[0], PackageName: &pkg[0], TypeName: &ty[0],
		NumParams: uint32(len(params)), NumInputs: uint32(len(ins)), NumOutputs: uint32(len(outs))}
	if len(params) > 0 {
		op.Params = &params[0]
	}
	if len(ins) > 0 {
		op.Inputs = &ins[0]
	}
	if len(outs) > 0 {
		op.Outputs = &outs[0]
	}
	// AAPCS64: Qnn_OpConfig_t (80 bytes) by value is a pointer to a copy the callee may change.
	cp := *op
	err := g.c.b.api.check("QnnGraph_addNode("+name+")", g.c.b.api.graphAddNode(g.h, &cp))
	runtime.KeepAlive(nm)
	runtime.KeepAlive(pkg)
	runtime.KeepAlive(ty)
	runtime.KeepAlive(params)
	runtime.KeepAlive(ins)
	runtime.KeepAlive(outs)
	runtime.KeepAlive(g.keep)
	return err
}

// Finalize compiles the graph for the HTP.
func (g *Graph) Finalize() error {
	err := g.c.b.api.check("QnnGraph_finalize", g.c.b.api.graphFinalize(g.h, 0, 0))
	runtime.KeepAlive(g.keep)
	g.keep = nil
	return err
}

// Execute runs the graph. Each tensor must carry the id and name of the graph's tensor, its data
// buffer set with SetBuffer.
func (g *Graph) Execute(in, out []Tensor) error {
	var ip, op *Tensor
	if len(in) > 0 {
		ip = &in[0]
	}
	if len(out) > 0 {
		op = &out[0]
	}
	err := g.c.b.api.check("QnnGraph_execute", g.c.b.api.graphExecute(g.h, ip, uint32(len(in)), op, uint32(len(out)), 0, 0))
	runtime.KeepAlive(in)
	runtime.KeepAlive(out)
	return err
}

// SetBuffer points t at buf as a raw client buffer.
func (t *Tensor) SetBuffer(buf []byte) {
	t.V2.MemType = MemRaw
	t.V2.Data = unsafe.Pointer(&buf[0])
	t.V2.DataSize = uint32(len(buf))
}

// deviceConfig is QnnDevice_Config_t: option 1 points at a QnnDevice_PlatformInfo_t.
type deviceConfig struct {
	Option uint32
	_      uint32
	Info   unsafe.Pointer
}

// DeviceInfo is the HTP device QnnDevice_getPlatformInfo reports.
type DeviceInfo struct {
	DeviceID, DeviceType, NumCores uint32
	VTCMMB                         uint64
	SocModel                       uint32
	SignedPD, DLBC                 bool
	Arch                           uint32 // QnnHtpDevice_Arch_t: 73, 81 ...
}

// createDevice creates the device from the platform info the backend reports, as QNN's samples
// do, so that the context (and its binary) carries the SoC.
func (b *Backend) createDevice() error {
	a := b.api
	var info unsafe.Pointer
	if err := a.check("QnnDevice_getPlatformInfo", a.deviceGetPlatformInfo(b.logger, &info)); err != nil {
		return err
	}
	defer a.deviceFreePlatformInfo(b.logger, info)
	b.Info = parsePlatformInfo(info)
	cfgs := []*deviceConfig{{Option: 1, Info: info}, nil}
	err := a.check("QnnDevice_create", a.deviceCreate(b.logger, &cfgs[0], &b.device))
	runtime.KeepAlive(cfgs)
	return err
}

// parsePlatformInfo reads the first hardware device of a QnnDevice_PlatformInfo_t (version 1):
// QnnDevice_HardwareDeviceInfo_t at hwDevices, its HTP QnnDevice_DeviceInfoExtension_t.
func parsePlatformInfo(p unsafe.Pointer) []DeviceInfo {
	if p == nil || *(*uint32)(p) != 1 {
		return nil
	}
	n := *(*uint32)(unsafe.Add(p, 8))
	hw := *(*unsafe.Pointer)(unsafe.Add(p, 16))
	var out []DeviceInfo
	for i := uint32(0); i < n; i++ {
		d := unsafe.Add(hw, uintptr(i)*40)
		v := unsafe.Add(d, 8)
		di := DeviceInfo{
			DeviceID:   *(*uint32)(v),
			DeviceType: *(*uint32)(unsafe.Add(v, 4)),
			NumCores:   *(*uint32)(unsafe.Add(v, 8)),
		}
		if ext := *(*unsafe.Pointer)(unsafe.Add(v, 24)); ext != nil && *(*uint32)(ext) == 0 { // on-chip
			oc := unsafe.Add(ext, 8)
			di.VTCMMB = *(*uint64)(oc)
			di.SocModel = *(*uint32)(unsafe.Add(oc, 8))
			di.SignedPD = *(*bool)(unsafe.Add(oc, 12))
			di.DLBC = *(*bool)(unsafe.Add(oc, 13))
			di.Arch = *(*uint32)(unsafe.Add(oc, 16))
		}
		out = append(out, di)
	}
	return out
}

func (g *Graph) param(name string, typ uint32) Param {
	n := cstr(name)
	g.keep = append(g.keep, n)
	return Param{Type: typ, Name: &n[0]}
}

// ParamBool is a bool8 scalar parameter.
func (g *Graph) ParamBool(name string, v bool) Param {
	p := g.param(name, ParamScalar)
	p.U[0] = DataTypeBool8
	if v {
		p.U[1] = 1
	}
	return p
}

// ParamU32 is a uint32 scalar parameter.
func (g *Graph) ParamU32(name string, v uint32) Param {
	p := g.param(name, ParamScalar)
	p.U[0], p.U[1] = DataTypeUint32, uint64(v)
	return p
}

// ParamF32 is a float32 scalar parameter.
func (g *Graph) ParamF32(name string, v float32) Param {
	p := g.param(name, ParamScalar)
	p.U[0], p.U[1] = DataTypeFloat32, uint64(math.Float32bits(v))
	return p
}

// ParamTensor is a tensor parameter: a static tensor of the graph (from Tensor) given by value.
func (g *Graph) ParamTensor(name string, t *Tensor) Param {
	p := g.param(name, ParamTensor)
	*(*Tensor)(unsafe.Pointer(&p.U[0])) = *t
	return p
}

// ParamU32s is a tensor parameter of uint32 values, made a static tensor named tensorName.
func (g *Graph) ParamU32s(name, tensorName string, v []uint32) (Param, error) {
	return g.paramInts(name, tensorName, DataTypeUint32, []uint32{uint32(len(v))}, u32Bytes(v))
}

// ParamU32sShaped is ParamU32s of a tensor of the dimensions given (pad_amount's [2, 2]).
func (g *Graph) ParamU32sShaped(name, tensorName string, dims, v []uint32) (Param, error) {
	return g.paramInts(name, tensorName, DataTypeUint32, dims, u32Bytes(v))
}

// ParamI32s is a tensor parameter of int32 values of the given shape, made a static tensor.
func (g *Graph) ParamI32s(name, tensorName string, dims []uint32, v []int32) (Param, error) {
	u := make([]uint32, len(v))
	for i, x := range v {
		u[i] = uint32(x)
	}
	return g.paramInts(name, tensorName, DataTypeInt32, dims, u32Bytes(u))
}

func (g *Graph) paramInts(name, tensorName string, dt uint32, dims []uint32, data []byte) (Param, error) {
	t, err := g.Tensor(TensorSpec{Name: tensorName, Type: TensorStatic, DataType: dt, Dims: dims, Data: data})
	if err != nil {
		return Param{}, err
	}
	return g.ParamTensor(name, t), nil
}

func u32Bytes(v []uint32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = byte(x), byte(x>>8), byte(x>>16), byte(x>>24)
	}
	return b
}

// linked is the address of QnnInterface_getProviders in the QnnHtp.dll linked into the binary
// (internal/qnn/qnnhtp: windows/arm64, unless built with the tag noqnnbao); nil when there is none.
var linked func() uintptr

// Linked is whether QnnHtp.dll is linked into the binary, for Load to take when no path is named.
func Linked() bool { return linked != nil }
