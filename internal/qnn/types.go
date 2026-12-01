//go:build arm64

package qnn

import "unsafe"

// Data types (Qnn_DataType_t).
const (
	DataTypeInt32   = 0x0032
	DataTypeUint32  = 0x0132
	DataTypeFloat16 = 0x0216
	DataTypeFloat32 = 0x0232
	DataTypeSFixed8 = 0x0308
	DataTypeUFixed8 = 0x0408
	DataTypeUFix16  = 0x0416
	DataTypeBool8   = 0x0508
)

// Tensor types (Qnn_TensorType_t).
const (
	TensorAppWrite = 0
	TensorAppRead  = 1
	TensorNative   = 3
	TensorStatic   = 4
)

// Memory types (Qnn_TensorMemType_t).
const (
	MemRaw       = 0
	MemMemHandle = 1
)

// Parameter types (Qnn_ParamType_t).
const (
	ParamScalar = 0
	ParamTensor = 1
)

const (
	tensorVersion2   = 2
	opConfigVersion1 = 1
	definitionUndef  = 0x7FFFFFFF // QNN_DEFINITION_UNDEFINED
	sparseUndef      = 0x7FFFFFFF // QNN_SPARSE_LAYOUT_UNDEFINED
	encodingUndef    = 0x7FFFFFFF // QNN_QUANTIZATION_ENCODING_UNDEFINED
)

// Version is Qnn_Version_t.
type Version struct{ Major, Minor, Patch uint32 }

// APIVersion is Qnn_ApiVersion_t.
type APIVersion struct{ Core, Backend Version }

// QuantizeParams is Qnn_QuantizeParams_t: the definition, the encoding and a 32-byte union whose
// largest member is Qnn_BwAxisScaleOffset_t.
type QuantizeParams struct {
	Definition int32
	Encoding   int32
	U          [4]uint64
}

// Tensor is Qnn_Tensor_t holding a Qnn_TensorV2_t (144 bytes). Version 2 extends version 1, and
// the array stride QnnGraph_execute expects is this size whatever the version.
type Tensor struct {
	Version uint32
	_       uint32
	V2      TensorV2
}

// TensorV2 is Qnn_TensorV2_t.
type TensorV2 struct {
	ID         uint32
	_          uint32
	Name       *byte
	Type       uint32
	DataFormat uint32
	DataType   uint32
	_          uint32
	Quant      QuantizeParams
	Rank       uint32
	_          uint32
	Dimensions *uint32
	MemType    uint32
	_          uint32
	// Data and DataSize are Qnn_ClientBuffer_t when MemType is MemRaw. Data is the
	// Qnn_MemHandle_t when MemType is MemMemHandle.
	Data     unsafe.Pointer
	DataSize uint32
	_        uint32
	// IsDynamicDimensions is nil: every dimension is static.
	IsDynamicDimensions *uint8
	SparseType          uint32
	SparseSpecified     uint32
	SparseDims          uint32
	IsProduced          uint8
	_                   [3]byte
}

// Param is Qnn_Param_t: a name and a Qnn_Scalar_t or Qnn_Tensor_t.
type Param struct {
	Type uint32
	_    uint32
	Name *byte
	U    [18]uint64 // sizeof(Qnn_Tensor_t)
}

// OpConfig is Qnn_OpConfig_t holding a Qnn_OpConfigV1_t.
type OpConfig struct {
	Version     uint32
	_           uint32
	Name        *byte
	PackageName *byte
	TypeName    *byte
	NumParams   uint32
	_           uint32
	Params      *Param
	NumInputs   uint32
	_           uint32
	Inputs      *Tensor
	NumOutputs  uint32
	_           uint32
	Outputs     *Tensor
}

// GraphConfig is QnnGraph_Config_t. Option 0 (custom) points at a backend config.
type GraphConfig struct {
	Option uint32
	_      uint32
	Custom unsafe.Pointer
}

// HTPGraphConfig is QnnHtpGraph_CustomConfig_t: the option and a 48-byte union (its largest member
// is the deprecated QnnHtpGraph_ParallelGraphExecutionConfig_t, 44 bytes).
type HTPGraphConfig struct {
	Option uint32
	_      uint32
	U      [6]uint64
}

// HTP graph config options (QnnHtpGraph_ConfigOption_t) and precisions (Qnn_Precision_t).
const (
	HTPGraphOptimization = 1
	HTPGraphPrecision    = 2
	HTPGraphVTCMSizeMB   = 3
	PrecisionFloat16     = 1
)

// TensorSpec describes a graph tensor to create.
type TensorSpec struct {
	Name     string
	Type     uint32
	DataType uint32
	Dims     []uint32
	// Data is the content of a static tensor. It must stay alive until the graph is finalized.
	Data []byte
}

// newTensor fills a Qnn_Tensor_t for s. The returned keep slice holds the C strings and
// dimension arrays the tensor points to.
func newTensor(s TensorSpec) (*Tensor, []any) {
	name := cstr(s.Name)
	dims := append([]uint32(nil), s.Dims...)
	t := &Tensor{Version: tensorVersion2}
	t.V2.Name = &name[0]
	t.V2.Type = s.Type
	t.V2.DataType = s.DataType
	t.V2.Quant = QuantizeParams{Definition: definitionUndef, Encoding: encodingUndef}
	t.V2.Rank = uint32(len(dims))
	if len(dims) > 0 {
		t.V2.Dimensions = &dims[0]
	}
	t.V2.SparseType = sparseUndef // 0 would be QNN_SPARSE_LAYOUT_HYBRID_COO
	t.V2.MemType = MemRaw
	if len(s.Data) > 0 {
		t.V2.Data = unsafe.Pointer(&s.Data[0])
		t.V2.DataSize = uint32(len(s.Data))
	}
	return t, []any{name, dims, s.Data}
}

// ScalarBool sets p to a bool8 scalar parameter.
func ScalarBool(name string, v bool) (Param, []byte) {
	n := cstr(name)
	p := Param{Type: ParamScalar, Name: &n[0]}
	p.U[0] = DataTypeBool8
	if v {
		p.U[1] = 1
	}
	return p, n
}

func cstr(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

func gostr(p *byte) string {
	if p == nil {
		return ""
	}
	var n int
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice(p, n))
}
