//go:build arm64 || amd64

package qnn

import (
	"math"
	"unsafe"
)

// Data types (Qnn_DataType_t).
const (
	DataTypeInt32   = 0x0032
	DataTypeUint32  = 0x0132
	DataTypeFloat16 = 0x0216
	DataTypeFloat32 = 0x0232
	DataTypeSFixed4 = 0x0304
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
	tensorVersion2       = 2
	opConfigVersion1     = 1
	definitionDefined    = 1          // QNN_DEFINITION_DEFINED
	definitionUndef      = 0x7FFFFFFF // QNN_DEFINITION_UNDEFINED
	encodingBwFloatBlock = 11         // QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK
	sparseUndef          = 0x7FFFFFFF // QNN_SPARSE_LAYOUT_UNDEFINED
	encodingUndef        = 0x7FFFFFFF // QNN_QUANTIZATION_ENCODING_UNDEFINED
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
	// Block, when not nil, quantizes a static weight of rank 2 [out, in] by blocks along in
	// (QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK: fp16 activations, minimum arch V69); the data is
	// then one signed value a byte (DataTypeSFixed8).
	Block *BlockQuant
}

// BlockQuant is a weight's quantization, symmetric (no offset): Bits (2, 4 or 8) a value and a
// scale for every Size values along the input axis (Scales: out × in/Size, row by row), or with
// Size 0 one a row (an output channel: Scales has out). Encoding is QNN's: EncodingFloatBlock
// (the default), EncodingBlock, EncodingAxis (8 bits) or EncodingBwAxis.
type BlockQuant struct {
	Encoding uint32
	Bits     uint32
	Size     uint32
	Scales   []float32
	// Offset is every scale's offset (real = scale · (q + Offset)): −128 for unsigned 8 bit
	// values (DataTypeUFixed8) centred on 128.
	Offset int32
	// BlockScales, for EncodingExpansion, are the unsigned integer scales of Size values of a
	// row (out × in/Size, BlockBits each) that multiply the row's scale (Scales, out).
	BlockScales []uint8
	BlockBits   uint32
	// Axis is the axis of the scales (0: the rows of [out, in]; 1 for MatMul's [in, out]).
	Axis int32
}

// blockwiseExpansion is Qnn_BlockwiseExpansion_t.
type blockwiseExpansion struct {
	Axis         int32
	_            int32
	ScaleOffsets unsafe.Pointer
	NumBlocks    uint32
	Bitwidth     uint32
	Storage      uint32 // QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8 = 0
	_            uint32
	BlockScales  unsafe.Pointer
}

// Quantization encodings (Qnn_QuantizationEncoding_t).
const (
	EncodingScaleOffset = 0
	EncodingAxis        = 1
	EncodingBwAxis      = 3
	EncodingBlock       = 4
	EncodingExpansion   = 5
	EncodingFloatBlock  = 11
)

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
	var keepQ []any
	if q := s.Block; q != nil {
		t.V2.Quant, keepQ = quantParams(q)
	}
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
	return t, append([]any{name, dims, s.Data}, keepQ...)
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

// TensorRef is a graph's application tensor as QnnGraph_execute needs it: the id and name the
// graph gave it, its type, data type and shape (from a context binary's description).
func TensorRef(id uint32, name string, typ, dataType uint32, dims []uint32) *Tensor {
	t, _ := newTensor(TensorSpec{Name: name, Type: typ, DataType: dataType, Dims: dims})
	t.V2.ID = id
	return t
}

// quantParams fills Qnn_QuantizeParams_t for q, and returns the arrays it points to.
func quantParams(q *BlockQuant) (QuantizeParams, []any) {
	enc := cmpOr(q.Encoding, EncodingFloatBlock)
	if q.Encoding == EncodingScaleOffset && len(q.Scales) == 1 {
		enc = EncodingScaleOffset
	}
	p := QuantizeParams{Definition: definitionDefined, Encoding: int32(enc)}
	ptr := func(v unsafe.Pointer) uint64 { return uint64(uintptr(v)) }
	switch p.Encoding {
	case EncodingFloatBlock: // Qnn_BwFloatBlockEncoding_t: bitwidth, blockSize, floatScaleOffset
		block := []uint32{1, q.Size}
		so := make([]float32, 2*len(q.Scales)) // Qnn_FloatScaleOffset_t: scale, offset
		for i, sc := range q.Scales {
			so[2*i] = sc
		}
		p.U[0], p.U[1], p.U[2] = uint64(q.Bits), ptr(unsafe.Pointer(&block[0])), ptr(unsafe.Pointer(&so[0]))
		return p, []any{block, so}
	case EncodingBlock: // Qnn_BlockEncoding_t: blockSize, scaleOffset
		block := []uint32{1, q.Size}
		so := make([]float32, 2*len(q.Scales)) // Qnn_ScaleOffset_t: scale, offset (int32 0)
		for i, sc := range q.Scales {
			so[2*i] = sc
		}
		p.U[0], p.U[1] = ptr(unsafe.Pointer(&block[0])), ptr(unsafe.Pointer(&so[0]))
		return p, []any{block, so}
	case EncodingScaleOffset: // Qnn_ScaleOffset_t: scale, offset
		p.U[0] = uint64(math.Float32bits(q.Scales[0])) | uint64(uint32(q.Offset))<<32
		return p, nil
	case EncodingExpansion: // a pointer to Qnn_BlockwiseExpansion_t
		so := make([]float32, 2*len(q.Scales))
		for i, sc := range q.Scales {
			so[2*i] = sc
			so[2*i+1] = math.Float32frombits(uint32(q.Offset))
		}
		bs := append([]uint8(nil), q.BlockScales...)
		e := &blockwiseExpansion{Axis: q.Axis, ScaleOffsets: unsafe.Pointer(&so[0]), NumBlocks: uint32(len(bs) / len(q.Scales)),
			Bitwidth: q.BlockBits, BlockScales: unsafe.Pointer(&bs[0])}
		p.U[0] = ptr(unsafe.Pointer(e))
		return p, []any{so, bs, e}
	case EncodingAxis: // Qnn_AxisScaleOffset_t: axis, numScaleOffsets, scaleOffset
		so := make([]float32, 2*len(q.Scales))
		for i, sc := range q.Scales {
			so[2*i] = sc
			so[2*i+1] = math.Float32frombits(uint32(q.Offset))
		}
		p.U[0], p.U[1] = uint64(uint32(q.Axis))|uint64(len(q.Scales))<<32, ptr(unsafe.Pointer(&so[0]))
		return p, []any{so}
	case EncodingBwAxis: // Qnn_BwAxisScaleOffset_t: bitwidth, axis, numElements, scales, offsets
		sc := append([]float32(nil), q.Scales...)
		off := make([]int32, len(q.Scales))
		for i := range off {
			off[i] = q.Offset
		}
		p.U[0], p.U[1], p.U[2], p.U[3] = uint64(q.Bits)|uint64(uint32(q.Axis))<<32, uint64(len(sc)), ptr(unsafe.Pointer(&sc[0])), ptr(unsafe.Pointer(&off[0]))
		return p, []any{sc, off}
	}
	return QuantizeParams{Definition: definitionUndef, Encoding: encodingUndef}, nil
}

func cmpOr(v, def uint32) uint32 {
	if v == 0 {
		return def
	}
	return v
}
