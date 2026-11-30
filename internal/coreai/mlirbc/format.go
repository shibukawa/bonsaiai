package mlirbc

// The bytecode's format, which the writer and the reader share: the reader (read.go, for checking
// programs and reading LLIR) is left out of the exports' CodeHash (model-recipes.yaml apple.code's
// !internal/coreai/mlirbc/read.go), what the writer writes is not.

// Section ids.
const (
	secString = iota
	secDialect
	secAttrType
	secAttrTypeOffset
	secIR
	secResource
	secResourceOffset
	secDialectVersions
	secProperties
	numSections
)

// Op encoding mask bits.
const (
	opHasAttrs         = 1 << 0
	opHasResults       = 1 << 1
	opHasOperands      = 1 << 2
	opHasSuccessors    = 1 << 3
	opHasInlineRegions = 1 << 4
	opHasUseListOrders = 1 << 5
	opHasProperties    = 1 << 6
)

// Version is the bytecode version read and written.
const Version = 6

var magic = []byte("ML\xefR")
