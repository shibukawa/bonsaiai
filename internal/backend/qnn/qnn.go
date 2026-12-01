// Package qnn implements the Qualcomm Hexagon NPU backend: QNN's HTP front end (QnnHtp.dll) on
// the Hexagon NPU Runtime Driver the Snapdragon NPU driver installs (internal/qnn). It runs the
// MIL programs converted for Core ML (.mlpackage): internal/qnn/qnnlower builds each as a QNN
// graph, which the driver compiles; the compiled context is kept in the compile cache.
// See docs/design/architecture.md (Qualcomm).
package qnn

// Provider is the QNN backend provider. Outside windows/arm64 it finds no device.
type Provider struct{}

// Name is the backend's name.
func (Provider) Name() string { return "qnn" }
