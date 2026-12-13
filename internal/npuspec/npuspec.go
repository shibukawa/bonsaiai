// Package npuspec is the one table of the names the NPUs go by: the device backends that open
// them (DeviceInfo.Backend, --backend, BONSAIAI_BACKEND), the program formats converted for them
// (llm.Options.Backend), the targets the shared layers keep their programs as (internal/cache)
// and their vendors (catalog.Vendors). internal/llm, internal/chat and internal/airole answer
// from it instead of each keeping a switch of its own.
//
// It imports nothing of bonsaiai, so that any package may (internal/airole does not import
// internal/llm). No model's export version hashes it (model-recipes.yaml code, internal/recipe
// CodeHash), and CodeHash does not follow imports: the files it hashes (internal/llm/convert.go,
// internal/chat/model.go) call internal/llm's functions, which answer from here. So a change of
// what Format.Ext, Format.Graph or a device's format is changes what those files write without a
// new version; such a change is a change of the exports, and raises their versions by hand. The
// tests of internal/llm, internal/chat and internal/airole pin what each name answers.
package npuspec

import (
	"slices"
	"strings"
)

// The vendors of the NPUs, as catalog.Vendors and DeviceInfo.Vendor.String() name them.
const (
	VendorAMD      = "amd"
	VendorApple    = "apple"
	VendorIntel    = "intel"
	VendorQualcomm = "qualcomm"
)

// Device is a device backend that opens an NPU.
type Device struct {
	// Name is the backend's name (DeviceInfo.Backend).
	Name string
	// Vendor is the vendor of its NPU.
	Vendor string
	// Format is the program format it runs (llm.ProgramBackend): Core AI's device runs Core ML's
	// programs, lowered as they load.
	Format string
	// Native is the format a model that converts for it as well writes (llm.NativeFormat):
	// Core AI's for Core AI's device, Format for the others.
	Native string
	// Auto: a device found when no backend is named (llm.FindDevice), in the order of Devices.
	Auto bool
	// NeuralEngine: it runs Apple's Neural Engine, which one process at a time opens (llm.OpenDevice
	// takes its lock).
	NeuralEngine bool
	// Display is what logs call it (llm.DeviceName); "" for the device's own name.
	Display string
}

// Devices are the device backends bonsaiai's commands open, in the order they are looked for
// when none is named (Auto). AMD's NPU is opened by its vendor (bonsaiai.WithVendor), not here.
var Devices = []Device{
	{Name: "coreml", Vendor: VendorApple, Format: "coreml", Native: "coreml", Auto: true, NeuralEngine: true, Display: "the Neural Engine"},
	{Name: "coreai", Vendor: VendorApple, Format: "coreml", Native: "coreai", NeuralEngine: true, Display: "the Neural Engine (Core AI)"},
	{Name: "levelzero", Vendor: VendorIntel, Format: "intel", Native: "intel", Auto: true},
	{Name: "qnn", Vendor: VendorQualcomm, Format: "qnn", Native: "qnn", Auto: true, Display: "the Hexagon NPU"},
	// last: OpenVINO runs on the CPU too, and enumerates only once enabled (llm.FindDevice)
	{Name: "openvino", Vendor: VendorIntel, Format: "intel", Native: "intel", Auto: true},
}

// Format is a program format bonsaiai-dev convert writes (llm.Options.Backend).
type Format struct {
	// Name is the format's name.
	Name string
	// Vendor is the vendor of the NPU its programs run on.
	Vendor string
	// Ext is the file name extension of a program of it.
	Ext string
	// Graph: a driver compiles its programs as whole graphs (llm.GraphNPU), not the Neural Engine.
	Graph bool
	// Device is the device backend an export of it is opened on whatever the command names
	// (llm.ExportDevice); "" for the device the command names.
	Device string
	// ONNX: the models bonsaiai converts from ONNX (RTMDet, PP-OCR, ...) have a form of it
	// (internal/chat ConvertedDevice).
	ONNX bool
	// Display is what logs call the NPU its programs run on (llm.TargetName).
	Display string
}

// Formats are the program formats.
var Formats = []Format{
	{Name: "coreml", Vendor: VendorApple, Ext: ".mlpackage", ONNX: true, Display: "the Neural Engine"},
	{Name: "coreai", Vendor: VendorApple, Ext: ".aimodel", Device: "coreai", Display: "the Neural Engine (Core AI)"},
	{Name: "intel", Vendor: VendorIntel, Ext: ".xml", Graph: true, ONNX: true, Display: "Intel's NPU"},
	// Core ML's programs, which the qnn device builds as QNN graphs (internal/qnn/qnnlower)
	{Name: "qnn", Vendor: VendorQualcomm, Ext: ".mlpackage", Graph: true, Device: "qnn", Display: "the Hexagon NPU"},
}

// Target is a target the shared layers keep programs for (internal/cache), to prepare models for
// on any machine (internal/airole ForTarget).
type Target struct {
	// Name is the target's name (cache.AMDTarget ...).
	Name string
	// Arch: the target is named Name-ARCH, by an architecture of the NPU (qnn-v81); Name alone
	// is none.
	Arch bool
	// Vendor, Device and Format are of the NPU it prepares for: "" for none (AMD's NPU runs
	// exports of IRON, of no format; the Core ML packages of coreml run on the CPU, of no NPU).
	Vendor, Device, Format string
}

// Targets are the targets models are prepared for, in the order errors list them.
var Targets = []Target{
	{Name: "amd-xdna2", Vendor: VendorAMD},
	{Name: "amd-xdna1", Vendor: VendorAMD},
	{Name: "coreai", Vendor: VendorApple, Device: "coreai", Format: "coreai"},
	{Name: "coreml", Format: "coreml"},
	{Name: "qnn", Arch: true, Vendor: VendorQualcomm, Device: "qnn", Format: "qnn"},
	// ggml's graphs on the HTP: one GGUF package for every generation, run by ggml's Hexagon
	// backend, not by a device backend of BonsaiAI's (no format: as AMD's exports of IRON)
	{Name: "ggml-hexagon", Vendor: VendorQualcomm},
}

// DeviceOf is the device backend name.
func DeviceOf(name string) (Device, bool) {
	return find(Devices, func(d Device) bool { return d.Name == name })
}

// FormatOf is the program format name.
func FormatOf(name string) (Format, bool) {
	return find(Formats, func(f Format) bool { return f.Name == name })
}

// TargetOf is the target of the shared layers name (amd-xdna2, coreai, qnn-v81).
func TargetOf(name string) (Target, bool) {
	return find(Targets, func(t Target) bool {
		if t.Arch {
			return strings.HasPrefix(name, t.Name+"-")
		}
		return name == t.Name
	})
}

// ProgramFormat is the program format name runs: a device backend's, or name itself when it is
// a format and no device's (intel); "" for neither.
func ProgramFormat(name string) string {
	if d, ok := DeviceOf(name); ok {
		return d.Format
	}
	if f, ok := FormatOf(name); ok {
		return f.Name
	}
	return ""
}

// DevicesFor are the device backends name asks for, in the order they are looked for: every
// Auto one for "", name itself for a device backend, the devices of a format named; false for a
// name that is none of them.
func DevicesFor(name string) ([]string, bool) {
	var out []string
	switch {
	case name == "":
		for _, d := range Devices {
			if d.Auto {
				out = append(out, d.Name)
			}
		}
	case isDevice(name):
		out = []string{name}
	default:
		if _, ok := FormatOf(name); !ok {
			return nil, false
		}
		for _, d := range Devices {
			if d.Format == name {
				out = append(out, d.Name)
			}
		}
	}
	return out, len(out) > 0
}

// VendorOf is the vendor of the NPU of a device backend or a program format name; "" for none.
func VendorOf(name string) string {
	if d, ok := DeviceOf(name); ok {
		return d.Vendor
	}
	if f, ok := FormatOf(name); ok {
		return f.Vendor
	}
	return ""
}

// ONNXForm reports whether the NPU of vendor has the forms of the models bonsaiai converts from
// ONNX (Core ML's packages, OpenVINO's IR).
func ONNXForm(vendor string) bool {
	return slices.ContainsFunc(Formats, func(f Format) bool { return f.ONNX && f.Vendor == vendor })
}

func isDevice(name string) bool { _, ok := DeviceOf(name); return ok }

func find[T any](s []T, match func(T) bool) (T, bool) {
	if i := slices.IndexFunc(s, match); i >= 0 {
		return s[i], true
	}
	var zero T
	return zero, false
}
