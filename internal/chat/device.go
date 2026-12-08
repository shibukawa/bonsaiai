package chat

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/npuspec"
)

// ChooseDevice is where m runs on a machine whose NPU is vendor's: flag (a command's --device)
// when given, else BONSAIAI_DEVICE, else the definitions' (DeviceFor). why says which.
func ChooseDevice(m Model, vendor, flag string) (device, why string, err error) {
	pick := func(d, from string) (string, string, error) {
		d = strings.ToLower(strings.TrimSpace(d))
		if !slices.Contains(Devices, d) {
			return "", "", fmt.Errorf("%s %q is not one of %s", from, d, strings.Join(Devices, ", "))
		}
		return d, from, nil
	}
	switch {
	case flag != "":
		return pick(flag, "--device")
	case os.Getenv("BONSAIAI_DEVICE") != "":
		return pick(os.Getenv("BONSAIAI_DEVICE"), "BONSAIAI_DEVICE")
	}
	if _, ok := m.Device[vendor]; ok {
		return m.DeviceFor(vendor), "models.yaml (" + vendor + ")", nil
	}
	return "npu", "the default", nil
}

// DefinedDevice is the device the definition of m gives for every NPU, as an app's model of its
// own does (ai.Definition's Device): chosen as a command's --device is, over BONSAIAI_DEVICE and the
// fallbacks of a model without a form for this NPU. "" when it gives none, or not for every NPU:
// models.yaml's device of a vendor ({amd: cpu}) is ChooseDevice's last pick, after BONSAIAI_DEVICE.
func DefinedDevice(m Model) string {
	d := ""
	for _, v := range Vendors {
		got, ok := m.Device[v]
		if !ok || d != "" && got != d {
			return ""
		}
		d = got
	}
	return d
}

// HereVendor is the vendor of this machine's NPU ("amd", "apple", "intel", "qualcomm"), "" without
// one. BONSAIAI_BACKEND naming a device backend or a program format makes it that one's vendor
// (npuspec.VendorOf): intel, levelzero and openvino "intel", coreml and coreai "apple": with openvino, a machine without Intel's NPU runs the commands'
// Intel path on OpenVINO's CPU, the IR it converts included.
var HereVendor = sync.OnceValue(hereVendor)

// the definitions' settings by vendor (catalog.Setting) are read for this machine's NPU
func init() { catalog.HereVendor = func() string { return HereVendor() } }

func hereVendor() string {
	if v := npuspec.VendorOf(strings.TrimSpace(os.Getenv(llm.BackendEnv))); v != "" {
		return v
	}
	infos, _ := bonsaiai.Enumerate(context.Background())
	for _, info := range infos {
		if v := info.Vendor.String(); slices.Contains(Vendors, v) {
			return v
		}
	}
	return ""
}

// ConvertedNPU reports whether the NPU of vendor runs the programs bonsaiai converts of m (from
// ONNX, or from a checkpoint by milpart: RTMDet, YuNet, EfficientSAM's encoder, ...): Apple's
// and Intel's; the Hexagon NPU, which lowers their Core ML packages, those models.yaml says were
// checked on it (device {qualcomm: npu}: SwiftF0, Basic Pitch, RTMDet, ...) or flag (a command's
// --device) npu.
func ConvertedNPU(m Model, vendor, flag string) bool {
	if npuspec.ONNXForm(vendor) {
		return true
	}
	if vendor == "qualcomm" {
		_, listed := m.Device[vendor]
		return listed || flag == "npu"
	}
	return false
}

// ConvertedDevice is where m, a model bonsaiai converts from ONNX for Core ML and OpenVINO (RTMDet,
// RTMO, PP-OCR, SwiftF0, Basic Pitch), runs on a machine whose NPU is vendor's: ChooseDevice's
// pick, except that an NPU with no converted form (AMD's, or none) runs it on the CPU with ONNX
// Runtime unless --device npu (flag) asks for the NPU. models.yaml's npu for the vendor counts as
// a form there (ConvertedNPU).
func ConvertedDevice(m Model, vendor, flag string) (device, why string, err error) {
	device, why, err = ChooseDevice(m, vendor, flag)
	if err != nil {
		return "", "", err
	}
	if device == "npu" && flag != "npu" && !ConvertedNPU(m, vendor, "") {
		v := vendor
		if v == "" {
			v = "none"
		}
		device, why = "cpu", fmt.Sprintf("no converted form of %s for this NPU (%s)", m.Name, v)
	}
	return device, why, nil
}
