package recipe

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"regexp"
	"slices"
)

// QualcommFile is how every chat model's packages for Qualcomm's Hexagon NPU are made, unless its
// own says (models.NAME.qualcomm):
//   - Code: the Go packages (or files) beside a model's own code (its apple.code) that write
//     its packages: the lowering to QNN's graphs, the calibration of the integer path, the
//     attention's form for one chunk, the compiler's settings. A change of them is a change of
//     every versioned model's packages (testdata/qualcomm-versions.txt)
//   - Calibration: how the activations' ranges of the integer path (int8 weights, 16 bit
//     activations) are measured on the CPU when the programs are converted (internal/llm/calib)
//   - Prebuild: the architectures of the HTP the packages are compiled for (v73: Snapdragon X,
//     v81: Snapdragon X2), each offline by QAIRT's compiler on the host (internal/qnn/qnnprep), as
//     it says. A change of one is a change of every versioned model's packages
type QualcommFile struct {
	Code        Strings                     `yaml:"code"`
	Calibration Calibration                 `yaml:"calibration"`
	Prebuild    map[string]QualcommPrebuild `yaml:"prebuild"`
}

// QualcommPrebuild is how the packages for an architecture of the HTP are compiled:
//   - QAIRT: the version of QAIRT whose compiler compiles them (internal/qnn/qairt pins its
//     files). It decides the drivers that read them: the version of the contexts' blob it writes
//     (2.37 to 2.41: 3.3.3, which HNRD 2.41 reads; docs/design/qualcomm.md 10)
//   - VTCM: the VTCM the graphs may use, in MB (the HTP's: a driver compiling for its own HTP
//     takes it, the offline compiler a smaller default of its own)
//   - SoC: the SoC (Qnn_SocModel_t) to compile for, 0 for the architecture's default
type QualcommPrebuild struct {
	QAIRT string `yaml:"qairt" json:"qairt"`
	VTCM  int    `yaml:"vtcm" json:"vtcm,omitempty"`
	SoC   int    `yaml:"soc" json:"soc,omitempty"`
}

// htpArch is an architecture of the HTP as the packages are named for it.
var htpArch = regexp.MustCompile(`^v[0-9]+$`)

// Calibration is how the ranges are measured: Tokens of each calibration text, the ranges times
// Margin (for texts unlike them).
type Calibration struct {
	Tokens int     `yaml:"tokens" json:"tokens,omitempty"`
	Margin float64 `yaml:"margin" json:"margin,omitempty"`
}

func (q QualcommFile) check(at string) error {
	if q.Calibration.Tokens < 0 || q.Calibration.Margin < 0 || q.Calibration.Margin > 0 && q.Calibration.Margin < 1 {
		return fmt.Errorf("%s.calibration: tokens %d, margin %v (tokens above 0, margin 1 or more)", at, q.Calibration.Tokens, q.Calibration.Margin)
	}
	for arch, p := range q.Prebuild {
		if !htpArch.MatchString(arch) {
			return fmt.Errorf("%s.prebuild: %q is not an architecture of the HTP (v73, v81)", at, arch)
		}
		if p.QAIRT == "" || p.VTCM < 0 || p.SoC < 0 {
			return fmt.Errorf("%s.prebuild.%s: qairt %q, vtcm %d, soc %d (a version of QAIRT; vtcm and soc 0 or more)", at, arch, p.QAIRT, p.VTCM, p.SoC)
		}
	}
	return nil
}

// QualcommArchs are the architectures of the HTP the packages are compiled for (qualcomm.prebuild),
// sorted.
func (f *File) QualcommArchs() []string { return slices.Sorted(maps.Keys(f.Qualcomm.Prebuild)) }

// QualcommPrebuildOf is how the packages for arch are compiled, false when they are not.
func (f *File) QualcommPrebuildOf(arch string) (QualcommPrebuild, bool) {
	p, ok := f.Qualcomm.Prebuild[arch]
	return p, ok
}

// Qualcomm is how a chat model is made for Qualcomm's Hexagon NPU:
//   - Version: the version of its packages compiled for an HTP (the sources keep them as vN:
//     converted/MODEL/qnn-v81/chat/v1). Raise it whenever its convert or its code changes what
//     they hold: testdata/qualcomm-versions.txt holds what each version is. A model without one
//     has its packages as v0-HASH
//   - Convert: the values its programs for the Hexagon NPU are converted with, by the same names
//     as apple.convert (format: int8 takes the HTP's integer path)
//   - Code: the Go packages that write its programs, after its apple.code and qualcomm's code
type Qualcomm struct {
	Version int     `yaml:"version"`
	Convert Convert `yaml:"convert"`
	Code    Strings `yaml:"code"`
}

func (q Qualcomm) check(at string) error {
	if q.Version < 0 {
		return fmt.Errorf("%s.version: %d", at, q.Version)
	}
	return q.Convert.check(at + ".convert")
}

// QualcommVersion is model's qualcomm.version, 0 when it has none.
func (f *File) QualcommVersion(model string) int {
	if m, ok := f.Models[model]; ok && m.Qualcomm != nil {
		return m.Qualcomm.Version
	}
	return 0
}

// QualcommConvertOf is model's qualcomm.convert (empty when it has none: the code's format, the
// Hexagon NPU's graph format, llm.GraphNPU).
func (f *File) QualcommConvertOf(model string) Convert {
	if m, ok := f.Models[model]; ok && m.Qualcomm != nil && m.Qualcomm.Convert != nil {
		return m.Qualcomm.Convert
	}
	return Convert{}
}

// QualcommCode is the code that writes model's packages for the Hexagon NPU: its own apple.code
// (the architecture's conversion, shared with Core AI's), qualcomm's code and its own
// qualcomm.code.
func (f *File) QualcommCode(model string) []string {
	var out []string
	add := func(cs []string) {
		for _, c := range cs {
			if !slices.Contains(out, c) {
				out = append(out, c)
			}
		}
	}
	m := f.Models[model]
	if m.Apple != nil {
		add(m.Apple.Code)
	}
	add(f.Qualcomm.Code)
	if m.Qualcomm != nil {
		add(m.Qualcomm.Code)
	}
	return out
}

// QualcommCalibration is the calibration of the integer path (qualcomm.calibration), with
// bonsaiai's values where it leaves them out (256 tokens, margin 2).
func (f *File) QualcommCalibration() Calibration {
	c := f.Qualcomm.Calibration
	if c.Tokens == 0 {
		c.Tokens = 256
	}
	if c.Margin == 0 {
		c.Margin = 2
	}
	return c
}

// QualcommFingerprint is the SHA-256 (hex) of model's qualcomm.convert, the calibration and how the
// packages are compiled (qualcomm.prebuild): what changes its packages beside the code
// (QualcommCode).
func (f *File) QualcommFingerprint(model string) string {
	b, _ := json.Marshal(struct {
		Convert     Convert
		Calibration Calibration
		Prebuild    map[string]QualcommPrebuild `json:",omitempty"`
	}{f.QualcommConvertOf(model), f.QualcommCalibration(), f.Qualcomm.Prebuild})
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
