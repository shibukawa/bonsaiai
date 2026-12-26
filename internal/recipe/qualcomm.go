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
//   - GGML: the model runs on ggml's graphs BonsaiAI builds (internal/llm/ggmldec through ggml's
//     Hexagon backend) from a package of a GGUF file for every HTP, in place of the QNN packages
//     (which stay its fallback); docs/design/qualcomm-hexagon.md
type Qualcomm struct {
	Version int           `yaml:"version"`
	Convert Convert       `yaml:"convert"`
	Code    Strings       `yaml:"code"`
	GGML    *QualcommGGML `yaml:"ggml"`
}

// QualcommGGML is how a model's package for ggml's graphs (target ggml-hexagon) is made: its
// checkpoint converted by llama.cpp's convert_hf_to_gguf.py at Commit (Qwen3.5's merges off,
// tools/ggml), then quantized by the llama-quantize of the release Release (the same commit).
//   - Version: the package's (converted/MODEL/ggml-hexagon/chat/vN); raise it whenever the rest
//     changes what it holds (testdata/ggml-versions.txt)
//   - Quant: llama-quantize's type (q4_0: what ggml-hexagon's matmuls take on the HTP, with q8_0
//     and mxfp4)
//   - Embedding: the token embedding's type (--token-embedding-type), llama-quantize's own when
//     empty (q6_k for q4_0)
//   - Tensors: the types of tensors by name (--tensor-type NAME=TYPE)
//   - QAT: the grid the checkpoint was trained on (q4_0: Google's quantization-aware releases):
//     the package's Q4_0 tensors are quantized again from the BF16 GGUF onto it
//     (ggml.QuantizeQ4_0Grid), each block's scale fit, where llama-quantize puts about 4 blocks
//     in 10 on another grid
//   - Context: the positions the cache holds when it runs (32768 when 0); not of the package,
//     so not in GGMLFingerprint
//   - Memory: the machine's memory in GB it runs on ggml's graphs from (chat.MachineMemory),
//     QNN's packages on one of less (none: every machine); not of the package either
//   - Requant: packages made from this one with tensors quantized again, by name, for machines
//     of less memory (GGMLRequant); each its own version and fingerprint, not this one's
type QualcommGGML struct {
	Version   int                    `yaml:"version"`
	Release   string                 `yaml:"release"`
	Commit    string                 `yaml:"commit"`
	Quant     string                 `yaml:"quant"`
	Embedding string                 `yaml:"embedding,omitempty"`
	Tensors   map[string]string      `yaml:"tensors,omitempty"`
	QAT       string                 `yaml:"qat,omitempty" json:",omitempty"`
	Context   int                    `yaml:"context,omitempty" json:"-"`
	Memory    int                    `yaml:"memory,omitempty" json:"-"`
	Requant   map[string]GGMLRequant `yaml:"requant,omitempty" json:"-"`
}

// GGMLRequant is a package made from a model's ggml-hexagon package (its version of the recipe)
// with the tensors Tensors names quantized again into Type, weighed by an importance matrix
// measured over tools/ggml's calibration texts (ggmlmodels.Requant): gpt-oss-20b's experts in
// Q2_K for 16 GB. A machine of less memory than Below runs it in place of the package (the one
// of the least Below above the machine's); its export is chat-NAME (converted/MODEL/ggml-hexagon/
// chat-NAME/vN).
//   - Version: raise it whenever it, the package it is made from or the calibration texts change
//     (testdata/ggml-versions.txt)
type GGMLRequant struct {
	Version int    `yaml:"version"`
	Below   int    `yaml:"below"`
	Tensors string `yaml:"tensors"`
	Type    string `yaml:"type"`
}

// GGMLRequantTypes are the types a package's tensors are quantized again into: those the HTP
// keeps as they are, smaller than MXFP4 (Q3_K it lays out as large: docs/design/qualcomm-hexagon.md).
var GGMLRequantTypes = []string{"q2_k"}

func (r GGMLRequant) check(at string) error {
	switch {
	case r.Version < 1:
		return fmt.Errorf("%s.version: %d (1 or more)", at, r.Version)
	case r.Below <= 0:
		return fmt.Errorf("%s.below: %d (the GB of memory a machine has less of to run it)", at, r.Below)
	case !slices.Contains(GGMLRequantTypes, r.Type):
		return fmt.Errorf("%s.type: %q (%v)", at, r.Type, GGMLRequantTypes)
	}
	if _, err := regexp.Compile(r.Tensors); err != nil || r.Tensors == "" {
		return fmt.Errorf("%s.tensors: %q is not a regular expression of tensors' names", at, r.Tensors)
	}
	return nil
}

var (
	ggmlRelease = regexp.MustCompile(`^b[0-9]+$`)
	ggmlCommit  = regexp.MustCompile(`^[0-9a-f]{40}$`)
	ggmlType    = regexp.MustCompile(`^[a-z0-9_]+$`)
)

func (g QualcommGGML) check(at string) error {
	switch {
	case g.Version < 1:
		return fmt.Errorf("%s.version: %d (1 or more)", at, g.Version)
	case !ggmlRelease.MatchString(g.Release):
		return fmt.Errorf("%s.release: %q is not a llama.cpp release (bNNNN)", at, g.Release)
	case !ggmlCommit.MatchString(g.Commit):
		return fmt.Errorf("%s.commit: %q is not a full commit", at, g.Commit)
	case !ggmlType.MatchString(g.Quant):
		return fmt.Errorf("%s.quant: %q", at, g.Quant)
	case g.Embedding != "" && !ggmlType.MatchString(g.Embedding):
		return fmt.Errorf("%s.embedding: %q", at, g.Embedding)
	case g.Context < 0:
		return fmt.Errorf("%s.context: %d", at, g.Context)
	case g.QAT != "" && g.QAT != "q4_0":
		return fmt.Errorf("%s.qat: %q (q4_0, the one grid fit)", at, g.QAT)
	case g.QAT != "" && g.Quant != g.QAT:
		return fmt.Errorf("%s.qat: %s with quant %s (the grid is fit to the quant's tensors)", at, g.QAT, g.Quant)
	}
	for n, t := range g.Tensors {
		if n == "" || !ggmlType.MatchString(t) {
			return fmt.Errorf("%s.tensors: %q: %q", at, n, t)
		}
	}
	for n, r := range g.Requant {
		if !ggmlType.MatchString(n) {
			return fmt.Errorf("%s.requant: %q is not a name", at, n)
		}
		if err := r.check(at + ".requant." + n); err != nil {
			return err
		}
	}
	return nil
}

func (q Qualcomm) check(at string) error {
	if q.Version < 0 {
		return fmt.Errorf("%s.version: %d", at, q.Version)
	}
	if q.GGML != nil {
		if err := q.GGML.check(at + ".ggml"); err != nil {
			return err
		}
	}
	return q.Convert.check(at + ".convert")
}

// QualcommGGMLOf is model's qualcomm.ggml: nil when it runs on QNN alone.
func (f *File) QualcommGGMLOf(model string) *QualcommGGML {
	if m, ok := f.Models[model]; ok && m.Qualcomm != nil {
		return m.Qualcomm.GGML
	}
	return nil
}

// GGMLFingerprint is the SHA-256 (hex) of how model's ggml-hexagon package is made, its version
// left out: what changes the package beside tools/ggml's scripts (ggmltools.Hash).
func (f *File) GGMLFingerprint(model string) string {
	g := f.QualcommGGMLOf(model)
	if g == nil {
		return ""
	}
	c := *g
	c.Version = 0
	b, _ := json.Marshal(c)
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// GGMLRequantFingerprint is the SHA-256 (hex) of how model's package name of qualcomm.ggml.requant
// is made, its version left out: its tensors and type, the package it is made from
// (GGMLFingerprint and its version) and calib, the calibration texts' hash (ggmltools.CalibrationHash).
func (f *File) GGMLRequantFingerprint(model, name, calib string) string {
	g := f.QualcommGGMLOf(model)
	if g == nil {
		return ""
	}
	r, ok := g.Requant[name]
	if !ok {
		return ""
	}
	r.Version, r.Below = 0, 0 // Below: where it runs, not what it is
	b, _ := json.Marshal(struct {
		Requant     GGMLRequant
		From        string
		FromVersion int
		Calib       string
	}{r, f.GGMLFingerprint(model), g.Version, calib})
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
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
