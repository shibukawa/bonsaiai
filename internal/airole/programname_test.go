package airole

import "testing"

// TestProgramName: a program by its file's name, a size's with its size, an export's one program
// by the export's name.
func TestProgramName(t *testing.T) {
	for path, want := range map[string]string{
		"/m/x.coreai/dit_double_1.aimodel":           "dit_double_1.aimodel",
		"/m/da3-base-v1.coreai/504x378/vit.aimodel":  "504x378/vit.aimodel",
		"504x504/head.aimodel":                       "504x504/head.aimodel",
		"/m/rtmdet-r1-fp16-640.coreai/model.aimodel": "rtmdet-r1-fp16-640.coreai",
		"/m/p.aimodel#s512x512":                      "p.aimodel",
		"/m/rtmdet-r1-fp16-640.mlpackage":            "rtmdet-r1-fp16-640.mlpackage",
		"/m/model.aimodel":                           "model.aimodel",
		"/m/1x/vit.aimodel":                          "vit.aimodel",
		"model.safetensors":                          "model.safetensors",
	} {
		if got := ProgramName(path); got != want {
			t.Errorf("%s: %q, want %q", path, got, want)
		}
	}
}
