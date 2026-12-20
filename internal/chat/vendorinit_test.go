package chat

import "testing"

// Reading the built-in models.yaml asks no vendor: a setting by vendor at a model's top level
// (settings: {speech: {amd: ...}}) has the table, which chat's init reads, ask HereVendor, which
// finds the NPU once and keeps it, before a test or a command sets BONSAIAI_BACKEND (on CI's
// machine without an NPU every model's memory was then its vendors' largest). A setting by vendor
// goes in a variant, read when a machine's model is picked.
func TestBuiltinAsksNoVendor(t *testing.T) {
	saved := HereVendor
	defer func() { HereVendor = saved }()
	asked := 0
	HereVendor = func() string { asked++; return "" }
	if err := LoadModels(nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if asked > 0 {
		t.Errorf("reading the built-in models.yaml asked HereVendor %d times", asked)
	}
}
