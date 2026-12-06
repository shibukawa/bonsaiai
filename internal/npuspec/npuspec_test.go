package npuspec

import (
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// TestNamesAgree checks the table against the names the other packages keep: the targets of
// internal/cache, the vendors of the definitions, and its own rows against each other.
func TestNamesAgree(t *testing.T) {
	for _, target := range []string{cache.AMDTarget, cache.CoreAITarget, cache.CoreMLTarget, cache.QNNTarget} {
		if _, ok := find(Targets, func(x Target) bool { return x.Name == target }); !ok {
			t.Errorf("no target %s of internal/cache", target)
		}
	}
	vendors := func(v string) {
		if v != "" && !slices.Contains(catalog.Vendors, v) {
			t.Errorf("vendor %q is not one of catalog.Vendors %v", v, catalog.Vendors)
		}
	}
	for _, d := range Devices {
		vendors(d.Vendor)
		for _, f := range []string{d.Format, d.Native} {
			if _, ok := FormatOf(f); !ok {
				t.Errorf("device %s: no format %s", d.Name, f)
			}
		}
	}
	for _, f := range Formats {
		vendors(f.Vendor)
		if f.Device != "" && !isDevice(f.Device) {
			t.Errorf("format %s: no device %s", f.Name, f.Device)
		}
	}
	for _, x := range Targets {
		vendors(x.Vendor)
		if x.Device != "" && !isDevice(x.Device) {
			t.Errorf("target %s: no device %s", x.Name, x.Device)
		}
		if _, ok := FormatOf(x.Format); x.Format != "" && !ok {
			t.Errorf("target %s: no format %s", x.Name, x.Format)
		}
	}
}
