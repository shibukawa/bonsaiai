package catalog

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// Setting is a setting of a model (models.yaml's settings: a transcription model's format) by
// the vendor of the machine's NPU, as PerVendor is a number: one value for every vendor ("" holds
// it), or a table of vendors and Apple's chips (format: {qualcomm: int8}). A vendor the table
// leaves out has no setting: the role's own default (the recipe's, the architecture's) stays.
type Setting map[string]string

// For is the setting on a machine whose NPU is vendor's: on Apple's, this machine's chip's when
// the table names it, else the vendor's, else the one for every vendor; false for none.
func (s Setting) For(vendor string) (string, bool) {
	if vendor == "apple" {
		if c := ChipName(); c != "" {
			if v, ok := s[c]; ok {
				return v, true
			}
		}
	}
	if v, ok := s[vendor]; ok {
		return v, true
	}
	v, ok := s[""]
	return v, ok
}

// UnmarshalYAML reads a value or a table of vendors and chips.
func (s *Setting) UnmarshalYAML(unmarshal func(any) error) error {
	var one string
	if err := unmarshal(&one); err == nil {
		*s = Setting{"": one}
		return nil
	}
	var by map[string]string
	if err := unmarshal(&by); err != nil {
		return fmt.Errorf("a value or a table of vendors (%s) and chips (%s)", strings.Join(Vendors, ", "), strings.Join(Chips, ", "))
	}
	for v := range by {
		if !slices.Contains(Vendors, v) && !slices.Contains(Chips, v) {
			return fmt.Errorf("%q is not a vendor (%s) or a chip (%s)", v, strings.Join(Vendors, ", "), strings.Join(Chips, ", "))
		}
	}
	*s = by
	return nil
}

// MarshalYAML writes s as UnmarshalYAML reads it: a value for every vendor, else the table.
func (s Setting) MarshalYAML() (any, error) {
	if v, ok := s[""]; ok && len(s) == 1 {
		return v, nil
	}
	return map[string]string(s), nil
}

// HereVendor is the vendor of this machine's NPU (Vendors; "" without one) that a model's
// settings by vendor are read for (SettingsFor): internal/chat sets it to its HereVendor, which
// finds the NPU.
var HereVendor = func() string { return "" }

// SettingsFor are the settings of by on a machine whose NPU is vendor's (Setting.For), nil when
// there are none. vendor is asked for only when a setting is a table.
func SettingsFor(by map[string]Setting, vendor func() string) map[string]string {
	var out map[string]string
	here, known := "", false
	for _, k := range slices.Sorted(maps.Keys(by)) {
		s := by[k]
		if _, one := s[""]; !one && !known {
			here, known = vendor(), true
		}
		if v, ok := s.For(here); ok {
			if out == nil {
				out = map[string]string{}
			}
			out[k] = v
		}
	}
	return out
}
