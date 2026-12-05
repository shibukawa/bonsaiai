package chat

import (
	"encoding/hex"
	"fmt"
	"slices"
	"strings"
)

// RunEntry is a model's or a variant's fields of Run in a definition file.
type RunEntry struct {
	Prefill *string `yaml:"prefill"`
	Format  *string `yaml:"format"`
	Context *int    `yaml:"context"`
	Paged   *int    `yaml:"paged"`
	Tier    *string `yaml:"tier"`
	Codes   *string `yaml:"codes"`
	// ExpertsForm is Run.ExpertsForm: q8 or nvfp4 (the forms llm.FormDerived models know)
	ExpertsForm *string `yaml:"experts_form"`
}

// variantEntry is a variant in a definition file: variants: {16: {memory: 2.3, prefill: auto}}.
type variantEntry struct {
	Memory   *PerVendor `yaml:"memory"`
	RunEntry `yaml:",inline"`
	// Export is the pinned export the variant runs, by target (the model's export).
	Export map[string]string `yaml:"export"`
}

// toRunExports checks a model's or a variant's export: each a target's export the model pins.
func toRunExports(pins map[string]map[string]Pin, raw map[string]string) (map[string]string, error) {
	out := map[string]string{}
	for target, name := range raw {
		if _, ok := pins[target][name]; !ok {
			return nil, fmt.Errorf("%s: %s is not an export the model pins (exports.%s)", target, name, target)
		}
		out[target] = name
	}
	return out, nil
}

// toRun checks a definition's fields of Run.
func toRun(e RunEntry) (Run, error) {
	var r Run
	if e.Prefill != nil {
		if r.Prefill = *e.Prefill; !slices.Contains([]string{PrefillAuto, PrefillOn, PrefillOff, PrefillOnDemand}, r.Prefill) {
			return r, fmt.Errorf("prefill %q is not %s, %s, %s or %s", r.Prefill, PrefillAuto, PrefillOn, PrefillOff, PrefillOnDemand)
		}
	}
	if e.Format != nil {
		if r.Format = strings.TrimSpace(*e.Format); r.Format == "" {
			return r, fmt.Errorf("format is empty")
		}
	}
	if e.Context != nil {
		if r.Context = *e.Context; r.Context <= 0 {
			return r, fmt.Errorf("context %d is not a positive number of tokens", r.Context)
		}
	}
	if e.Paged != nil {
		if r.Paged = *e.Paged; r.Paged == 0 || r.Paged < -1 {
			return r, fmt.Errorf("paged %d is not a chunk of tokens or -1 (never)", r.Paged)
		}
	}
	if e.Codes != nil {
		r.Codes = strings.TrimSpace(*e.Codes)
		if _, err := hex.DecodeString(r.Codes); err != nil || len(r.Codes) != 8 {
			return r, fmt.Errorf("codes %q is not the 8 hex digits of a codes directory's hash", r.Codes)
		}
	}
	if e.ExpertsForm != nil {
		if r.ExpertsForm = strings.TrimSpace(*e.ExpertsForm); r.ExpertsForm != "q8" && r.ExpertsForm != "nvfp4" {
			return r, fmt.Errorf("experts_form %q is not q8 or nvfp4", r.ExpertsForm)
		}
	}
	if e.Tier != nil {
		if r.Tier = strings.TrimSpace(*e.Tier); r.Tier == "" {
			return r, fmt.Errorf("tier is empty (none for no shorter caches)")
		}
		if _, err := Tiers(r.Tier); err != nil {
			return r, fmt.Errorf("tier %q is not auto, none or a list of caches: %w", r.Tier, err)
		}
	}
	return r, nil
}

// toVariants checks a definition's variants: each above the model's machine (the least of its
// vendors', where they differ), giving something, and the fields of Run only for a chat model.
func toVariants(m Model, es map[int]*variantEntry) (map[int]Variant, error) {
	least := m.Machine
	for _, gb := range m.MachineBy {
		least = min(least, int(gb))
	}
	out := map[int]Variant{}
	for gb, e := range es {
		switch {
		case e == nil:
			return nil, fmt.Errorf("variant of %d GB gives nothing", gb)
		case m.Machine <= 0:
			return nil, fmt.Errorf("variants need machine, the memory the model itself is for")
		case gb <= least:
			return nil, fmt.Errorf("variant of %d GB is not above machine (%d GB), which the model itself is for", gb, least)
		}
		r, err := toRun(e.RunEntry)
		if err != nil {
			return nil, fmt.Errorf("variant of %d GB: %w", gb, err)
		}
		if !r.Zero() && m.Kind != KindChat {
			return nil, fmt.Errorf("variant of %d GB: prefill, format, context, paged, tier and codes are for chat models (bonsaiai-chat)", gb)
		}
		v := Variant{Run: r}
		if e.Memory != nil {
			v.Memory = *e.Memory
		}
		if e.Export != nil {
			if v.RunExports, err = toRunExports(m.Pins, e.Export); err != nil {
				return nil, fmt.Errorf("variant of %d GB: export: %w", gb, err)
			}
		}
		if v.Memory == nil && r.Zero() && v.RunExports == nil {
			return nil, fmt.Errorf("variant of %d GB gives nothing", gb)
		}
		out[gb] = v
	}
	return out, nil
}
