package chat

import (
	"encoding/hex"
	"fmt"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
)

// RunEntry is a model's or a variant's fields of Run in a definition file.
type RunEntry struct {
	Prefill *string `yaml:"prefill"`
	Format  *string `yaml:"format"`
	Context *int    `yaml:"context"`
	Paged   *int    `yaml:"paged"`
	Tier    *string `yaml:"tier"`
	Codes   *string `yaml:"codes"`
	Experts *string `yaml:"experts"`
	KV      *string `yaml:"kv"`
	// FormatFor gives some tensors another weight format: SUBSTRING=FORMAT rules (Run.FormatFor).
	FormatFor *[]string `yaml:"format_for"`
	// Drafter is the drafter of its Core AI programs, OWNER/NAME@COMMIT (Run.Drafter).
	Drafter *string `yaml:"drafter"`
}

// variantEntry is a variant in a definition file: variants: {16: {memory: 2.3, prefill: auto}}.
type variantEntry struct {
	Memory   *PerVendor `yaml:"memory"`
	RunEntry `yaml:",inline"`
	// Export is the pinned export the variant runs, by target (the model's export).
	Export map[string]string `yaml:"export"`
	// Settings change the model's settings (Variant.Settings): any kind of model, a value or a
	// table by vendor (settings: {format: {qualcomm: fp16}}).
	Settings map[string]catalog.Setting `yaml:"settings"`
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
		if r.Prefill = *e.Prefill; !slices.Contains([]string{PrefillAuto, PrefillOn, PrefillOff}, r.Prefill) {
			return r, fmt.Errorf("prefill %q is not %s, %s or %s", r.Prefill, PrefillAuto, PrefillOn, PrefillOff)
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
	if e.Experts != nil {
		if r.Experts = strings.TrimSpace(*e.Experts); r.Experts == "" {
			return r, fmt.Errorf("experts is empty (mxfp4 for the checkpoint's)")
		}
	}
	if e.KV != nil {
		r.KV = strings.TrimSpace(*e.KV)
		if f, err := decode.ParseKVFormat(r.KV); err != nil || f == decode.KVChunks {
			return r, fmt.Errorf("kv %q is not f16, int8 or int4", r.KV)
		}
	}
	if e.FormatFor != nil {
		if len(*e.FormatFor) == 0 {
			return r, fmt.Errorf("format_for is empty")
		}
		for _, rule := range *e.FormatFor {
			if sub, f, ok := strings.Cut(rule, "="); !ok || sub == "" || f == "" || strings.ContainsAny(rule, ",/\\ ") {
				return r, fmt.Errorf("format_for %q is not SUBSTRING=FORMAT", rule)
			}
		}
		r.FormatFor = strings.Join(*e.FormatFor, ",")
	}
	if e.Drafter != nil {
		r.Drafter = strings.TrimSpace(*e.Drafter)
		if base, rev, _ := strings.Cut(r.Drafter, "@"); !strings.Contains(base, "/") || len(rev) < 8 {
			return r, fmt.Errorf("drafter %q is not OWNER/NAME@COMMIT", r.Drafter)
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

// toChips checks a definition's chips: each a chip of ExportChips (the M2's stands for it and the
// later ones), giving fields of Run, of a chat model.
func toChips(m Model, es map[string]*RunEntry) (map[string]Run, error) {
	out := map[string]Run{}
	for chip, e := range es {
		if !slices.Contains(ExportChips, chip) {
			return nil, fmt.Errorf("chips: %q is not a chip whose exports differ (%s; the last stands for the later chips)", chip, strings.Join(ExportChips, ", "))
		}
		if m.Kind != KindChat {
			return nil, fmt.Errorf("chips: %s: prefill, format, context, paged, tier, codes, format_for and drafter are for chat models (bonsaiai-chat)", chip)
		}
		if e == nil {
			return nil, fmt.Errorf("chips: %s gives nothing", chip)
		}
		r, err := toRun(*e)
		if err != nil {
			return nil, fmt.Errorf("chips: %s: %w", chip, err)
		}
		if r.Zero() {
			return nil, fmt.Errorf("chips: %s gives nothing", chip)
		}
		out[chip] = r
	}
	return out, nil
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
		for k, set := range e.Settings {
			if k == "" || len(set) == 0 {
				return nil, fmt.Errorf("variant of %d GB: settings %q gives nothing", gb, k)
			}
		}
		v.Settings = e.Settings
		if v.Memory == nil && r.Zero() && v.RunExports == nil && v.Settings == nil {
			return nil, fmt.Errorf("variant of %d GB gives nothing", gb)
		}
		out[gb] = v
	}
	return out, nil
}
