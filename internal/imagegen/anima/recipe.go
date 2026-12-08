package anima

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// This file reads the model's recipe into the options a conversion is made with; it writes no
// program. model-recipes.yaml's apple.code leaves it out of the conversion's hash: the values it
// reads are in the recipe's fingerprint (apple.convert) and in the exports' names (2026-12-02).

func init() { fillRecipe = FromRecipe }

// FromRecipe fills what a Core AI export's o leaves out from model name's recipe
// (model-recipes.yaml apple.convert): the formats of the text and the DiT (text_format,
// dit_format), the DiT's blocks a program holds (group) and the queries an attention scores at a
// time (qchunk), and the formats of some tensors (format_for, optional: ConvertOptions.FormatFor).
// An export for Intel's NPU takes the same values from intel.convert, and one for Qualcomm's
// Hexagon NPU from qualcomm.convert, each where it gives one
// (none given: Formats; a group by DefaultGroup, which keeps a program within Windows' 2 s on the
// NPU at each size; the code's qchunk). Other backends take those of the code.
func FromRecipe(name string, o *ConvertOptions) error {
	if o.Backend == llm.BackendIntel {
		return fromIntelRecipe(name, o)
	}
	if o.Backend == llm.BackendQNN {
		return fromConvert(name, o, chat.QualcommConvert)
	}
	if o.Backend != llm.BackendCoreAI {
		return nil
	}
	if err := chat.FillConvert(name, map[string]*int{"group": &o.Group, "qchunk": &o.QChunk},
		map[string]*string{"text_format": &o.TextFormat, "dit_format": &o.DitFormat}); err != nil {
		return fmt.Errorf("anima: %w", err)
	}
	if o.FormatFor != nil {
		return nil
	}
	c, by, err := chat.AppleConvert(name)
	if err != nil {
		return fmt.Errorf("anima: %w", err)
	}
	if _, ok := c["format_for"]; ok { // optional: none gives every tensor its part's format
		if o.FormatFor, err = c.Strings(by, "format_for"); err != nil {
			return fmt.Errorf("anima: %w", err)
		}
	}
	return nil
}

// fromIntelRecipe is FromRecipe for Intel's NPU: what o leaves out, from intel.convert where it
// gives it.
func fromIntelRecipe(name string, o *ConvertOptions) error {
	return fromConvert(name, o, chat.IntelConvert)
}

// fromConvert fills what o leaves out from the convert of model name's recipe that of gives
// (intel.convert, qualcomm.convert), where it gives it.
func fromConvert(name string, o *ConvertOptions, of func(string) (recipe.Convert, string, error)) error {
	c, by, err := of(name)
	if err != nil {
		return fmt.Errorf("anima: %w", err)
	}
	for key, p := range map[string]*int{"group": &o.Group, "qchunk": &o.QChunk} {
		if _, ok := c[key]; ok && *p <= 0 {
			if *p, err = c.Int(by, key); err != nil {
				return fmt.Errorf("anima: %w", err)
			}
		}
	}
	for key, p := range map[string]*string{"text_format": &o.TextFormat, "dit_format": &o.DitFormat} {
		if _, ok := c[key]; ok && *p == "" {
			if *p, err = c.String(by, key); err != nil {
				return fmt.Errorf("anima: %w", err)
			}
		}
	}
	if _, ok := c["dit_rows"]; ok && o.DitRows == nil {
		if o.DitRows, err = c.Ints(by, "dit_rows"); err != nil {
			return fmt.Errorf("anima: %w", err)
		}
	}
	if _, ok := c["vae_split"]; ok && o.VaeSplit == nil {
		if o.VaeSplit, err = c.Ints(by, "vae_split"); err != nil {
			return fmt.Errorf("anima: %w", err)
		}
	}
	if _, ok := c["format_for"]; ok && o.FormatFor == nil {
		if o.FormatFor, err = c.Strings(by, "format_for"); err != nil {
			return fmt.Errorf("anima: %w", err)
		}
	}
	return nil
}
