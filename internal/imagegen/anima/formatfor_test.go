package anima

import (
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestExportNameFormatFor names the rules of FormatFor (by their hash, in their order) and leaves
// the name of an export without them as it was.
func TestExportNameFormatFor(t *testing.T) {
	o := ConvertOptions{Backend: "coreai", Width: 1024, Height: 1024, Dit: "anima-turbo-v1.2.safetensors", TextFormat: "int8", DitFormat: "int8", Group: 4, QChunk: 512}
	plain := ExportName(o)
	if strings.Contains(plain, "-f") {
		t.Errorf("%s: a tag with no rules", plain)
	}
	o.FormatFor = []string{"dit.blocks.0.=fp16", "dit.blocks.27.=fp16"}
	a := ExportName(o)
	if a == plain || !strings.Contains(a, "-int8-int8-f") {
		t.Errorf("%s: no tag of the rules (without them %s)", a, plain)
	}
	o.FormatFor = []string{"dit.blocks.27.=fp16", "dit.blocks.0.=fp16"}
	if b := ExportName(o); b == a {
		t.Errorf("%s: the same name for the rules in another order (the last match wins)", b)
	}
}

// TestCheckFormatFor takes rules of a weight format that name a tensor of the text encoder or the
// DiT, and refuses the others.
func TestCheckFormatFor(t *testing.T) {
	names := []string{"qwen.layers.0.mlp.up_proj.weight", "dit.blocks.3.mlp.layer1.weight", "dit.llm_adapter.blocks.0.mlp.0.weight",
		"vae.decoder.mid_block.attentions.0.to_q.weight"}
	for _, c := range []struct {
		rules []string
		ok    bool
	}{
		{nil, true},
		{[]string{"qwen.layers.0.=fp16", "dit.blocks.3.=lut8", "mlp=int4-g32"}, true},
		{[]string{"dit.blocks.3.mlp.layer1.weight=int8"}, true},
		{[]string{"dit.blocks.3."}, false},      // no format
		{[]string{"=fp16"}, false},              // no substring
		{[]string{"dit.blocks.3.=fp32"}, false}, // no weight format
		{[]string{"dit.block.3.=fp16"}, false},  // mistyped: no tensor
		{[]string{"mid_block.=fp16"}, false},    // the VAE's alone
		{[]string{"dit.blocks.4.=fp16"}, false}, // no such block
		{[]string{"qwen.layers.0.=lut6r"}, true},
	} {
		if err := CheckFormatFor(c.rules, names); (err == nil) != c.ok {
			t.Errorf("%q: %v, want ok %v", c.rules, err, c.ok)
		}
	}
}

// TestFromRecipeNoFormatFor leaves FormatFor empty for a recipe without format_for (the
// built-in Anima-Turbo's), and keeps rules given before it.
func TestFromRecipeNoFormatFor(t *testing.T) {
	o := ConvertOptions{Backend: llm.BackendCoreAI}
	if err := FromRecipe("Anima-Turbo", &o); err != nil {
		t.Fatal(err)
	}
	if o.FormatFor != nil || o.TextFormat == "" {
		t.Errorf("%+v: want the recipe's formats and no rules", o)
	}
	o = ConvertOptions{Backend: llm.BackendCoreAI, FormatFor: []string{"dit.blocks.0.=fp16"}}
	if err := FromRecipe("Anima-Turbo", &o); err != nil {
		t.Fatal(err)
	}
	if len(o.FormatFor) != 1 {
		t.Errorf("%q: the rules given were replaced", o.FormatFor)
	}
}
