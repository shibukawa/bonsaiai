package ming

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// FromRecipe fills what o leaves out from the apple.convert of model name's recipe
// (model-recipes.yaml): the text encoder's projections' format (text_format) and its experts'
// (experts_format, experts_group, experts_quant), the DiT's (dit_format) and the VAE's
// (vae_format), the DiT's blocks a program (group) and the VAE attention's queries at a time
// (qchunk), so that a change of them is one of the recipe, not of the code.
func FromRecipe(name string, o *ConvertOptions) error {
	err := chat.FillConvert(name,
		map[string]*int{"group": &o.Image.Group, "qchunk": &o.Image.QChunk, "experts_group": &o.Text.ExpertsGroup},
		map[string]*string{"text_format": &o.Text.Format, "experts_format": &o.Text.ExpertsFormat, "experts_quant": &o.Text.ExpertsQuant,
			"dit_format": &o.Image.DitFormat, "vae_format": &o.Image.VaeFormat})
	if err != nil {
		return fmt.Errorf("ming: %w", err)
	}
	return nil
}
