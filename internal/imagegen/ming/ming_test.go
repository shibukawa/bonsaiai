package ming

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestTemplateTokens checks a prompt in Ming's chat template against the ids Ming's processor
// gives (BailingMM2's apply_chat_template, transformers 4.57.1): BONSAIAI_TEST_MING_DIR is
// Ming-Image's mllm/ (or a checkpoint folder of ming_ling_checkpoint.py).
func TestTemplateTokens(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_MING_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_MING_DIR not set")
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	got := tok.Encode(fmt.Sprintf(Template, "An apple on a table."))
	want := []int32{157151, 90827, 157152, 651, 4929, 82317, 10618, 37862, 311, 198, 198, 14136, 5381, 6350, 928, 156895,
		157151, 39, 116171, 157152, 2380, 22745, 366, 259, 3742, 13, 156895, 157151, 8469, 7342, 5468, 157152}
	if !slices.Equal(got, want) {
		t.Fatalf("ids\n got %v\nwant %v", got, want)
	}
}

// TestPatchify checks that unpatchify inverts patchify on a size whose patches do not fill the rows.
func TestPatchify(t *testing.T) {
	c := Config{Width: 832, Height: 1248, Latent: 64}
	c.Tokens = (c.Width / 16) * (c.Height / 16)
	c.ImageRows = (c.Tokens + 511) / 512 * 512
	lat := make([]float32, 16*(c.Height/8)*(c.Width/8))
	for i := range lat {
		lat[i] = float32(i)
	}
	back := make([]float32, len(lat))
	c.unpatchify(c.patchify(lat), back)
	if !slices.Equal(lat, back) {
		t.Fatal("unpatchify(patchify(x)) != x")
	}
}
