package ming

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// A checkpoint derived under BonsaiAI's name before (hwnpu) is derived all the same, of the
// version DeriveVersion asks for.
func TestIsDerivedLegacyKey(t *testing.T) {
	for _, c := range []struct {
		config string
		want   bool
	}{
		{fmt.Sprintf(`{"bonsaiai_mxfp4":{"version":%d}}`, DeriveVersion), true},
		{fmt.Sprintf(`{"hwnpu_mxfp4":{"version":%d}}`, DeriveVersion), true},
		{fmt.Sprintf(`{"hwnpu_mxfp4":{"version":%d}}`, DeriveVersion-1), false},
		{`{"model_type":"bailing_moe"}`, false},
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(c.config), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := IsDerived(dir); got != c.want {
			t.Errorf("IsDerived(%s) = %v, want %v", c.config, got, c.want)
		}
	}
}
