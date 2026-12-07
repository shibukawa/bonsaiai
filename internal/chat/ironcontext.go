package chat

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

// OpenIronContextRows gives m, an export in dir that reads rows the host computes from the tokens
// (iron.Model.ReadsContextRows: Qwen4's n-gram embedding), its table: the export's config.json
// says the model, and the table is the first found of the export's directory, then the
// checkpoints derived from a release in the cache (derived/OWNER/NAME, whose derivation writes
// Qwen4's n-gram table: bonsaiai-dev mxfp4 or bonsaiai-dev ngram), each checked against the
// config when opened. Nothing for an export that reads none.
func OpenIronContextRows(m *iron.Model, dir string) error {
	if !m.ReadsContextRows() {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return fmt.Errorf("chat: %s reads n-gram rows, and its config.json: %w", dir, err)
	}
	if !qwen4.IsConfig(raw) {
		return fmt.Errorf("chat: %s reads rows computed from the tokens, which only Qwen4-MoE's exports do", dir)
	}
	c, err := qwen4.ParseConfig(raw)
	if err != nil {
		return err
	}
	var ci llm.ContextInputs = c
	inputs := ci.ContextInputs()
	dirs := []string{dir}
	for _, pat := range []string{cache.Sub("context", "*", "*", ngramExport), cache.Sub("derived", "*", "*")} {
		more, _ := filepath.Glob(pat)
		dirs = append(dirs, more...)
	}
	var firstErr error
	for _, d := range dirs {
		if !hasContextTables(d, inputs) {
			continue
		}
		rows, err := ci.OpenContextRows(d)
		if err != nil {
			firstErr = cmpErr(firstErr, err) // another model's table
			continue
		}
		return m.SetContextRows(rows, c.PLEEmbedDim)
	}
	if firstErr != nil {
		return firstErr
	}
	return fmt.Errorf("chat: no %s of this model in %s or the derived checkpoints (bonsaiai-dev ngram -o %s hf:Qwen/Qwen4-35B-A3B writes it)",
		qwen4.NGramFile, dir, filepath.Join(dir, qwen4.NGramFile))
}

func hasContextTables(dir string, inputs []llm.TokenInput) bool {
	for _, lk := range inputs {
		if _, err := os.Stat(filepath.Join(dir, lk.Table)); err != nil {
			return false
		}
	}
	return len(inputs) > 0
}

func cmpErr(a, b error) error {
	if a != nil {
		return a
	}
	return b
}
