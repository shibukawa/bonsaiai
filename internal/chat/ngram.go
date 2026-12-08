package chat

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

// NGramKind is the kind of entry of a model's table of rows the host computes from the tokens
// (llm.ContextInputs: Qwen4-MoE's n-gram embedding, qwen4.NGramFile, 10.9 GB in MXFP4 rows,
// mapped): the derived checkpoint's file alone (converted/MODEL/any/ngram/v0-HASH), which the
// sources and Hugging Face hold as they hold a conversion. A machine that converts nothing (a
// reader), on AMD's NPU and on a Mac alike, takes it at prepare in place of the derived checkpoint
// (Qwen4's release: 114 GB read), and puts it where contextDir and OpenIronContextRows look.
const NGramKind = "ngram"

// ngramExport is the name of the entry's folder (its export under converted/MODEL/any).
const ngramExport = "ngram"

// ContextTables are the files of the tables model m's host reads rows of computed from the tokens
// (llm.ContextInputs), by the model's family, so that what reads an entry's recipe without the
// model's config (HostWant, hf plan) keys it the same.
func ContextTables(m Model) []string {
	if m.Family == "qwen4" {
		return []string{qwen4.NGramFile}
	}
	return nil
}

// ContextTablesDir is the folder repo's tables of rows computed from the tokens are kept in:
// context/OWNER/NAME/ngram under the cache's root.
func ContextTablesDir(repo string) string {
	base, _, _ := strings.Cut(repo, "@")
	return cache.Sub("context", filepath.FromSlash(base), ngramExport)
}

// ngramRecipe is the key of model m's table: the release's commit and the derived checkpoint's
// version (derivedRecipe) and the files. nil for a model with none, or when the commit is not
// known.
func ngramRecipe(ctx context.Context, m Model) map[string]string {
	t := ContextTables(m)
	if len(t) == 0 {
		return nil
	}
	r := derivedRecipe(ctx, m, m.Source())
	if r == nil {
		return nil
	}
	r["target"] = "any"
	r["files"] = strings.Join(t, ",")
	return r
}

// PrepareContextTables has model m's tables of rows computed from the tokens (ContextTables) in
// ContextTablesDir: from the sources (NGramKind), else (a builder) linked from the derived
// checkpoint where it is here, else written from the release read from Hugging Face a piece at a
// time, and put in the sources written back to. Nothing for a model with none.
func PrepareContextTables(ctx context.Context, m Model, log io.Writer) error {
	tables := ContextTables(m)
	if len(tables) == 0 {
		return nil
	}
	repo := m.Source()
	out := ContextTablesDir(repo)
	if haveTables(out, tables) && llm.ExportDone(out+".done") {
		return nil
	}
	// the derived checkpoint here has them (a machine that converted the model): linked, not
	// fetched again (10.9 GB), and put in the sources written back to as the entry
	if all := !slices.ContainsFunc(tables, func(t string) bool { return derivedTable(repo, t) == "" }); all {
		for _, t := range tables {
			if err := linkOrCopy(derivedTable(repo, t), filepath.Join(out, t), "the derived checkpoint", log); err != nil {
				return fmt.Errorf("chat: %s: its n-gram table: %w", m.Name, err)
			}
		}
		if r := ngramRecipe(ctx, m); r != nil {
			putConverted(sharedPlace(NGramKind, r, out), out, log)
		}
		os.WriteFile(out+".done", nil, 0o644)
		return nil
	}
	build := func() error {
		for _, t := range tables {
			dst := filepath.Join(out, t)
			if src := derivedTable(repo, t); src != "" {
				if err := linkOrCopy(src, dst, "the derived checkpoint", log); err != nil {
					return err
				}
				continue
			}
			if t != qwen4.NGramFile {
				return fmt.Errorf("chat: %s: no %s in the derived checkpoint", m.Name, t)
			}
			if err := os.MkdirAll(out, 0o755); err != nil {
				return err
			}
			base, rev, _ := strings.Cut(repo, "@")
			if err := qwen4.WriteNGramTable(qwen4.NewHTTPSource(ctx, base, rev), dst, log); err != nil {
				return err
			}
		}
		return nil
	}
	if err := SharedExport(ctx, NGramKind, ngramRecipe(ctx, m), out, log, build); err != nil {
		return fmt.Errorf("chat: %s: its n-gram table: %w", m.Name, err)
	}
	if !haveTables(out, tables) {
		return fmt.Errorf("chat: %s: its tables are not in %s", m.Name, out)
	}
	os.WriteFile(out+".done", nil, 0o644)
	return nil
}

// derivedTable is table t of the checkpoint derived here from repo's release (DerivedDir: of its
// revision), "" when it is not there.
func derivedTable(repo, t string) string {
	if p := filepath.Join(DerivedDir(repo), t); exists(p) {
		return p
	}
	return ""
}

func haveTables(dir string, tables []string) bool {
	for _, t := range tables {
		if !exists(filepath.Join(dir, t)) {
			return false
		}
	}
	return true
}
