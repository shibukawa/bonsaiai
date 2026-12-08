package chat

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// StaticKind is the kind of entry of a static embedding's table of token vectors (the checkpoint's
// model.safetensors as it is: F16, mapped by staticembed), which the sources and Hugging Face hold
// as they hold a conversion: Hugging Face's original/ has no weights, so a machine that takes the
// model from the converted models alone takes the table from this entry.
const StaticKind = "static"

// StaticFile is the checkpoint's file a static embedding runs.
const StaticFile = "model.safetensors"

// StaticOut is the folder a static embedding's table is kept in: static/OWNER/NAME under the
// cache's root.
func StaticOut(repo string) string {
	base, _, _ := strings.Cut(repo, "@")
	return cache.Sub("static", filepath.FromSlash(base))
}

// PrepareStatic is the path of model m's table of token vectors (a static embedding): the entry
// of the sources (StaticKind), else the checkpoint's file downloaded from its repository and kept
// as the entry (put in the sources written back to). A machine that converts nothing takes the
// checkpoint's file where no source has the entry, as before the entry.
func PrepareStatic(ctx context.Context, m Model, log io.Writer) (string, error) {
	repo := m.Source()
	out := StaticOut(repo)
	want := filepath.Join(out, StaticFile)
	if _, err := os.Stat(want); err == nil && llm.ExportDone(out+".done") {
		return want, nil
	}
	build := func() error {
		src, err := fetch(ctx, repo, StaticFile, log)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(out, 0o755); err != nil {
			return err
		}
		os.Remove(want)
		if err := os.Link(src, want); err != nil { // the same bytes: linked, else copied
			raw, rerr := os.ReadFile(src)
			if rerr != nil {
				return rerr
			}
			if err := os.WriteFile(want, raw, 0o644); err != nil {
				return err
			}
		}
		return nil
	}
	err := SharedExport(ctx, StaticKind, staticRecipe(ctx, m), out, log, build)
	var nf *llm.NotFetchedError
	fallback := errors.As(err, &nf)
	if fallback {
		// a context that converts nothing (a reader, or the prefetch before a builder's prepare)
		// and no source with the entry: the checkpoint's file, not marked done, so that a prepare
		// that converts still keeps it as the entry and puts it in the sources
		err = build()
	}
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(want); err != nil {
		return "", fmt.Errorf("chat: %s: the table of token vectors is not there: %w", m.Name, err)
	}
	if !fallback {
		os.WriteFile(out+".done", nil, 0o644)
	}
	return want, nil
}

// staticRecipe is the key of model m's table of token vectors: the model, its repository and the
// SHA-256 the definitions pin of the file (the bytes), with its commit when it is known. nil when
// neither the file's SHA-256 nor the commit is known (it is taken from the repository then, not
// shared).
func staticRecipe(ctx context.Context, m Model) map[string]string {
	base, _, _ := strings.Cut(m.Repo, "@")
	r := map[string]string{"model": m.Name, "target": "any", "source": base, "file": StaticFile}
	if d, ok := m.SHA256[StaticFile]; ok {
		r["sha256:"+StaticFile] = strings.ToLower(d)
		return r
	}
	commit := sourceCommit(ctx, m)
	if commit == "" {
		return nil
	}
	r["commit"] = commit
	return r
}
