// Package finish does to a finished export what its recipe's finish says (model-recipes.yaml
// models.NAME.amd.finish, models.NAME.apple.finish): the steps after the script or the
// conversion that made it, before it is moved into place and described (entry.json).
package finish

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// Run does steps to the export in dir, then checks that it holds no tokenizer file the steps do
// not make binary (recipe.IsTokenizerFile): a model whose recipe forgets one stops its build
// rather than ship the text the runtime would parse. A step done before (its binary file there,
// its text gone: an export finished already) is done again by nothing. source is the checkpoint
// the export was made from (an flm step reads it; "" for none), then the recipe's drafter's
// directory and its name (OWNER/NAME@COMMIT; the flm step qwen35 writes it into the export).
func Run(dir string, steps []recipe.Step, source ...string) error {
	made := map[string]string{}
	for _, s := range steps {
		if s.FLM != "" {
			if len(source) == 0 || source[0] == "" {
				return fmt.Errorf("finish: flm: no checkpoint the export was made from")
			}
			if s.FLM == "nemotronh" {
				// from the GGUF and importance matrix flm.json names (read by ranges), not the release
				if err := flmdec.WriteNHExport(dir, "", "", nil); err != nil {
					return fmt.Errorf("finish: flm: %w", err)
				}
				continue
			}
			if s.FLM == "gemma4" {
				if err := flmdec.WriteG4Export(dir, source[0]); err != nil {
					return fmt.Errorf("finish: flm: %w", err)
				}
				continue
			}
			if s.FLM == "qwen35" {
				drafter, repo := "", ""
				if len(source) >= 3 {
					drafter, repo = source[1], source[2]
				}
				if err := flmdec.WriteF35Export(dir, source[0], drafter, repo); err != nil {
					return fmt.Errorf("finish: flm: %w", err)
				}
				continue
			}
			cfg, err := flmdec.ReadConfig(source[0])
			if err != nil {
				return fmt.Errorf("finish: flm: %w", err)
			}
			// a variant whose experts are in other formats (fewer bits, places) decodes with IRON
			if ok, err := flmdec.TakesExport(dir, cfg.NumExperts); err != nil {
				return fmt.Errorf("finish: flm: %w", err)
			} else if ok {
				if err := flmdec.WriteExport(filepath.Join(dir, flmdec.ExportDir), source[0]); err != nil {
					return fmt.Errorf("finish: flm: %w", err)
				}
			}
		}
		for _, f := range s.Remove {
			if err := os.Remove(filepath.Join(dir, filepath.FromSlash(f))); err != nil && !errors.Is(err, fs.ErrNotExist) {
				return fmt.Errorf("finish: remove %s: %w", f, err)
			}
		}
		for _, f := range s.Tokenizer {
			src := filepath.Join(dir, filepath.FromSlash(f))
			dst := tokenizer.BinaryPath(src)
			if other, ok := made[dst]; ok {
				return fmt.Errorf("finish: %s and %s make the same %s", other, f, filepath.Base(dst))
			}
			made[dst] = f
			if _, err := os.Stat(src); errors.Is(err, fs.ErrNotExist) {
				if _, err := os.Stat(dst); err == nil {
					continue // finished before
				}
				return fmt.Errorf("finish: the export has no %s (finish: tokenizer)", f)
			}
			if err := tokenizer.WriteBinary(src, dst); err != nil {
				return fmt.Errorf("finish: %s: %w", f, err)
			}
			if err := os.Remove(src); err != nil {
				return err
			}
		}
	}
	left, err := Leftover(dir)
	if err != nil {
		return err
	}
	if len(left) > 0 {
		return fmt.Errorf("finish: the export holds %s, which its recipe's finish does not make binary (add finish: [{tokenizer: [%s]}])", strings.Join(left, ", "), strings.Join(left, ", "))
	}
	return nil
}

// Check reports what keeps the export in dir, made by hand (bonsaiai-dev sources import, its first
// use here: chat.ShareMadeHere) or converted (chat.FinishCoreAI), out of the sources: a tokenizer
// file not made binary yet (Leftover). how is what makes it binary, for the message ("": nothing
// in hand does, the recipe lacks a finish for it). The tools' check data is left out of every
// entry (store.Describe), not refused.
func Check(dir, how string) error {
	left, err := Leftover(dir)
	if err != nil {
		return err
	}
	if len(left) > 0 {
		if how == "" {
			how = fmt.Sprintf("its recipe's finish (add finish: [{tokenizer: [%s]}] and raise its version)", strings.Join(left, ", "))
		}
		return fmt.Errorf("the export holds %s, which %s makes binary", strings.Join(left, ", "), how)
	}
	return nil
}

// Leftover are the tokenizer files (recipe.IsTokenizerFile) in the export in dir, as paths in it.
func Leftover(dir string) ([]string, error) {
	var out []string
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, p)
		if !d.IsDir() && recipe.IsTokenizerFile(filepath.ToSlash(rel)) {
			out = append(out, filepath.ToSlash(rel))
		}
		return nil
	})
	sort.Strings(out)
	return out, err
}
