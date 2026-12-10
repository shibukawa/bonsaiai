package chat

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/calib"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// qnnConverted calibrates a chat model's program converted for the Hexagon NPU when it has int8
// weights (backendHook.converted).
func qnnConverted(ctx context.Context, tokenizer, out string, model llm.Model, w llm.Weights, opts llm.Options, log io.Writer) error {
	if !qnnIntegers(opts) {
		return nil
	}
	return calibrateQNN(ctx, tokenizer, out, model, w, opts, log)
}

// qnnIntegers is whether a Hexagon NPU program of opts has int8 weights, whose linears run on
// the HTP's integer path with the ranges calibrateQNN measures.
func qnnIntegers(opts llm.Options) bool {
	if opts.Format == "int8" {
		return true
	}
	for _, f := range opts.FormatFor {
		if strings.HasSuffix(f, "=int8") {
			return true
		}
	}
	return false
}

// calibrateQNN writes the activations' ranges (internal/llm/calib) into each program (.mlpackage)
// of the conversion out, measured on the CPU when the programs are converted (a prebuild's, then
// shared with them) as model-recipes.yaml's qualcomm.calibration says, and kept beside them for
// the model's other programs of the same weights: qnn/calib-HASH.json, HASH of the version, the
// calibration and the converter's weight options.
func calibrateQNN(ctx context.Context, tokPath, out string, model llm.Model, w llm.Weights, opts llm.Options, log io.Writer) error {
	rf, err := recipe.Get()
	if err != nil {
		return err
	}
	cal := rf.QualcommCalibration()
	key, _ := json.Marshal(struct {
		V           int
		Format      string
		FormatFor   []string
		Params      map[string]string
		Quant       string
		Calibration recipe.Calibration
	}{calib.Version, opts.Format, opts.FormatFor, opts.Params, opts.Quant, cal})
	h := sha256.Sum256(key)
	file := filepath.Join(filepath.Dir(out), "calib-"+hex.EncodeToString(h[:4])+".json")
	r, err := readCalib(file)
	if err != nil {
		return err
	}
	if r == nil {
		unlock, err := cache.Lock(ctx, file, filepath.Base(file), log)
		if err != nil {
			return err
		}
		defer unlock()
		if r, err = readCalib(file); err != nil {
			return err
		}
	}
	if r == nil {
		tok, err := tokenizer.Load(tokPath)
		if err != nil {
			return fmt.Errorf("chat: the calibration's tokenizer: %w", err)
		}
		seqs, err := calib.Seqs(tok, cal.Tokens)
		if err != nil {
			return err
		}
		if log != nil {
			fmt.Fprintf(log, "measuring the activations' ranges for the Hexagon NPU's integer path on the CPU; this takes a few minutes\n")
		}
		if _, routed := model.(llm.Routed); routed {
			// its experts on the CPU from the conversion's file, which its manifest names
			man, err := llm.ReadManifest(strings.TrimSuffix(out, ".mlpackage") + ".parts.json")
			if err != nil {
				return err
			}
			if man.Experts == nil || man.Experts.Host == nil {
				return fmt.Errorf("chat: %s's experts are not the host's", out)
			}
			var rows llm.ContextRows
			if ci, ok := model.(llm.ContextInputs); ok {
				// the tables beside the checkpoint the weights are read from (Qwen4's n-gram
				// table in its derived checkpoint)
				cp, ok := w.(llm.CheckpointPath)
				if !ok {
					return fmt.Errorf("chat: the tables of %s's inputs from the tokens before: its weights are not a file", out)
				}
				if rows, err = ci.OpenContextRows(contextDir(filepath.Join(filepath.Dir(cp.Path()), "config.json"), ci.ContextInputs())); err != nil {
					return err
				}
				defer rows.Close()
			}
			r, err = calib.MeasureRouted(ctx, model, w, opts, man.Experts.Host, rows, seqs, cal.Margin, log)
		} else {
			r, err = calib.Measure(ctx, model, w, opts, seqs, cal.Margin, log)
		}
		if err != nil {
			return err
		}
		b, err := json.MarshalIndent(r, "", "\t")
		if err != nil {
			return err
		}
		tmp := file + ".tmp"
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		if err := os.Rename(tmp, file); err != nil {
			return err
		}
	}
	base := strings.TrimSuffix(out, ".mlpackage") // a program, or the parts of one split (base.partN.mlpackage)
	pkgs, err := filepath.Glob(base + ".*.mlpackage")
	if err != nil {
		return err
	}
	if _, err := os.Stat(base + ".mlpackage"); err == nil {
		pkgs = append(pkgs, base+".mlpackage")
	}
	if len(pkgs) == 0 {
		return fmt.Errorf("chat: no program of %s to put the ranges in", out)
	}
	slices.Sort(pkgs)
	return calib.Write(r, pkgs...)
}

func readCalib(file string) (*calib.Ranges, error) {
	b, err := os.ReadFile(file)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var r calib.Ranges
	if err := json.Unmarshal(b, &r); err != nil || r.Version != calib.Version {
		return nil, nil // measured again
	}
	return &r, nil
}
