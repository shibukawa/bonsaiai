package ailower

// What lowers a Core ML package on the device, lints one, and reads an asset's inputs and
// outputs to run it: model-recipes.yaml leaves this file out of the exports' CodeHash
// (apple.code's !internal/coreai/ailower/run.go), as no export is written by it.

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// LintPackage lowers an .mlpackage's main function without reading its weights (they lower as
// zeros) and returns what the Neural Engine would get wrong for some values in the program
// (docs/design/apple-neural-engine.md).
func LintPackage(dir string) ([]string, error) {
	fn, weights, closer, err := openPackage(dir)
	if err != nil {
		return nil, err
	}
	if closer != nil {
		defer closer.Close()
	}
	if weights != nil {
		weights = headersOnly{weights}
	}
	var notes []string
	l := newLowerer(newWriter(), map[[32]byte]string{}, weights)
	l.notes = &notes
	if _, _, err := l.lower(fn, fn.GetBlockSpecializations()[fn.GetOpset()], "main"); err != nil {
		return notes, fmt.Errorf("%s: %w", filepath.Base(dir), err)
	}
	return notes, nil
}

// headersOnly reads a weight file's blob headers (64 bytes) and gives zeros for the data.
type headersOnly struct{ r io.ReaderAt }

func (h headersOnly) ReadAt(p []byte, off int64) (int, error) {
	if len(p) <= 64 {
		return h.r.ReadAt(p, off)
	}
	clear(p)
	return len(p), nil
}

// LowerPackage lowers an .mlpackage's main function.
func LowerPackage(dir string) (*Program, error) {
	fn, weights, closer, err := openPackage(dir)
	if err != nil {
		return nil, err
	}
	if closer != nil {
		defer closer.Close()
	}
	p, err := Lower(fn, weights)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(dir), err)
	}
	return p, nil
}

// ReadIO reads the inputs and outputs of an asset written by WriteAsset.
func ReadIO(dir string) (inputs, outputs []Feature, err error) { return ReadFunctionIO(dir, "main") }

// ReadFunctionIO reads the inputs and outputs of the function fn of an asset written by
// WriteAsset ("" or main: of its function main).
func ReadFunctionIO(dir, fn string) (inputs, outputs []Feature, err error) {
	b, err := os.ReadFile(filepath.Join(dir, ioFile(fn)))
	if err != nil {
		return nil, nil, err
	}
	var io struct{ Inputs, Outputs []Feature }
	if err := json.Unmarshal(b, &io); err != nil {
		return nil, nil, fmt.Errorf("ailower: %s: %w", dir, err)
	}
	return io.Inputs, io.Outputs, nil
}
