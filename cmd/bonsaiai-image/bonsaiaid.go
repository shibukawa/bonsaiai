package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/imagewire"
)

// bonsaiai-image runs no engine of its own: its models run in bonsaiaid through the ai package, and
// what it asks that is not a model (its list, why a family picked a model, an export's family,
// Anima's conversion) goes to bonsaiaid's engine on a session of its
// own (internal/imagewire.Host). With BONSAIAI_DAEMON=off it says that it needs bonsaiaid.

// bonsaiaid runs fn on a session with bonsaiaid, whose notes went to the log of ai's session before.
func bonsaiaid(ctx context.Context, fn func(*imagewire.Session) error) error {
	s, err := imagewire.Dial(ctx, io.Discard)
	if err != nil {
		return err
	}
	defer s.Close()
	return fn(s)
}

// npuVendor is the vendor of this machine's NPU ("amd", "apple", "intel"), "" without one:
// BONSAIAI_BACKEND's (openvino is an Intel machine), else the one bonsaiaid found (cat's).
func npuVendor(cat *ai.Catalog) string {
	if v := imagewire.Vendor(os.Getenv(imagewire.BackendEnv)); v != "" {
		return v
	}
	return cat.Spec().Vendor
}

// listModels writes the list of the models of kinds with, in place of the download, what each
// runs from on this machine (bonsaiaid's: the CPU, an AMD export, converted on the first run, or
// "-"). An error is written in its place.
func listModels(w io.Writer, cat *ai.Catalog, kinds ...catalog.Kind) {
	ks := make([]string, len(kinds))
	for i, k := range kinds {
		ks[i] = string(k)
	}
	err := bonsaiaid(context.Background(), func(s *imagewire.Session) error { return s.List(context.Background(), w, npuVendor(cat), ks...) })
	if err != nil {
		fmt.Fprintf(w, "(the list: %v)\n", err)
	}
}

// picked says on the standard error why name, a family or a use, picked the model it picked.
func picked(ctx context.Context, name string) error {
	return bonsaiaid(ctx, func(s *imagewire.Session) error { return s.Picked(ctx, name, os.Stderr) })
}

// imageExport is the model an export's directory runs as (ai/imagegen.Export, in bonsaiaid).
func imageExport(ctx context.Context, dir string) (d ai.Definition, err error) {
	if dir, err = filepath.Abs(dir); err != nil { // bonsaiaid's working directory is not ours
		return d, err
	}
	err = bonsaiaid(ctx, func(s *imagewire.Session) error {
		d, err = s.Export(ctx, dir)
		return err
	})
	return d, err
}
