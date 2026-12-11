package qnnprep

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// Compile compiles req's jobs in this process: each program lowered to a QNN graph (qnnlower) on a
// backend of the HTP req names (qnn.API.NewOfflineBackend), whose context is written with its
// description.
func Compile(ctx context.Context, req Request, log io.Writer) error {
	api, err := qnn.Load(req.Lib)
	if err != nil {
		return fmt.Errorf("qnnprep: %s: %w", req.Lib, err)
	}
	qnnlower.Optimization, qnnlower.VTCMMB = req.Opt, req.VTCM
	for i, j := range req.Jobs {
		if err := ctx.Err(); err != nil {
			return err
		}
		start := time.Now()
		bin, meta, err := compileOne(api, req, j.Program)
		if err != nil {
			return fmt.Errorf("qnnprep: %s: %w", filepath.Base(j.Program), err)
		}
		raw, err := json.Marshal(meta)
		if err != nil {
			return err
		}
		if err := writeFile(j.Out+".json", raw); err != nil {
			return err
		}
		if err := writeFile(j.Out, bin); err != nil {
			return err
		}
		fmt.Fprintf(log, "[%d/%d] %s for the HTP v%d: %.1f MB in %s\n", cmp.Or(j.N, i+1), cmp.Or(req.Total, len(req.Jobs)), filepath.Base(j.Out), req.Arch, float64(len(bin))/1e6, time.Since(start).Round(100*time.Millisecond))
	}
	return nil
}

// compileOne compiles the program at path on a backend of its own (a context holds one program).
func compileOne(api *qnn.API, req Request, path string) ([]byte, qnnlower.Meta, error) {
	b, err := api.NewOfflineBackend(uint32(req.Arch), uint32(req.SoC))
	if err != nil {
		return nil, qnnlower.Meta{}, err
	}
	defer b.Close()
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		return nil, qnnlower.Meta{}, err
	}
	defer m.Close()
	bin, err := m.Binary()
	return bin, m.Meta(), err
}

// writeFile writes b at path through path.part.
func writeFile(path string, b []byte) error {
	tmp := path + ".part"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}
