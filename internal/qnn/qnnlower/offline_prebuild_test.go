//go:build windows

package qnnlower

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// TestOfflinePrebuild compiles every Core ML program (*.mlpackage) in QV_PREBUILD_IN for an HTP of
// QV_PREBUILD_ARCH (81) with the front end BONSAIAI_QNN_LIB names (QAIRT's x86-64 QnnHtp.dll with
// HtpPrepare.dll, in a windows/amd64 build), at QV_PREBUILD_OPT (3), and writes NAME.qnn and
// NAME.qnn.json into QV_PREBUILD_OUT, as the packages hold them.
func TestOfflinePrebuild(t *testing.T) {
	in, out := os.Getenv("QV_PREBUILD_IN"), os.Getenv("QV_PREBUILD_OUT")
	if in == "" || out == "" {
		t.Skip("QV_PREBUILD_IN and QV_PREBUILD_OUT not set")
	}
	arch, _ := strconv.Atoi(os.Getenv("QV_PREBUILD_ARCH"))
	if arch == 0 {
		arch = 81
	}
	Optimization = 3
	if v, err := strconv.Atoi(os.Getenv("QV_PREBUILD_OPT")); err == nil {
		Optimization = v
	}
	VTCMMB, _ = strconv.Atoi(os.Getenv("QV_PREBUILD_VTCM"))
	defer func() { VTCMMB = 0; extraGraphConfigs = nil }()
	// QV_PREBUILD_EXTRA: opt:TYPE=VALUE (QnnHtpGraph_OptimizationOption_t) or cfg:OPTION=VALUE (a
	// 32-bit value), comma separated
	for _, x := range strings.Split(os.Getenv("QV_PREBUILD_EXTRA"), ",") {
		kind, kv, ok := strings.Cut(x, ":")
		if !ok {
			continue
		}
		k, v, _ := strings.Cut(kv, "=")
		ki, _ := strconv.Atoi(k)
		vf, _ := strconv.ParseFloat(v, 64)
		switch kind {
		case "opt":
			c := qnn.HTPGraphConfig{Option: qnn.HTPGraphOptimization}
			c.U[0] = uint64(ki) | uint64(math.Float32bits(float32(vf)))<<32
			extraGraphConfigs = append(extraGraphConfigs, c)
		case "cfg":
			c := qnn.HTPGraphConfig{Option: uint32(ki)}
			c.U[0] = uint64(vf)
			extraGraphConfigs = append(extraGraphConfigs, c)
		}
	}
	a, err := qnn.Load("")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("front end %q, HTP API %v", a.BuildID(), a.Version.Backend)
	progs, _ := filepath.Glob(filepath.Join(in, os.Getenv("QV_PREBUILD_GLOB")+"*.mlpackage"))
	if len(progs) == 0 {
		t.Fatalf("no programs in %s", in)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, p := range progs {
		start := time.Now()
		b, err := a.NewOfflineBackend(uint32(arch), 0)
		if err != nil {
			t.Fatal(err)
		}
		m, err := OpenPackage(b, p)
		if err != nil {
			b.Close()
			t.Fatalf("%s: %v", filepath.Base(p), err)
		}
		bin, err := m.Binary()
		meta := m.Meta()
		m.Close()
		b.Close()
		if err != nil {
			t.Fatalf("%s: %v", filepath.Base(p), err)
		}
		raw, err := json.Marshal(meta)
		if err != nil {
			t.Fatal(err)
		}
		name := filepath.Join(out, trimExt(filepath.Base(p))+".qnn")
		if err := os.WriteFile(name+".json", raw, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, bin, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %d bytes in %v", filepath.Base(name), len(bin), time.Since(start).Round(time.Millisecond))
	}
}

func trimExt(s string) string { return s[:len(s)-len(filepath.Ext(s))] }
