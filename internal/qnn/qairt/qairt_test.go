package qairt

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// The files are read out of a zip served with ranges, a block at a time, and checked.
func TestExtract(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	big := make([]byte, 3*blockSize+123) // over blocks, stored as it is
	for i := range big {
		big[i] = byte(rng.Uint32())
	}
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, f := range []struct {
		name string
		data []byte
		m    uint16
	}{{"qairt/1/lib/p/other.bin", bytes.Repeat([]byte("x"), 5*blockSize), zip.Deflate}, {"qairt/1/lib/p/a.dll", big, zip.Store}, {"qairt/1/lib/p/b.dll", []byte(strings.Repeat("bonsai ", 1000)), zip.Deflate}} {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: f.name, Method: f.m})
		if err != nil {
			t.Fatal(err)
		}
		w.Write(f.data)
	}
	zw.Close()
	var requests atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		http.ServeContent(w, r, "sdk.zip", time.Time{}, bytes.NewReader(buf.Bytes()))
	}))
	defer srv.Close()
	sum := func(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
	dir := t.TempDir()
	sums := map[string]string{"a.dll": sum(big), "b.dll": sum([]byte(strings.Repeat("bonsai ", 1000)))}
	if err := extract(context.Background(), srv.URL, "qairt/1/lib/p/", []string{"a.dll", "b.dll"}, sums, dir); err != nil {
		t.Fatal(err)
	}
	for name, s := range sums {
		if got, err := fileSum(filepath.Join(dir, name)); err != nil || got != s {
			t.Errorf("%s: %s %v", name, got, err)
		}
	}
	// the 5 MB file before them is not read
	if n := requests.Load(); n > 8 {
		t.Errorf("%d requests", n)
	}
	// a file whose SHA-256 is not the pinned one is not kept
	if err := extract(context.Background(), srv.URL, "qairt/1/lib/p/", []string{"b.dll"}, map[string]string{"b.dll": sum(nil)}, dir); err == nil {
		t.Error("a file of another SHA-256 taken")
	}
	if _, err := os.Stat(filepath.Join(dir, "b.dll.part")); err == nil {
		t.Error("the part left")
	}
}

// Fetch takes the pinned files of every version from Qualcomm (BONSAIAI_TEST_QAIRT_FETCH: about
// 70 MB each), and a second time finds them.
func TestFetch(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QAIRT_FETCH") == "" {
		t.Skip("BONSAIAI_TEST_QAIRT_FETCH not set")
	}
	root := t.TempDir()
	for _, v := range Versions() {
		lib, err := Fetch(context.Background(), root, v, io.Discard)
		if err != nil {
			t.Fatalf("%s: %v", v, err)
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(lib), Prepare)); err != nil {
			t.Fatal(err)
		}
		if _, err := Fetch(context.Background(), root, v, failWriter{t}); err != nil {
			t.Fatal(err)
		}
	}
}

type failWriter struct{ t *testing.T }

func (w failWriter) Write(p []byte) (int, error) {
	w.t.Errorf("taken again: %s", p)
	return len(p), nil
}
