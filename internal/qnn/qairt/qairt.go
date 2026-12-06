// Package qairt takes the files of Qualcomm's AI Runtime SDK (QAIRT) that compile the packages
// for the Hexagon NPU offline (internal/qnn/qnnprep): the x86-64 QnnHtp.dll and HtpPrepare.dll of
// a version model-recipes.yaml names (qualcomm.prebuild), out of the SDK's zip on Qualcomm's
// Software Center, which serves it without signing in and answers ranges: the files alone (about
// 70 MB of 1.5 GB) are read, through the zip's directory at its end. Their SHA-256 are pinned
// here, a version at a time.
//
// The files are under Qualcomm's AI Stack License (the SDK's LICENSE.pdf): they are taken on the
// machine that compiles, kept in the cache, and not redistributed.
package qairt

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Platform is the folder of the SDK's libraries the offline compiler is taken from.
const Platform = "x86_64-windows-msvc"

// Lib is the front end the compiler is loaded through, Prepare the compiler beside it.
const (
	Lib     = "QnnHtp.dll"
	Prepare = "HtpPrepare.dll"
)

// pins are the SHA-256 of the files taken (lib/PLATFORM/NAME) of each version known.
var pins = map[string]map[string]string{
	// blob 3.3.3: HNRD 2.41 (the Snapdragon X2's driver of 2026-12) reads its contexts
	"2.41.0.251128": {
		Lib:     "b19643ebdd23a4c5d1c44afaaefa377ef1843010d0c6aeba7d03f8ddc3a7e72c",
		Prepare: "0a3e76194fd34792612ee19f9a464255d644bdb24fe0a1783de09dff34ca7884",
	},
}

// Versions are the versions whose files are pinned, sorted.
func Versions() []string {
	var vs []string
	for v := range pins {
		vs = append(vs, v)
	}
	slices.Sort(vs)
	return vs
}

// URL is the SDK's zip of version on Qualcomm's Software Center.
func URL(version string) string {
	return "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/" + version + "/v" + version + ".zip"
}

// Dir is the folder under the cache root the files of version are kept in.
func Dir(root, version string) string {
	return filepath.Join(root, "tools", "qairt", version, Platform)
}

// Fetch makes sure the folder of version under the cache root (Dir) holds its pinned files,
// taking them from the SDK's zip when it does not, and returns the front end's path (Lib).
func Fetch(ctx context.Context, root, version string, log io.Writer) (string, error) {
	want, ok := pins[version]
	if !ok {
		return "", fmt.Errorf("qairt: no files of QAIRT %s are pinned (internal/qnn/qairt: %s)", version, strings.Join(Versions(), ", "))
	}
	dir := Dir(root, version)
	var missing []string
	for name, sum := range want {
		if got, err := fileSum(filepath.Join(dir, name)); err != nil || got != sum {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		slices.Sort(missing)
		fmt.Fprintf(log, "taking %s of QAIRT %s from %s\n", strings.Join(missing, " and "), version, URL(version))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", err
		}
		if err := extract(ctx, URL(version), "qairt/"+version+"/lib/"+Platform+"/", missing, want, dir); err != nil {
			return "", err
		}
	}
	return filepath.Join(dir, Lib), nil
}

// extract writes the files names of the zip at url under prefix into dir, each checked against
// its SHA-256 (sums).
func extract(ctx context.Context, url, prefix string, names []string, sums map[string]string, dir string) error {
	ra, err := openRange(ctx, url)
	if err != nil {
		return err
	}
	z, err := zip.NewReader(ra, ra.size)
	if err != nil {
		return fmt.Errorf("qairt: %s: %w", url, err)
	}
	for _, name := range names {
		i := slices.IndexFunc(z.File, func(f *zip.File) bool { return f.Name == prefix+name })
		if i < 0 {
			return fmt.Errorf("qairt: %s holds no %s", url, prefix+name)
		}
		if err := writeChecked(z.File[i], filepath.Join(dir, name), sums[name]); err != nil {
			return err
		}
	}
	return nil
}

// writeChecked writes the zip's file f at to through to.part, if its SHA-256 is sum.
func writeChecked(f *zip.File, to, sum string) error {
	r, err := f.Open()
	if err != nil {
		return err
	}
	defer r.Close()
	tmp := to + ".part"
	w, err := os.Create(tmp)
	if err != nil {
		return err
	}
	h := sha256.New()
	_, err = io.Copy(io.MultiWriter(w, h), r)
	if cerr := w.Close(); err == nil {
		err = cerr
	}
	if err == nil && hex.EncodeToString(h.Sum(nil)) != sum {
		err = fmt.Errorf("qairt: %s: SHA-256 %x, pinned %s", path.Base(f.Name), h.Sum(nil), sum)
	}
	if err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, to)
}

func fileSum(p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// blockSize is what a request for a range reads at least: zip's reader reads the directory a few
// KB at a time.
const blockSize = 1 << 20

// rangeReader is an io.ReaderAt over a file served with ranges, which reads it a block at a time
// and keeps the last blocks read.
type rangeReader struct {
	ctx  context.Context
	url  string
	size int64

	mu     sync.Mutex
	blocks map[int64][]byte
	order  []int64
}

// openRange finds where url leads and the size of the file there.
func openRange(ctx context.Context, url string) (*rangeReader, error) {
	resp, err := get(ctx, url, 0, 0)
	if err != nil {
		return nil, err
	}
	resp.Body.Close()
	_, total, ok := strings.Cut(resp.Header.Get("Content-Range"), "/")
	size, err := strconv.ParseInt(total, 10, 64)
	if !ok || err != nil {
		return nil, fmt.Errorf("qairt: %s: no size in its Content-Range %q", url, resp.Header.Get("Content-Range"))
	}
	return &rangeReader{ctx: ctx, url: resp.Request.URL.String(), size: size, blocks: map[int64][]byte{}}, nil
}

func get(ctx context.Context, url string, from, to int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, to))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusPartialContent {
		resp.Body.Close()
		return nil, fmt.Errorf("qairt: %s: %s for a range (206 Partial Content expected)", url, resp.Status)
	}
	return resp, nil
}

func (r *rangeReader) ReadAt(p []byte, off int64) (int, error) {
	n := 0
	for n < len(p) {
		at := off + int64(n)
		if at >= r.size {
			return n, io.EOF
		}
		b, err := r.block(at / blockSize)
		if err != nil {
			return n, err
		}
		n += copy(p[n:], b[at%blockSize:])
	}
	return n, nil
}

// block is the i-th block of the file, read or kept.
func (r *rangeReader) block(i int64) ([]byte, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if b, ok := r.blocks[i]; ok {
		return b, nil
	}
	from := i * blockSize
	to := min(from+blockSize, r.size) - 1
	resp, err := get(r.ctx, r.url, from, to)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b := make([]byte, to-from+1)
	if _, err := io.ReadFull(resp.Body, b); err != nil {
		return nil, fmt.Errorf("qairt: %s: %w", r.url, err)
	}
	const keep = 4 // the directory's blocks while a file's are read
	if len(r.order) == keep {
		delete(r.blocks, r.order[0])
		r.order = r.order[1:]
	}
	r.blocks[i] = b
	r.order = append(r.order, i)
	return b, nil
}

var _ io.ReaderAt = (*rangeReader)(nil)
