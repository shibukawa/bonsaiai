// Package llamacpp takes llama.cpp's tools a ggml-hexagon package is made with (docs/design/
// qualcomm-hexagon.md P2): the source at a release's commit (convert_hf_to_gguf.py, its gguf-py)
// by git, the release's CPU build for this machine (llama-quantize) from GitHub's releases with
// its SHA-256 pinned here, and a Python that runs the converter. They run on the machine that
// makes packages, not on a user's: the package is a GGUF file.
package llamacpp

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// Release is a llama.cpp release the recipes name (model-recipes.yaml qualcomm.ggml.release).
type Release struct {
	Commit string
	// Assets are the release's CPU builds by GOOS/GOARCH: file name and SHA-256 (GitHub's
	// digest of the asset).
	Assets map[string][2]string
}

// Releases are the releases whose files are pinned.
var Releases = map[string]Release{
	// GenieX v0.13.0's llama.cpp (its third-party/llama.cpp). The packages are made with it; the
	// runtime's libraries are GenieX v0.14.0's (tools/ggml/bundle), whose headers only add to it.
	"b13041": {Commit: "56354d960f6da37d0de1d52f3cc5254b24298423", Assets: map[string][2]string{
		"windows/arm64": {"llama-b13041-bin-win-cpu-arm64.zip", "11fc88dcd75c5e7d720b2bdf80dc698df711796bdd544177a9d8f1a6058982de"},
		"windows/amd64": {"llama-b13041-bin-win-cpu-x64.zip", "014e9f29c16027b371c8bb6e73feb77b55a34db41a809ed0feba23d9c8699282"},
		"linux/arm64":   {"llama-b13041-bin-ubuntu-arm64.tar.gz", "3ffe6acc7078816c6297aeb56a7469f3df6389a552d1572e634bfd4a28915a17"},
		"linux/amd64":   {"llama-b13041-bin-ubuntu-x64.tar.gz", "dd5996d2b31493e9de650e9751aaaed3d4fc019b7c92073f9c3024b7cf61ed9a"},
		"darwin/arm64":  {"llama-b13041-bin-macos-arm64.tar.gz", "83ffec2854024e57601771881029bc06d730ae6f2b3de6b990ada24823472c64"},
		"darwin/amd64":  {"llama-b13041-bin-macos-x64.tar.gz", "f9af8801395ae03c74682f5046142d4e82c08f5586c0478ac40d7a8e2276bbc4"},
	}},
}

// Of is a release, checked against the commit a recipe names with it.
func Of(release, commit string) (Release, error) {
	r, ok := Releases[release]
	if !ok {
		return Release{}, fmt.Errorf("llamacpp: release %s is not pinned (internal/llamacpp)", release)
	}
	if commit != "" && commit != r.Commit {
		return Release{}, fmt.Errorf("llamacpp: release %s is commit %s, not %s", release, r.Commit, commit)
	}
	return r, nil
}

func exe(name string) string {
	if runtime.GOOS == "windows" {
		return name + ".exe"
	}
	return name
}

// Quantize is llama-quantize of the release, its build for this machine unpacked under root
// (downloaded once, its SHA-256 checked).
func Quantize(ctx context.Context, release, root string, log io.Writer) (string, error) {
	r, err := Of(release, "")
	if err != nil {
		return "", err
	}
	a, ok := r.Assets[runtime.GOOS+"/"+runtime.GOARCH]
	if !ok {
		return "", fmt.Errorf("llamacpp: release %s has no CPU build for %s/%s pinned", release, runtime.GOOS, runtime.GOARCH)
	}
	dir := filepath.Join(root, release+"-"+runtime.GOOS+"-"+runtime.GOARCH)
	if p, err := find(dir, exe("llama-quantize")); err == nil {
		return p, nil
	}
	url := "https://github.com/ggml-org/llama.cpp/releases/download/" + release + "/" + a[0]
	fmt.Fprintf(log, "llama.cpp %s: downloading %s\n", release, a[0])
	b, err := download(ctx, url)
	if err != nil {
		return "", err
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != a[1] {
		return "", fmt.Errorf("llamacpp: %s has SHA-256 %x, not %s", a[0], sum, a[1])
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if err := unpack(a[0], b, tmp); err != nil {
		return "", err
	}
	os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		return "", err
	}
	return find(dir, exe("llama-quantize"))
}

func download(ctx context.Context, url string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "bonsaiai")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("llamacpp: %s: %s", url, resp.Status)
	}
	return io.ReadAll(resp.Body)
}

// unpack writes a zip or a tar.gz into dir, its paths kept inside dir.
func unpack(name string, b []byte, dir string) error {
	write := func(rel string, mode os.FileMode, r io.Reader) error {
		p := filepath.Join(dir, filepath.FromSlash(rel))
		if !strings.HasPrefix(p, filepath.Clean(dir)+string(filepath.Separator)) {
			return fmt.Errorf("llamacpp: %s: %s leaves the folder", name, rel)
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		f, err := os.OpenFile(p, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, mode|0o600)
		if err != nil {
			return err
		}
		_, err = io.Copy(f, r)
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		return err
	}
	if strings.HasSuffix(name, ".zip") {
		z, err := zip.NewReader(bytes.NewReader(b), int64(len(b)))
		if err != nil {
			return err
		}
		for _, f := range z.File {
			if f.FileInfo().IsDir() {
				continue
			}
			rc, err := f.Open()
			if err != nil {
				return err
			}
			err = write(f.Name, f.Mode().Perm(), rc)
			rc.Close()
			if err != nil {
				return err
			}
		}
		return nil
	}
	gz, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeReg:
			if err := write(h.Name, os.FileMode(h.Mode).Perm(), tr); err != nil {
				return err
			}
		case tar.TypeSymlink:
			p := filepath.Join(dir, filepath.FromSlash(h.Name))
			os.MkdirAll(filepath.Dir(p), 0o755)
			if filepath.IsAbs(h.Linkname) || strings.Contains(h.Linkname, "..") {
				return fmt.Errorf("llamacpp: %s: link %s -> %s", name, h.Name, h.Linkname)
			}
			os.Symlink(h.Linkname, p)
		}
	}
}

func find(dir, name string) (string, error) {
	var found string
	filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && d.Name() == name && found == "" {
			found = p
		}
		return nil
	})
	if found == "" {
		return "", fmt.Errorf("llamacpp: no %s in %s", name, dir)
	}
	return found, nil
}

// Source is llama.cpp's source at commit under root, fetched once with git (the commit names its
// content: nothing else to check).
func Source(ctx context.Context, commit, root string, log io.Writer) (string, error) {
	dir := filepath.Join(root, "src-"+commit)
	if _, err := os.Stat(filepath.Join(dir, "convert_hf_to_gguf.py")); err == nil {
		return dir, nil
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "llama.cpp: fetching the source at %s\n", commit[:12])
	git := func(args ...string) error {
		c := exec.CommandContext(ctx, "git", append([]string{"-C", tmp, "-c", "core.longpaths=true"}, args...)...)
		c.Stdout, c.Stderr = io.Discard, log
		return c.Run()
	}
	// what the converter reads: its script, its modules and gguf-py (not the web UI, whose paths
	// pass Windows' 260 characters)
	for _, a := range [][]string{{"init", "-q"}, {"sparse-checkout", "set", "--no-cone", "/*.py", "/conversion/", "/gguf-py/", "/models/templates/"},
		{"fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", commit}, {"checkout", "-q", "FETCH_HEAD"}} {
		if err := git(a...); err != nil {
			return "", fmt.Errorf("llamacpp: git %s: %w", a[0], err)
		}
	}
	c := exec.CommandContext(ctx, "git", "-C", tmp, "rev-parse", "HEAD")
	out, err := c.Output()
	if err != nil || strings.TrimSpace(string(out)) != commit {
		return "", fmt.Errorf("llamacpp: the source fetched is %q, not %s", strings.TrimSpace(string(out)), commit)
	}
	os.RemoveAll(filepath.Join(tmp, ".git"))
	os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		return "", err
	}
	return dir, nil
}

// PythonEnv names the Python that runs llama.cpp's converter (it needs torch, numpy, safetensors,
// sentencepiece and transformers; torch has no windows/arm64 wheel, so a Snapdragon takes an x64
// Python under emulation): else python3, then python, on PATH.
const PythonEnv = "BONSAIAI_GGUF_PYTHON"

// Python is the Python that runs the converter, checked to import what it needs.
func Python(ctx context.Context) (string, error) {
	cands := []string{os.Getenv(PythonEnv), "python3", "python"}
	var tried []string
	for _, c := range cands {
		if c == "" {
			continue
		}
		p, err := exec.LookPath(c)
		if err != nil {
			tried = append(tried, c+": not found")
			continue
		}
		cmd := exec.CommandContext(ctx, p, "-s", "-E", "-c", "import torch, numpy, safetensors, sentencepiece, transformers")
		if out, err := cmd.CombinedOutput(); err != nil {
			tried = append(tried, fmt.Sprintf("%s: %s", p, strings.TrimSpace(string(out))))
			continue
		}
		return p, nil
	}
	return "", fmt.Errorf("llamacpp: no Python with torch, numpy, safetensors, sentencepiece and transformers (%s names one): %s", PythonEnv, strings.Join(tried, "; "))
}
