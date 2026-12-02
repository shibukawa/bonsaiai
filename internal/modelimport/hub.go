// Package modelimport brings a model of a structure bonsaiai runs into the definitions without
// code (docs/design/model-import.md): it inspects a Hugging Face repository without its weights
// (Inspect), writes the model's entry over the model it is like (Scaffold) and checks the files
// as they are (Verify). bonsaiai-dev models inspect, new and verify run them.
package modelimport

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// Ref is a Hugging Face repository at a revision ("" for main).
type Ref struct {
	Repo, Rev string
}

var repoRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$`)

// ParseRef reads hf:OWNER/NAME[@REVISION], OWNER/NAME[@REVISION], or the URL of a repository's
// page on Hugging Face as a browser shows it: https://huggingface.co/OWNER/NAME, with
// /tree/REVISION, /blob/REVISION/FILE or /resolve/REVISION/FILE (hf.co, and HF_ENDPOINT's host,
// too).
func ParseRef(s string) (Ref, error) {
	bad := fmt.Errorf("%q is not a repository of Hugging Face (hf:OWNER/NAME[@REVISION], or its page's URL https://huggingface.co/OWNER/NAME)", s)
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://") {
		return parseURL(s, bad)
	}
	repo, rev, _ := strings.Cut(strings.TrimPrefix(s, "hf:"), "@")
	if !repoRE.MatchString(repo) {
		return Ref{}, bad
	}
	return Ref{Repo: repo, Rev: rev}, nil
}

// parseURL reads the URL of a repository's page.
func parseURL(s string, bad error) (Ref, error) {
	u, err := url.Parse(s)
	if err != nil {
		return Ref{}, bad
	}
	hosts := []string{"huggingface.co", "www.huggingface.co", "hf.co"}
	if e, err := url.Parse(os.Getenv("HF_ENDPOINT")); err == nil && e.Host != "" {
		hosts = append(hosts, e.Host)
	}
	if !slices.Contains(hosts, strings.ToLower(u.Host)) {
		return Ref{}, fmt.Errorf("%q is not on Hugging Face (%s)", s, strings.Join(hosts, ", "))
	}
	// split before unescaping: a revision may be refs%2Fpr%2F3
	parts := strings.Split(strings.Trim(u.EscapedPath(), "/"), "/")
	switch {
	case len(parts) >= 1 && (parts[0] == "datasets" || parts[0] == "spaces"):
		return Ref{}, fmt.Errorf("%q is not a model's repository (a %s)", s, strings.TrimSuffix(parts[0], "s"))
	case len(parts) < 2:
		return Ref{}, bad
	}
	owner, err1 := url.PathUnescape(parts[0])
	name, err2 := url.PathUnescape(parts[1])
	if err1 != nil || err2 != nil {
		return Ref{}, bad
	}
	r := Ref{Repo: owner + "/" + name}
	if !repoRE.MatchString(r.Repo) {
		return Ref{}, bad
	}
	if len(parts) >= 4 && (parts[2] == "tree" || parts[2] == "blob" || parts[2] == "resolve" || parts[2] == "commit") {
		rev, err := url.PathUnescape(parts[3])
		if err != nil {
			return Ref{}, bad
		}
		r.Rev = rev
	}
	return r, nil
}

func (r Ref) String() string {
	if r.Rev == "" {
		return "hf:" + r.Repo
	}
	return "hf:" + r.Repo + "@" + r.Rev
}

// Name is the repository's name without its owner.
func (r Ref) Name() string { _, n, _ := strings.Cut(r.Repo, "/"); return n }

// Owner is the repository's owner.
func (r Ref) Owner() string { o, _, _ := strings.Cut(r.Repo, "/"); return o }

// Hub reads repositories of Hugging Face: what /api/models says of them and their small files,
// kept under Dir by commit (a commit's files do not change), and ranges of their files.
type Hub struct {
	Endpoint string // HF_ENDPOINT, else https://huggingface.co
	Token    string
	Dir      string
	Client   *http.Client
}

// NewHub reads Hugging Face with bonsaiai's token, keeping files under the cache root's
// import/hub.
func NewHub() *Hub {
	return &Hub{Endpoint: os.Getenv("HF_ENDPOINT"), Token: chat.HFToken(), Dir: filepath.Join(cache.Root(), "import", "hub")}
}

func (h *Hub) base() string {
	return strings.TrimSuffix(cmp.Or(h.Endpoint, "https://huggingface.co"), "/")
}

// RepoFile is a file of a repository: its size, and the SHA-256 of a file in LFS ("" for one
// kept in git).
type RepoFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
}

// Info is what Hugging Face says of a repository at a revision.
type Info struct {
	Repo   string     `json:"repo"`
	Commit string     `json:"commit"`
	Files  []RepoFile `json:"files"`
	// License and BaseModels are the card's license and base_model.
	License    string   `json:"license,omitempty"`
	BaseModels []string `json:"base_models,omitempty"`
	// LicenseName and LicenseLink are the card's license_name and license_link (a license
	// "other").
	LicenseName string `json:"license_name,omitempty"`
	LicenseLink string `json:"license_link,omitempty"`
	Gated       bool   `json:"gated,omitempty"`
}

// File is the file of Info named name.
func (i Info) File(name string) (RepoFile, bool) {
	for _, f := range i.Files {
		if f.Name == name {
			return f, true
		}
	}
	return RepoFile{}, false
}

// Info reads /api/models/REPO/revision/REV?blobs=true.
func (h *Hub) Info(ctx context.Context, r Ref) (Info, error) {
	u := fmt.Sprintf("%s/api/models/%s/revision/%s?blobs=true", h.base(), r.Repo, url.PathEscape(cmp.Or(r.Rev, "main")))
	raw, err := h.get(ctx, u, -1, 0)
	if err != nil {
		return Info{}, err
	}
	var v struct {
		SHA      string `json:"sha"`
		Gated    any    `json:"gated"`
		Siblings []struct {
			Name string `json:"rfilename"`
			Size int64  `json:"size"`
			LFS  *struct {
				SHA256 string `json:"sha256"`
				Size   int64  `json:"size"`
			} `json:"lfs"`
		} `json:"siblings"`
		Card struct {
			License     any    `json:"license"`
			BaseModel   any    `json:"base_model"`
			LicenseName string `json:"license_name"`
			LicenseLink string `json:"license_link"`
		} `json:"cardData"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return Info{}, fmt.Errorf("%s: %w", u, err)
	}
	info := Info{Repo: r.Repo, Commit: v.SHA, License: strings.Join(strs(v.Card.License), ","), BaseModels: strs(v.Card.BaseModel),
		LicenseName: v.Card.LicenseName, LicenseLink: v.Card.LicenseLink}
	if g, ok := v.Gated.(string); ok && g != "" {
		info.Gated = true
	}
	for _, s := range v.Siblings {
		f := RepoFile{Name: s.Name, Size: s.Size}
		if s.LFS != nil {
			f.SHA256, f.Size = s.LFS.SHA256, cmp.Or(s.LFS.Size, s.Size)
		}
		info.Files = append(info.Files, f)
	}
	return info, nil
}

// strs is a card's value as strings: one, or a list.
func strs(v any) []string {
	switch v := v.(type) {
	case string:
		return []string{v}
	case []any:
		var out []string
		for _, x := range v {
			if s, ok := x.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

var commitRE = regexp.MustCompile(`^[0-9a-f]{40}$`)

// File is the path here of a file of repo at rev, which it downloads unless a commit's is
// here; fs.ErrNotExist when the repository has none.
func (h *Hub) File(ctx context.Context, repo, rev, name string) (string, error) {
	rev = cmp.Or(rev, "main")
	p := filepath.Join(h.Dir, filepath.FromSlash(repo), rev, filepath.FromSlash(name))
	if commitRE.MatchString(rev) {
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
	}
	raw, err := h.get(ctx, h.resolve(repo, rev, name), -1, 0)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return "", err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return "", err
	}
	return p, os.Rename(tmp, p)
}

// Read is File's content.
func (h *Hub) Read(ctx context.Context, repo, rev, name string) ([]byte, error) {
	p, err := h.File(ctx, repo, rev, name)
	if err != nil {
		return nil, err
	}
	return os.ReadFile(p)
}

func (h *Hub) resolve(repo, rev, name string) string {
	return fmt.Sprintf("%s/%s/resolve/%s/%s", h.base(), repo, url.PathEscape(cmp.Or(rev, "main")), name)
}

// Tensor is a tensor of a safetensors header.
type Tensor struct {
	DType string `json:"dtype"`
	Shape []int  `json:"shape"`
}

// Header reads the header of a safetensors file of repo at rev with two Range requests: its
// tensors, by name.
func (h *Hub) Header(ctx context.Context, repo, rev, name string) (map[string]Tensor, error) {
	u := h.resolve(repo, rev, name)
	head, err := h.get(ctx, u, 0, 8)
	if err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(head)
	if n == 0 || n > 100<<20 {
		return nil, fmt.Errorf("%s: a header of %d bytes", name, n)
	}
	raw, err := h.get(ctx, u, 8, int64(n))
	if err != nil {
		return nil, err
	}
	return parseHeader(name, raw)
}

func parseHeader(name string, raw []byte) (map[string]Tensor, error) {
	var all map[string]json.RawMessage
	if err := json.Unmarshal(raw, &all); err != nil {
		return nil, fmt.Errorf("%s: header: %w", name, err)
	}
	out := map[string]Tensor{}
	for k, v := range all {
		if k == "__metadata__" {
			continue
		}
		var t Tensor
		if err := json.Unmarshal(v, &t); err != nil {
			return nil, fmt.Errorf("%s: header: %s: %w", name, k, err)
		}
		out[k] = t
	}
	return out, nil
}

// get reads u whole (off < 0) or n bytes from off.
func (h *Hub) get(ctx context.Context, u string, off, n int64) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	if h.Token != "" {
		req.Header.Set("Authorization", "Bearer "+h.Token)
	}
	if off >= 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", off, off+n-1))
	}
	resp, err := cmp.Or(h.Client, http.DefaultClient).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusNotFound:
		return nil, fmt.Errorf("%s: %w", u, fs.ErrNotExist)
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return nil, fmt.Errorf("%s: %s (a gated or private repository: HF_TOKEN, or hf auth login, of an account that may read it)", u, resp.Status)
	case off >= 0 && resp.StatusCode != http.StatusPartialContent:
		return nil, fmt.Errorf("%s: %s for a range", u, resp.Status)
	case off < 0 && resp.StatusCode != http.StatusOK:
		return nil, fmt.Errorf("%s: %s", u, resp.Status)
	}
	b, err := io.ReadAll(resp.Body)
	if err == nil && off >= 0 && int64(len(b)) != n {
		err = fmt.Errorf("%s: %d bytes of %d", u, len(b), n)
	}
	return b, err
}

// notFound reports whether err is a file the repository does not have.
func notFound(err error) bool { return errors.Is(err, fs.ErrNotExist) }
