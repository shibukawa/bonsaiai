package store

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// The converted models on Hugging Face (docs/prebuilt.md 5): repositories that hold, for a
// model, what a source holds under converted/MODEL/ (TARGET/EXPORT/VERSION/...), put there by
// bonsaiai-dev models hf push. The definitions name each repository with the commit each target reads
// (models.yaml's hub): a Mac reads the commit of coreai-<its architecture>, else of apple; a
// machine with AMD's NPU the commit of amd-xdna2. They are read after the sources and the
// bundled models, and before the models' own repositories, read only.
//
// A repository also holds, as a source does under original/, the small files of the
// repositories its model is converted from (config.json, the chat template; not the weights:
// bonsaiai-dev models hf push), with their bonsaiai-lock.json: what a run reads beside the
// conversions, so that one runs from Hugging Face's conversions alone.

// HubEnv=false keeps bonsaiai from reading the converted models on Hugging Face (they are made
// here, or come from the sources, instead). HuggingFaceEnv=false keeps it off them too.
const HubEnv = "BONSAIAI_MODEL_HUB"

// ErrHubRefused is in the error of a repository of Hugging Face that refuses to be read here: a
// gated one whose terms are not agreed to or that no one signed in to, a private one without a
// token that reads it. Its error says what to do, and what the repository holds is not converted
// here instead (llm.MayConvert; BONSAIAI_MODEL_HUB=false does that, docs/prebuilt.md 5.2).
var ErrHubRefused = errors.New("refused by Hugging Face")

// HubEndpoint is Hugging Face's address (tests replace it).
var HubEndpoint = "https://huggingface.co"

// HubRepo is a repository of a model's conversions on Hugging Face and the commit each target
// reads in it (models.yaml's hub: amd-xdna2, apple, coreai-ARCH, coreml, qnn-ARCH).
type HubRepo struct {
	Repo string            // OWNER/NAME
	Pins map[string]string // by target: a commit (40 hex digits), or main
}

// HubAuth is asked for a token when a repository refuses (401, 403) a request that carried
// sent ("" for none): it returns the token to try again with, or why there is none (a gated
// repository whose terms the person did not agree to, no one at the terminal).
type HubAuth func(ctx context.Context, repo string, status int, sent string) (string, error)

var (
	hubMu     sync.RWMutex
	hubModels map[string][]HubRepo // by model, the repositories in the order they are read
	// hubOriginals are, by a repository models are converted from (OWNER/NAME), the models
	// converted from it, in the order their repositories are read for its files
	hubOriginals map[string][]string
	hubArch      func() string // this Mac's architecture of the Neural Engine (h14g)
	hubAuth      HubAuth
	hubTokens    = map[string]string{}  // by repository, the token it took
	hubStores    = map[string]*WebDAV{} // by REPO@COMMIT
)

// SetHub sets the repositories of the models' conversions on Hugging Face (by model, in the
// order they are read), what tells this machine's architecture of the Neural Engine ("" on a
// machine that is not a Mac; asked when a Core AI conversion is first looked for) and what is
// asked for a token when a repository refuses one.
func SetHub(models map[string][]HubRepo, arch func() string, auth HubAuth) {
	hubMu.Lock()
	hubModels, hubArch, hubAuth = models, arch, auth
	hubMu.Unlock()
	clearLocks()
}

// SetHubOriginals sets the models converted from each repository (OWNER/NAME: a model's own,
// and those it reads with it): the files of original/OWNER/NAME are read from those models'
// repositories on Hugging Face, in their order.
func SetHubOriginals(models map[string][]string) {
	hubMu.Lock()
	hubOriginals = models
	hubMu.Unlock()
	clearLocks() // a layer's locks are by its rank, whose repositories changed
}

// originalRepos are the repositories on Hugging Face that may hold the files of repo, in the
// order they are read: each model's of hubOriginals[repo] in turn, a repository once.
// hubMu is held.
func originalRepos(repo string) []HubRepo {
	var out []HubRepo
	for _, m := range hubOriginals[repo] {
		for _, r := range hubModels[m] {
			if !slices.ContainsFunc(out, func(o HubRepo) bool { return o.Repo == r.Repo }) {
				out = append(out, r)
			}
		}
	}
	return out
}

// hubOn reports whether the converted models on Hugging Face are read.
func hubOn() bool {
	if v := strings.TrimSpace(os.Getenv(HubEnv)); v != "" {
		if b, err := strconv.ParseBool(v); err == nil && !b {
			return false
		}
	}
	return true
}

// hubSources are the layers of the converted models on Hugging Face: one for each place a
// repository has in its model's order (the first repository of every model, then the second
// ...), so that a model's second repository is read only when its first does not have what is
// looked for.
func hubSources() []Source {
	hubMu.RLock()
	n := 0
	for _, rs := range hubModels {
		n = max(n, len(rs))
	}
	for repo := range hubOriginals {
		n = max(n, len(originalRepos(repo)))
	}
	hubMu.RUnlock()
	var out []Source
	for i := range n {
		out = append(out, Source{Store: Hub{Rank: i}, From: "hub"})
	}
	return out
}

// Hub is a Store of the converted models on Hugging Face (docs/prebuilt.md 5): the object of
// converted/MODEL/TARGET/REST is REST's file in TARGET of the Rank-th repository of MODEL, at
// the commit this machine reads there; that of original/OWNER/NAME/REST is the file of the same
// path in the Rank-th repository of the models converted from OWNER/NAME (originalRepos), at the
// commit this machine reads of their conversions (any's: the files are of no target). Everything
// else is not there. It is read only.
type Hub struct{ Rank int }

func (h Hub) String() string {
	if h.Rank == 0 {
		return "hub (the converted models on Hugging Face)"
	}
	return fmt.Sprintf("hub %d (the converted models on Hugging Face, the next repository of each)", h.Rank+1)
}

// HubPin is the commit the repository's pins give a target on this machine (arch: its
// architecture of the Neural Engine, "" on a machine that is not a Mac), "" for none: a Mac
// takes coreai-ARCH, else apple, for its Core AI exports, their prebuilt programs and the
// tables; a machine with AMD's NPU takes amd-xdna2; another target its own (qnn-v81: the
// package of a chat model for that HTP, which holds what it reads).
func HubPin(pins map[string]string, target, arch string) string {
	apple := func() string {
		if arch != "" && pins["coreai-"+arch] != "" {
			return pins["coreai-"+arch]
		}
		return pins["apple"]
	}
	switch {
	case target == "coreai":
		return apple()
	case strings.HasPrefix(target, "coreai-"):
		if pins[target] != "" {
			return pins[target]
		}
		return pins["apple"]
	case target == "any":
		// the entries every machine reads beside its conversions at the commit of those, else at
		// the repository's any (a model that runs on the CPU alone: a static embedding's). A Mac
		// whose model has no Core AI exports takes the commit of its Core ML packages (Supertonic:
		// apple.target coreml), so that its small files (original/) come from there too
		c := pins["amd-xdna2"]
		if arch != "" || runtime.GOOS == "darwin" {
			c = cmp.Or(apple(), pins["coreml"])
		}
		if c == "" {
			c = pins["any"]
		}
		return c
	}
	return pins[target]
}

// at is the store and the key in it of key: the repository at its commit, and REST (TARGET/...);
// ok false when this layer does not have it.
func (h Hub) at(key string) (st *WebDAV, repo, rest string, ok bool, err error) {
	parts := strings.SplitN(key, "/", 4)
	if len(parts) < 4 || !SafeKey(key) {
		return nil, "", "", false, nil
	}
	if parts[0] == "original" {
		return h.atOriginal(parts[1]+"/"+parts[2], parts[3])
	}
	if parts[0] != "converted" {
		return nil, "", "", false, nil
	}
	hubMu.RLock()
	rs, archOf := hubModels[parts[1]], hubArch
	hubMu.RUnlock()
	if h.Rank >= len(rs) {
		return nil, "", "", false, nil
	}
	r := rs[h.Rank]
	arch := ""
	if archOf != nil && !strings.HasPrefix(parts[2], "amd-") && (runtime.GOOS == "darwin" || parts[2] != "any") {
		arch = archOf()
	}
	commit := HubPin(r.Pins, parts[2], arch)
	if commit == "" {
		return nil, "", "", false, nil
	}
	st, err = hubStore(r.Repo, commit)
	return st, r.Repo, parts[2] + "/" + parts[3], err == nil, err
}

// atOriginal is at of original/REPO/REST: REST of repo, the repository a model is converted from.
func (h Hub) atOriginal(repo, rest string) (st *WebDAV, hub, key string, ok bool, err error) {
	hubMu.RLock()
	rs, archOf := originalRepos(repo), hubArch
	hubMu.RUnlock()
	if h.Rank >= len(rs) {
		return nil, "", "", false, nil
	}
	r := rs[h.Rank]
	arch := ""
	if archOf != nil && runtime.GOOS == "darwin" {
		arch = archOf()
	}
	commit := HubPin(r.Pins, "any", arch)
	if commit == "" {
		return nil, "", "", false, nil
	}
	st, err = hubStore(r.Repo, commit)
	return st, r.Repo, OriginalKey(repo, rest), err == nil, err
}

// hubStore is the read-only store of repo at commit (its files' resolve URLs).
func hubStore(repo, commit string) (*WebDAV, error) {
	k := repo + "@" + commit
	hubMu.Lock()
	defer hubMu.Unlock()
	if st, ok := hubStores[k]; ok {
		return st, nil
	}
	st, err := OpenWebDAV(WebDAVConfig{Name: "hub " + repo, URL: strings.TrimSuffix(HubEndpoint, "/") + "/" + repo + "/resolve/" + commit + "/",
		ReadOnly: true, Bearer: func() string { hubMu.RLock(); defer hubMu.RUnlock(); return hubTokens[repo] }})
	if err != nil {
		return nil, err
	}
	hubStores[k] = st
	return st, nil
}

// signed does f, and once more with the token HubAuth gives when the repository refuses it.
func signed(ctx context.Context, repo string, f func() error) error {
	err := f()
	var de *davError
	if !errors.As(err, &de) || de.StatusCode != http.StatusUnauthorized && de.StatusCode != http.StatusForbidden {
		return err
	}
	hubMu.RLock()
	auth, sent := hubAuth, hubTokens[repo]
	hubMu.RUnlock()
	if auth == nil {
		return fmt.Errorf("store: %s on Hugging Face asks to sign in (%s): %w", repo, de.Status, err)
	}
	tok, aerr := auth(ctx, repo, de.StatusCode, sent)
	if aerr != nil {
		return aerr
	}
	hubMu.Lock()
	hubTokens[repo] = tok
	hubMu.Unlock()
	return f()
}

func (h Hub) Get(ctx context.Context, key, dst string, bar func(done, total int64)) (int64, error) {
	st, repo, rest, ok, err := h.at(key)
	if err != nil {
		return 0, err
	}
	if !ok {
		return 0, fmt.Errorf("store: %s: %s: %w", h, key, ErrNotFound)
	}
	var n int64
	err = signed(ctx, repo, func() (err error) { n, err = st.Get(ctx, rest, dst, bar); return err })
	return n, err
}

func (h Hub) GetRange(ctx context.Context, key string, offset, n int64, dst string, bar func(done, total int64)) error {
	st, repo, rest, ok, err := h.at(key)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("store: %s: %s: %w", h, key, ErrNotFound)
	}
	return signed(ctx, repo, func() error { return st.GetRange(ctx, rest, offset, n, dst, bar) })
}

func (h Hub) Read(ctx context.Context, key string) ([]byte, error) {
	st, repo, rest, ok, err := h.at(key)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("store: %s: %s: %w", h, key, ErrNotFound)
	}
	var b []byte
	err = signed(ctx, repo, func() (err error) { b, err = st.Read(ctx, rest); return err })
	return b, err
}

func (h Hub) Has(ctx context.Context, key string) (int64, bool, error) {
	st, repo, rest, ok, err := h.at(key)
	if err != nil || !ok {
		return 0, false, err
	}
	var n int64
	var has bool
	err = signed(ctx, repo, func() (err error) { n, has, err = st.Has(ctx, rest); return err })
	return n, has, err
}

func (h Hub) readOnly() error {
	return fmt.Errorf("store: %s is read only (bonsaiai-dev models hf push puts conversions there)", h)
}

func (h Hub) Put(context.Context, string, string) error   { return h.readOnly() }
func (h Hub) Write(context.Context, string, []byte) error { return h.readOnly() }
func (h Hub) Delete(context.Context, string) error        { return h.readOnly() }

// List lists nothing: Hugging Face's files are not listed through the layers (bonsaiai-dev models hf
// check reads them).
func (h Hub) List(context.Context, string) ([]string, error) { return nil, nil }

// HubRead reads the small file rest of repo at rev (a commit, or main) on Hugging Face, signing
// in as the hub layer does when the repository refuses. ErrNotFound when it is not there.
func HubRead(ctx context.Context, repo, rev, rest string) ([]byte, error) {
	if Offline(ctx) {
		return nil, ErrNotFound
	}
	st, err := hubStore(repo, rev)
	if err != nil {
		return nil, err
	}
	var b []byte
	err = signed(ctx, repo, func() (err error) { b, err = st.Read(ctx, rest); return err })
	return b, err
}

// HubGet downloads the file rest of repo at rev to dst, as HubRead.
func HubGet(ctx context.Context, repo, rev, rest, dst string, bar func(done, total int64)) (int64, error) {
	if Offline(ctx) {
		return 0, ErrNotFound
	}
	st, err := hubStore(repo, rev)
	if err != nil {
		return 0, err
	}
	var n int64
	err = signed(ctx, repo, func() (err error) { n, err = st.Get(ctx, rest, dst, bar); return err })
	return n, err
}

// SetHubToken makes the requests to repo carry tok (bonsaiai-dev models hf, which signed in to write).
func SetHubToken(repo, tok string) {
	hubMu.Lock()
	hubTokens[repo] = tok
	hubMu.Unlock()
}
