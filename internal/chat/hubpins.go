package chat

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"regexp"
	"slices"
	"strings"
	"sync"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// The converted models on Hugging Face (docs/prebuilt.md): models.yaml's hub names, for a
// model, the repositories its conversions are in and the commit each target reads there, and at
// its top the namespace bonsaiai-dev models hf push puts them in (hub: {push: bonsaiai}).

// HubPush is the namespace on Hugging Face that bonsaiai-dev models hf push puts the conversions in
// (models.yaml's hub.push, the last file's that gives it), and HubPushFile that file.
var HubPush, HubPushFile string

var (
	hubNamespace = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	// HubTarget matches the targets a repository of hub pins a commit for: amd-xdna2 (AMD's
	// NPU), apple (every Mac), coreai-ARCH (a Mac of that Neural Engine, before apple), coreml
	// (the Core ML packages the CPU runs, on every OS), qnn-ARCH (Qualcomm's Hexagon NPU of that
	// HTP: qnn-v81, a Snapdragon X2), ggml-hexagon (ggml's graphs on any HTP), and the
	// generations to come (amd-xdna1, intel-npu4).
	HubTarget = regexp.MustCompile(`^(amd-xdna[0-9]+|apple|coreai-h[0-9]+[a-z]+|coreml|qnn-v[0-9]+|ggml-hexagon|intel-npu[0-9]+|any)$`)
)

// toHub checks a model's hub and orders its repositories: those of the files read last first,
// then by name.
func toHub(h map[string]map[string]string, files map[string]hubOrigin) ([]HubRepo, error) {
	var out []HubRepo
	for repo, pins := range h {
		owner, name, ok := strings.Cut(repo, "/")
		if !ok || !hubNamespace.MatchString(owner) || !hubNamespace.MatchString(name) {
			return nil, fmt.Errorf("%q is not a repository of Hugging Face (OWNER/NAME)", repo)
		}
		for t, c := range pins {
			if !HubTarget.MatchString(t) {
				return nil, fmt.Errorf("%s: %q is not a target (amd-xdna2, apple, coreai-ARCH, coreml, qnn-ARCH, any)", repo, t)
			}
			if c != "main" && !commitRE.MatchString(c) {
				return nil, fmt.Errorf("%s: %s: %q is not a commit (40 hex digits) or main", repo, t, c)
			}
		}
		out = append(out, HubRepo{Repo: repo, Pins: pins, File: files[repo].file})
	}
	slices.SortFunc(out, func(a, b HubRepo) int {
		return cmp.Or(cmp.Compare(files[b.Repo].at, files[a.Repo].at), strings.Compare(a.Repo, b.Repo))
	})
	return out, nil
}

// setHub gives the store the repositories of the catalog's conversions on Hugging Face, and,
// by the repository each model is converted from (its own and those of with), the models whose
// repositories hold that one's small files (original/: hf push puts them beside the
// conversions).
func setHub(catalog []Model) {
	models := map[string][]shared.HubRepo{}
	originals := map[string][]string{}
	for _, m := range catalog {
		for _, r := range m.Hub {
			models[m.Name] = append(models[m.Name], shared.HubRepo{Repo: r.Repo, Pins: r.Pins})
		}
		if len(m.Hub) == 0 {
			continue
		}
		for _, repo := range OriginalRepos(m) {
			originals[repo] = append(originals[repo], m.Name)
		}
	}
	shared.SetHub(models, hubArch, hubAuth)
	shared.SetHubOriginals(originals)
}

// OriginalRepos are the repositories model m is converted from, OWNER/NAME without a revision:
// its own, then those it reads with it (with), in the order of their roles.
func OriginalRepos(m Model) []string {
	var out []string
	if m.Repo != "" {
		out = append(out, m.Repo)
	}
	for _, role := range slices.Sorted(maps.Keys(m.With)) {
		r, _, _ := strings.Cut(m.With[role], "@")
		if !slices.Contains(out, r) {
			out = append(out, r)
		}
	}
	return out
}

// hubAuth is what a repository of conversions that refuses a request does: a gated one signs in
// or sends the person to agree to its terms as the models' own repositories do (gate); a
// private one takes the token of HF_TOKEN or hf auth login.
//
// With no one at the terminal, a repository that refused is not asked again in the process: the
// same error comes back at once (a prepare reads many files of it).
func hubAuth(ctx context.Context, repo string, status int, sent string) (string, error) {
	if err, ok := hubRefused.Load(repo); ok {
		return "", err.(error)
	}
	tok, err := hubAuthOnce(ctx, repo, status, sent)
	if err != nil && errors.Is(err, shared.ErrHubRefused) && !interactive() {
		hubRefused.Store(repo, err)
	}
	return tok, err
}

// hubRefused are the errors of the repositories that refused, by repository (hubAuth).
var hubRefused sync.Map

func hubAuthOnce(ctx context.Context, repo string, status int, sent string) (string, error) {
	if isGated(ctx, repo) {
		// HF_TOKEN or hf auth login's first, as for a private one: its account may have agreed
		if t := hfToken(); t != "" && t != sent {
			return t, nil
		}
		if err := gate(ctx, repo, status, sent, os.Stderr); err != nil {
			return "", err
		}
		return hfToken(), nil
	}
	if t := hfToken(); t != "" && t != sent {
		return t, nil
	}
	return "", fmt.Errorf("chat: %s on Hugging Face refuses to be read (%d): a private repository needs a token that reads it (HF_TOKEN, or hf auth login), or %s=false to convert here instead: %w",
		repo, status, shared.HubEnv, shared.ErrHubRefused)
}
