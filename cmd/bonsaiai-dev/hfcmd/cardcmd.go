package hfcmd

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// CardCmd is bonsaiai-dev models hf card: the cards of the repositories made again, without a
// conversion to put (push makes the card only when something goes). The card is made as push
// makes it, from models.yaml and the repository's config.json at main (what is there), with
// the part written by hand kept; only README.md goes, in a commit of its own. The pins in
// models.yaml stay: a run reads no card.
type CardCmd struct {
	Model  []string `arg:"" optional:"" help:"Models whose cards to make again (when left out: every model whose hub names its repository in the namespace, asked first)."`
	To     string   `placeholder:"NAMESPACE" help:"The namespace on Hugging Face of the repositories, this time (else models.yaml's hub.push)."`
	All    bool     `help:"Do not ask before putting the cards of every model."`
	DryRun bool     `name:"dry-run" help:"Print the cards that would change; put nothing."`
}

func (c CardCmd) Run(d *devopt.Defs) error {
	if err := load(d); err != nil {
		return err
	}
	ctx, stop := signalContext()
	defer stop()
	ns := cmp.Or(c.To, chat.HubPush)
	if ns == "" {
		return errors.New("no namespace of the repositories: give models.yaml hub: {push: NAMESPACE}, or --to")
	}
	chat.HubPush = ns
	var ms []chat.Model
	for _, n := range c.Model {
		m, ok := chat.Lookup(n)
		if !ok {
			return fmt.Errorf("%s: no such model", n)
		}
		ms = append(ms, m)
	}
	if len(c.Model) == 0 {
		for _, m := range chat.Catalog {
			if slices.ContainsFunc(m.Hub, func(h chat.HubRepo) bool { return h.Repo == HubRepoName(m) }) {
				ms = append(ms, m)
			}
		}
		slices.SortFunc(ms, func(a, b chat.Model) int { return strings.Compare(a.Name, b.Name) })
		if len(ms) == 0 {
			return fmt.Errorf("no model's hub names a repository in %s", ns)
		}
	}

	var tok, hfCLI string
	if !c.DryRun {
		if len(c.Model) == 0 && !c.All && !confirm(fmt.Sprintf("Make the cards of %d repositories in %s again, and put those that changed?", len(ms), ns)) {
			return errors.New("nothing put")
		}
		var err error
		if tok, _, err = writeToken(ctx, ns); err != nil {
			return err
		}
		if hfCLI, err = hfCommand(); err != nil {
			return err
		}
	}
	var failed []string
	for _, m := range ms {
		if err := c.card(ctx, tok, hfCLI, m); err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", m.Name, err)
			failed = append(failed, m.Name)
		}
	}
	if len(failed) > 0 {
		return fmt.Errorf("cards not put: %s", strings.Join(failed, ", "))
	}
	return nil
}

// card makes model m's card again and puts it when it changed (prints it with --dry-run).
func (c CardCmd) card(ctx context.Context, tok, hfCLI string, m chat.Model) error {
	repo := HubRepoName(m)
	if tok != "" {
		shared.SetHubToken(repo, tok)
	}
	b, err := shared.HubRead(ctx, repo, "main", "config.json")
	if err != nil {
		return fmt.Errorf("no config.json in %s (nothing pushed yet?): %w", repo, err)
	}
	var man manifest
	if err := json.Unmarshal(b, &man); err != nil {
		return fmt.Errorf("%s's config.json: %w", repo, err)
	}
	if man.Bonsaiai.Model != m.Name {
		return fmt.Errorf("%s's config.json is of %q, not of %s", repo, man.Bonsaiai.Model, m.Name)
	}
	upstream, _, err := modelInfo(ctx, "", m.Repo, "")
	if err != nil {
		return fmt.Errorf("%s: %w", m.Repo, err)
	}
	old, _ := shared.HubRead(ctx, repo, "main", "README.md")
	now := card(m, man.Bonsaiai.Source.Commit, man, upstream.gated(), kept(old))
	if now == string(old) {
		fmt.Fprintf(os.Stderr, "%s: the card is as it is made now\n", repo)
		return nil
	}
	if c.DryRun {
		fmt.Printf("=== %s/README.md\n%s\n", repo, now)
		return nil
	}
	dir := cache.Sub("work", "hf-card", m.Name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	file := filepath.Join(dir, "README.md")
	if err := os.WriteFile(file, []byte(now), 0o644); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, hfCLI, "upload", repo, file, "README.md", "--repo-type", "model", "--commit-message", "Make the card again (bonsaiai-dev models hf card)")
	cmd.Env = append(os.Environ(), "HF_TOKEN="+tok)
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("hf upload: %w", err)
	}
	fmt.Fprintf(os.Stderr, "%s: the card put\n", repo)
	return nil
}
