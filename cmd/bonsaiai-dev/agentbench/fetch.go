package agentbench

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

var errNoGit = errors.New("git is needed to clone the tracks")

// FetchCmd is bonsaiai-dev agentbench fetch.
type FetchCmd struct {
	dirs
}

// Run clones each track at its pinned commit into --bench/LANG, that commit alone (a track's
// history is hundreds of megabytes). A track already at the commit is left.
func (c *FetchCmd) Run() error {
	if _, err := exec.LookPath("git"); err != nil {
		return errNoGit
	}
	for _, t := range Tracks {
		if t.Repo == "" { // the scrum track: agentbench's own files
			continue
		}
		dir := filepath.Join(c.Bench, t.Lang)
		if head, err := git(dir, "rev-parse", "HEAD"); err == nil && head == t.Commit {
			fmt.Printf("%s: %s at %.12s\n", t.Lang, dir, t.Commit)
			continue
		}
		if _, err := os.Stat(filepath.Join(dir, ".git")); err != nil {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return err
			}
			if _, err := git(dir, "init", "-q"); err != nil {
				return err
			}
			if _, err := git(dir, "remote", "add", "origin", t.Repo); err != nil {
				return err
			}
		}
		fmt.Fprintf(os.Stderr, "%s: cloning %s at %.12s ...\n", t.Lang, t.Repo, t.Commit)
		if _, err := git(dir, "fetch", "-q", "--depth", "1", "origin", t.Commit); err != nil {
			return err
		}
		if _, err := git(dir, "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"); err != nil {
			return err
		}
		fmt.Printf("%s: %s at %.12s\n", t.Lang, dir, t.Commit)
	}
	return nil
}

// git runs git in dir and returns what it printed, trimmed.
func git(dir string, args ...string) (string, error) {
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return strings.TrimSpace(string(out)), nil
}
