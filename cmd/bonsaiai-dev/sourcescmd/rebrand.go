package sourcescmd

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/coreai/rebrand"
	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// RebrandCmd is bonsaiai-dev sources rebrand: it makes the Core AI exports (and the Core ML
// packages) of the version before a model's current one, in the sources written back to, the
// current version without converting them again: their names of before the rename to bonsaiai
// rewritten (internal/coreai/rebrand, the same bytes as made now) and their build record given
// (build.json: the recipe's values, the prebuilt programs, the slot models.yaml pins them by;
// docs/design/self-contained-exports.md). Only for a model whose version was raised for those
// alone: one whose conversion changed otherwise is made again (bonsaiai-dev models package).
type RebrandCmd struct {
	Models []string `arg:"" name:"MODEL" help:"Models of the definitions whose exports to make the current version."`
	DryRun bool     `name:"dry-run" help:"Show what would be put, put nothing."`
	Work   string   `help:"The folder the entries are unpacked and rewritten in (default: a new temporary one, removed after)."`
	Out    string   `help:"Rewrite the entries into this folder (models/MODEL/EXPORT, as a cache holds them) and put nothing: to compare them with exports made now."`

	failed []string // the exports not rewritten
}

func (c *RebrandCmd) Run(d *devopt.Defs) error {
	if err := load(d); err != nil {
		return err
	}
	ctx, stop := signalContext()
	defer stop()
	to := shared.Writebacks()
	if c.Out != "" {
		to = shared.Sources() // read from, written to none
	}
	if len(to) == 0 {
		return errors.New("no source is written back to (BONSAIAI_MODEL_SOURCE ?writeback=true)")
	}
	work := c.Work
	if c.Out != "" {
		work = c.Out
	}
	if work == "" {
		var err error
		if work, err = os.MkdirTemp("", "bonsaiai-rebrand-"); err != nil {
			return err
		}
		defer os.RemoveAll(work)
	}
	n := 0
	for _, name := range c.Models {
		m, ok := chat.Lookup(name)
		if !ok {
			return fmt.Errorf("%s: no such model", name)
		}
		for _, target := range []string{cache.CoreAITarget, cache.CoreMLTarget} {
			if m.Targets[target] == 0 {
				continue
			}
			for _, s := range to {
				k, err := c.rebrandTarget(ctx, s, m, target, work)
				n += k
				if err != nil {
					return fmt.Errorf("%s/%s: %w", m.Name, target, err)
				}
			}
		}
	}
	verb := "put"
	if c.DryRun {
		verb = "would put"
	}
	fmt.Fprintf(os.Stderr, "%s %d entries\n", verb, n)
	if len(c.failed) > 0 {
		return fmt.Errorf("%d not rewritten (make them again: bonsaiai-dev models package): %s", len(c.failed), strings.Join(c.failed, ", "))
	}
	return nil
}

// rebrandTarget makes the exports of model m for target that s holds of the version before the
// current one the current version (of each export, the newest of those versions), unless s holds
// it at the current version made now (its slot). One at the current version of before (no slot:
// renamed only, at the rename) is rewritten where it is. It returns how many it put.
func (c *RebrandCmd) rebrandTarget(ctx context.Context, s shared.Source, m chat.Model, target, work string) (int, error) {
	cur := m.Targets[target]
	prefix := "converted/" + m.Name + "/" + target + "/"
	keys, err := s.Store.List(ctx, prefix)
	if err != nil {
		return 0, err
	}
	// of each export, its entries' folders
	byExport := map[string][]string{}
	for _, k := range keys {
		dir, ok := strings.CutSuffix(k, "/"+shared.EntryFile)
		if !ok {
			continue
		}
		parts := strings.Split(dir, "/")
		if len(parts) < 5 {
			continue
		}
		export := strings.Join(parts[3:len(parts)-1], "/")
		byExport[export] = append(byExport[export], dir)
	}
	n := 0
	for _, export := range slices.Sorted(func(yield func(string) bool) {
		for e := range byExport {
			if !yield(e) {
				return
			}
		}
	}) {
		var from, at string
		best := 0
		have := false
		for _, dir := range byExport[export] {
			e, err := shared.ReadEntryAt(ctx, s, dir)
			if err != nil || e.Develop {
				continue
			}
			switch {
			case e.Version == cur && e.Slot != "":
				have = true
			case e.Version == cur:
				at = dir // of before, at the current version's folder
			case e.Version > best && e.Version < cur:
				best, from = e.Version, dir
			}
		}
		if at != "" {
			from = at
		}
		if have || from == "" {
			continue
		}
		rel := shared.EntryPath(m.Name, target, export, fmt.Sprintf("v%d", cur))
		fmt.Printf("%s -> %s\n", from, rel)
		if c.DryRun {
			n++
			continue
		}
		if err := c.rebrandEntry(ctx, s, m, from, rel, export, work); errors.Is(err, errNoSlot) {
			fmt.Printf("  %s: no slot of the model's (an export no run takes now): left as it is\n", export)
			continue
		} else if err != nil {
			// told, and the others gone on with: one made otherwise now is made again
			fmt.Printf("  %s: %v: not put (bonsaiai-dev models package makes it)\n", export, err)
			c.failed = append(c.failed, m.Name+"/"+export)
			continue
		}
		n++
	}
	return n, nil
}

// rebrandEntry fetches the entry at from in s, rewrites it (rebrand.Dir), gives it its build
// record, and puts it in s at rel as the model's current version.
func (c *RebrandCmd) rebrandEntry(ctx context.Context, s shared.Source, m chat.Model, from, rel, export, work string) error {
	// in a folder of the model's as a cache holds it: what the build record's model and slot are
	// found by (its folder, and the conversion's model, llm.Starting)
	dst := filepath.Join(work, "models", m.DirName(), filepath.FromSlash(export))
	os.RemoveAll(dst)
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if c.Out == "" {
		defer os.RemoveAll(dst)
	}
	if _, err := shared.FetchEntry(ctx, []shared.Source{s}, from, func(shared.Entry) bool { return true }, dst, nil); err != nil {
		return err
	}
	old, err := shared.ReadEntry(dst)
	if err != nil {
		return err
	}
	if _, err := rebrand.Dir(dst); err != nil {
		return err
	}
	if llm.Starting != nil {
		llm.Starting(chat.WithModel(ctx, m), dst)
	}
	b, err := llm.ReadBuild(dst)
	if errors.Is(err, llm.ErrNoBuild) && llm.BuildOf != nil {
		if b = llm.BuildOf(dst); b != nil {
			err = llm.WriteBuild(dst, b)
		}
	}
	if err != nil {
		return err
	}
	if b == nil || b.Slot == "" {
		// a Mac's export (or Core ML package: apple.target coreml) is pinned and found by its slot:
		// one of no slot is of no export a run takes now (an earlier release's), and stays. The CPU's
		// Core ML packages are found by their names, slot or not
		if old.Target == cache.CoreAITarget || m.Targets[cache.CoreAITarget] == 0 {
			return errNoSlot
		}
	}
	if err := rebrand.Check(dst); err != nil {
		return err
	}
	e := old
	e.Version, e.Path = m.Targets[old.Target], rel
	if b != nil {
		e.Slot = b.Slot
	}
	e.Made, e.Pack, e.Files = time.Now().UTC(), nil, nil
	e.MadeBy = map[string]string{"host": hostName(), "migrated": "bonsaiai-dev sources rebrand from " + from}
	os.Remove(filepath.Join(dst, shared.EntryFile))
	if _, err := shared.Describe(dst, e); err != nil {
		return err
	}
	if c.Out != "" {
		return nil // kept to compare, put nowhere
	}
	if from == rel {
		// rewritten where it is: its entry of before (of the same key) goes first, so that it is
		// put again (PutEntry leaves an entry of the same key)
		if err := s.Store.Delete(ctx, rel+"/"+shared.EntryFile); err != nil {
			return err
		}
	}
	return shared.PutEntry(ctx, s, dst)
}

// hostName is this machine's name, for an entry's MadeBy.
func hostName() string {
	h, _ := os.Hostname()
	return h
}

// errNoSlot is rebrandEntry's error for an export no slot of its model's names.
var errNoSlot = errors.New("no slot")
