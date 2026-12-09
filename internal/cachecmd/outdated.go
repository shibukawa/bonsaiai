package cachecmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"

	"github.com/shibukawa/bonsaiai/internal/aieng"
	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// Outdated is what bonsaiaid says of its cache's conversions (aieng's CheckExports), and whether
// it is a builder: a source written back to, so that it makes what the sources lack.
type Outdated struct {
	Builder bool                `json:"builder"`
	Exports []cache.ExportState `json:"exports"`
}

// OutdatedCmd is bonsaiai models outdated: which conversions of the cache this bonsaiai would not take
// as they are (an earlier version, lowering or commit of their files), and whether the sources
// hold the ones it takes. It changes nothing; bonsaiai models update makes them again.
type OutdatedCmd struct {
	All     bool `help:"List the conversions that are current too."`
	JSON    bool `help:"Write what was found as JSON."`
	Offline bool `help:"Do not ask the sources whether they hold the current conversions."`
	// Program is the command whose models update the table names (bonsaiai when empty): bonsaiai-chat's
	// models outdated says bonsaiai-chat models update.
	Program string `kong:"-"`
}

func (c OutdatedCmd) Run(ctx context.Context) error {
	return run(ctx, Request{Command: "outdated", Outdated: c})
}

func (c OutdatedCmd) exec(e *Env) error {
	if _, err := e.open(); err != nil { // the definitions and the sources, as the commands read them
		return err
	}
	eng, err := aieng.Get()
	if err != nil {
		return err
	}
	states, err := eng.CheckExports(e.Ctx, !c.Offline)
	if err != nil {
		return err
	}
	o := Outdated{Builder: shared.Builder(), Exports: states}
	if c.JSON {
		enc := json.NewEncoder(e.Out)
		enc.SetIndent("", "  ")
		return enc.Encode(o)
	}
	writeOutdated(e, o, c.All, !c.Offline, c.Program)
	return nil
}

// writeOutdated writes the table of bonsaiai models outdated; program is the command that says it
// (bonsaiai when empty).
func writeOutdated(e *Env, o Outdated, all, asked bool, program string) {
	if program == "" {
		program = "bonsaiai"
	}
	n := map[string]int{}
	var bytes int64
	tw := tabwriter.NewWriter(e.Out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODEL\tKIND\tSTATE\tVERSION\tSOURCES\tSIZE\tCONVERSION\tWHY")
	for _, s := range o.Exports {
		n[s.State]++
		if s.State == cache.ExportOutdated {
			bytes += s.Bytes
		}
		if s.State == cache.ExportCurrent && !all {
			continue
		}
		version := fmt.Sprint(s.Have)
		if s.State == cache.ExportOutdated {
			version = fmt.Sprintf("%d -> %d", s.Have, s.Want)
		}
		src := "-"
		switch {
		case s.State != cache.ExportOutdated:
		case !asked:
			src = "not asked"
		case s.InSources:
			src = "has it"
		default:
			src = "not there"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", s.Model, s.Kind, s.State, version, src, cache.FormatSize(s.Bytes), shortPath(s.Path), s.Why)
	}
	tw.Flush()
	fmt.Fprintf(e.Out, "\n%d current, %d outdated (%s), %d not judged.\n", n[cache.ExportCurrent], n[cache.ExportOutdated], cache.FormatSize(bytes), n[cache.ExportUnknown])
	if n[cache.ExportOutdated] == 0 {
		return
	}
	if o.Builder {
		fmt.Fprintf(e.Out, "%s models update makes the outdated ones again (this machine is a builder: what the sources lack is converted here and put there).\n", program)
	} else {
		fmt.Fprintf(e.Out, "%s models update takes the current ones from the sources; those the sources do not have stay until a builder (a source with ?writeback=true) puts them there.\n", program)
	}
}

// shortPath is p under the cache's root, or p.
func shortPath(p string) string {
	if rel, err := filepath.Rel(cache.Root(), p); err == nil && !strings.HasPrefix(rel, "..") {
		return rel
	}
	return p
}

// RemoveExportsCmd removes conversions of the cache by their folders (bonsaiai models update):
// each must be a conversion under the cache's root (with an entry.json, or a Core AI export made
// here), and goes with its mark (.done) and Core AI's compiled programs of it.
//
// With Marks, a conversion that has a mark loses that alone: no longer whole, it stays where it
// is, and the current one is fetched over it, the files the two have in common taken from it
// and not downloaded again (store's held files), and Core AI's compiled programs of those kept
// (DropCoreAICmd removes the others' after). One without a mark is removed as without Marks.
type RemoveExportsCmd struct {
	Paths []string
	Marks bool
}

func (c RemoveExportsCmd) exec(e *Env) error {
	root := cache.Root()
	var errs []error
	for _, p := range c.Paths {
		rel, err := filepath.Rel(root, p)
		if err != nil || rel == "." || strings.HasPrefix(rel, "..") || !conversion(p) {
			errs = append(errs, fmt.Errorf("%s is not a conversion of the cache (%s)", p, root))
			continue
		}
		x := cache.Unit{Name: filepath.ToSlash(rel), Kind: cache.KindConverted, Path: p, Paths: []string{p, p + ".done"}}
		if why := e.inUse(x); why != "" {
			fmt.Fprintf(e.Err, "%s: kept: %s (it can be removed once it is let go)\n", x.Name, why)
			continue
		}
		if c.Marks {
			if err := os.Remove(p + ".done"); err == nil {
				fmt.Fprintf(e.Out, "let go of %s (the current one takes from it the files that did not change)\n", x.Name)
				continue
			} else if !os.IsNotExist(err) {
				errs = append(errs, fmt.Errorf("%s: %w", x.Name, err))
				continue
			}
		}
		if err := x.Remove(); err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", x.Name, err))
			continue
		}
		fmt.Fprintf(e.Out, "removed %s\n", x.Name)
	}
	return errors.Join(errs...)
}

// conversion reports whether the folder p is a conversion a command may remove: one with an
// entry.json, or a Core AI export or a Core ML package made here.
func conversion(p string) bool {
	if fi, err := os.Stat(p); err != nil || !fi.IsDir() {
		return false
	}
	if _, err := os.Stat(filepath.Join(p, shared.EntryFile)); err == nil {
		return true
	}
	ext := strings.ToLower(filepath.Ext(p))
	return ext == ".coreai" || ext == ".mlpackage"
}

// inUse is e.InUse of x, "" when there is no InUse.
func (e *Env) inUse(x cache.Unit) string {
	if e.InUse == nil {
		return ""
	}
	return e.InUse(x)
}

// CheckOutdated asks bonsaiaid (here with BONSAIAI_DAEMON=off) for bonsaiai models outdated's findings,
// all of them; sources asks the sources too.
func CheckOutdated(ctx context.Context, sources bool) (Outdated, error) {
	var out, errOut bytes.Buffer
	err := runTo(ctx, Request{Command: "outdated", Outdated: OutdatedCmd{All: true, JSON: true, Offline: !sources}}, &out, &errOut)
	if err != nil {
		return Outdated{}, errors.Join(err, errors.New(strings.TrimSpace(errOut.String())))
	}
	var o Outdated
	if err := json.Unmarshal(out.Bytes(), &o); err != nil {
		return Outdated{}, fmt.Errorf("bonsaiai: what bonsaiaid said of the cache: %w", err)
	}
	return o, nil
}

// RemoveExports asks bonsaiaid to remove the conversions at paths (RemoveExportsCmd).
func RemoveExports(ctx context.Context, paths []string) error {
	return run(ctx, Request{Command: "remove-exports", RemoveExports: RemoveExportsCmd{Paths: paths}})
}

// LetGoExports asks bonsaiaid to remove the marks of the conversions at paths (RemoveExportsCmd
// with Marks): each is then fetched again over what it holds.
func LetGoExports(ctx context.Context, paths []string) error {
	return run(ctx, Request{Command: "remove-exports", RemoveExports: RemoveExportsCmd{Paths: paths, Marks: true}})
}

// Refetched reports whether bonsaiai models update fetches the current conversion over the
// outdated one s (LetGoExports) and does not remove it first: the sources hold the current one,
// and it is of a kind whose mark (.done) says it is whole (a Core AI export, a Core ML package).
// Another (the pack of a model's experts, a derived checkpoint; one a builder makes again here)
// is removed.
func Refetched(s cache.ExportState) bool {
	return s.InSources && (s.Kind == "coreai" || s.Kind == "coreml")
}

// DropCoreAICmd removes Core AI's compiled programs of the exports of Hashes (their main.hash in
// hex: cache.CoreAIHashes) that the cache holds no more: those of the programs an update
// replaced (cache.DropCoreAI).
type DropCoreAICmd struct {
	Hashes []string
}

func (c DropCoreAICmd) exec(e *Env) error {
	if n := cache.DropCoreAI(c.Hashes); n > 0 {
		fmt.Fprintf(e.Out, "removed %s of Core AI's compiled programs of the conversions replaced\n", cache.FormatSize(n))
	}
	return nil
}

// DropCoreAI asks bonsaiaid to remove Core AI's compiled programs of hashes that the cache holds
// no more (DropCoreAICmd).
func DropCoreAI(ctx context.Context, hashes []string) error {
	if len(hashes) == 0 {
		return nil
	}
	return run(ctx, Request{Command: "drop-coreai", DropCoreAI: DropCoreAICmd{Hashes: hashes}})
}

// WriteOutdated writes the table of program's models outdated of o (all: the current ones too).
func WriteOutdated(o Outdated, all bool, program string) {
	writeOutdated(&Env{Out: os.Stdout, Err: os.Stderr}, o, all, true, program)
}
