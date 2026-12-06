package exportprep

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Apple is an image model's Core AI export (one export of every part and size: imageslot.Image)
// for Prepare to make ready. What it converts and records is the model's (Build, Convert, Record:
// in its apple.code); the order of the steps is this package's.
type Apple struct {
	// Dir holds the exports; Model is the model of the definitions whose checkpoint is
	// downloaded (models.yaml files: coreai) unless Files names the files.
	Dir, Model string
	Log        io.Writer
	// Name is the export's name in Dir and whether models.yaml pins it (imageslot.ExportName).
	Name func() (name string, pinned bool, err error)
	// Build readies the options a build converts with (the recipe's: read only when the export is
	// neither here nor in the shared layers) and returns the name of their export.
	Build func() (string, error)
	// Files, when set, are the checkpoint's files Convert reads.
	Files func() ([]chat.File, error)
	// Clear, when set, are the directories cleared before out is converted (out and what Convert
	// writes beside it); nil: out.
	Clear func(out string) []string
	// Note is the log's line before the conversion of out (it may hold several).
	Note func(out string) string
	// Convert writes the export out of Build's options.
	Convert func(out string, log io.Writer) error
	// Record writes out's build record (llm.AddBuild) and makes whole what Convert wrote beside it
	// (Finish), before out's mark.
	Record func(ctx context.Context, out string) error
}

// Prepare makes the export ready in a.Dir, as bonsaiai-chat makes its models ready, and returns
// its directory: the export models.yaml pins (a.Name) here or from the shared layers, else the one
// a build makes (a.Build) here or from them, else it downloads the checkpoint files that are
// missing and converts it. NAME.done, written last, says an export is whole; one cut off is
// converted again. A converted export goes in the shared layers that are written
// (llm.SharedExports).
func (a Apple) Prepare(ctx context.Context) (string, error) {
	log := a.Log
	if log == nil {
		log = io.Discard
	}
	name, pinned, err := a.Name()
	if err != nil {
		return "", err
	}
	out := filepath.Join(a.Dir, name)
	if llm.FetchExport(ctx, out, out+".done") { // here, or from the shared layers
		return out, nil
	}
	// converted here: the options a build takes (the recipe's)
	built, err := a.Build()
	if err != nil {
		return "", err
	}
	if pinned {
		// the pinned export is in no source: the one this build makes, when it is here
		out = filepath.Join(a.Dir, built)
		if llm.FetchExport(ctx, out, out+".done") {
			return out, nil
		}
	}
	var want []chat.File
	if a.Files != nil {
		want, err = a.Files()
	} else {
		want, err = chat.RepoFiles(ctx, a.Model, "coreai")
	}
	if err != nil {
		return "", err
	}
	if err := FetchCheckpoint(ctx, want, out, log); err != nil {
		return "", err
	}
	if err := os.MkdirAll(a.Dir, 0o755); err != nil {
		return "", err
	}
	clear := []string{out}
	if a.Clear != nil {
		clear = a.Clear(out)
	}
	for _, d := range clear { // an export cut off is written again from nothing
		if err := os.RemoveAll(d); err != nil {
			return "", err
		}
	}
	fmt.Fprintln(log, a.Note(out))
	t0 := time.Now()
	// the model the build record is of (its slot): the family's folder names none (llm.Starting)
	if llm.Starting != nil {
		llm.Starting(ctx, out)
	}
	if err := a.Convert(out, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	// what is left of the checkpoints read goes back to the OS before the programs load
	debug.FreeOSMemory()
	if err := Finish(ctx, out, func(out string) error { return a.Record(ctx, out) }); err != nil {
		return "", err
	}
	return out, nil
}

// FetchCheckpoint downloads the files of want that are missing, for the conversion of out
// (llm.MayConvert: none in a ctx that only fetches).
func FetchCheckpoint(ctx context.Context, want []chat.File, out string, log io.Writer) error {
	if err := chat.FetchFiles(ctx, want, log); err != nil {
		return err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return err
	}
	return ctx.Err()
}

// Finish makes the export out whole once converted: its build record (record), its mark
// (NAME.done, last), and puts it in the shared layers that are written (llm.ShareExport).
func Finish(ctx context.Context, out string, record func(out string) error) error {
	if err := record(out); err != nil {
		return err
	}
	if err := cache.WriteDone(out+".done", out); err != nil {
		return err
	}
	llm.ShareExport(ctx, out)
	return nil
}
