// Command rebrand rewrites, in place, exports and Core ML packages made before the rename of
// hwnpu to bonsaiai as bonsaiai makes them now (internal/coreai/rebrand), and gives those made
// before exports recorded what they are a build record (llm.BuildFile: the recipe's values as
// their model's recipe gives them, the prebuilt programs, the slot models.yaml pins them by;
// docs/design/self-contained-exports.md), as a build makes it now: rebrand DIR... prints what it
// changed in each. DIR is a cache's models/MODEL folder or one under it, so that the model is
// known by its folder (as the sources' keys take it).
package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	// the kinds' slots (chat.RegisterSlots), in the packages the engines link
	_ "github.com/shibukawa/bonsaiai/ai/imagegen/engine"
	_ "github.com/shibukawa/bonsaiai/ai/sound/engine"
	_ "github.com/shibukawa/bonsaiai/ai/speech/engine"
	_ "github.com/shibukawa/bonsaiai/ai/text/engine"
	_ "github.com/shibukawa/bonsaiai/ai/vision/engine"
	_ "github.com/shibukawa/bonsaiai/internal/chat"

	"github.com/shibukawa/bonsaiai/internal/coreai/rebrand"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: rebrand DIR...")
		os.Exit(2)
	}
	for _, dir := range os.Args[1:] {
		changed, err := rebrand.Dir(dir)
		if err == nil {
			var built []string
			built, err = builds(dir)
			changed = append(changed, built...)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", dir, err)
			os.Exit(1)
		}
		for _, c := range changed {
			fmt.Printf("%s: %s\n", dir, c)
		}
	}
}

// builds writes the build record of each export under dir that has none (llm.BuildOf): the
// folders the sources hold (their entry.json), else the exports and packages themselves.
func builds(dir string) ([]string, error) {
	if llm.BuildOf == nil {
		return nil, errors.New("no build records: internal/chat is not linked")
	}
	var out []string
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || !d.IsDir() {
			return err
		}
		ext := filepath.Ext(path)
		_, entry := os.Stat(filepath.Join(path, "entry.json"))
		if entry != nil && ext != ".coreai" && ext != ".mlpackage" {
			return nil
		}
		if strings.HasSuffix(path, ".aimodel") {
			return filepath.SkipDir
		}
		if _, err := llm.ReadBuild(path); !errors.Is(err, llm.ErrNoBuild) {
			return err // one of its own (nil), or one this binary does not read
		}
		if entry != nil {
			// an export the sources hold as folders of it (DA3's sizes): their records
			if subs, _ := filepath.Glob(filepath.Join(path, "*", "entry.json")); len(subs) > 0 {
				return nil
			}
		}
		b := llm.BuildOf(path)
		if b == nil {
			return nil
		}
		if err := llm.WriteBuild(path, b); err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		out = append(out, filepath.Join(rel, llm.BuildFile)+" (slot "+b.Slot+")")
		if ext == ".mlpackage" {
			return filepath.SkipDir
		}
		return nil
	})
	return out, err
}
