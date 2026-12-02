package modelscmd

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/signal"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/modelimport"
)

// The commands that bring a model of a structure bonsaiai runs into the definitions
// (docs/design/model-import.md): inspect, new, verify.

// InspectCmd is bonsaiai-dev models inspect.
type InspectCmd struct {
	Repo    string `arg:"" name:"hf:OWNER/NAME[@REV]|URL" help:"The repository: hf:OWNER/NAME[@REVISION], or its page's URL (https://huggingface.co/OWNER/NAME, /tree/REVISION too)."`
	Extends string `placeholder:"MODEL" help:"Compare with this model of the definitions (default: the likest)."`
	JSON    bool   `help:"Write the report as JSON."`
}

func (c InspectCmd) Run(d *devopt.Defs) error {
	if err := d.Load(); err != nil {
		return err
	}
	ref, err := modelimport.ParseRef(c.Repo)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	r, err := modelimport.Inspect(ctx, modelimport.NewHub(), ref, modelimport.Options{Extends: c.Extends, Log: os.Stderr})
	if err != nil {
		return err
	}
	if c.JSON {
		e := json.NewEncoder(os.Stdout)
		e.SetIndent("", "  ")
		if err := e.Encode(r); err != nil {
			return err
		}
	} else {
		r.Print(os.Stdout)
	}
	if code := r.Verdict.ExitCode(); code != 0 {
		os.Exit(code)
	}
	return nil
}

// NewCmd is bonsaiai-dev models new.
type NewCmd struct {
	Repo    string `arg:"" name:"hf:OWNER/NAME[@REV]|URL" help:"The repository: hf:OWNER/NAME[@REVISION], or its page's URL (https://huggingface.co/OWNER/NAME, /tree/REVISION too)."`
	Extends string `default:"auto" placeholder:"MODEL" help:"The model of the definitions it extends: auto takes the likest (models inspect)."`
	Name    string `help:"The model's name (default: the repository's)."`
	Tag     string `help:"Put it in the family of the model it extends as FAMILY:TAG (default: none, so that the family picks it only by the tag)."`
	To      string `type:"path" placeholder:"FILE" help:"The definition file to write it in (default: the user's, ~/.config/bonsaiai/models.yaml)."`
	DryRun  bool   `help:"Print the entry, write nothing."`
	Force   bool   `help:"Write it though its chat template or special tokens are not those of the model it extends (they are noted in the entry; bonsaiai runs it with that model's chat format)."`
}

func (c NewCmd) Run(d *devopt.Defs) error {
	if err := d.Load(); err != nil {
		return err
	}
	ref, err := modelimport.ParseRef(c.Repo)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	r, err := modelimport.Inspect(ctx, modelimport.NewHub(), ref, modelimport.Options{Extends: c.Extends, Log: os.Stderr})
	if err != nil {
		return err
	}
	if r.Verdict == modelimport.NeedsCode || r.Verdict == modelimport.Differs && !c.Force {
		r.Print(os.Stderr)
		os.Exit(r.Verdict.ExitCode())
	}
	entry, name, err := modelimport.Scaffold(r, modelimport.ScaffoldOptions{Name: c.Name, Tag: c.Tag, Force: c.Force})
	if err != nil {
		return err
	}
	if c.DryRun {
		fmt.Print(entry)
		return nil
	}
	to := c.To
	if to == "" {
		to = chat.UserModelsFile()
	}
	if err := modelimport.AddEntry(to, name, entry, os.Stderr); err != nil {
		return err
	}
	fmt.Printf("wrote %s in %s\n\n", name, to)
	if err := check(os.Stdout, []string{name}); err != nil {
		return err
	}
	fmt.Printf("\nnext:  bonsaiai-dev models verify %s\n", name)
	if to != chat.UserModelsFile() {
		fmt.Printf("       (with --models %s, or BONSAIAI_MODELS)\n", to)
	}
	return nil
}

// VerifyCmd is bonsaiai-dev models verify.
type VerifyCmd struct {
	Name      string `arg:"" name:"MODEL" help:"A model of the definitions, by its name."`
	NoWeights bool   `help:"Do not download the checkpoint: the tokenizer, the chat template and the special tokens alone."`
	JSON      bool   `help:"Write what was found as JSON."`
}

func (c VerifyCmd) Run(d *devopt.Defs) error {
	if err := d.Load(); err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	v, err := modelimport.Verify(ctx, modelimport.NewHub(), c.Name, modelimport.VerifyOptions{Weights: !c.NoWeights, Log: os.Stderr})
	if err != nil {
		return err
	}
	if c.JSON {
		e := json.NewEncoder(os.Stdout)
		e.SetIndent("", "  ")
		if err := e.Encode(v); err != nil {
			return err
		}
	} else {
		v.Print(os.Stdout)
	}
	if !v.OK() {
		os.Exit(1)
	}
	return nil
}
