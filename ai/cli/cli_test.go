package cli

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/hwnpu/ai"
	"github.com/shibukawa/hwnpu/ai/flow"
	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/cache"
	"github.com/shibukawa/hwnpu/internal/chat"
	"github.com/shibukawa/hwnpu/internal/llm"
	"github.com/shibukawa/hwnpu/modelstore"
)

type fakeModel struct{}

func (fakeModel) Close() error { return nil }

// testApp is an app of one model whose role writes a file for it, in a cache of its own, with
// only the built-in definitions, on a machine taken to have Intel's NPU.
func testApp(t *testing.T) *ai.App {
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	t.Setenv("LOCALAPPDATA", dir)
	t.Setenv(chat.ModelsEnv, "")
	t.Setenv(chat.PolicyEnv, "")
	t.Setenv(chat.MemoryEnv, "8")
	t.Setenv(llm.BackendEnv, llm.BackendIntel)
	saved := chat.SystemModelsFile
	chat.SystemModelsFile = func() string { return "" }
	t.Cleanup(func() {
		chat.SystemModelsFile = saved
		cache.SetRoot("")
		chat.LoadModels(nil, false, nil)
	})
	role := &airole.Role{Name: "transcribe", Kinds: []chat.Kind{chat.KindTranscribe},
		Prepare: func(e airole.PrepareEnv) (f airole.Files, err error) {
			p := filepath.Join(e.Dir, "program.xml")
			if err := os.MkdirAll(e.Dir, 0o755); err != nil {
				return f, err
			}
			f.Set("program", p)
			return f, os.WriteFile(p, nil, 0o644)
		},
		Load: func(context.Context, airole.Files, airole.LoadEnv) (io.Closer, error) { return fakeModel{}, nil }}
	app := ai.NewApp("demo", ai.Define[fakeModel](role, "transcribe"))
	off := false
	app.Store = ai.Store{Models: modelstore.Options{Root: t.TempDir(), Sources: []string{}, HuggingFace: &off}}
	return app
}

func TestCommands(t *testing.T) {
	app := testApp(t)
	ctx := context.Background()
	list := func() string {
		t.Helper()
		var b bytes.Buffer
		if err := List(ctx, app, ListOptions{Out: &b}); err != nil {
			t.Fatal(err)
		}
		return b.String()
	}
	if s := list(); !strings.Contains(s, "demo's models, for this machine's NPU (intel)") || !strings.Contains(s, "missing") || !strings.Contains(s, "1.6 GB to download") ||
		!strings.Contains(s, "hwnpu counts on about 3 GB for models on a machine of 8 GB") ||
		!strings.Contains(s, "Next:\n  demo models download   download and convert the models") || strings.Contains(s, "model-name") || strings.Contains(s, "models list") {
		t.Errorf("the list before anything:\n%s", s)
	}
	// an app's own question that says no: nothing is downloaded, and it saw the sizes
	var need ai.Need
	no := func(p *ai.Plan) error { need = p.Need(); return ErrDeclined }
	if err := Download(ctx, app, PrepareOptions{Confirm: no, Out: io.Discard, Log: io.Discard}); !errors.Is(err, ErrDeclined) {
		t.Fatalf("download declined: %v", err)
	}
	if len(need.Models) != 1 || need.Models[0] != "whisper-large-v3-turbo" || need.DownloadBytes <= 0 || need.FreeBytes != need.DownloadBytes+need.DiskBytes {
		t.Errorf("the need asked about: %+v", need)
	}
	if p, err := app.Plan(ctx); err != nil || p.Ready() {
		t.Fatalf("after a declined download: %v, ready %v", err, p != nil && p.Ready())
	}
	var out, log bytes.Buffer
	if err := Download(ctx, app, PrepareOptions{Quiet: true, Out: &out, Log: &log}); err != nil {
		t.Fatalf("download: %v", err)
	}
	// off a terminal the sizes are shown, not asked about
	if !strings.Contains(log.String(), "Not here yet:\n  whisper-large-v3-turbo  about 1.6 GB to download") || strings.Contains(log.String(), "[y/N]") {
		t.Errorf("the sizes before the download:\n%s", log.String())
	}
	if !strings.Contains(log.String(), "transcribe (whisper-large-v3-turbo): downloading\n") || !strings.Contains(out.String(), "prepared, not compiled") {
		t.Errorf("download wrote:\n%s\n%s", log.String(), out.String())
	}
	if s := list(); !strings.Contains(s, "prepared, not compiled") || !strings.Contains(s, "All here, not compiled") {
		t.Errorf("the list after the download:\n%s", s)
	}
	if err := Prepare(ctx, app, PrepareOptions{Quiet: true, Out: io.Discard, Log: io.Discard}); err != nil {
		t.Fatalf("prepare: %v", err)
	}
	if s := list(); !strings.Contains(s, "whisper-large-v3-turbo  compiled") || !strings.Contains(s, "All here and compiled") {
		t.Errorf("the list after prepare:\n%s", s)
	}
	var j bytes.Buffer
	if err := List(ctx, app, ListOptions{JSON: true, Out: &j}); err != nil || !strings.Contains(j.String(), `"usable_gb": 3`) || !strings.Contains(j.String(), `"compiled": true`) {
		t.Errorf("the list as JSON: %v\n%s", err, j.String())
	}
}

// TestRun: an app that parses its command line itself hands its arguments over.
func TestRun(t *testing.T) {
	app := testApp(t)
	ctx := context.Background()
	for _, args := range [][]string{nil, {"interpret", "talk.wav"}, {"--mic"}} {
		if handled, err := Run(ctx, app, args); handled || err != nil {
			t.Errorf("%q is the app's own: handled %v, %v", args, handled, err)
		}
	}
	for _, args := range [][]string{{"models"}, {"models", "list", "--json"}, {"models", "download", "-q"}, {"models", "compile", "-q"}, {"models", "--json"}} {
		if handled, err := Run(ctx, app, args); !handled || err != nil {
			t.Errorf("%q: handled %v, %v", args, handled, err)
		}
	}
	if p, err := app.Plan(ctx); err != nil || !p.Compiled() {
		t.Errorf("after \"models compile\": %v, compiled %v", err, p != nil && p.Compiled())
	}
	if handled, err := Run(ctx, app, []string{"models", "remove"}); !handled || err == nil {
		t.Errorf("an unknown command of models: handled %v, %v", handled, err)
	}
	if handled, err := Run(ctx, app, []string{"models", "list", "--no-such-flag"}); !handled || err == nil {
		t.Errorf("an unknown flag: handled %v, %v", handled, err)
	}
	if !strings.Contains(Usage, "models prepare") || !strings.Contains(Usage, "status") {
		t.Errorf("the usage:\n%s", Usage)
	}
}

func TestNetworkLines(t *testing.T) {
	nodes := []flow.NodeInfo{
		{Name: "mic", To: []flow.EdgeInfo{{To: "vad"}}},
		{Name: "vad", To: []flow.EdgeInfo{{To: "transcribe"}}},
		{Name: "transcribe", To: []flow.EdgeInfo{{To: "captions"}, {To: "translate"}}},
		{Name: "captions"},
		{Name: "translate", To: []flow.EdgeInfo{{To: "speech", Policy: "keep 4"}}},
		{Name: "speech", To: []flow.EdgeInfo{{To: "out"}}},
		{Name: "out"},
	}
	want := []string{"mic → vad → transcribe → captions, translate", "translate → speech (keep 4) → out"}
	if got := network(nodes); strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("the network as lines:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if got := network(nil); len(got) != 0 {
		t.Errorf("no network gave %q", got)
	}
}

// TestStateParts: the list tells a model whose parts are all here from one to download, and
// counts the programs its first load compiles.
func TestStateParts(t *testing.T) {
	here := ai.Item{Parts: []ai.Part{{Name: "a.aimodel", Bytes: 10, Here: true, Compile: true}, {Name: "b.aimodel", Bytes: 20, Here: true, Compile: true}, {Name: "other files", Bytes: 5, Here: true}}}
	if s := state(here, "coreai"); s != "downloaded, not prepared" {
		t.Errorf("parts here: %q", s)
	}
	if c := compiles(here, "coreai"); c != "2 programs" {
		t.Errorf("compiles %q", c)
	}
	away := ai.Item{Parts: []ai.Part{{Name: "a.aimodel", Bytes: 10, Compile: true}}}
	if s := state(away, "coreai"); s != "missing" {
		t.Errorf("a part to download: %q", s)
	}
	built := ai.Item{Parts: []ai.Part{{Name: "model.safetensors", Bytes: 10, Here: true, Input: true}}}
	if s := state(built, "coreai"); s != "downloaded, not prepared" {
		t.Errorf("the checkpoint here: %q", s)
	}
	if s := state(ai.Item{}, "coreai"); s != "missing" {
		t.Errorf("no parts known: %q", s)
	}
	if s := state(ai.Item{Ready: true}, "coreai"); s != "prepared, not compiled" {
		t.Errorf("prepared: %q", s)
	}
	if c := compiles(ai.Item{Ready: true, Compiled: true, Parts: here.Parts}, "coreai"); c != "-" {
		t.Errorf("compiled: %q", c)
	}
	// a program compiled here before (Core AI's cache holds it) is not to compile
	half := ai.Item{Ready: true, Parts: []ai.Part{{Name: "a.aimodel", Here: true, Compile: true, Compiled: true}, {Name: "b.aimodel", Here: true, Compile: true}}}
	if c := compiles(half, "coreai"); !strings.HasPrefix(c, "1 of 2 programs") {
		t.Errorf("half compiled: %q", c)
	}
	half.Parts = half.Parts[:1]
	if c := compiles(half, "coreai"); c != "-" {
		t.Errorf("all compiled: %q", c)
	}
}

// TestStateUnknownSize: a part to download whose size is not known is still to download.
func TestStateUnknownSize(t *testing.T) {
	it := ai.Item{Parts: []ai.Part{{Name: "transformer/config.json", Input: true}}}
	if s := state(it, "coreai"); s != "missing" {
		t.Errorf("a file of unknown size, not here: %q", s)
	}
}
