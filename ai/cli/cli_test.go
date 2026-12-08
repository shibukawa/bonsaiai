package cli

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/flow"
	"github.com/shibukawa/bonsaiai/internal/aiensure"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/modelstore"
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
	// the download's size as the plan has it (models.yaml's bytes), not a number written here
	before, err := app.Plan(ctx)
	if err != nil || before.DownloadBytes() <= 0 {
		t.Fatalf("the plan before anything: %v", err)
	}
	down := size(before.DownloadBytes())
	if s := list(); !strings.Contains(s, "demo's models, for this machine's NPU (intel)") || !strings.Contains(s, "missing") || !strings.Contains(s, down+" to download") ||
		!strings.Contains(s, "bonsaiai counts on about 3 GB for models on a machine of 8 GB") ||
		!strings.Contains(s, "Next:\n  demo models download   download and convert the models") || strings.Contains(s, "model-name") || strings.Contains(s, "models list") {
		t.Errorf("the list before anything:\n%s", s)
	}
	// an app's own question that says no: nothing is downloaded, and it saw the sizes
	var need ai.Need
	no := func(p *ai.Plan) error { need = p.Need(); return ErrDeclined }
	if err := Download(ctx, app, PrepareOptions{Confirm: no, Out: io.Discard, Log: io.Discard}); !errors.Is(err, ErrDeclined) {
		t.Fatalf("download declined: %v", err)
	}
	if len(need.Models) != 1 || need.Models[0] != "cohere-transcribe-2.0-nano" || need.DownloadBytes <= 0 || need.FreeBytes != max(need.DownloadBytes, need.DiskBytes) {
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
	if !strings.Contains(log.String(), "Not here yet:\n  cohere-transcribe-2.0-nano  about "+down+" to download") || strings.Contains(log.String(), "[y/N]") {
		t.Errorf("the sizes before the download:\n%s", log.String())
	}
	if !strings.Contains(log.String(), "transcribe (cohere-transcribe-2.0-nano): downloading\n") || !strings.Contains(out.String(), "prepared, not compiled") {
		t.Errorf("download wrote:\n%s\n%s", log.String(), out.String())
	}
	if s := list(); !strings.Contains(s, "prepared, not compiled") || !strings.Contains(s, "All here, not compiled") {
		t.Errorf("the list after the download:\n%s", s)
	}
	if err := Prepare(ctx, app, PrepareOptions{Quiet: true, Out: io.Discard, Log: io.Discard}); err != nil {
		t.Fatalf("prepare: %v", err)
	}
	if s := list(); !strings.Contains(s, "cohere-transcribe-2.0-nano  compiled") || !strings.Contains(s, "All here and compiled") {
		t.Errorf("the list after prepare:\n%s", s)
	}
	var j bytes.Buffer
	if err := List(ctx, app, ListOptions{JSON: true, Out: &j}); err != nil || !strings.Contains(j.String(), `"usable_gb": 3`) || !strings.Contains(j.String(), `"compiled": true`) {
		t.Errorf("the list as JSON: %v\n%s", err, j.String())
	}
}

// TestEnsureOwn: on a machine that is no builder, a command's Ensure does not prepare a model of
// the definitions (a NotPreparedError names what "models prepare" takes), and makes a model the
// flags made ready from what is here alone: no source reached, nothing converted.
func TestEnsureOwn(t *testing.T) {
	app := testApp(t)
	ctx := context.Background()
	var np *aiensure.NotPreparedError
	if err := Ensure(ctx, app, PrepareOptions{Log: io.Discard}); !errors.As(err, &np) || np.Err != nil ||
		!slices.Equal(np.Models, []string{"cohere-transcribe-2.0-nano"}) || !slices.Equal(np.Prepare, []string{"cohere-transcribe-2.0-nano"}) {
		t.Fatalf("a model of the definitions that is not here: %v (%+v)", err, np)
	}

	var prepared, asked int
	var local, missing bool
	role := &airole.Role{Name: "transcribe", Kinds: []chat.Kind{chat.KindTranscribe},
		// the plan's parts: Ensure plans from what is here (PlanHere), no source asked
		Parts: func(e airole.PrepareEnv) ([]airole.Part, error) {
			if !shared.Offline(e.Ctx) {
				asked++
			}
			return nil, nil
		},
		Prepare: func(e airole.PrepareEnv) (f airole.Files, err error) {
			if airole.Prefetch(e.Ctx) {
				return f, nil
			}
			prepared++
			local = shared.Offline(e.Ctx) && shared.FetchOnly(e.Ctx) && shared.NoCheckpoint(e.Ctx)
			p := filepath.Join(e.Dir, "program.xml")
			if missing {
				// what a role does for a program that is neither here nor converted now
				return f, llm.MayConvert(e.Ctx, p)
			}
			if err := os.MkdirAll(e.Dir, 0o755); err != nil {
				return f, err
			}
			f.Set("program", p)
			return f, os.WriteFile(p, nil, 0o644)
		},
		Load: func(context.Context, airole.Files, airole.LoadEnv) (io.Closer, error) { return fakeModel{}, nil }}
	d := ai.Definition{Extends: "whisper-large-v3-turbo", Settings: map[string]string{"threads": "2"}}
	own := ai.NewApp("demo", ai.Define[fakeModel](role, d.ID()))
	own.Store = app.Store
	own.Store.Definitions = []ai.Definition{d}

	// what is here does not make it: the error says what is missing and what prepares it
	missing = true
	np = nil
	err := Ensure(ctx, own, PrepareOptions{Log: io.Discard})
	var nh *ai.NotHereError
	if !errors.As(err, &np) || !errors.As(err, &nh) || !slices.Equal(np.Models, []string{d.ID()}) || !slices.Equal(np.Prepare, []string{"whisper-large-v3-turbo"}) {
		t.Fatalf("a model of the flags that what is here does not make: %v (%+v)", err, np)
	}
	if want := "program.xml is not here (bonsaiai models prepare whisper-large-v3-turbo prepares what it is made of)"; !strings.HasSuffix(err.Error(), want) || !local {
		t.Errorf("its error: %v (prepared with no source: %v), want it to end %q", err, local, want)
	}

	// what is here makes it: prepared, with no source reached
	missing, local, prepared = false, false, 0
	if err := Ensure(ctx, own, PrepareOptions{Log: io.Discard}); err != nil || prepared != 1 || !local {
		t.Fatalf("a model of the flags: %v, prepared %d times (with no source: %v)", err, prepared, local)
	}
	if p, err := own.PlanHere(ctx); err != nil || !p.Ready() {
		t.Errorf("after it: %v, ready %v", err, p != nil && p.Ready())
	}
	if err := Ensure(ctx, own, PrepareOptions{Log: io.Discard}); err != nil || prepared != 1 {
		t.Errorf("again: %v, prepared %d times", err, prepared)
	}
	if asked != 0 {
		t.Errorf("the plans of Ensure asked the sources for the parts %d times", asked)
	}
	// Plan ("models prepare", a list) asks the sources, for what a download takes
	if p, err := own.Plan(ctx); err != nil || !p.Ready() || asked == 0 {
		t.Errorf("Plan: %v, the sources asked for the parts %d times", err, asked)
	}

	// a model of an export the definitions pin by name: "models prepare" takes the export's name
	x := ai.PinnedExport("whisper-large-v3-turbo", "whisper-x.amd-npu2")
	named := ai.NewApp("demo", ai.Define[fakeModel](role, x.ID()))
	named.Store = app.Store
	named.Store.Definitions = []ai.Definition{x}
	missing, np = true, nil
	if err := Ensure(ctx, named, PrepareOptions{Log: io.Discard}); !errors.As(err, &np) || !slices.Equal(np.Prepare, []string{"whisper-x.amd-npu2"}) ||
		!strings.HasSuffix(err.Error(), "(bonsaiai models prepare whisper-x.amd-npu2 prepares what it is made of)") {
		t.Errorf("a model of a pinned export that is not here: %v (%+v)", err, np)
	}
	missing = false

	// a model of files of the user's own: nothing of the definitions prepares it
	e := &aiensure.NotPreparedError{App: "demo", Models: []string{"depth+1234abcd"}, Err: errors.New("x is not an export")}
	if got, want := e.Error(), "demo: depth+1234abcd (a model the flags make) is not prepared on this machine, and what is here does not make it ready: x is not an export"; got != want {
		t.Errorf("the error of a model of the user's files:\n%s\nwant\n%s", got, want)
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
