// Package aihost is bonsaiaid's side of the ai package (docs/design/bonsaiaid.md): it serves the
// sessions an app opens with bonsaiaid's engine (ai.Host over internal/airpc) and runs the app's
// plan, its preparing and compiling, and its models in the engine's process, so that Apple's
// compiler keeps one cache (coreai-cache/<OS>/bonsaiaid/) for every program.
//
// It imports the packages of models, whose roles (airole.Register) the apps' uses name; the
// engine's package (internal/daemon/engine) does not, and cmd/bonsaiaid joins the two (engine.Engine.AI).
package aihost

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/airpc"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
	"github.com/shibukawa/bonsaiai/internal/daemon"
	"github.com/shibukawa/bonsaiai/internal/npustatus"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/modelstore"

	// the packages of models, for their roles
	_ "github.com/shibukawa/bonsaiai/ai/imagegen"
	_ "github.com/shibukawa/bonsaiai/ai/sound"
	_ "github.com/shibukawa/bonsaiai/ai/speech"
	_ "github.com/shibukawa/bonsaiai/ai/text"
	_ "github.com/shibukawa/bonsaiai/ai/vision"
)

// Handler serves the sessions of the ai package (daemon.AIPath, upgraded to daemon.AIProtocol),
// logging what they do to log.
func Handler(log io.Writer) http.Handler { return Options{Log: log}.Handler() }

// Options are what the sessions are served with.
type Options struct {
	// Log receives what the sessions do (nil: nowhere).
	Log io.Writer
	// Held are the directories of the models the engine holds outside the ai package (its chat
	// models, engine.Engine.HeldDirs), which the cache's commands leave too; nil for none.
	Held func() []string
}

// Handler serves the sessions of the ai package (daemon.AIPath, upgraded to daemon.AIProtocol).
func (o Options) Handler() http.Handler {
	return airpc.Handler(daemon.AIProtocol, func(s *airpc.Session) any {
		client := daemon.ClientOf(s.Header())
		if client == "" {
			client = "a client" // one from before it said who it is
		}
		h := &Host{s: s, log: o.Log, held: o.Held, client: client, handles: map[string]uint64{}}
		s.OnClose(h.closed)
		return h
	})
}

// Held are the models the sessions' Runtimes hold, one copy each, for the engine's status.
func Held() []daemon.HeldModel {
	var out []daemon.HeldModel
	for _, m := range ai.Held() {
		out = append(out, daemon.HeldModel{Role: m.Role, Model: m.Model, Uses: m.Uses})
	}
	return out
}

// loading keeps the loads and the runs of every session one at a time, as the engine's chat
// models load: the NPU's compiler and its memory take one model after another. It knows who
// holds it (the client's program and process, daemon.ClientHeader, and what it does): a client
// that waits is told so on its own output, and bonsaiaid's status shows it (Busy).
var loading syncx.Turn

// Busy is who holds the turn of the loads now and what for ("" when no one does), for the
// engine's status.
func Busy() string {
	if b, ok := loading.Holder(); ok {
		return b.String()
	}
	return ""
}

// lock takes the turn of the loads for the session's client doing what; w (nil: the client's log
// of its Runtime, else none) is told who it waits for.
func (h *Host) lock(ctx context.Context, what string, w io.Writer) (func(), error) {
	if w == nil {
		h.mu.Lock()
		w = h.openLog
		h.mu.Unlock()
	}
	unlock, err := loading.Lock(ctx, h.client, what, func(b syncx.Holder) {
		h.logf("%s waits: %s", h.client, b)
		if w != nil {
			syncx.Tell(w, "bonsaiaid")(b)
		}
	})
	if err != nil {
		return nil, err
	}
	return unlock, nil
}

func init() {
	// bonsaiaid tells its clients the settings its roles take (daemon.Hello.Roles)
	daemon.RoleSettings = airole.Capabilities
}

// Host is a session's ai.Host: a client's app, planned and run, and one Runtime of it.
type Host struct {
	s      *airpc.Session
	log    io.Writer
	held   func() []string
	client string // who the client is (daemon.ClientHeader): "bonsaiai-image (pid 92875)"

	mu      sync.Mutex
	app     string
	rt      *ai.Runtime
	openLog io.Writer         // the client's log of its Runtime (Open)
	handles map[string]uint64 // the models' objects of the session, by their uses' keys
}

var (
	_ ai.Host       = (*Host)(nil)
	_ cachecmd.Host = (*Host)(nil)
)

func (h *Host) logf(format string, args ...any) {
	if h.log != nil {
		fmt.Fprintf(h.log, "bonsaiaid engine: "+format+"\n", args...)
	}
}

// Plan plans the app for this machine (App.Plan).
func (h *Host) Plan(ctx context.Context, spec ai.AppSpec) (ai.PlanSpec, error) {
	app, err := ai.AppFromSpec(spec)
	if err != nil {
		return ai.PlanSpec{}, err
	}
	plan := app.Plan
	if spec.Here {
		plan = app.PlanHere
	}
	p, err := plan(ctx)
	if err != nil {
		return ai.PlanSpec{}, err
	}
	return p.Spec(), nil
}

// Run plans the app and makes its uses ready (Plan.Run), its stages told to fn and the models'
// logs written to log; it returns the uses as they are after it.
func (h *Host) Run(ctx context.Context, spec ai.AppSpec, o ai.RunSpec, log func([]byte), fn func(ai.Progress)) ([]ai.Item, error) {
	app, err := ai.AppFromSpec(spec)
	if err != nil {
		return nil, err
	}
	what := "preparing " + spec.Name + "'s models"
	if names := useNames(spec); names != "" {
		what = "preparing " + names + " (" + spec.Name + ")"
	}
	unlock, err := h.lock(ctx, what, writer(log, false))
	if err != nil {
		return nil, err
	}
	defer unlock()
	// the client's, as the Runtime's calls are (Open): what a load of the preparing waits for
	// (another process's Neural Engine, llm's lock) is said on its log
	ctx = syncx.WithCaller(ctx, syncx.Caller{Who: h.client, Log: writer(log, false)})
	plan := app.Plan
	if o.Local {
		plan = app.PlanHere // from what is here: no source asked for its parts either
	}
	p, err := plan(ctx)
	if err != nil {
		return nil, err
	}
	p.NoCompile, p.AcceptLicenses, p.AllowOffNPU, p.Local = o.NoCompile, o.AcceptLicenses, o.AllowOffNPU, o.Local
	if !p.Compiled() {
		h.logf("preparing %s's models", spec.Name)
	}
	err = p.RunTo(ctx, writer(log, o.Live), fn)
	return p.Items, err
}

// Open opens the app's Runtime of the session (App.Open). Its log and its loading's function
// stay the client's for the session.
func (h *Host) Open(ctx context.Context, spec ai.AppSpec, o ai.OpenSpec, log func([]byte), loading func(ai.Progress)) (string, error) {
	app, err := ai.AppFromSpec(spec)
	if err != nil {
		return "", err
	}
	var opts []ai.Option
	if o.Compile {
		opts = append(opts, ai.CompileOnLoad())
	}
	if o.AllowOffNPU {
		opts = append(opts, ai.AllowOffNPU())
	}
	for role, set := range o.Settings {
		opts = append(opts, ai.LoadSettings(role, set))
	}
	if log != nil {
		opts = append(opts, ai.WithLog(writer(log, o.Live)))
	}
	if loading != nil {
		opts = append(opts, ai.WithLoading(loading))
	}
	rt, err := app.Open(ctx, opts...)
	if err != nil {
		return "", err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.rt != nil {
		rt.Close()
		return "", errors.New("aihost: a session opens one Runtime")
	}
	h.rt, h.app, h.openLog = rt, spec.Name, writer(log, false)
	// every call of the session's models from now on is a run's: on a machine that is no
	// builder it reaches no source (a size first used, a program first compiled included)
	h.s.WithContext(ai.RunContext)
	// and is the client's: a model whose one copy another client is using says so on this
	// client's log while the call waits (syncx.Turn.LockFor), rather than nothing at all
	h.s.WithContext(func(ctx context.Context) context.Context {
		return syncx.WithCaller(ctx, syncx.Caller{Who: h.client, Log: h.openLog})
	})
	return rt.Target(), nil
}

// Catalog is ai.Store.Catalog of the store a client sent, in bonsaiaid's definitions.
func (h *Host) Catalog(ctx context.Context, st ai.StoreSpec) (ai.CatalogSpec, error) {
	return ai.HostCatalog(st)
}

// Find is ai.Catalog.Find of the store a client sent, for the role named role.
func (h *Host) Find(ctx context.Context, st ai.StoreSpec, name, role string) (ai.ModelInfo, error) {
	return ai.HostFind(st, name, role)
}

func (h *Host) runtime() (*ai.Runtime, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.rt == nil {
		return nil, errors.New("aihost: the session has no Runtime (Open)")
	}
	return h.rt, nil
}

// Get loads the use of key (Use.Get) and returns the session's object of its model.
func (h *Host) Get(ctx context.Context, key string) (ai.GotSpec, error) {
	rt, err := h.runtime()
	if err != nil {
		return ai.GotSpec{}, err
	}
	// the load goes on until it ends or the client cancels it, not only for the call: a model
	// may keep the context it was loaded with
	lctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	stop := context.AfterFunc(ctx, cancel)
	unlock, err := h.lock(ctx, "loading "+key+" ("+h.appName()+")", nil)
	if err != nil {
		stop()
		cancel()
		return ai.GotSpec{}, err
	}
	m, info, err := rt.GetKey(lctx, key)
	unlock()
	if !stop() && err != nil {
		cancel()
	}
	if err != nil {
		return ai.GotSpec{}, err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	// the others of its group of InTurns were released by the load
	held := map[string]bool{}
	for _, k := range rt.LoadedKeys() {
		held[k] = true
	}
	for k, id := range h.handles {
		if !held[k] {
			h.s.Forget(id)
			delete(h.handles, k)
		}
	}
	id, ok := h.handles[key]
	if !ok {
		id = h.s.Register(m)
		h.handles[key] = id
		uses := 1
		for _, m := range ai.Held() {
			if m.Role == info.Role && m.Model == info.Model {
				uses = m.Uses
			}
		}
		if uses > 1 {
			h.logf("%s: %s for %s, the copy %d Runtimes hold (loaded once)", key, info.Model, h.app, uses)
		} else {
			h.logf("%s: holds %s (%s) for %s", key, info.Model, info.Took.Round(1e6), h.app)
		}
	}
	return ai.GotSpec{Handle: id, Loaded: info}, nil
}

// Release unloads the use of key (Use.Release).
func (h *Host) Release(ctx context.Context, key string) error {
	rt, err := h.runtime()
	if err != nil {
		return err
	}
	h.mu.Lock()
	if id, ok := h.handles[key]; ok {
		h.s.Forget(id)
		delete(h.handles, key)
	}
	h.mu.Unlock()
	return rt.ReleaseKey(key)
}

// CloseRuntime unloads the session's models (Runtime.Close).
func (h *Host) CloseRuntime(ctx context.Context) error {
	h.mu.Lock()
	rt := h.rt
	h.rt = nil
	for k, id := range h.handles {
		h.s.Forget(id)
		delete(h.handles, k)
	}
	h.mu.Unlock()
	if rt == nil {
		return nil
	}
	return rt.Close()
}

// closed unloads the models of a session that ended (the client exited or closed its Runtime).
func (h *Host) closed() {
	if err := h.CloseRuntime(context.Background()); err != nil {
		h.logf("closing %s's models: %v", h.app, err)
	}
}

// writer is the client's log as a writer: Terminal says whether it redraws its bars
// (console.Live), nil for none.
func writer(fn func([]byte), live bool) io.Writer {
	if fn == nil {
		return nil
	}
	return &clientLog{fn: fn, live: live}
}

type clientLog struct {
	fn   func([]byte)
	live bool
}

func (c *clientLog) Write(p []byte) (int, error) {
	c.fn(append([]byte(nil), p...))
	return len(p), nil
}

func (c *clientLog) Terminal() bool { return c.live }

// Machine runs a command of the cache or of the memory (bonsaiai cache, bonsaiai memory) in the engine,
// with the engine's settings, its output and its question at the client: what the engine's
// models are loaded from stays (Env.InUse), and what removes waits for the loads going on and
// keeps the next from starting until it is done.
func (h *Host) Machine(ctx context.Context, r cachecmd.Request, out, errOut func([]byte), ask func(string) bool) error {
	e := &cachecmd.Env{Ctx: ctx, Out: writer(out, false), Err: writer(errOut, false), Ask: ask, InUse: h.inUse}
	if r.Command != "info" && r.Command != "ls" {
		unlock, err := h.lock(ctx, "running bonsaiai "+r.Command, e.Err)
		if err != nil {
			return err
		}
		defer unlock()
		h.logf("bonsaiai %s for %s", r.Command, h.client)
		// the models kept after their last client (ai.Linger) are let go of: unloaded, so that
		// their files can go
		ai.EvictLingering()
	}
	return r.Exec(e)
}

// CacheState is the engine's cache, for bonsaiai status.
func (h *Host) CacheState(ctx context.Context, scan bool) (cachecmd.State, error) {
	s, err := modelstore.Open(modelstore.Options{Log: io.Discard})
	if err != nil {
		return cachecmd.State{}, err
	}
	var held []string
	for _, m := range ai.Held() {
		held = append(held, m.Model)
	}
	return cachecmd.LocalState(s, npustatus.View{Store: s}.LayerNames(), scan, held), nil
}

// inUse says which model the engine holds loaded from a unit's files, "" for none.
func (h *Host) inUse(x modelstore.Unit) string {
	return Options{Held: h.held}.why(append([]string{x.Path}, x.Paths...))
}

// UnitInUse reports whether the engine holds a model loaded from the files of the unit of
// folder unit (cache.SetInUse: what the cache does not remove, by a command or to make room).
func (o Options) UnitInUse(unit string) bool { return o.why([]string{unit}) != "" }

// why says which model the engine holds loaded from the files under paths (a unit's), "" for
// none.
func (o Options) why(paths []string) string {
	under := func(p string) bool {
		for _, q := range paths {
			if q != "" && (p == q || strings.HasPrefix(p, q+string(filepath.Separator)) || strings.HasPrefix(q, p+string(filepath.Separator))) {
				return true
			}
		}
		return false
	}
	for _, m := range ai.Held() {
		for _, p := range m.Paths {
			if under(p) {
				return fmt.Sprintf("bonsaiaid holds %s loaded, for %d %s", m.Model, m.Uses, plural(m.Uses, "client"))
			}
		}
	}
	if o.Held != nil {
		for _, d := range o.Held() {
			if under(d) {
				return "bonsaiaid holds the chat model of " + filepath.Base(d) + " loaded"
			}
		}
	}
	return ""
}

func plural(n int, s string) string {
	if n == 1 {
		return s
	}
	return s + "s"
}

// useNames are the names of the app's uses, for what a turn of the loads is for.
func useNames(spec ai.AppSpec) string {
	var names []string
	for _, u := range spec.Uses {
		if u.Name != "" && !slices.Contains(names, u.Name) {
			names = append(names, u.Name)
		}
	}
	return strings.Join(names, " ")
}

// appName is the session's app's name.
func (h *Host) appName() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.app
}
