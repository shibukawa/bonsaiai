// Package webui is bonsaiaid's web page (docs/design/bonsaiaid-web.md): what bonsaiaid holds and does,
// the models of its definitions, which are here and what they take on the disk, and the models'
// preparing, downloading and removal, with their progress.
//
// The supervisor serves it (daemon.Supervisor.Web, on the loopback with a token) and it is a
// client of the supervisor's own socket, as bonsaiai's commands are: the models are listed,
// prepared and removed by bonsaiaid's engine through the ai package and the cache's commands, so
// that they take their turns with every other client's and the supervisor never touches the NPU.
package webui

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
	"github.com/shibukawa/bonsaiai/internal/daemon"
)

//go:embed assets
var assets embed.FS

// AppName is the app the page prepares the models as: bonsaiai's, as bonsaiai models prepare does.
const AppName = "bonsaiai"

// Handler is the web page's handler for the supervisor host is (daemon.Supervisor.Web).
func Handler(host daemon.WebHost) http.Handler {
	// the ai package and the cache's commands find bonsaiaid by the socket's variable: this
	// supervisor's, wherever it listens (a worktree's, on a socket of its own)
	os.Setenv(daemon.SocketEnv, host.Socket())
	s := &server{host: host, jobs: newJobs()}
	files, _ := fs.Sub(assets, "assets")
	mux := http.NewServeMux()
	mux.Handle("GET /", http.FileServerFS(files))
	mux.HandleFunc("GET /api/hello", s.hello)
	mux.HandleFunc("GET /api/status", s.status)
	mux.HandleFunc("GET /api/models", s.models)
	mux.HandleFunc("GET /api/cache", s.cache)
	mux.HandleFunc("POST /api/plan", s.plan)
	mux.HandleFunc("GET /api/jobs", s.listJobs)
	mux.HandleFunc("POST /api/jobs", s.startJob)
	mux.HandleFunc("POST /api/jobs/{id}/cancel", s.cancelJob)
	mux.HandleFunc("POST /api/remove", s.remove)
	mux.HandleFunc("GET /api/log", s.log)
	mux.HandleFunc("GET /api/events", s.events)
	return mux
}

type server struct {
	host daemon.WebHost
	jobs *jobs
}

func (s *server) client() *daemon.Client { return daemon.NewClient(s.host.Socket()) }

func (s *server) hello(w http.ResponseWriter, r *http.Request) {
	daemon.WriteJSON(w, http.StatusOK, s.host.Hello())
}

func (s *server) status(w http.ResponseWriter, r *http.Request) {
	st, err := s.client().Status(r.Context())
	if err != nil {
		daemon.WriteError(w, http.StatusBadGateway, err.Error())
		return
	}
	daemon.WriteJSON(w, http.StatusOK, st)
}

// Model is a model of the definitions as the page lists it: the catalog's, with what the cache
// holds of it and whether bonsaiaid holds it loaded.
type Model struct {
	ai.ModelInfo
	// Uses are the uses of the definitions that pick it on this machine.
	Uses []string `json:"uses,omitempty"`
	// DiskBytes is what the cache holds of it now (its files, programs and exports); Units their
	// number.
	DiskBytes int64 `json:"disk_bytes"`
	Units     int   `json:"units"`
	// Loaded says that bonsaiaid holds it loaded (it is not removed while it is).
	Loaded bool `json:"loaded,omitempty"`
}

// Models is GET /api/models.
type Models struct {
	Models []Model      `json:"models"`
	Uses   []ai.UseInfo `json:"uses"`
	Files  []string     `json:"files,omitempty"`
	Cache  CacheSummary `json:"cache"`
}

// CacheSummary is the cache as the page shows it.
type CacheSummary struct {
	Root       string           `json:"root"`
	Layers     []string         `json:"layers,omitempty"`
	FreeBytes  int64            `json:"free_bytes"`
	TotalBytes int64            `json:"total_bytes"`
	UsedBytes  int64            `json:"used_bytes"`
	ByKind     map[string]int64 `json:"by_kind,omitempty"`
	Limits     cache.Limits     `json:"limits"`
	Held       []string         `json:"held,omitempty"`
	Errors     []string         `json:"errors,omitempty"`
}

func summarize(st cachecmd.State) CacheSummary {
	c := CacheSummary{Root: st.Root, Layers: st.Layers, FreeBytes: st.Free, TotalBytes: st.Total,
		UsedBytes: st.Usage.Bytes, ByKind: st.Usage.ByKind(), Limits: st.Limits, Held: st.HeldModels}
	for _, e := range []string{st.DiskErr, st.LimitsErr, st.UsageErr} {
		if e != "" && !slices.Contains(c.Errors, e) {
			c.Errors = append(c.Errors, e)
		}
	}
	return c
}

func (s *server) models(w http.ResponseWriter, r *http.Request) {
	cat, err := ai.NewApp(AppName).Store.Catalog()
	if err != nil {
		daemon.WriteError(w, http.StatusBadGateway, err.Error())
		return
	}
	st, err := cachecmd.RemoteState(r.Context(), true)
	if err != nil {
		daemon.WriteError(w, http.StatusBadGateway, err.Error())
		return
	}
	daemon.WriteJSON(w, http.StatusOK, listModels(cat, st))
}

// listModels joins the catalog and the cache: a unit is of a model by its name (programs,
// exports) or its repository (OWNER/NAME of the checkpoint).
func listModels(cat *ai.Catalog, st cachecmd.State) Models {
	picked := map[string][]string{}
	for _, u := range cat.Uses {
		if u.Model != "" {
			picked[u.Model] = append(picked[u.Model], u.Name)
		}
	}
	type size struct {
		bytes int64
		units int
	}
	byModel := map[string]size{}
	for _, x := range st.Usage.Units {
		if x.Model == "" {
			continue
		}
		k := strings.ToLower(x.Model)
		v := byModel[k]
		v.bytes += x.Bytes
		v.units++
		byModel[k] = v
	}
	held := map[string]bool{}
	for _, m := range st.HeldModels {
		held[strings.ToLower(m)] = true
	}
	out := Models{Uses: cat.Uses, Files: cat.Files, Cache: summarize(st)}
	for _, mi := range cat.Models {
		m := Model{ModelInfo: mi, Uses: picked[mi.Name], Loaded: held[strings.ToLower(mi.Name)]}
		keys := []string{strings.ToLower(mi.Name)}
		if repo, _, _ := strings.Cut(mi.Repo, "@"); repo != "" && !strings.EqualFold(repo, mi.Name) {
			keys = append(keys, strings.ToLower(repo))
		}
		for _, k := range keys {
			m.DiskBytes += byModel[k].bytes
			m.Units += byModel[k].units
		}
		out.Models = append(out.Models, m)
	}
	return out
}

func (s *server) cache(w http.ResponseWriter, r *http.Request) {
	st, err := cachecmd.RemoteState(r.Context(), r.URL.Query().Get("scan") != "")
	if err != nil {
		daemon.WriteError(w, http.StatusBadGateway, err.Error())
		return
	}
	daemon.WriteJSON(w, http.StatusOK, summarize(st))
}

// ModelsRequest names the models of a plan, a job or a removal.
type ModelsRequest struct {
	Models []string `json:"models"`
	// Action is a job's: prepare (download and compile) or download (no NPU).
	Action string `json:"action,omitempty"`
	// AcceptLicenses accepts the licenses that ask for it (the page showed them).
	AcceptLicenses bool `json:"accept_licenses,omitempty"`
}

func readModels(w http.ResponseWriter, r *http.Request) (ModelsRequest, bool) {
	var req ModelsRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		daemon.WriteError(w, http.StatusBadRequest, "webui: "+err.Error())
		return req, false
	}
	req.Models = slices.DeleteFunc(req.Models, func(m string) bool { return strings.TrimSpace(m) == "" })
	if len(req.Models) == 0 {
		daemon.WriteError(w, http.StatusBadRequest, "webui: name the models")
		return req, false
	}
	return req, true
}

// Plan is POST /api/plan: what making the models ready takes.
type Plan struct {
	Items    []ai.Item    `json:"items"`
	Need     ai.Need      `json:"need"`
	Licenses []ai.License `json:"licenses"`
	// Target is the NPU the models are compiled for, "" when there is none here (then a prepare
	// only downloads and converts).
	Target   string  `json:"target"`
	Ready    bool    `json:"ready"`
	Compiled bool    `json:"compiled"`
	MemoryGB float64 `json:"memory_gb"`
	UsableGB float64 `json:"usable_gb"`
	Builder  bool    `json:"builder"`
}

func plan(ctx context.Context, models []string) (*ai.Plan, error) {
	app, err := ai.ModelsApp(ai.NewApp(AppName), models...)
	if err != nil {
		return nil, err
	}
	return app.Plan(ctx)
}

func (s *server) plan(w http.ResponseWriter, r *http.Request) {
	req, ok := readModels(w, r)
	if !ok {
		return
	}
	p, err := plan(r.Context(), req.Models)
	if err != nil {
		daemon.WriteError(w, http.StatusBadRequest, err.Error())
		return
	}
	daemon.WriteJSON(w, http.StatusOK, Plan{Items: p.Items, Need: p.Need(), Licenses: p.Licenses(), Target: p.Target(),
		Ready: p.Ready(), Compiled: p.Compiled(), MemoryGB: p.MemoryGB(), UsableGB: p.UsableGB(), Builder: p.Builder()})
}

func (s *server) listJobs(w http.ResponseWriter, r *http.Request) {
	daemon.WriteJSON(w, http.StatusOK, s.jobs.list())
}

func (s *server) startJob(w http.ResponseWriter, r *http.Request) {
	req, ok := readModels(w, r)
	if !ok {
		return
	}
	switch req.Action {
	case "":
		req.Action = "prepare"
	case "prepare", "download":
	default:
		daemon.WriteError(w, http.StatusBadRequest, fmt.Sprintf("webui: no action %q (prepare, download)", req.Action))
		return
	}
	j := s.jobs.start(req, s.host.Watch, runJob)
	daemon.WriteJSON(w, http.StatusAccepted, j)
}

// runJob makes the models ready as bonsaiai models prepare (or download) does, told to j as it goes.
func runJob(ctx context.Context, req ModelsRequest, j *job) error {
	p, err := plan(ctx, req.Models)
	if err != nil {
		return err
	}
	p.Quiet = true
	p.NoCompile = req.Action == "download"
	p.AcceptLicenses = req.AcceptLicenses
	if !p.NoCompile && p.Target() == "" {
		j.logf("no NPU that runs the models was found here: downloading and converting only")
	}
	j.planned(p.Items)
	err = p.Run(ctx, j.progress)
	var le *ai.LicenseError
	if errors.As(err, &le) {
		return fmt.Errorf("%s's license (%s, %s) asks to be accepted first: %w", le.License.Model, le.License.ID, le.License.URL, err)
	}
	return err
}

func (s *server) cancelJob(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.Atoi(r.PathValue("id"))
	if err != nil || !s.jobs.cancel(id) {
		daemon.WriteError(w, http.StatusNotFound, "webui: no such job going on")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// Removed is POST /api/remove's answer: bonsaiai cache clear's output.
type Removed struct {
	Output string `json:"output"`
	Error  string `json:"error,omitempty"`
}

func (s *server) remove(w http.ResponseWriter, r *http.Request) {
	req, ok := readModels(w, r)
	if !ok {
		return
	}
	var out strings.Builder
	// the page asked the user first: bonsaiai cache clear -y, which keeps what bonsaiaid holds loaded
	err := cachecmd.RunWith(r.Context(), cachecmd.Request{Command: "clear", Clear: cachecmd.ClearCmd{Patterns: req.Models, Yes: true}}, &out, &out, nil)
	res := Removed{Output: out.String()}
	if err != nil {
		res.Error = err.Error()
	}
	daemon.WriteJSON(w, http.StatusOK, res)
}

// Log is GET /api/log?since=N.
type Log struct {
	Text string `json:"text"`
	Next int64  `json:"next"`
	// Where is the whole log (a file, or the journal).
	Where string `json:"where"`
}

func (s *server) log(w http.ResponseWriter, r *http.Request) {
	off, _ := strconv.ParseInt(r.URL.Query().Get("since"), 10, 64)
	b, next := s.host.Log(off)
	daemon.WriteJSON(w, http.StatusOK, Log{Text: string(b), Next: next, Where: daemon.LogWhere()})
}

// events is a stream of server-sent events while the page is open: "status" every few seconds
// (bonsaiaid's, which starts no engine), "jobs" when they change, "log" with what was logged. An
// open stream keeps the supervisor from exiting idle (WebHost.Watch), not the engine.
func (s *server) events(w http.ResponseWriter, r *http.Request) {
	rc := http.NewResponseController(w)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	done := s.host.Watch()
	defer done()
	send := func(event string, v any) bool {
		b, err := json.Marshal(v)
		if err != nil {
			return true
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
			return false
		}
		return rc.Flush() == nil
	}
	off, _ := strconv.ParseInt(r.URL.Query().Get("log"), 10, 64)
	sendLog := func() bool {
		b, next := s.host.Log(off)
		if len(b) == 0 && next == off {
			return true
		}
		off = next
		return send("log", Log{Text: string(b), Next: next})
	}
	sendStatus := func() bool {
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		st, err := s.client().Status(ctx)
		if err != nil {
			return send("status", map[string]string{"error": err.Error()})
		}
		return send("status", st)
	}
	version := s.jobs.version()
	if !sendStatus() || !send("jobs", s.jobs.list()) || !sendLog() {
		return
	}
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	statusEvery := 0
	for {
		select {
		case <-r.Context().Done():
			return
		case <-tick.C:
		}
		if v := s.jobs.version(); v != version {
			version = v
			if !send("jobs", s.jobs.list()) {
				return
			}
		}
		if !sendLog() {
			return
		}
		if statusEvery++; statusEvery == 4 {
			statusEvery = 0
			if !sendStatus() {
				return
			}
		}
	}
}
