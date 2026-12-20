package webui

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
)

// Job is a preparing or a downloading the page started, as the page shows it. It goes on in the
// supervisor when the page is closed; the next page shows it.
type Job struct {
	ID     int      `json:"id"`
	Action string   `json:"action"`
	Models []string `json:"models"`
	// State is running, done, failed or canceled.
	State   string    `json:"state"`
	Error   string    `json:"error,omitempty"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	// Uses are the job's uses as they go, in the plan's order.
	Uses []JobUse `json:"uses"`
	// Log is the last of the lines of what is being done.
	Log []string `json:"log,omitempty"`
}

// JobUse is a use of a job: its model and its last progress.
type JobUse struct {
	Use      string   `json:"use"`
	Model    string   `json:"model"`
	Stage    ai.Stage `json:"stage"`
	Fraction float64  `json:"fraction"`
	Detail   string   `json:"detail,omitempty"`
	Bytes    int64    `json:"bytes,omitempty"`
	Total    int64    `json:"total_bytes,omitempty"`
	// Since is when its stage began; Expected how long the stage took here the last time.
	Since    time.Time     `json:"since,omitzero"`
	Expected time.Duration `json:"expected,omitempty"`
}

// jobLines is how many lines of its log a job keeps; keptJobs how many ended jobs are kept.
const (
	jobLines = 200
	keptJobs = 20
)

type job struct {
	mu     sync.Mutex
	j      Job
	cancel context.CancelFunc
	bump   func()
}

func (j *job) snapshot() Job {
	j.mu.Lock()
	defer j.mu.Unlock()
	c := j.j
	c.Models, c.Uses, c.Log = slices.Clone(c.Models), slices.Clone(c.Uses), slices.Clone(c.Log)
	return c
}

func (j *job) update(f func(*Job)) {
	j.mu.Lock()
	f(&j.j)
	j.mu.Unlock()
	j.bump()
}

func (j *job) logf(format string, args ...any) {
	j.update(func(x *Job) { x.Log = appendLine(x.Log, fmt.Sprintf(format, args...)) })
}

func appendLine(log []string, line string) []string {
	for _, l := range strings.Split(strings.TrimRight(line, "\n"), "\n") {
		if l = strings.TrimRight(l, "\r"); l != "" {
			log = append(log, l)
		}
	}
	if over := len(log) - jobLines; over > 0 {
		log = slices.Delete(log, 0, over)
	}
	return log
}

// planned sets the job's uses from its plan's items, before it runs.
func (j *job) planned(items []ai.Item) {
	j.update(func(x *Job) {
		x.Uses = x.Uses[:0]
		for _, it := range items {
			stage := ai.StageQueued
			if it.Ready && it.Compiled {
				stage = ai.StageDone
			}
			x.Uses = append(x.Uses, JobUse{Use: it.Use, Model: it.Model, Stage: stage, Fraction: -1, Total: it.Download})
		}
	})
}

// progress is the plan's Run's function.
func (j *job) progress(p ai.Progress) {
	j.update(func(x *Job) {
		if p.Message != "" {
			x.Log = appendLine(x.Log, p.Message)
		}
		i := slices.IndexFunc(x.Uses, func(u JobUse) bool { return u.Use == p.Use && u.Model == p.Model })
		if i < 0 {
			x.Uses = append(x.Uses, JobUse{Use: p.Use, Model: p.Model})
			i = len(x.Uses) - 1
		}
		u := &x.Uses[i]
		if p.Stage != "" {
			if u.Stage != p.Stage {
				u.Since, u.Detail = p.Since, ""
			}
			u.Stage = p.Stage
		}
		if p.Message == "" { // a line of the log tells no fraction
			u.Fraction = p.Fraction
		}
		if p.Detail != "" {
			u.Detail = p.Detail
		}
		if p.Bytes > 0 {
			u.Bytes = p.Bytes
		}
		if p.TotalBytes > 0 {
			u.Total = p.TotalBytes
		}
		if !p.Since.IsZero() {
			u.Since = p.Since
		}
		u.Expected = p.Expected
		if u.Stage == ai.StageDone {
			u.Fraction = 1
		}
	})
}

// jobs are the page's jobs, the newest last.
type jobs struct {
	mu   sync.Mutex
	all  []*job
	next int
	ver  int64
}

func newJobs() *jobs { return &jobs{next: 1} }

func (js *jobs) bump() {
	js.mu.Lock()
	js.ver++
	js.mu.Unlock()
}

func (js *jobs) version() int64 {
	js.mu.Lock()
	defer js.mu.Unlock()
	return js.ver
}

func (js *jobs) list() []Job {
	js.mu.Lock()
	all := slices.Clone(js.all)
	js.mu.Unlock()
	out := make([]Job, 0, len(all))
	for _, j := range all {
		out = append(out, j.snapshot())
	}
	return out
}

// start runs run for req in the background, watched (the supervisor does not exit idle under it:
// its session holds it too, but not before it has opened), and keeps the last ended jobs.
func (js *jobs) start(req ModelsRequest, watch func() func(), run func(context.Context, ModelsRequest, *job) error) Job {
	ctx, cancel := context.WithCancel(context.Background())
	js.mu.Lock()
	j := &job{cancel: cancel, bump: js.bump}
	j.j = Job{ID: js.next, Action: req.Action, Models: slices.Clone(req.Models), State: "running", Started: time.Now()}
	js.next++
	js.all = append(js.all, j)
	js.trim()
	js.ver++
	js.mu.Unlock()
	done := watch()
	go func() {
		defer done()
		defer cancel()
		err := run(ctx, req, j)
		j.update(func(x *Job) {
			x.Ended = time.Now()
			switch {
			case err == nil:
				x.State = "done"
			case errors.Is(err, context.Canceled) && ctx.Err() != nil:
				x.State = "canceled"
			default:
				x.State, x.Error = "failed", err.Error()
			}
		})
	}()
	return j.snapshot()
}

// trim drops the oldest ended jobs over keptJobs; on js.mu.
func (js *jobs) trim() {
	ended := 0
	for _, j := range js.all {
		if j.snapshot().State != "running" {
			ended++
		}
	}
	for i := 0; ended > keptJobs && i < len(js.all); {
		if js.all[i].snapshot().State != "running" {
			js.all = slices.Delete(js.all, i, i+1)
			ended--
			continue
		}
		i++
	}
}

// cancel cancels the job id going on; false when there is none.
func (js *jobs) cancel(id int) bool {
	js.mu.Lock()
	defer js.mu.Unlock()
	for _, j := range js.all {
		if j.snapshot().ID == id && j.snapshot().State == "running" {
			j.cancel()
			return true
		}
	}
	return false
}
