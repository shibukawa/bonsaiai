// Package qnnprep compiles the Core ML programs (.mlpackage) of a model for an architecture of
// Qualcomm's HTP offline, with QAIRT's compiler on the host (its x86-64 QnnHtp.dll and
// HtpPrepare.dll, internal/qnn/qairt) and not a Snapdragon's driver, which compiles for its own HTP
// alone: the packages for the Hexagon NPU (internal/chat, qnnprebuilt.go) are made for every
// architecture on one machine. The contexts are NAME.qnn with NAME.qnn.json (qnnlower.Meta), as a
// driver's are.
//
// The compiler is x86-64 code: a windows/amd64 process loads it (Run compiles in it); Windows on
// Arm runs an x86-64 helper (qnnc) under its emulation, built from this checkout with
// GOARCH=amd64, or the one BONSAIAI_QNN_COMPILER names. QAIRT's arm64 libraries do not compile on
// the host: their QnnHtp.dll takes the driver (docs/design/qualcomm.md 10).
package qnnprep

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Job is a program to compile (Program, an .mlpackage) and the context to write (Out, NAME.qnn,
// with Out.json).
type Job struct {
	Program string `json:"program"`
	Out     string `json:"out"`
	// N is the job's number among those of the run it is of (from 1; 0: its place in Jobs), for
	// the progress of a helper given some of them (Request.Total).
	N int `json:"n,omitempty"`
}

// Request is what to compile and how: Lib is QAIRT's x86-64 QnnHtp.dll (HtpPrepare.dll beside
// it), Arch the HTP's architecture (81), SoC its SoC (0: the architecture's default), VTCM the
// VTCM the graphs may use in MB (0: the compiler's default), Opt the compiler's optimization level
// (0: the compiler's default).
type Request struct {
	Lib  string `json:"lib"`
	Arch int    `json:"arch"`
	SoC  int    `json:"soc,omitempty"`
	VTCM int    `json:"vtcm,omitempty"`
	Opt  int    `json:"opt,omitempty"`
	Jobs []Job  `json:"jobs"`
	// Total is how many jobs the run has when Jobs are some of them (0: len(Jobs)).
	Total int `json:"total,omitempty"`
}

// WorkersEnv is how many helpers Run compiles with at once on Windows on Arm (default: 2, or 1
// on a machine of 2 processors): QAIRT's compiler keeps about two processors busy a program under
// the emulation, so the programs of a model are shared between helpers (a Snapdragon X2 Plus of
// 6 processors and 32 GB: MoGe-2 vitb's 18 programs took 103 minutes one after another). Three
// at once ran out of memory there ("bad allocation" in the graph's prepare) on Ming-Image's DiT
// over 8192 rows and on MoGe-2 vitl's ViT for v73; two compiled both.
const WorkersEnv = "BONSAIAI_QNN_COMPILERS"

// CompilerEnv names an x86-64 helper (qnnc) to compile with on Windows on Arm, in place of the one
// built from the checkout.
const CompilerEnv = "BONSAIAI_QNN_COMPILER"

// helperPkg is the helper's package, built with GOARCH=amd64.
const helperPkg = "./internal/qnn/qnnprep/qnnc"

// module is bonsaiai's module, whose checkout the helper is built from.
const module = "github.com/shibukawa/bonsaiai"

// Run compiles req's jobs: here in a windows/amd64 process, else through the x86-64 helper,
// built into toolDir (the cache's tools) from the checkout the current folder is in.
func Run(ctx context.Context, req Request, toolDir string, log io.Writer) error {
	if len(req.Jobs) == 0 {
		return nil
	}
	if runtime.GOOS == "windows" && runtime.GOARCH == "amd64" {
		return Compile(ctx, req, log)
	}
	if runtime.GOOS != "windows" {
		return fmt.Errorf("qnnprep: the packages for the Hexagon NPU are compiled on Windows (x86-64, or on Arm through an x86-64 helper): not on %s yet", runtime.GOOS)
	}
	exe, err := helper(ctx, toolDir, log)
	if err != nil {
		return err
	}
	// the jobs shared between helpers that compile at once, each its share one after another
	shares := share(req.Jobs, workers(len(req.Jobs)), programBytes)
	if len(shares) > 1 {
		fmt.Fprintf(log, "compiling with %d helpers at once (%s)\n", len(shares), WorkersEnv)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var (
		mu    sync.Mutex
		wg    sync.WaitGroup
		first error
	)
	locked := &lockedWriter{w: log}
	for _, jobs := range shares {
		r := req
		r.Jobs, r.Total = jobs, len(req.Jobs)
		raw, err := json.Marshal(r)
		if err != nil {
			return err
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			cmd := exec.CommandContext(ctx, exe)
			cmd.Stdin = bytes.NewReader(raw)
			out := quiet(locked)
			cmd.Stdout, cmd.Stderr = out, out
			err := cmd.Run()
			out.Flush()
			if err != nil {
				mu.Lock()
				if first == nil {
					first = fmt.Errorf("qnnprep: %s: %w", filepath.Base(exe), err)
					cancel() // the others' work is of no use
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return first
}

// workers is how many helpers compile n jobs at once: WorkersEnv, else 2 (1 on a machine of 2
// processors); never more than the jobs.
func workers(n int) int {
	w := min(2, max(1, runtime.NumCPU()/2))
	if v, err := strconv.Atoi(strings.TrimSpace(os.Getenv(WorkersEnv))); err == nil && v > 0 {
		w = v
	}
	return max(1, min(w, n))
}

// programBytes is the size of a program (a Core ML package's files), what its compile takes with.
func programBytes(program string) int64 {
	var n int64
	filepath.WalkDir(program, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}

// share shares jobs between n helpers, each job numbered by its place (Job.N): the largest
// programs first, each to the helper with the least so far, a helper's jobs in the run's order.
func share(jobs []Job, n int, size func(program string) int64) [][]Job {
	numbered := make([]Job, len(jobs))
	sizes := make([]int64, len(jobs))
	order := make([]int, len(jobs))
	for i, j := range jobs {
		j.N = i + 1
		numbered[i], sizes[i], order[i] = j, size(j.Program), i
	}
	n = max(1, min(n, len(jobs)))
	if n == 1 {
		return [][]Job{numbered}
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(sizes[b], sizes[a]) })
	picked := make([][]int, n)
	load := make([]int64, n)
	for _, i := range order {
		least := 0
		for w := range load {
			if load[w] < load[least] {
				least = w
			}
		}
		picked[least] = append(picked[least], i)
		load[least] += max(sizes[i], 1)
	}
	var out [][]Job
	for _, is := range picked {
		slices.Sort(is)
		var js []Job
		for _, i := range is {
			js = append(js, numbered[i])
		}
		if len(js) > 0 {
			out = append(out, js)
		}
	}
	return out
}

// lockedWriter writes one helper's line at a time.
type lockedWriter struct {
	mu sync.Mutex
	w  io.Writer
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

// helper is the x86-64 helper to run: CompilerEnv's, else built from the checkout.
func helper(ctx context.Context, toolDir string, log io.Writer) (string, error) {
	if p := os.Getenv(CompilerEnv); p != "" {
		return p, nil
	}
	dir, err := checkout(ctx)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(toolDir, 0o755); err != nil {
		return "", err
	}
	exe := filepath.Join(toolDir, "qnnc-amd64.exe")
	fmt.Fprintf(log, "building the x86-64 compiler's helper (%s, GOARCH=amd64) into %s\n", helperPkg, exe)
	cmd := exec.CommandContext(ctx, "go", "build", "-o", exe, helperPkg)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOOS=windows", "GOARCH=amd64", "CGO_ENABLED=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("qnnprep: go build %s (GOARCH=amd64): %w\n%s", helperPkg, err, out)
	}
	return exe, nil
}

// checkout is the folder of the checkout of bonsaiai the current folder is in.
func checkout(ctx context.Context) (string, error) {
	out, err := exec.CommandContext(ctx, "go", "env", "GOMOD").Output()
	gomod := strings.TrimSpace(string(out))
	if err == nil && gomod != "" && gomod != os.DevNull {
		if raw, err := os.ReadFile(gomod); err == nil && moduleOf(raw) == module {
			return filepath.Dir(gomod), nil
		}
	}
	return "", fmt.Errorf("qnnprep: the x86-64 compiler's helper is built from a checkout of %s with Go: run in one, or name a helper built with GOARCH=amd64 go build %s (%s)", module, helperPkg, CompilerEnv)
}

// moduleOf is the module go.mod's content raw declares.
func moduleOf(raw []byte) string {
	sc := bufio.NewScanner(bytes.NewReader(raw))
	for sc.Scan() {
		if f := strings.Fields(sc.Text()); len(f) == 2 && f[0] == "module" {
			return f[1]
		}
	}
	return ""
}

// quietWriter passes the helper's lines on but the compiler's notes on its stages and what it
// says of every host (noise): what says nothing of the compile.
type quietWriter struct {
	w   io.Writer
	buf []byte
}

// noise are the lines quietWriter leaves out: the compiler's stages ("Starting stage: ...",
// "Completed stage: ...", "read_total_bytes=..."), its summary of DDR's bandwidth, its notes (<W>,
// <I>; "...cc:737:WARNING:Could not find ncvt for conv cost...") and the errors it logs on every
// machine without a Hexagon NPU or under emulation.
func noise(line []byte) bool {
	t := bytes.TrimSpace(line)
	for _, p := range []string{"Starting stage", "Completed stage", "<W>", "<I>", "<V>", "<D>"} {
		if bytes.HasPrefix(t, []byte(p)) {
			return true
		}
	}
	for _, p := range []string{"_total_bytes=", "spill_bytes=", "fill_bytes=", "DDR bandwidth summary", ":WARNING:", "Failed to get library path from the function pointer", "loadRemoteSymbols failed"} {
		if bytes.Contains(t, []byte(p)) {
			return true
		}
	}
	return len(t) == 0 || progress.Match(t)
}

// progress is the compiler's bar of its progress ("[#####     ]  10% [######    ]  12% ...").
var progress = regexp.MustCompile(`^\[[# ]*\]\s+[0-9]+%`)

func quiet(w io.Writer) *quietWriter { return &quietWriter{w: w} }

func (q *quietWriter) Write(p []byte) (int, error) {
	q.buf = append(q.buf, p...)
	for {
		i := bytes.IndexByte(q.buf, '\n')
		if i < 0 {
			return len(p), nil
		}
		if line := q.buf[:i+1]; !noise(line) {
			q.w.Write(line)
		}
		q.buf = q.buf[i+1:]
	}
}

// Flush writes what is left of a line.
func (q *quietWriter) Flush() {
	if len(q.buf) > 0 {
		q.w.Write(append(q.buf, '\n'))
		q.buf = nil
	}
}

// ErrUnsupported is Compile's where the compiler cannot be loaded (not windows/amd64).
var ErrUnsupported = errors.New("qnnprep: QAIRT's x86-64 compiler is loaded by a windows/amd64 process")
