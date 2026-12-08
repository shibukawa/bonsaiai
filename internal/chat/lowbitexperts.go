package chat

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// A model whose experts the host runs may run them in internal/lowbit's formats of 2 and 3 bits
// in place of the checkpoint's MXFP4 (Qwen4-35B-A3B's 17 GB, which 16 GB does not hold): models.yaml's
// experts picks a plan of the model's recipe (apple.experts) by the machine's memory, a pack of
// its own (LowbitDir). A machine that prepares the model takes the pack from the sources, without
// the MXFP4 pack; a builder makes it after the programs: the importance of the experts' columns
// measured over experts.CalibTexts with the model as prepared (the MXFP4 pack, the Neural
// Engine's programs), then the release's experts (bf16) rounded with it
// (experts.WriteLowbitPack).

// ExpertsMXFP4 is models.yaml's experts for the checkpoint's MXFP4 pack.
const ExpertsMXFP4 = "mxfp4"

// LowbitKind is the kind of entry of a pack in internal/lowbit's formats; StatsKind of the
// importance of a model's experts' columns it is made with.
const (
	LowbitKind = "experts-lowbit"
	StatsKind  = "experts-stats"
)

// statsFile is the statistics' file in their directory.
const statsFile = "stats.safetensors"

// LowbitDir is where the pack of repo's experts in the plan named name goes: the cache's
// experts-lowbit/OWNER/NAME/PLAN.
func LowbitDir(repo, name string) string {
	base, _, _ := strings.Cut(repo, "@")
	return cache.Sub("experts-lowbit", filepath.FromSlash(base), name)
}

// lowbitPlan is the plan of s's experts (Setup.Experts: a name of models.yaml's experts_plans,
// else of the recipe's apple.experts), "" for the checkpoint's MXFP4. A Mac that takes pinned
// exports reads no recipe: models.yaml's plans are what it finds its pack by.
func lowbitPlan(s Setup) (string, error) {
	if s.Experts == "" || s.Experts == ExpertsMXFP4 {
		return "", nil
	}
	m, ok := Lookup(s.Name)
	if !ok {
		m, ok = Lookup(s.Repo)
	}
	by := cmp.Or(m.Recipe, m.Name, s.Name)
	p, ok := m.ExpertsPlans[s.Experts]
	if !ok {
		f, err := recipe.Get()
		if err != nil {
			return "", err
		}
		p, ok = f.ExpertsPlan(by, s.Experts)
	}
	if !ok {
		return "", fmt.Errorf("chat: %s's experts %q: no such plan in its recipe's apple.experts", by, s.Experts)
	}
	if _, err := experts.ParseLowbitPlan(p); err != nil {
		return "", fmt.Errorf("chat: %s's experts %q: %w", by, s.Experts, err)
	}
	return p, nil
}

// lowbitRecipe is what the pack of plan is made from: the experts' pack's recipe (the model, its
// checkpoint, the pins), the plan and experts.LowbitVersion. nil when the commit is not known.
func lowbitRecipe(ctx context.Context, m Model, repo, plan string) map[string]string {
	r := expertsRecipe(ctx, m, repo, true)
	if r == nil {
		return nil
	}
	r["lowbit"], r["lowbit_version"] = plan, fmt.Sprint(experts.LowbitVersion)
	return r
}

// statsRecipe is what the statistics are made from: the experts' pack's recipe and
// experts.LowbitVersion.
func statsRecipe(ctx context.Context, m Model, repo string) map[string]string {
	r := expertsRecipe(ctx, m, repo, true)
	if r == nil {
		return nil
	}
	r["stats_version"] = fmt.Sprint(experts.LowbitVersion)
	return r
}

// lowbitExperts is the pack of s's experts in internal/lowbit's formats Prepare runs.
type lowbitExperts struct {
	name, plan string
	pack       string // its file
	here       bool   // in the cache (taken from the sources): no MXFP4 pack needed
}

// takeLowbit is the pack of s's experts in the plan its Setup.Experts names, taken from the
// sources when one has it; nil for MXFP4.
func takeLowbit(ctx context.Context, s Setup, m Model) (*lowbitExperts, error) {
	plan, err := lowbitPlan(s)
	if err != nil || plan == "" {
		return nil, err
	}
	dir := LowbitDir(s.Repo, s.Experts)
	lb := &lowbitExperts{name: s.Experts, plan: plan, pack: filepath.Join(dir, experts.PackFile)}
	if lb.here, err = FetchShared(ctx, LowbitKind, lowbitRecipe(ctx, m, s.Repo, plan), nil, dir, s.Log); err != nil {
		return nil, err
	}
	lb.here = lb.here && exists(lb.pack)
	if s.Log != nil {
		where := "to be made here from the MXFP4 pack and the release"
		if lb.here {
			where = "here"
		}
		fmt.Fprintf(s.Log, "the experts in %s (%s): %s\n", lb.name, plan, where)
	}
	return lb, nil
}

// makeLowbit makes lb's pack here (a builder: no source has it) once c, the model with the MXFP4
// pack, is prepared: the statistics (from the sources, else measured with c), then the pack from
// the release's experts.
func makeLowbit(ctx context.Context, s Setup, m Model, model llm.Model, c Config, lb *lowbitExperts) error {
	hl, ok := model.(llm.HostLowbit)
	if !ok {
		return fmt.Errorf("chat: %s's experts cannot be written in 2 and 3 bits (experts %s)", c.Name, lb.name)
	}
	dir := filepath.Dir(lb.pack)
	if err := llm.MayConvert(ctx, dir); err != nil {
		return err
	}
	base, _, _ := strings.Cut(s.Repo, "@")
	sdir := cache.Sub("experts-stats", filepath.FromSlash(base))
	measure := func() error {
		st, err := calibrateExperts(ctx, c, s.Log)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(sdir, 0o755); err != nil {
			return err
		}
		return st.Save(filepath.Join(sdir, statsFile))
	}
	if err := SharedExport(ctx, StatsKind, statsRecipe(ctx, m, s.Repo), sdir, s.Log, measure); err != nil {
		return err
	}
	st, err := experts.LoadStats(filepath.Join(sdir, statsFile))
	if err != nil {
		return err
	}
	plan, err := experts.ParseLowbitPlan(lb.plan)
	if err != nil {
		return err
	}
	write := func() error {
		rows, err := hl.LowbitRows(ctx, s.Repo, RepoDir(s.Repo))
		if err != nil {
			return err
		}
		if cl, ok := rows.(io.Closer); ok {
			defer cl.Close()
		}
		rec := &experts.HostRecord{Checkpoint: filepath.Join(ExpertsDir(s.Repo), experts.PackFile), Layers: map[int]experts.MXFP4{}, Act: hl.ExpertAct()}
		for _, l := range hl.RoutedLayers() {
			rec.Layers[l] = hl.HostExperts(l)
		}
		fmt.Fprintf(s.Log, "writing the experts of %s as %s (%s) into %s, from the release\n", c.Name, plan, lb.name, dir)
		return experts.WriteLowbitPack(rec, hl.ExpertShape(), rows, plan, st, dir, s.Log)
	}
	return SharedExport(ctx, LowbitKind, lowbitRecipe(ctx, m, s.Repo, lb.plan), dir, s.Log, write)
}

// calibPiece is the tokens of a piece of the calibration's texts, each read from an empty cache.
const calibPiece = 1024

// calibrateExperts measures the importance of the columns of c's experts (experts.Stats) over
// experts.CalibTexts, the model loaded with its experts run a row at a time on the CPU.
func calibrateExperts(ctx context.Context, c Config, log io.Writer) (*experts.Stats, error) {
	if log == nil {
		log = io.Discard
	}
	st := &experts.Stats{}
	c.Experts.Stats, c.PromptDir, c.ExpertsPack = st, "", ""
	e, err := Load(ctx, c)
	if err != nil {
		return nil, err
	}
	defer e.Close()
	var pieces [][]int32
	for _, t := range experts.CalibTexts() {
		ids := e.Tok.Encode(t)
		for i := 0; i+16 < len(ids); i += calibPiece {
			pieces = append(pieces, ids[i:min(i+calibPiece, len(ids))])
		}
	}
	start := time.Now()
	for i, p := range pieces {
		_, err := e.Generate(ctx, Request{Prompt: p, MaxTokens: 1}, func([]int32) (bool, error) { return true, nil })
		if err != nil {
			return nil, err
		}
		fmt.Fprintf(log, "measuring the importance of the experts' columns: %d of %d pieces (%v)\n", i+1, len(pieces), time.Since(start).Round(time.Second))
	}
	if st.Rows() == 0 {
		return nil, fmt.Errorf("chat: the calibration ran no experts")
	}
	return st, nil
}
