package agentbench

import (
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
)

// ReportCmd is bonsaiai-dev agentbench report.
type ReportCmd struct {
	In    string `name:"in" default:"agentbench/results.jsonl" type:"path" placeholder:"FILE" help:"The results (agentbench run --out)."`
	Split string `default:"all" enum:"dev,heldout,all" help:"The split to report."`
	Out   string `short:"o" type:"path" placeholder:"FILE" help:"Write the report here (Markdown) in place of standard output."`
}

func (c *ReportCmd) Run() error {
	rs, err := readResults(c.In)
	if err != nil {
		return err
	}
	if c.Split != "all" {
		rs = slices.DeleteFunc(rs, func(r Result) bool { return r.Split != c.Split })
	}
	if len(rs) == 0 {
		return fmt.Errorf("no results in %s (agentbench run)", c.In)
	}
	w := io.Writer(os.Stdout)
	if c.Out != "" {
		f, err := os.Create(c.Out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	report(w, rs)
	return nil
}

// group is the results of one model with one config.
type group struct {
	model, config string
	rs            []Result
}

// report writes the results as tables, a row for each model and config: what was solved, and
// what the runs cost.
func report(w io.Writer, rs []Result) {
	var groups []*group
	at := map[string]*group{}
	for _, r := range rs {
		k := r.Model + "|" + r.Config
		g := at[k]
		if g == nil {
			g = &group{model: r.Model, config: r.Config}
			at[k], groups = g, append(groups, g)
		}
		g.rs = append(g.rs, r)
	}
	slices.SortStableFunc(groups, func(a, b *group) int {
		return strings.Compare(a.model+"|"+a.config, b.model+"|"+b.config)
	})

	fmt.Fprintln(w, "## Solved")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "| model | config | context | problems | solved | 95 % | easy | polyglot | false claims | tests changed |")
	fmt.Fprintln(w, "|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
	for _, g := range groups {
		n, solved := len(g.rs), count(g.rs, func(r Result) bool { return r.Passed })
		lo, hi := wilson(solved, n)
		fmt.Fprintf(w, "| %s | %s | %d | %d | %d (%.0f %%) | %.0f–%.0f %% | %s | %s | %d | %d |\n",
			g.model, g.config, maxOf(g.rs, func(r Result) int { return r.Context }), n, solved, pct(solved, n), 100*lo, 100*hi,
			tier(g.rs, "easy"), tier(g.rs, "polyglot"),
			count(g.rs, func(r Result) bool { return r.Claimed && !r.Passed }),
			count(g.rs, func(r Result) bool { return r.TestsChanged }))
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w, "False claims: the agent answered that the work is done while the tests fail. Tests changed: it changed or removed a test file (scoring uses the exercise's own).")
	fmt.Fprintln(w)

	fmt.Fprintln(w, "## Cost and context")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "| model | config | mean time | mean rounds | mean tokens generated | most tokens in the context | folded | cut or no room | loop or steps | timeout | no answer | sent back | check failing |")
	fmt.Fprintln(w, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
	for _, g := range groups {
		fmt.Fprintf(w, "| %s | %s | %.0f s | %.1f | %.0f | %d | %d | %d | %d | %d | %d | %d | %d |\n",
			g.model, g.config,
			mean(g.rs, func(r Result) float64 { return float64(r.WallMS) / 1000 }),
			mean(g.rs, func(r Result) float64 { return float64(r.Rounds) }),
			mean(g.rs, func(r Result) float64 { return float64(r.Generated) }),
			maxOf(g.rs, func(r Result) int { return r.TokensMax }),
			count(g.rs, func(r Result) bool { return r.Folds > 0 }),
			count(g.rs, func(r Result) bool { return r.Ended == "cut" || r.Ended == "context" }),
			count(g.rs, func(r Result) bool { return r.Ended == "loop" || r.Ended == "steps" }),
			count(g.rs, func(r Result) bool { return r.Ended == "timeout" }),
			count(g.rs, func(r Result) bool { return (r.Ended == "answer" || r.Ended == "check") && r.Answer == "" }),
			count(g.rs, func(r Result) bool { return r.SentBack > 0 }),
			count(g.rs, func(r Result) bool { return r.Ended == "check" }))
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Folded: runs in which old tool results were folded to fit the context. Cut or no room: the answer was cut by -n or the context, or the conversation did not fit even folded. No answer: the task ended with an answer that was empty. Check failing: the task ended while the agent's check failed, which the agent reports (a false claim among them is one the agent itself did not believe). The last seven columns count runs.")
	finding(w, groups)
}

// finding is the table of what the runs read and called to find their way: the hidden tests
// passed (scrum), the prompts' tokens and the calls of each tool, a run's mean. Nothing when no
// run has them (results of before they were kept).
func finding(w io.Writer, groups []*group) {
	tools := map[string]bool{}
	any := false
	for _, g := range groups {
		for _, r := range g.rs {
			any = any || r.PromptTokens > 0 || r.TestsTotal > 0
			for name := range r.ToolCalls {
				tools[name] = true
			}
		}
	}
	if !any {
		return
	}
	names := slices.Sorted(maps.Keys(tools))
	fmt.Fprintln(w)
	fmt.Fprintln(w, "## Finding the way")
	fmt.Fprintln(w)
	head, rule := "| model | config | hidden tests passed | mean prompt tokens | mean calls |", "|---|---|---:|---:|---:|"
	for _, n := range names {
		head += " " + n + " |"
		rule += "---:|"
	}
	fmt.Fprintln(w, head)
	fmt.Fprintln(w, rule)
	for _, g := range groups {
		passed, total := 0, 0
		for _, r := range g.rs {
			passed, total = passed+r.TestsPassed, total+r.TestsTotal
		}
		share := "-"
		if total > 0 {
			share = fmt.Sprintf("%d/%d (%.0f %%)", passed, total, pct(passed, total))
		}
		line := fmt.Sprintf("| %s | %s | %s | %.0f | %.1f |", g.model, g.config, share,
			mean(g.rs, func(r Result) float64 { return float64(r.PromptTokens) }),
			mean(g.rs, func(r Result) float64 {
				n := 0
				for _, c := range r.ToolCalls {
					n += c
				}
				return float64(n)
			}))
		for _, n := range names {
			line += fmt.Sprintf(" %.1f |", mean(g.rs, func(r Result) float64 { return float64(r.ToolCalls[n]) }))
		}
		fmt.Fprintln(w, line)
	}
	fmt.Fprintln(w)
	fmt.Fprintln(w, "Hidden tests passed: the hidden tests and subtests of the scrum track's problems that passed, of all of them, over the runs (a problem's share counts though it is not solved). Prompt tokens: those of all the requests of a run, each round's read again. Calls: by tool, a run's mean.")
}

// tier is the solved of a tier's results, "3/10" ("-" for none).
func tier(rs []Result, name string) string {
	n := count(rs, func(r Result) bool { return r.Tier == name })
	if n == 0 {
		return "-"
	}
	return fmt.Sprintf("%d/%d", count(rs, func(r Result) bool { return r.Tier == name && r.Passed }), n)
}

func count(rs []Result, f func(Result) bool) int {
	n := 0
	for _, r := range rs {
		if f(r) {
			n++
		}
	}
	return n
}

func mean(rs []Result, f func(Result) float64) float64 {
	sum := 0.0
	for _, r := range rs {
		sum += f(r)
	}
	return sum / float64(max(len(rs), 1))
}

func maxOf(rs []Result, f func(Result) int) int {
	m := 0
	for _, r := range rs {
		m = max(m, f(r))
	}
	return m
}

func pct(k, n int) float64 { return 100 * float64(k) / float64(max(n, 1)) }

// wilson is the 95 % Wilson score interval of k successes in n: with a few dozen problems the
// share alone says less than it seems to.
func wilson(k, n int) (lo, hi float64) {
	if n == 0 {
		return 0, 0
	}
	const z = 1.959964
	p, nn := float64(k)/float64(n), float64(n)
	den := 1 + z*z/nn
	mid := (p + z*z/(2*nn)) / den
	half := z * math.Sqrt(p*(1-p)/nn+z*z/(4*nn*nn)) / den
	return max(0, mid-half), min(1, mid+half)
}
