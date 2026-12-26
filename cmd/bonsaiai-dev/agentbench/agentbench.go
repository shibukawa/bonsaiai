// Package agentbench is bonsaiai-dev agentbench: it measures the coding agent (bonsaiai-chat
// agent) on practice exercises of Exercism (MIT), a model and a config at a time, so that a
// change to the agent's loop or its prompt is compared on the same problems.
//
// The method is parmanu's (github.com/dadwritestech/parmanu, src/eval), which runs Aider's
// polyglot benchmark:
//
//   - The problems are a fixed list (problems.txt) of two tracks at pinned commits: the easiest
//     of Go and Python, which a model of 2B solves some of, and a few of those Aider chose for
//     its polyglot benchmark, which the largest models solve 5 to 50 % of, as a ceiling.
//   - A fixed third of them is the dev split, to tune the agent on; the others are held out
//     and run once the dev numbers are final.
//   - The agent works in a copy of the exercise without its example solution. Scoring copies
//     its solution files alone into a fresh copy and runs the tests there, so that a test or a
//     build file it changed does not count.
//   - A result is a line of a JSONL file: a run cut off goes on where it stopped, and a line
//     removed is run again.
//   - An answer that says the work is done while the tests fail is counted (false claims).
//
// The scrum track (scrum.go, docs/design/agentbench-scrum.md) is agentbench's own: a web
// service of about 7,000 lines, which the agent builds from a specification (greenfield), adds
// a feature to or fixes a bug of, scored by hidden tests. It measures what one file cannot: how
// the agent finds its way in a project it cannot read whole.
//
// Beside pass and fail a result holds what tells a small context from a large one: the tokens
// the conversation reached, the old tool results folded to fit, and whether the answer was cut.
//
//	bonsaiai-dev agentbench fetch
//	bonsaiai-dev agentbench verify
//	bonsaiai-dev agentbench run -m gemma-4-E2B-it --config check
//	bonsaiai-dev agentbench report
//
// It is not part of go test: a run takes a model, an NPU and hours.
package agentbench

// Cmd is bonsaiai-dev agentbench.
type Cmd struct {
	Fetch   FetchCmd   `cmd:"" help:"Clone the tracks of Exercism the problems are from, at their pinned commits, into --bench (the scrum track needs none: it is in agentbench)."`
	List    ListCmd    `cmd:"" help:"List the problems: their language, tier (easy, polyglot), difficulty and split."`
	Verify  VerifyCmd  `cmd:"" help:"Check the problems on this machine without a model: each exercise's tests must fail on its stub and pass on its example solution."`
	Run     RunCmd     `cmd:"" help:"Run the agent on the problems of a split with a model and a config, score each, and add the results to --out (problems that have one are skipped)."`
	Rescore RescoreCmd `cmd:"" help:"Read each result's run again from its files, without the model, and score it again: for a change to how agentbench reads a run."`
	Report  ReportCmd  `cmd:"" help:"Print the results as a table: solved (with a 95 % interval), false claims, tests changed, time, tokens, folds, by model and config."`
}

// dirs are where the tracks, the agent's work and the results are.
type dirs struct {
	Bench string `default:"agentbench/tracks" type:"path" placeholder:"DIR" help:"Where the tracks are: DIR/go, DIR/python (agentbench fetch clones them)."`
}
