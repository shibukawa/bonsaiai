package agentbench

import (
	"bufio"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"time"
)

// Result is a line of the results: one exercise run by one model with one config.
type Result struct {
	Config   string `json:"config"`
	Model    string `json:"model"`
	Exercise string `json:"exercise"`
	Lang     string `json:"lang"`
	Tier     string `json:"tier"`
	Split    string `json:"split"`
	// Commit is bonsaiai-dev's revision ("" when it was not built from a checkout) and Bench
	// the track's commit.
	Commit  string    `json:"commit"`
	Bench   string    `json:"bench"`
	Started time.Time `json:"started"`
	WallMS  int64     `json:"wall_ms"`

	// AgentExit is the agent's exit status and TimedOut that it ran past the wall time.
	AgentExit int  `json:"agent_exit"`
	TimedOut  bool `json:"timed_out"`
	// Ended is how the task ended: answer, check (an answer while the agent's check failed),
	// cut (the answer was cut by -n or the context), context (the conversation did not fit
	// even folded), loop, steps, timeout, error.
	Ended string `json:"ended"`
	// Claimed says that the agent answered that the work is done; with Passed false it is a
	// false claim.
	Claimed bool `json:"claimed"`

	Passed       bool `json:"passed"`
	TestExit     int  `json:"test_exit"`
	TestTimedOut bool `json:"test_timed_out"`
	// TestsChanged says that the agent changed or removed a test file (scoring uses the
	// exercise's own).
	TestsChanged bool `json:"tests_changed"`
	// TestsPassed and TestsTotal are the hidden tests and subtests of a scrum problem that
	// passed, of all of them: a greenfield problem is rarely all or nothing.
	TestsPassed int `json:"tests_passed,omitempty"`
	TestsTotal  int `json:"tests_total,omitempty"`

	// Rounds are the requests to the model. TokensMax is the most tokens the conversation
	// reached (a request's prompt and its answer), Generated the tokens of all the answers and
	// Context the model's context.
	Rounds    int `json:"rounds"`
	TokensMax int `json:"tokens_max"`
	Generated int `json:"generated"`
	Context   int `json:"context"`
	// Folds are the old tool results folded to fit the context, Checks the runs of the check,
	// SentBack the answers sent back while it failed, ThinkCuts the answers whose thinking was
	// closed at the budget.
	// PromptTokens are the tokens of all the requests' prompts (what the model read, again for
	// each round), and ToolCalls the calls of each tool: how far a model goes to find its way.
	PromptTokens int            `json:"prompt_tokens,omitempty"`
	ToolCalls    map[string]int `json:"tool_calls,omitempty"`
	Folds        int            `json:"folds"`
	Checks       int            `json:"checks"`
	SentBack     int            `json:"sent_back"`
	ThinkCuts    int            `json:"think_cuts"`

	// Answer is the end of the last answer and TestTail the end of the tests' output.
	Answer   string `json:"answer"`
	TestTail string `json:"test_tail"`
}

// key tells the results of one exercise, model and config apart.
func (r Result) key() string { return r.Config + "|" + r.Model + "|" + r.Exercise }

// appendResult adds a line to the results.
func appendResult(path string, r Result) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// readResults are the results of a file, the last line of each key (a run again replaces the
// one before), in the order the keys first appear. A line that is not JSON, as the last one of
// a run cut off, is skipped; no file is no results.
func readResults(path string) ([]Result, error) {
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []Result
	at := map[string]int{}
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 16<<20)
	for sc.Scan() {
		var r Result
		if json.Unmarshal(sc.Bytes(), &r) != nil || r.Exercise == "" {
			continue
		}
		if i, ok := at[r.key()]; ok {
			out[i] = r
			continue
		}
		at[r.key()] = len(out)
		out = append(out, r)
	}
	return out, sc.Err()
}
