package coding

import (
	"context"
	"encoding/json"
	"os"
	"regexp"
	"slices"
	"strings"
)

// Three helps from the JavaScript tsumi mahjong runs (AMD, 2026-12-19): gpt-oss-20b and
// FrogNano-4B changed an earlier task's file for the new one and then the earlier test, or the
// code, to match (a correct format made to sort, to pass the model's own wrong test); Gemma 4
// E2B ended tasks in 3 or 4 requests without the files they named, which no test of the check
// missed; gpt-oss-20b wrote 8 of its 198 calls' arguments as JSON with a quote or bracket out of
// place in a long string of code.

var (
	// a test's result in a check's output: node --test's "✔ NAME (12ms)" / "✖ NAME (3ms)", go
	// test's "--- PASS: TestX (0.00s)", "ok  \tpkg\t0.1s", "--- FAIL: TestX", "FAIL\tpkg"
	nodeResultRe = regexp.MustCompile(`(?m)^\s*([✔✖])\s+(.+?)\s+\([\d.]+m?s\)\s*$`)
	goResultRe   = regexp.MustCompile(`(?m)^(?:\s*--- (PASS|FAIL): (\S+)|(ok|FAIL)\s+(\S+)\s)`)
	// a path a task names: a directory and a file with an extension, or a file of a known kind
	namedRe = regexp.MustCompile(`(?:^|[\s"'(「（:])((?:[\w.-]+/)*[\w-]+(?:\.test)?\.(?:js|mjs|cjs|ts|tsx|jsx|go|py|rs|html|css|json|md|sh|yaml|yml))\b`)
)

// testResults are the tests a check's output names as passed and as failed.
func testResults(out string) (passed, failed map[string]bool) {
	passed, failed = map[string]bool{}, map[string]bool{}
	for _, m := range nodeResultRe.FindAllStringSubmatch(out, -1) {
		if m[1] == "✔" {
			passed[m[2]] = true
		} else {
			failed[m[2]] = true
		}
	}
	for _, m := range goResultRe.FindAllStringSubmatch(out, -1) {
		name, ok := m[2], m[1] == "PASS"
		if name == "" {
			name, ok = m[4], m[3] == "ok"
		}
		if ok {
			passed[name] = true
		} else {
			failed[name] = true
		}
	}
	return passed, failed
}

// baseline runs the check before the task changes anything and returns the tests it passes.
func (s *Session) baseline(ctx context.Context) map[string]bool {
	out, _ := s.cfg.command(ctx, s.check, s.cfg.Timeout, 1<<20, 1<<24)
	if !strings.Contains(out.Text, "[killed after") {
		s.checkFinished = true
	}
	passed, _ := testResults(out.Text)
	return passed
}

// broken is what follows a failing check's output: the tests that passed when the task began
// and fail now ("" for none).
func (s *Session) broken(out string) string {
	if len(s.passedAtStart) == 0 {
		return ""
	}
	_, failed := testResults(out)
	var names []string
	for n := range failed {
		if s.passedAtStart[n] {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		return ""
	}
	slices.Sort(names)
	return "\n\nThese passed when the task began and fail now: " + strings.Join(names, ", ") +
		". A change of this task broke them: fix the code you changed. Do not change those tests (or the code they test) to make them pass, unless the task asks for it."
}

// namedMissing are the paths the task names that are not there (relative to the working
// directory), in the order named.
func (s *Session) namedMissing(task string) []string {
	var out []string
	for _, m := range namedRe.FindAllStringSubmatch(task, -1) {
		p := m[1]
		if slices.Contains(out, p) || strings.HasPrefix(p, ".") {
			continue
		}
		if _, err := os.Stat(s.cfg.resolve(p, false)); err != nil {
			out = append(out, p)
		}
	}
	return out
}

// lenientArgs reads arguments that are not JSON by the tool's own parameter names: each
// "name": followed by a string up to the next parameter's name (or the end), the string's
// escapes read as JSON's where they can be. ok false when the names are not all found.
func lenientArgs(t *Tool, raw string) (map[string]any, bool) {
	var schema struct {
		Properties map[string]struct {
			Type string `json:"type"`
		} `json:"properties"`
	}
	if json.Unmarshal(t.Decl.Parameters, &schema) != nil {
		return nil, false
	}
	type at struct {
		name       string
		start, end int // the key's quote, the value's first byte
	}
	var keys []at
	for name := range schema.Properties {
		re := regexp.MustCompile(`"` + regexp.QuoteMeta(name) + `"\s*:\s*`)
		for _, loc := range re.FindAllStringIndex(raw, -1) {
			keys = append(keys, at{name, loc[0], loc[1]})
		}
	}
	if len(keys) == 0 {
		return nil, false
	}
	slices.SortFunc(keys, func(a, b at) int { return a.start - b.start })
	args := map[string]any{}
	for i, k := range keys {
		end := len(raw)
		if i+1 < len(keys) {
			end = keys[i+1].start
		}
		v := strings.TrimSpace(raw[k.end:end])
		v = strings.TrimRight(v, "} \n\t")
		v = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(v), ","))
		if schema.Properties[k.name].Type != "string" {
			var x any
			if json.Unmarshal([]byte(v), &x) == nil {
				args[k.name] = x
			}
			continue
		}
		v = strings.TrimRight(v, "]) \n\t") // a bracket out of place after the string
		if !strings.HasPrefix(v, `"`) || !strings.HasSuffix(v, `"`) || len(v) < 2 {
			return nil, false
		}
		var s string
		if json.Unmarshal([]byte(v), &s) != nil {
			// a quote not escaped inside: escape the inner quotes that are not
			inner := v[1 : len(v)-1]
			inner = regexp.MustCompile(`(^|[^\\])"`).ReplaceAllString(inner, `$1\"`)
			if json.Unmarshal([]byte(`"`+inner+`"`), &s) != nil {
				return nil, false
			}
		}
		args[k.name] = s
	}
	return args, true
}
