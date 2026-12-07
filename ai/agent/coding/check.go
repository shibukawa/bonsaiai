package coding

import (
	"context"
	"fmt"
	"strings"
)

// The check's output is shorter than bash's: it comes after every round that changes a file,
// and 16K of context holds few of bash's 100 lines.
const checkLines, checkBytes = 40, 3072

// stillFails sends back an answer given while the check fails (%s: the command).
const stillFails = "The check (%s) still fails; its result is above. Fix the code and let the check run again, or, if the check itself is wrong, answer and say why."

// setCheck runs the tool check: the command becomes the task's check and runs now.
func (s *Session) setCheck(ctx context.Context, args map[string]any) Outcome {
	command := strings.TrimSpace(str(args, "command"))
	if command == "" {
		return failed("command is required.")
	}
	out, ran := s.cfg.command(ctx, command, s.cfg.Timeout, checkLines, checkBytes)
	if !ran || ctx.Err() != nil {
		return out
	}
	s.check = command
	if out.Failed {
		s.failed = out.Text
		return done("The check is registered. It fails now:\n" + out.Text)
	}
	s.failed = ""
	return done("The check is registered. It passes now.")
}

// runCheck runs the check after a round that changed a file, shown as a call of check, and
// says how it went, for the round's last result.
func (s *Session) runCheck(ctx context.Context, ev Events) string {
	s.calls++
	c := Call{ID: fmt.Sprintf("call_%d", s.calls), Name: "check", What: s.check, Args: map[string]any{"command": s.check}}
	if ev.Call != nil {
		ev.Call(c)
	}
	out, _ := s.cfg.command(ctx, s.check, s.cfg.Timeout, checkLines, checkBytes)
	if ev.Result != nil {
		ev.Result(c, out)
	}
	if out.Failed {
		s.failed = out.Text
		return fmt.Sprintf("The check (%s) fails:\n%s", s.check, out.Text)
	}
	s.failed = ""
	return fmt.Sprintf("The check (%s) passes. If the task is done, stop calling tools and answer.", s.check)
}
