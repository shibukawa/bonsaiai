package ai

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
)

// logTool is macOS's log command.
const logTool = "/usr/bin/log"

// startCompileLog reads the Neural Engine compiler's log (log stream, its lines of procedures)
// until ctx ends, which kills the command; nil when it cannot (no log command, it would not
// start) or BONSAIAI_DEV=prepare.compilelog=off. The lines are read on a goroutine of their own:
// a compile never waits for them (log stream waits, when they are not read). The predicate
// leaves the service's other lines in logd, and a prepare's whole compile is a few hundred.
func startCompileLog(ctx context.Context) *compileLog {
	if devenv.IsOff("prepare.compilelog") {
		return nil
	}
	if _, err := os.Stat(logTool); err != nil {
		return nil
	}
	cmd := exec.CommandContext(ctx, logTool, "stream", "--style", "compact",
		"--predicate", `process == "ANECompilerService" AND eventMessage CONTAINS "procedure"`)
	cmd.WaitDelay = time.Second
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil
	}
	if err := cmd.Start(); err != nil {
		return nil
	}
	l := newCompileLog()
	go func() {
		defer close(l.exited)
		sc := bufio.NewScanner(out)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		for sc.Scan() {
			l.feed(sc.Text(), time.Now())
		}
		cmd.Wait()
	}()
	return l
}
