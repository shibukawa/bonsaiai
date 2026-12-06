// Command qnnc is qnnprep's x86-64 helper: it reads a qnnprep.Request as JSON on standard input
// and compiles its jobs with QAIRT's x86-64 compiler (qnnprep.Compile), writing its progress on
// standard output. Windows on Arm runs it under its emulation (qnnprep.Run builds it with
// GOARCH=amd64).
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/signal"

	"github.com/shibukawa/bonsaiai/internal/qnn/qnnprep"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	var req qnnprep.Request
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		fmt.Fprintln(os.Stderr, "qnnc: the request:", err)
		os.Exit(2)
	}
	if err := qnnprep.Compile(ctx, req, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "qnnc:", err)
		os.Exit(1)
	}
}
