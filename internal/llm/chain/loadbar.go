package chain

import (
	"context"
	"io"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

type loadBarsKey struct{}

// WithLoadBars has each program Open, OpenWith, OpenOn and Share load under ctx draw a load bar on
// w ("  loading NAME", airole.ProgramName): its first load compiles it for the NPU, minutes for some,
// and ai.Plan's row of the model shows each program's by the bar's name (its parts). It is asked
// for by the roles whose packages load their programs without bars of their own (the vision,
// speech and sound roles, 2026-12-01); those that draw their own (chat, the image generators) do
// not, so that a program has one bar. w nil draws none.
func WithLoadBars(ctx context.Context, w io.Writer) context.Context {
	if w == nil {
		return ctx
	}
	return context.WithValue(ctx, loadBarsKey{}, w)
}

// loadBar starts the load bar of the program at path when ctx asks for one (WithLoadBars); done
// ends it, failed when err is not nil. Nothing is drawn without.
func loadBar(ctx context.Context, path string) (done func(err error)) {
	w, _ := ctx.Value(loadBarsKey{}).(io.Writer)
	if w == nil {
		return func(error) {}
	}
	label := "  loading " + airole.ProgramName(path)
	if _, fn := llm.SplitFunction(path); fn != "" {
		label += "#" + fn
	}
	bar := console.NewLoadBar(w, label, llm.ProgramBytes(path))
	return func(err error) {
		if err != nil {
			bar.Failed("failed")
			return
		}
		bar.Done(console.Duration(bar.Elapsed()))
	}
}
