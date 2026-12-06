package llm

// (Not in the exports' CodeHash (model-recipes.yaml apple.code names arch.go, not this file): what
// the host gives a program per token, read at run time, not by the conversion.)

// ContextInputs is a model whose program takes inputs the host computes per token from the
// tokens before it as well (Qwen4's n-gram embedding: a token's rows of a table found from it and
// the two before it). As TokenInputs', they follow x in a token's row (decode.Session.Step), and
// their table stays on the host: a file of the model's own beside its config.json, which
// OpenContextRows reads.
type ContextInputs interface {
	// ContextInputs are the inputs, in a row's order; Table names their file.
	ContextInputs() []TokenInput
	// OpenContextRows opens the inputs' tables in dir.
	OpenContextRows(dir string) (ContextRows, error)
}

// ContextRows computes the ContextInputs' values of a token.
type ContextRows interface {
	// Row appends to dst the inputs' values of the last token of history, the sequence from its
	// start up to and including that token (only its end is read), and returns dst. It may run in
	// several goroutines at once (a prompt chunk's rows are computed in parallel).
	Row(dst []float32, history []int32) []float32
	Close() error
}
