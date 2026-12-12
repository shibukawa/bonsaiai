package llm

import "io"

// HostTensored is a model with tensors the host reads from the checkpoint beside those of the
// programs (Tensors): the experts of a HostRouted model. Inventory checks them as well, so that
// a checkpoint that holds them in another form does not pass as whole.
type HostTensored interface {
	HostTensors() map[string][]int
}

// Repacked is a model whose checkpoint holds tensors otherwise than its release does, in a form
// the conversions do not read (gpt-oss saved by Transformers with its experts unpacked to bf16):
// such a checkpoint is written again in the release's form first, and converted from that.
type Repacked interface {
	// Unpacked says what of the checkpoint is to be written again.
	Unpacked() string
	// Repack writes the checkpoint in directory dir again into out, unless out has it whole.
	Repack(dir, out string, log io.Writer) error
}
