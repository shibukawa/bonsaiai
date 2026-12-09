package llm

import (
	"fmt"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

// PackExperts writes the experts the parts of the manifest at path (out.parts.json) run on the
// host (experts.HostRecord) as a pack beside the manifest (experts.WritePack: their tensors as
// the checkpoint has them, in one file), and names the pack in the manifest in place of the
// checkpoint, relative to it: an export that runs from its own files alone, wherever it is taken.
// It is for the few experts of a program beside a model's (Qwen4's multi-token prediction layer:
// one layer's, 0.4 GB); a model's own are a pack of the cache, which its programs of every
// cache share (chat.prepareHostExperts).
func PackExperts(path string) error {
	m, err := readManifest(path)
	if err != nil {
		return err
	}
	if m.Experts == nil || m.Experts.Host == nil {
		return fmt.Errorf("llm: %s has no experts the host runs", path)
	}
	if err := experts.WritePack(m.Experts.Host, filepath.Dir(path)); err != nil {
		return err
	}
	e, h := *m.Experts, *m.Experts.Host
	h.Checkpoint = experts.PackFile
	e.Host = &h
	m.Experts = &e
	return WriteManifest(path, m)
}
