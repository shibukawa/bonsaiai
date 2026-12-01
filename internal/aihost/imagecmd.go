package aihost

import (
	"context"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/imagecmd"
	"github.com/shibukawa/bonsaiai/internal/imagewire"
)

// bonsaiai-image's questions that are not a model (internal/imagewire.Host), answered in the
// engine with its definitions and cache (internal/imagecmd).

var _ imagewire.Host = (*Host)(nil)

// ImageList writes bonsaiai-image's list of the models of kinds.
func (h *Host) ImageList(ctx context.Context, kinds []string, vendor string, out func([]byte)) error {
	return imagecmd.List(writer(out, false), vendor, kinds...)
}

// ImagePicked writes why name picks its model.
func (h *Host) ImagePicked(ctx context.Context, name string, log func([]byte)) error {
	return imagecmd.Picked(name, writer(log, false))
}

// ImageExport is the model an export's directory runs as.
func (h *Host) ImageExport(ctx context.Context, dir string) (ai.Definition, error) {
	return imagecmd.Export(dir)
}

// ImageConvert converts an Anima checkpoint into an export (bonsaiai-image convert), its log at
// the client.
func (h *Host) ImageConvert(ctx context.Context, c imagewire.Convert, live bool, log func([]byte)) error {
	h.logf("bonsaiai-image convert %s for a client", c.Out)
	return imagecmd.Convert(c, writer(log, live))
}
