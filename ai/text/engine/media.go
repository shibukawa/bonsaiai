package engine

import (
	"crypto/sha256"
	"fmt"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/aieng"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// checkMedia refuses, before the model reads anything, the images and clips of msgs that the model
// does not read (a text.ErrMedia naming the models of the definitions that do), and more of them
// than a prompt holds (text.MaxMedia). Nothing turns them into text for the model (an OCR, a
// transcription): an app that wants that asks those models itself.
func (c *chatter) checkMedia(msgs []text.Message) error {
	images, audio := false, false
	seen := map[[32]byte]bool{}
	add := func(md text.Media) {
		images, audio = images || !md.Audio, audio || md.Audio
		seen[sha256.Sum256(append([]byte(md.URL), md.Data...))] = true
	}
	for _, m := range msgs {
		for _, md := range m.Media {
			add(md)
		}
		for _, p := range m.Parts {
			if p.Media != nil {
				add(*p.Media)
			}
		}
	}
	if len(seen) > text.MaxMedia {
		return fmt.Errorf("%w: %d images and clips in the conversation; a prompt holds at most %d (text.KeepMedia drops the oldest)", text.ErrMedia, len(seen), text.MaxMedia)
	}
	switch {
	case images && !c.Images():
		return unreadable(c.model, "images", "vision")
	case audio && !c.Audio():
		return unreadable(c.model, "audio", "audio")
	}
	return nil
}

// unreadable is the error of model given what it does not read (images, audio): the models with
// feature (vision, audio) that this machine's definitions have, the use's pick first.
func unreadable(model, what, feature string) error {
	msg := fmt.Sprintf("%s reads no %s", model, what)
	if e, err := aieng.Get(); err == nil {
		models, _, _, _ := e.Table()
		pick := ""
		if m, _, ok, err := e.Pick(feature, e.MachineMemory()); ok && err == nil {
			pick = m.Name
		}
		if r := readers(models, feature, pick); len(r) > 0 {
			msg += "; a model that does: " + strings.Join(r, ", ")
		}
	}
	return fmt.Errorf("%w: %s", text.ErrMedia, msg)
}

// readers are the chat models of models with feature, not in development: pick (the model the use
// named feature picks on this machine) first, said so.
func readers(models []catalog.Model, feature, pick string) []string {
	var out []string
	for _, m := range models {
		if m.Kind != catalog.KindChat || m.Develop || !slices.Contains(m.Features, feature) {
			continue
		}
		if m.Name == pick {
			// the use is a model's name for every way of asking: --model, the API's model
			out = slices.Insert(out, 0, fmt.Sprintf("%s (the use %s)", m.Name, feature))
			continue
		}
		out = append(out, m.Name)
	}
	return out
}
