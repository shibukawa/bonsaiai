package engine

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// The models named for an image a model does not read: the chat models with the feature, not
// in development, the use's pick first with how to ask for it.
func TestReaders(t *testing.T) {
	models := []catalog.Model{
		{Name: "LFM3-1.7B", Kind: catalog.KindChat, Features: []string{"tools"}},
		{Name: "LFM3-Omni-2B", Kind: catalog.KindChat, Features: []string{"vision", "audio"}},
		{Name: "LFM3-VL-2B", Kind: catalog.KindChat, Features: []string{"vision"}},
		{Name: "VL-dev", Kind: catalog.KindChat, Features: []string{"vision"}, Develop: true},
		{Name: "d1-Omni-2B", Kind: catalog.KindDecision, Features: []string{"vision"}},
	}
	if got, want := readers(models, "vision", "LFM3-VL-2B"), []string{"LFM3-VL-2B (the use vision)", "LFM3-Omni-2B"}; !slices.Equal(got, want) {
		t.Errorf("vision: %q, want %q", got, want)
	}
	if got, want := readers(models, "audio", ""), []string{"LFM3-Omni-2B"}; !slices.Equal(got, want) {
		t.Errorf("audio: %q, want %q", got, want)
	}
	err := unreadable("LFM3-1.7B", "images", "vision")
	if !errors.Is(err, text.ErrMedia) || !strings.Contains(err.Error(), "LFM3-1.7B reads no images") {
		t.Errorf("unreadable: %v", err)
	}
}

// More different images and clips than a prompt holds are refused before the model is asked, and
// a raw prompt takes none.
func TestMediaLimits(t *testing.T) {
	var msgs []text.Message
	for i := range text.MaxMedia + 1 {
		msgs = append(msgs, text.Message{Role: "user", Media: []text.Media{{Data: []byte{byte(i)}}}})
	}
	if err := (&chatter{}).checkMedia(msgs); !errors.Is(err, text.ErrMedia) || !strings.Contains(err.Error(), "at most 16") {
		t.Errorf("%d images: %v", len(msgs), err)
	}
	if _, err := rawPrompt([]text.Message{{Role: "user", Text: "x", Media: []text.Media{{Data: []byte{1}}}}}, text.ChatOptions{Raw: true}); !errors.Is(err, text.ErrMedia) {
		t.Errorf("a raw prompt with an image: %v", err)
	}
}
