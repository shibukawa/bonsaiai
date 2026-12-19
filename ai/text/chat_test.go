package text

import (
	"strings"
	"testing"
)

// KeepMedia keeps the latest images and clips, in Media and in Parts, and leaves a note for each
// taken out; the messages given are not changed.
func TestKeepMedia(t *testing.T) {
	img := func(b byte) Media { return Media{Data: []byte{b}} }
	p := img(3)
	msgs := []Message{
		{Role: "user", Text: "a", Media: []Media{img(1), {Audio: true, Data: []byte{2}}}},
		{Role: "user", Parts: []Part{{Text: "b"}, {Media: &p}}},
		{Role: "user", Text: "c", Media: []Media{img(4), img(5)}},
	}
	out, n := KeepMedia(msgs, 3)
	if n != 2 {
		t.Fatalf("%d taken out, want 2", n)
	}
	if len(out[0].Media) != 0 || out[0].Text != "[an image no longer shown] [a clip no longer shown]\na" {
		t.Errorf("first %+v", out[0])
	}
	if out[1].Parts[1].Media == nil || len(out[2].Media) != 2 {
		t.Errorf("the latest 3 not kept: %+v %+v", out[1], out[2])
	}
	if len(msgs[0].Media) != 2 {
		t.Error("the messages given were changed")
	}
	out, n = KeepMedia(msgs, 2)
	if n != 3 || out[1].Parts[1].Media != nil || !strings.Contains(out[1].Parts[1].Text, "no longer shown") {
		t.Errorf("keep 2: %d, %+v", n, out[1])
	}
	if _, n := KeepMedia(msgs, 16); n != 0 {
		t.Errorf("keep 16: %d taken out", n)
	}
}
