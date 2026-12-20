package coding

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// blind is a script that reads no images, as the engine says it (text.ErrMedia).
type blind struct{ script }

func (b *blind) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	for _, m := range msgs {
		if len(m.Media) > 0 {
			return 0, fmt.Errorf("%w: blind reads no images; a model that does: LFM3-VL-2B", text.ErrMedia)
		}
	}
	return b.script.Count(ctx, msgs, o)
}

// The images of a task go with its message; a model that does not read them is an error that
// leaves the conversation as it was, and the next task runs.
func TestRunMedia(t *testing.T) {
	img := []text.Media{{Data: []byte("\x89PNG\r\n\x1a\n")}}
	m := &script{answers: []text.Answer{said("A cat.")}}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.RunMedia(context.Background(), "what is this?", img, Events{}); err != nil || got != "A cat." {
		t.Fatalf("RunMedia = %q, %v", got, err)
	}
	if u := m.seen[0][1]; u.Role != "user" || len(u.Media) != 1 || u.Text != "what is this?" {
		t.Errorf("the task's message %+v", u)
	}

	b := &blind{script{answers: []text.Answer{said("Hello.")}}}
	s, err = New(b, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.RunMedia(context.Background(), "what is this?", img, Events{}); !errors.Is(err, text.ErrMedia) {
		t.Fatalf("an image to a model without vision: %v", err)
	}
	if n := len(s.Messages()); n != 1 {
		t.Errorf("%d messages after the refused task, want the system prompt alone", n)
	}
	if got, err := s.Run(context.Background(), "hi", Events{}); err != nil || got != "Hello." {
		t.Errorf("the next task: %q, %v", got, err)
	}
}

// An image read goes to the model in a user message after the round's results; a model that
// does not read it is told so in the result and the task goes on.
func TestReadImage(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cat.png"), png, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "blob.bin"), []byte{1, 0, 2}, 0o644); err != nil {
		t.Fatal(err)
	}
	m := &script{answers: []text.Answer{calls(call("read", map[string]any{"path": "cat.png"})), said("A cat.")}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "what is in cat.png?", Events{}); err != nil || got != "A cat." {
		t.Fatalf("Run = %q, %v", got, err)
	}
	last := m.seen[1]
	tool, shown := last[len(last)-2], last[len(last)-1]
	if tool.Role != "tool" || !strings.Contains(tool.Text, "cat.png is an image, image/png") {
		t.Errorf("the result %+v", tool)
	}
	if shown.Role != "user" || len(shown.Media) != 1 || string(shown.Media[0].Data) != string(png) || shown.Text != "Above: the image of cat.png that read returned." {
		t.Errorf("the image's message %+v", shown)
	}
	if out := s.read(context.Background(), map[string]any{"path": "blob.bin"}); !out.Failed || len(out.Media) > 0 {
		t.Errorf("a binary file read: %+v", out)
	}
	// WebP is not what the vision encoders decode: a binary file, not an image
	webp := append([]byte("RIFF\x10\x00\x00\x00WEBPVP8 "), 0, 0, 0, 0)
	if err := os.WriteFile(filepath.Join(dir, "a.webp"), webp, 0o644); err != nil {
		t.Fatal(err)
	}
	if out := s.read(context.Background(), map[string]any{"path": "a.webp"}); !out.Failed || len(out.Media) > 0 {
		t.Errorf("a WebP file read: %+v", out)
	}

	b := &blind{script{answers: []text.Answer{calls(call("read", map[string]any{"path": "cat.png"})), said("I cannot see it.")}}}
	s, err = New(b, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	var notes []string
	if got, err := s.Run(context.Background(), "what is in cat.png?", Events{Note: func(n string) { notes = append(notes, n) }}); err != nil || got != "I cannot see it." {
		t.Fatalf("Run without vision = %q, %v", got, err)
	}
	last = b.seen[1]
	if tool := last[len(last)-1]; tool.Role != "tool" || !strings.Contains(tool.Text, "Not shown to you: blind reads no images; a model that does: LFM3-VL-2B. Tell the user so.") {
		t.Errorf("the result without vision %+v", tool)
	}
	if len(notes) != 1 || !strings.Contains(notes[0], "LFM3-VL-2B") {
		t.Errorf("notes %q", notes)
	}
}

func TestMediaWords(t *testing.T) {
	img, clip := text.Media{}, text.Media{Audio: true}
	for _, c := range []struct {
		media []text.Media
		want  string
	}{{[]text.Media{img}, "image"}, {[]text.Media{img, img}, "images"}, {[]text.Media{clip}, "clip"}, {[]text.Media{clip, clip}, "clips"}, {[]text.Media{img, clip}, "images and clips"}} {
		if got := mediaWords(c.media); got != c.want {
			t.Errorf("%d media: %q, want %q", len(c.media), got, c.want)
		}
	}
}

// seeing is a script that reads images.
type seeing struct{ script }

func (*seeing) Images() bool { return true }
func (*seeing) Audio() bool  { return false }

// read's declaration says it shows images to a model that reads them, and is as it was for one
// that does not.
func TestReadDeclaration(t *testing.T) {
	desc := func(m Model) (string, string) {
		s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"read"}})
		if err != nil {
			t.Fatal(err)
		}
		return s.Tools()[0].Description, s.System()
	}
	plain, sys := desc(&script{})
	if !strings.Contains(plain, "Read a text file. Returns up to 200 lines") || strings.Contains(sys, "look at an image") {
		t.Errorf("a model without vision: %s\n%s", plain, sys)
	}
	seen, sys := desc(&seeing{})
	if !strings.Contains(seen, "or an image (PNG, JPEG, HEIC, ...) or a video (MP4, MOV, WebM: pictures of it), which you are then shown") || !strings.Contains(sys, "To look at an image or a video, read it by its exact name.") {
		t.Errorf("a model with vision: %s\n%s", seen, sys)
	}
}

// picky reads every image but one whose data is "bad", as a decoder refuses a file.
type picky struct{ script }

func (p *picky) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	for _, m := range msgs {
		for _, md := range m.Media {
			if string(md.Data) == "bad" {
				return 0, fmt.Errorf("%w: image: unknown format", text.ErrMedia)
			}
		}
	}
	return p.script.Count(ctx, msgs, o)
}

// An image the model cannot read leaves the round's others shown; its result says why.
func TestShowEach(t *testing.T) {
	m := &picky{}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	s.msgs = append(s.msgs, text.Message{Role: "tool", Name: "a", Text: "a"}, text.Message{Role: "tool", Name: "b", Text: "b"})
	s.show(context.Background(), []shownMedia{
		{at: 1, tool: "a", media: []text.Media{{Data: []byte("bad")}}},
		{at: 2, tool: "b", media: []text.Media{{Data: []byte("good")}}},
	}, Events{})
	last := s.msgs[len(s.msgs)-1]
	if last.Role != "user" || len(last.Media) != 1 || string(last.Media[0].Data) != "good" || last.Text != "Above: the image that b returned." {
		t.Errorf("shown %+v", last)
	}
	if !strings.Contains(s.msgs[1].Text, "Not shown to you: image: unknown format") || strings.Contains(s.msgs[2].Text, "Not shown") {
		t.Errorf("results %q, %q", s.msgs[1].Text, s.msgs[2].Text)
	}
}

// A conversation keeps its latest images and clips, as many as a prompt holds.
func TestKeepMediaInSession(t *testing.T) {
	s, err := New(&script{}, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	for i := range text.MaxMedia + 3 {
		s.msgs = append(s.msgs, text.Message{Role: "user", Media: []text.Media{{Data: []byte{byte(i)}}}})
	}
	if err := s.fit(context.Background()); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, m := range s.msgs {
		n += len(m.Media)
	}
	if n != text.MaxMedia || !strings.Contains(s.msgs[1].Text, "no longer shown") || len(s.msgs[len(s.msgs)-1].Media) != 1 {
		t.Errorf("%d media kept", n)
	}
}

// capped refuses a conversation of more images and clips than a prompt holds, as the engine does.
type capped struct{ script }

func (c *capped) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	n := 0
	for _, m := range msgs {
		n += len(m.Media)
	}
	if n > text.MaxMedia {
		return 0, fmt.Errorf("%w: %d images and clips, at most %d", text.ErrMedia, n, text.MaxMedia)
	}
	return c.script.Count(ctx, msgs, o)
}

// The image a read returns when the conversation holds text.MaxMedia already is shown, the oldest
// a note in its place: not the new one refused (an agent reading 18 cards saw 16, 2026-12-20).
func TestShowOverKept(t *testing.T) {
	s, err := New(&capped{}, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	for i := range text.MaxMedia {
		s.msgs = append(s.msgs, text.Message{Role: "user", Media: []text.Media{{Data: []byte{byte(i)}}}})
	}
	s.msgs = append(s.msgs, text.Message{Role: "tool", Name: "read", Text: "new.png is an image"})
	at := len(s.msgs) - 1
	s.show(context.Background(), []shownMedia{{at: at, tool: "read", media: []text.Media{{Data: []byte("new")}}}}, Events{})
	n := 0
	for _, m := range s.msgs {
		n += len(m.Media)
	}
	last := s.msgs[len(s.msgs)-1]
	if n != text.MaxMedia || len(last.Media) != 1 || string(last.Media[0].Data) != "new" ||
		!strings.Contains(s.msgs[1].Text, "no longer shown") || strings.Contains(s.msgs[at].Text, "Not shown") {
		t.Errorf("%d media, the last %+v, the result %q", n, last, s.msgs[at].Text)
	}
}

// A file that starts as an MP4 but is no video nor sound (a camera's raw picture) is a binary file.
func TestReadOtherISOBMFF(t *testing.T) {
	dir := t.TempDir()
	cr3 := append([]byte{0, 0, 0, 24}, []byte("ftypcrx \x00\x00\x00\x01crx isom\x00\x00\x00\x00")...)
	if err := os.WriteFile(filepath.Join(dir, "a.cr3"), cr3, 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := New(&script{}, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if out := s.read(context.Background(), map[string]any{"path": "a.cr3"}); !out.Failed || len(out.Media) > 0 || !strings.Contains(out.Text, "binary") {
		t.Errorf("a.cr3: %+v", out)
	}
}

// The images sent with a task stay with it when the task is compacted into notes.
func TestCompactKeepsTaskMedia(t *testing.T) {
	dir := project(t)
	line := strings.Repeat("x", 79) + "\n"
	for name, n := range map[string]int{"small.txt": 20, "big.txt": 25} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(strings.Repeat(line, n)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "small.txt"})),
		calls(call("read", map[string]any{"path": "big.txt"})),
		said("NOTES: two files of x."),
		said("done"),
	}}
	s, err := New(m, Config{Dir: dir, Reserve: 1})
	if err != nil {
		t.Fatal(err)
	}
	base, _ := s.Count(context.Background())
	s.cfg.ContextLimit = base + 900
	img := []text.Media{{Data: []byte("\x89PNG\r\n\x1a\n")}}
	if got, err := s.RunMedia(context.Background(), "read the two files", img, Events{}); err != nil || got != "done" {
		t.Fatalf("RunMedia = %q, %v", got, err)
	}
	if last := m.seen[len(m.seen)-1]; len(m.seen) != 4 || !strings.Contains(last[1].Text, "NOTES:") || len(last[1].Media) != 1 {
		t.Errorf("after the compaction the task is %+v", last[1])
	}
}
