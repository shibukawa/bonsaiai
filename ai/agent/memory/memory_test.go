package memory

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var ctx = context.Background()

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

func TestFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "memory.jsonl")
	f := must(OpenFile(path))
	a, _ := f.Add(ctx, "Tests run with make check.")
	b, _ := f.Add(ctx, "  The user   writes commit messages in Japanese. ")
	if again, _ := f.Add(ctx, "tests run with MAKE CHECK."); again.ID != a.ID {
		t.Errorf("the same note again got %d, want %d", again.ID, a.ID)
	}
	if _, err := f.Add(ctx, strings.Repeat("x", MaxNote+1)); err == nil {
		t.Error("a note too long was kept")
	}
	if err := f.Forget(ctx, a.ID); err != nil {
		t.Fatal(err)
	}
	if err := f.Forget(ctx, a.ID); !errors.Is(err, ErrNoNote) {
		t.Errorf("a note forgotten twice: %v", err)
	}
	c, _ := f.Add(ctx, "Deploy with ./deploy.sh.")
	os.WriteFile(path, append(must(os.ReadFile(path)), []byte(`{"id":9,"te`)...), 0o644) // cut by a crash

	f2 := must(OpenFile(path))
	got := must(f2.Notes(ctx))
	if len(got) != 2 || got[0].ID != b.ID || got[0].Text != "The user writes commit messages in Japanese." || got[1].ID != c.ID {
		t.Fatalf("notes read back: %+v", got)
	}
	if d, _ := f2.Add(ctx, "New."); d.ID != c.ID+1 {
		t.Errorf("next id %d, want %d", d.ID, c.ID+1)
	}
}

func TestDir(t *testing.T) {
	d := Dir(filepath.Join(t.TempDir(), "memory"))
	if names, err := d.Names(ctx); err != nil || len(names) != 0 {
		t.Fatalf("no directory: %v %v", names, err)
	}
	s := must(d.Open(ctx, "bonsaiai"))
	must(s.Add(ctx, "a note"))
	must(d.Open(ctx, "empty")) // not made until a note is added
	must(must(d.Open(ctx, "日本語")).Add(ctx, "メモ"))
	if names := must(d.Names(ctx)); !slices.Equal(names, []string{"bonsaiai", "日本語"}) {
		t.Errorf("names %v", names)
	}
	for _, bad := range []string{"", "../x", "a/b", ".hidden", "a b", strings.Repeat("x", 65)} {
		if _, err := d.Open(ctx, bad); err == nil {
			t.Errorf("%q opened", bad)
		}
	}
}

func TestNameFor(t *testing.T) {
	for dir, want := range map[string]string{"/home/u/src/bonsaiai": "bonsaiai", "/w/my app": "my-app", "/w/.dot": "dot", "/": "default", "/w/プロジェクト": "プロジェクト"} {
		if got := NameFor(dir); got != want {
			t.Errorf("NameFor(%q) = %q, want %q", dir, got, want)
		}
	}
}

func TestCore(t *testing.T) {
	notes := []Note{{ID: 1, Text: "first note here"}, {ID: 2, Text: "second note here"}, {ID: 3, Text: "third note here"}}
	core, rest := Core(notes, 2*(len("second note here")+8))
	if len(core) != 2 || core[0].ID != 2 || core[1].ID != 3 || len(rest) != 1 {
		t.Errorf("core %v rest %v", core, rest)
	}
	if p := Prompt(core); p != "\n\nNotes kept from earlier conversations (follow them):\n- [2] second note here\n- [3] third note here" {
		t.Errorf("prompt %q", p)
	}
}

func TestSearch(t *testing.T) {
	notes := []Note{
		{ID: 1, Text: "The staging server is staging.example.com."},
		{ID: 2, Text: "テストは make check で実行する。"},
		{ID: 3, Text: "The user prefers tabs over spaces."},
		{ID: 4, Text: "本番環境へのデプロイは金曜日に行わない。"},
	}
	for q, want := range map[string]int{"what is the staging server?": 1, "テストを実行して": 2, "tabs or spaces?": 3, "デプロイしていい？": 4} {
		got := Search(notes, q, 1)
		if len(got) != 1 || got[0].ID != want {
			t.Errorf("%q: %v, want note %d", q, got, want)
		}
	}
	if got := Search(notes, "zzz", 3); len(got) != 0 {
		t.Errorf("no word in common: %v", got)
	}
}

func TestTerms(t *testing.T) {
	if got := strings.Join(Terms("Run make_check 2回 テスト"), " "); got != "run make_check 2 回 テス スト" {
		t.Errorf("terms: %q", got)
	}
}

func TestTools(t *testing.T) {
	f := must(OpenFile(filepath.Join(t.TempDir(), "m")))
	if got := Remember(ctx, f, " Use  Go 1.26. "); got != "Kept as note [1]." {
		t.Errorf("remember: %q", got)
	}
	if got := Remember(ctx, f, ""); !strings.HasPrefix(got, "Not kept") {
		t.Errorf("remember empty: %q", got)
	}
	if got := Forget(ctx, f, 7); got != "There is no note [7]." {
		t.Errorf("forget: %q", got)
	}
	if got := Forget(ctx, f, 1); got != "Note [1] dropped." {
		t.Errorf("forget: %q", got)
	}
	if !AsksToRemember("このコマンドを覚えておいて") || AsksToRemember("run the tests") {
		t.Error("AsksToRemember")
	}
}
