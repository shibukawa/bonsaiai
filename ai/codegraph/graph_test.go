package codegraph

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// write makes the files under a new directory.
func write(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, content := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

var game = map[string]string{
	"go.mod": "module example.com/game\n\ngo 1.22\n",
	"main.go": `package main

import "example.com/game/board"

func main() {
	g := board.New(3)
	g.Move(1, 1)
	run(g)
}

func run(g *board.Board) { g.Move(0, 0) }
`,
	"board/board.go": `package board

import "fmt"

// Board is the grid of the game. It has cells.
type Board struct {
	cells []int
	log   *Log
}

// New makes a board of n by n cells.
func New(n int) *Board { return &Board{cells: make([]int, n*n), log: &Log{}} }

// Move puts a stone.
func (b *Board) Move(x, y int) bool {
	b.log.Add(fmt.Sprint(x, y))
	return b.free(x, y)
}

func (b *Board) free(x, y int) bool { return b.cells[y*3+x] == 0 }

// Log records the moves.
type Log struct{ moves []string }

func (l *Log) Add(m string) { l.moves = append(l.moves, m) }

// Add of another type, which b.log.Add is not.
type Other struct{}

func (Other) Add(m string) {}
`,
	"board/board_test.go": `package board

import "testing"

func TestMove(t *testing.T) {
	if !New(3).Move(1, 1) {
		t.Fatal("taken")
	}
}

func TestFreeCells(t *testing.T) {}
`,
}

func names(syms []*Symbol) []string {
	var out []string
	for _, s := range syms {
		out = append(out, s.Qual())
	}
	return out
}

func users(g *Graph, s *Symbol) []string {
	es, _ := g.Uses(s)
	var out []string
	for _, e := range es {
		out = append(out, e.From.Qual())
	}
	return out
}

func one(t *testing.T, g *Graph, name string) *Symbol {
	t.Helper()
	syms := g.Lookup(name)
	if len(syms) != 1 {
		t.Fatalf("Lookup(%q) = %v", name, names(syms))
	}
	return syms[0]
}

// Calls are resolved by package (board.New), by receiver (g := board.New(): its result's type),
// through a field (b.log.Add: Log's, not Other's), within the package (b.free), and tests reach
// what they call and what is named after them.
func TestGraph(t *testing.T) {
	g, err := Build(write(t, game))
	if err != nil {
		t.Fatal(err)
	}
	move := one(t, g, "Board.Move")
	if move.File != "board/board.go" || move.Kind != Method || move.Sig != "func (b *Board) Move(x, y int) bool" || move.Doc != "Move puts a stone." {
		t.Errorf("Move: %+v", *move)
	}
	if got := users(g, move); !slices.Equal(got, []string{"main", "run", "TestMove"}) { // the code before the tests
		t.Errorf("users of Move: %v", got)
	}
	var calls []string
	for _, e := range g.Calls(move) {
		calls = append(calls, e.To.Qual())
	}
	if !slices.Equal(calls, []string{"Log.Add", "Board.free"}) {
		t.Errorf("calls of Move: %v", calls)
	}
	if got := users(g, one(t, g, "Other.Add")); len(got) != 0 {
		t.Errorf("users of Other.Add: %v", got)
	}
	if got := names(g.Tests(one(t, g, "free"))); !slices.Equal(got, []string{"TestMove", "TestFreeCells"}) {
		t.Errorf("tests of free: %v", got)
	}
	if got := names(g.Impact(one(t, g, "Log.Add"), 2)); !slices.Equal(got, []string{"Board.Move", "TestMove", "main", "run"}) {
		t.Errorf("impact of Log.Add: %v", got)
	}
	for _, q := range []string{"board.New", "New()", "func New", "board.Board.Move", "(*Board).Move", "board.move"} {
		if got := g.Lookup(q); len(got) != 1 {
			t.Errorf("Lookup(%q) = %v", q, names(got))
		}
	}
	if got := g.Lookup("board/board_test.go"); !slices.Equal(names(got), []string{"TestMove", "TestFreeCells"}) {
		t.Errorf("a file: %v", names(got))
	}
}

// Explore shows a name's source with its uses and tests, lists a file's names, finds names by
// words, and reads a changed file again.
func TestExplore(t *testing.T) {
	dir := write(t, game)
	g, err := Build(dir)
	if err != nil {
		t.Fatal(err)
	}
	out, shown := g.Explore("Board.Move", ExploreOptions{})
	for _, want := range []string{
		"board/board.go lines 15-18, method Board.Move:\n// Move puts a stone.\nfunc (b *Board) Move(x, y int) bool {\n",
		"Used by: main.main (main.go:7); main.run (main.go:11); TestMove (board/board_test.go:6)",
		"Uses: Log.Add; Board.free",
		"Tests: TestMove (board/board_test.go:5)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("Move: no %q in\n%s", want, out)
		}
	}
	if !slices.Equal(shown, []string{"board/board.go"}) {
		t.Errorf("shown: %v", shown)
	}
	// words: the best match's source (a comment's word, a phrase of a name's words)
	if out, _ := g.Explore("stone", ExploreOptions{}); !strings.HasPrefix(out, "board/board.go lines 15-18, method Board.Move:") {
		t.Errorf("words:\n%s", out)
	}
	if out, _ := g.Explore("board move", ExploreOptions{}); !strings.HasPrefix(out, "board/board.go lines 15-18, method Board.Move:") {
		t.Errorf("a phrase:\n%s", out)
	}
	// a directory: its files and their names
	if out, _ := g.Explore("board/", ExploreOptions{}); !strings.Contains(out, "Code in board (package board):\nboard.go: type Board, New, Board.Move, Board.free, type Log, Log.Add, type Other, Other.Add\nand 1 test files") {
		t.Errorf("a directory:\n%s", out)
	}
	// a name many things have: the most used one's source, the others listed
	if out, _ := g.Explore("Add", ExploreOptions{}); !strings.HasPrefix(out, "board/board.go lines 25-25, method Log.Add:") || !strings.Contains(out, "Also matching (explore NAME for its code):\n  Other.Add ") {
		t.Errorf("many:\n%s", out)
	}
	if out, _ := g.Explore("nothing_here", ExploreOptions{}); !strings.HasPrefix(out, `No code here matches "nothing_here". The directories with code: . (1 files), board (1 files)`) {
		t.Errorf("none:\n%s", out)
	}
	// a file: its declarations with their lines
	if out, _ := g.Explore("board/board.go", ExploreOptions{}); !strings.HasPrefix(out, "board/board.go declares:\n  line 6: type Board struct\n  line 12: func New(n int) *Board\n") {
		t.Errorf("a file:\n%s", out)
	}
	// Brief: a name's definition and users; a word's names
	if got := g.Brief("free", 300); got != "Board.free is defined at board/board.go:20: func (b *Board) free(x, y int) bool. Used by Board.Move (board/board.go:17)" {
		t.Errorf("Brief(free) = %q", got)
	}
	if got := g.Brief("stone", 300); !strings.HasPrefix(got, "code named like stone: Board.Move (board/board.go:15)") {
		t.Errorf("Brief(stone) = %q", got)
	}
	// a change on the disk is read before the next query
	p := filepath.Join(dir, "main.go")
	src, _ := os.ReadFile(p)
	later := time.Now().Add(time.Second)
	os.WriteFile(p, []byte(strings.Replace(string(src), "run(g)\n", "run(g)\n\tstart(g)\n", 1)+"\nfunc start(g *board.Board) { g.Move(2, 2) }\n"), 0o644)
	os.Chtimes(p, later, later)
	if out, _ := g.Explore("Board.Move", ExploreOptions{}); !strings.Contains(out, "main.start (main.go:14)") {
		t.Errorf("after the change:\n%s", out)
	}
}

// Map lists each file with its declarations, those others use first when it has no room for
// all.
func TestMap(t *testing.T) {
	g, err := Build(write(t, game))
	if err != nil {
		t.Fatal(err)
	}
	want := "board/board.go: type Board struct; New(n int) *Board; (b *Board) Move(x, y int) bool; (b *Board) free(x, y int) bool; type Log struct; (l *Log) Add(m string); type Other struct; (Other) Add(m string)\nmain.go: main(); run(g *board.Board)"
	if got := g.Map(1000); got != want {
		t.Errorf("Map:\n%s\nwant\n%s", got, want)
	}
	if got := g.Map(80); got != "board/board.go: type Board struct; (b *Board) Move(x, y int) bool\n(1 more files)" {
		t.Errorf("small Map:\n%s", got)
	}
}

func TestSplitName(t *testing.T) {
	if got := splitName("HTTPServer.ServeHTTP read_file"); !slices.Equal(got, []string{"http", "server", "serve", "http", "read", "file"}) {
		t.Errorf("splitName: %v", got)
	}
}
