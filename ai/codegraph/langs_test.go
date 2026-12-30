package codegraph

import (
	"slices"
	"strings"
	"testing"
)

var jsProject = map[string]string{
	"src/board.js": `// Board is the grid of the game.
export class Board {
  constructor(n) { this.cells = new Array(n * n).fill(0); }
  // move puts a stone.
  move(x, y) {
    this.log(x, y);
    return this.free(x, y);
  }
  free(x, y) { return this.cells[y * 3 + x] === 0; }
  log(x, y) { console.log(` + "`moved ${x},${y} {}`" + `); }
}

/** newBoard makes a board of n by n cells. */
export function newBoard(n) {
  return new Board(n);
}

export const size = (b) => b.cells.length / 2;
`,
	"src/main.ts": `import { newBoard, size as boardSize } from './board.js';
import * as util from './util';
import { readFile } from 'fs';

function run(): void {
  const board = newBoard(3);
  board.move(1, 1);
  util.show(boardSize(board));
}

export default run;
`,
	"src/util/index.js": `const re = /a\/b{2}/g;
export function show(s) { return ` + "`size: ${s}`" + ` + re.source; }
`,
	"src/start.js": `import run from './main';
run();
`,
	"test/board.test.js": `const { newBoard } = require('../src/board');
test('moves a stone', () => {
  expect(newBoard(3).move(0, 0)).toBe(true);
});
describe('board', () => {
  it('is free at first', () => { newBoard(3).free(1, 1); });
});
`,
}

func TestJavaScript(t *testing.T) {
	g, err := Build(write(t, jsProject))
	if err != nil {
		t.Fatal(err)
	}
	move := one(t, g, "Board.move")
	if move.File != "src/board.js" || move.Kind != Method || move.Line != 5 || move.End != 8 || move.Doc != "move puts a stone." || move.Sig != "Board.move(x, y)" {
		t.Errorf("Board.move: %+v", *move)
	}
	var calls []string
	for _, e := range g.Calls(move) {
		calls = append(calls, e.To.Qual())
	}
	if !slices.Equal(calls, []string{"Board.log", "Board.free"}) {
		t.Errorf("calls of Board.move: %v", calls)
	}
	if got := users(g, move); !slices.Contains(got, "run") || !slices.Contains(got, "moves a stone") {
		t.Errorf("users of Board.move: %v", got)
	}
	nb := one(t, g, "newBoard")
	if nb.Doc != "newBoard makes a board of n by n cells." || !nb.Exported || nb.Sig != "export function newBoard(n)" {
		t.Errorf("newBoard: %+v", *nb)
	}
	if got := users(g, nb); !slices.Equal(got, []string{"run", "moves a stone", "is free at first"}) {
		t.Errorf("users of newBoard: %v", got)
	}
	if got := users(g, one(t, g, "Board")); !slices.Equal(got, []string{"newBoard"}) {
		t.Errorf("users of Board: %v", got)
	}
	// an alias (size as boardSize), a namespace (util.show), a default export (import run)
	if got := users(g, one(t, g, "size")); !slices.Equal(got, []string{"run"}) {
		t.Errorf("users of size: %v", got)
	}
	if got := users(g, one(t, g, "show")); !slices.Equal(got, []string{"run"}) {
		t.Errorf("users of show (a namespace's): %v", got)
	}
	if one(t, g, "size").Kind != Func {
		t.Errorf("size is not a function")
	}
	// is free at first calls it, moves a stone through Board.move
	if got := names(g.Tests(one(t, g, "Board.free"))); !slices.Equal(got, []string{"is free at first", "moves a stone"}) {
		t.Errorf("tests of Board.free: %v", got)
	}
	// the module of util/index.js is util
	if s := one(t, g, "show"); s.Pkg != "src/util" || s.Package != "util" {
		t.Errorf("show's module: %q %q", s.Pkg, s.Package)
	}
	if got := g.Outline("src", 600); !strings.Contains(got, "board.js: type Board, Board.constructor, Board.move, Board.free, Board.log, newBoard, size") {
		t.Errorf("Outline:\n%s", got)
	}
}

var pyProject = map[string]string{
	"pkg/__init__.py": "",
	"pkg/board.py": `"""The board of the game."""
import os


class Board:
    """Board is the grid of the game."""

    def __init__(self, n):
        self.cells = [0] * (n * n)

    @property
    def size(self):
        return len(self.cells)

    def move(self, x, y):
        """move puts a stone. It logs it."""
        self.log(x, y)
        return self.free(x, y)

    def free(self, x, y):
        return self.cells[y * 3 + x] == 0

    def log(self, x, y):
        print(f"moved {x}, {y}")
        print("""a
long string with def in it""")


def new_board(n):
    return Board(n)


SIZE = 3
_cache = {}
`,
	"main.py": `from pkg.board import new_board, SIZE
from pkg import board as b
import pkg.board


def run():
    x = b.Board(SIZE)
    x.move(1, 1)
    y = new_board(2)
    pkg.board.new_board(1)
`,
	"tests/test_board.py": `from pkg.board import Board


def test_move():
    assert Board(3).move(0, 0)


class TestBoard:
    def test_free(self):
        Board(3).free(1, 1)
`,
}

func TestPython(t *testing.T) {
	g, err := Build(write(t, pyProject))
	if err != nil {
		t.Fatal(err)
	}
	move := one(t, g, "Board.move")
	if move.File != "pkg/board.py" || move.Kind != Method || move.Line != 15 || move.End != 18 || move.Doc != "move puts a stone." || move.Sig != "Board.move(self, x, y)" {
		t.Errorf("Board.move: %+v", *move)
	}
	var calls []string
	for _, e := range g.Calls(move) {
		calls = append(calls, e.To.Qual())
	}
	if !slices.Equal(calls, []string{"Board.log", "Board.free"}) {
		t.Errorf("calls of Board.move: %v", calls)
	}
	if got := users(g, move); !slices.Contains(got, "run") || !slices.Contains(got, "test_move") {
		t.Errorf("users of Board.move: %v", got)
	}
	nb := one(t, g, "new_board")
	if got := users(g, nb); !slices.Equal(got, []string{"run"}) {
		t.Errorf("users of new_board: %v", got)
	}
	if got := users(g, one(t, g, "Board")); !slices.Contains(got, "new_board") || !slices.Contains(got, "run") || !slices.Contains(got, "test_move") || !slices.Contains(got, "TestBoard.test_free") {
		t.Errorf("users of Board: %v", got)
	}
	if s := one(t, g, "SIZE"); s.Kind != Const || !slices.Equal(users(g, s), []string{"run"}) {
		t.Errorf("SIZE: %+v, users %v", *s, users(g, s))
	}
	if s := one(t, g, "_cache"); s.Exported {
		t.Errorf("_cache is exported")
	}
	if got := names(g.Tests(one(t, g, "Board.free"))); !slices.Equal(got, []string{"TestBoard.test_free", "test_move"}) {
		t.Errorf("tests of Board.free: %v", got)
	}
	if one(t, g, "test_move").Test != true {
		t.Errorf("test_move is no test")
	}
	if got := g.Outline("pkg", 600); !strings.Contains(got, "board.py: type Board, Board.__init__, Board.size, Board.move, Board.free, Board.log, new_board") {
		t.Errorf("Outline:\n%s", got)
	}
	// the docstring's def is no definition
	if got := g.Lookup("in"); len(got) != 0 {
		t.Errorf("a string's word: %v", names(got))
	}
}

func TestTestFile(t *testing.T) {
	for rel, want := range map[string]bool{
		"a/b_test.go": true, "a/b.go": false,
		"tests/test_x.py": true, "test_x.py": true, "x_test.py": true, "pkg/x.py": false, "pkg/tests/helpers.py": true,
		"src/x.test.ts": true, "src/x.spec.js": true, "src/__tests__/x.js": true, "src/x.js": false, "test/helpers/server.js": true,
	} {
		if got := TestFile(rel); got != want {
			t.Errorf("TestFile(%q) = %v", rel, got)
		}
	}
}

// Within narrows the answer; a path's end names a file; a route finds its lines; keywords
// before a name are dropped.
func TestExploreWithin(t *testing.T) {
	g, err := Build(write(t, pyProject))
	if err != nil {
		t.Fatal(err)
	}
	if out, _ := g.Explore("board.py", ExploreOptions{}); !strings.HasPrefix(out, "pkg/board.py declares:") {
		t.Errorf("a path's end:\n%s", out)
	}
	if out, _ := g.Explore("", ExploreOptions{Within: "pkg"}); !strings.HasPrefix(out, "Code in pkg:") {
		t.Errorf("within alone:\n%s", out)
	}
	if out, _ := g.Explore("Board", ExploreOptions{Within: "tests"}); strings.Contains(out, "pkg/board.py lines") {
		t.Errorf("within tests, the class's source:\n%s", out)
	}
	if out, _ := g.Explore("class Board", ExploreOptions{}); !strings.HasPrefix(out, "pkg/board.py lines 5-26, type Board:") {
		t.Errorf("class Board:\n%s", out)
	}
	if out, _ := g.Explore("def new_board", ExploreOptions{}); !strings.HasPrefix(out, "pkg/board.py lines 29-30, func new_board:") {
		t.Errorf("class Board:\n%s", out)
	}
	if out, _ := g.Explore(`"moved {x}"`, ExploreOptions{}); !strings.Contains(out, "pkg/board.py:24 (in Board.log): print(f\"moved {x}, {y}\")") {
		t.Errorf("a string:\n%s", out)
	}
	if out, _ := g.Explore("x", ExploreOptions{Within: "nowhere"}); !strings.HasPrefix(out, "There is no code at nowhere.") {
		t.Errorf("a path of nothing:\n%s", out)
	}
}
