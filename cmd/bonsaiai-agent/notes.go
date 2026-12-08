package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcli"

	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// notes are bonsaiai-agent's sets of notes (docs/design/agent-memory.md): files in the user's
// settings (memory.DefaultDir), a set for each working directory, its name the directory's
// unless /session chose another, which sessions.json there remembers.
type notes struct {
	dir  memory.Dir
	work string // the working directory
	name string // the set in use
}

// sessionsFile maps working directories to the sets /session chose for them.
const sessionsFile = "sessions.json"

// openNotes picks the set for the working directory: name when given, else the one chosen for
// it before, else its own name.
func openNotes(ctx context.Context, dir memory.Dir, work, name string) (*notes, memory.Store, error) {
	if dir == "" {
		return nil, nil, errors.New("no settings directory for the notes (--no-notes runs without them)")
	}
	n := &notes{dir: dir, work: work}
	n.name = cmp.Or(name, n.chosen()[work], memory.NameFor(work))
	s, err := dir.Open(ctx, n.name)
	return n, s, err
}

// chosen are the sets chosen for directories.
func (n *notes) chosen() map[string]string {
	m := map[string]string{}
	if b, err := os.ReadFile(filepath.Join(string(n.dir), sessionsFile)); err == nil {
		json.Unmarshal(b, &m)
	}
	return m
}

// choose keeps name as the set of the working directory ("" or its own name: none chosen).
func (n *notes) choose(name string) error {
	m := n.chosen()
	if name == memory.NameFor(n.work) {
		delete(m, n.work)
	} else {
		m[n.work] = name
	}
	b, _ := json.MarshalIndent(m, "", "  ")
	if err := os.MkdirAll(string(n.dir), 0o755); err != nil {
		return err
	}
	tmp := filepath.Join(string(n.dir), sessionsFile+".tmp")
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(string(n.dir), sessionsFile))
}

// commands are /memory and /session.
func (n *notes) commands(s *coding.Session) chatcli.Commands {
	ctx := context.Background()
	return chatcli.Commands{
		{Names: []string{"memory", "notes"}, Args: "[add TEXT|forget N]", About: "show the notes of this session (* in the system prompt), add one, or forget one by its number",
			Run: func(arg string) bool {
				verb, rest, _ := strings.Cut(arg, " ")
				rest = strings.TrimSpace(rest)
				switch verb {
				case "":
					n.show(ctx, s)
				case "add":
					console.Notef("[%s]\n", memory.Remember(ctx, s.Memory(), rest))
				case "forget", "remove", "rm":
					id, err := strconv.Atoi(strings.Trim(rest, "[]"))
					if err != nil {
						chatcli.PrintError(fmt.Errorf("/memory forget N: %q is not a note's number", rest))
						return false
					}
					console.Notef("[%s]\n", memory.Forget(ctx, s.Memory(), id))
				default:
					chatcli.PrintError(fmt.Errorf("/memory: %q is not add or forget", verb))
				}
				return false
			}},
		{Names: []string{"session", "sessions"}, Args: "[NAME]", About: "list the sets of notes, or switch to NAME (made when new) for this directory and start a new conversation",
			Run: func(arg string) bool {
				if arg == "" {
					n.list(ctx)
					return false
				}
				st, err := n.dir.Open(ctx, arg)
				if err == nil {
					err = n.choose(arg)
				}
				if err == nil {
					err = s.SetMemory(st)
				}
				if err != nil {
					chatcli.PrintError(err)
					return false
				}
				n.name = arg
				notes, _ := st.Notes(ctx)
				console.Notef("[session %s: %d notes; a new conversation]\n", arg, len(notes))
				return false
			}},
	}
}

// show writes the notes of the set in use.
func (n *notes) show(ctx context.Context, s *coding.Session) {
	all, err := s.Memory().Notes(ctx)
	if err != nil {
		chatcli.PrintError(err)
		return
	}
	if len(all) == 0 {
		console.Notef("[session %s has no notes: ask the agent to remember something, or /memory add TEXT]\n", n.name)
		return
	}
	core := s.Core()
	fmt.Printf("session %s, %d notes:\n", n.name, len(all))
	for _, note := range all {
		mark := " "
		if slices.ContainsFunc(core, func(c memory.Note) bool { return c.ID == note.ID }) {
			mark = "*"
		}
		fmt.Printf("%s [%d] %s\n", mark, note.ID, note.Text)
	}
	console.Notef("[* in the system prompt of this conversation; the others are found for each task by its words]\n")
}

// list writes the sets, the one in use marked.
func (n *notes) list(ctx context.Context) {
	names, err := n.dir.Names(ctx)
	if err != nil {
		chatcli.PrintError(err)
		return
	}
	if !slices.Contains(names, n.name) {
		names = append(names, n.name)
		slices.Sort(names)
	}
	for _, name := range names {
		count := 0
		if st, err := n.dir.Open(ctx, name); err == nil {
			all, _ := st.Notes(ctx)
			count = len(all)
		}
		mark := " "
		if name == n.name {
			mark = "*"
		}
		fmt.Printf("%s %s (%d notes)\n", mark, name, count)
	}
	console.Notef("[%s; /session NAME switches]\n", string(n.dir))
}
