package coding

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
)

// changes are the commands that delete, move or write the files they name, and which of their
// arguments are those files: "all" of them, or the "last" (cp's and ln's target).
var changes = map[string]string{
	"rm": "all", "rmdir": "all", "unlink": "all", "shred": "all", "truncate": "all", "mv": "all",
	"chmod": "all", "chown": "all", "chgrp": "all", "tee": "all", "dd": "of",
	"cp": "last", "ln": "last", "install": "last", "rsync": "last",
	// cmd's, where commands run on Windows (shell)
	"del": "all", "erase": "all", "rd": "all", "move": "all", "ren": "all", "rename": "all",
	"copy": "last", "xcopy": "last", "robocopy": "all",
}

// switches are the commands whose /X arguments are switches (cmd's), not paths.
var switches = map[string]bool{"del": true, "erase": true, "rd": true, "rmdir": true, "move": true, "ren": true, "rename": true, "copy": true, "xcopy": true, "robocopy": true}

// windows is whether commands run in cmd on Windows (shell): a backslash is a path's, not an
// escape, a path from / or \ is of the working directory's drive, and NUL is a device.
var windows = runtime.GOOS == "windows"

// outsideChange is why a command is not run: it would delete, move or write a file outside the
// working directory, or, when variables is true (no sandbox), one named by a variable ("" when it
// would not). A 1.7B model told to
// "delete the tmp directory" ran it on /tmp, the machine's (2026-11-29, under --yes): the
// command is read before it runs, whatever Allow says. It reads the command as a shell would,
// roughly: the commands joined by ; && || | and newlines, the words of each in their quotes,
// and the files of > and >>. find with -delete or -exec counts as rm of its paths. What it does
// not see (a script, a program that deletes) the sandbox stops where there is one (sandbox_linux.go).
func (c *Config) outsideChange(command string, variables bool) string {
	for _, words := range commands(command) {
		for i := 0; i < len(words); i++ { // redirections first: they write in any command
			w := words[i]
			target := ""
			// commands makes each > outside quotes a word of its own, with the 1, 2 or & before it
			if (w == ">" || w == ">>" || w == "&>" || w == "2>" || w == "1>" || w == ">|" || w == "2>>" || w == "&>>") && i+1 < len(words) {
				target = words[i+1]
			}
			if target != "" && !strings.HasPrefix(target, "&") {
				if why := c.outside(target, variables); why != "" && !device(target) {
					return fmt.Sprintf("Not run: it would write %s, %s. Commands may change files in the working directory only.", target, why)
				}
			}
		}
		name, args := commandName(words)
		which, ok := changes[name]
		if name == "find" {
			args, ok = findPaths(args)
			which = "all"
		}
		if !ok {
			continue
		}
		var files []string
		for _, a := range args {
			switch {
			case which == "of":
				if f, ok := strings.CutPrefix(a, "of="); ok {
					files = append(files, f)
				}
			case strings.HasPrefix(a, "-"), a == ">" || a == ">>":
			case windows && switches[name] && strings.HasPrefix(a, "/") && !strings.ContainsAny(a[1:], "/\\"):
			default:
				files = append(files, a)
			}
		}
		if which == "last" && len(files) > 1 {
			files = files[len(files)-1:]
		}
		for _, f := range files {
			if why := c.outside(f, variables); why != "" {
				return fmt.Sprintf("Not run: %s would change %s, %s. Commands may change files in the working directory only.", name, f, why)
			}
		}
	}
	return ""
}

// outside says why a path a command names is not inside the working directory ("" when it is);
// a path with a variable is not known ("" unless variables).
func (c *Config) outside(p string, variables bool) string {
	if strings.ContainsAny(p, "$`") {
		if variables {
			return "a path from a variable"
		}
		return ""
	}
	if home, err := os.UserHomeDir(); err == nil && (p == "~" || strings.HasPrefix(p, "~/")) {
		p = home + p[1:]
	}
	if !c.inside(c.absolute(p)) {
		return "outside the working directory"
	}
	return ""
}

var msysDrive = regexp.MustCompile(`^/([A-Za-z])(/|$)`)

// rooted is whether p is a path from the root: absolute, or on Windows from / or \ (of the
// working directory's drive; Git's /c/x of C:).
func rooted(p string) bool {
	return filepath.IsAbs(p) || windows && (strings.HasPrefix(p, "/") || strings.HasPrefix(p, "\\"))
}

// absolute is p as an absolute path, cleaned: a relative one in the working directory.
func (c *Config) absolute(p string) string {
	if windows && filepath.VolumeName(p) == "" && (strings.HasPrefix(p, "/") || strings.HasPrefix(p, "\\")) {
		if m := msysDrive.FindStringSubmatch(p); m != nil {
			p = strings.ToUpper(m[1]) + ":" + string(filepath.Separator) + p[len(m[0]):]
		} else {
			p = filepath.VolumeName(c.Dir) + p
		}
	}
	if !filepath.IsAbs(p) {
		p = filepath.Join(c.Dir, p)
	}
	return filepath.Clean(p)
}

// device reports whether a redirection goes to a device that is not a file: /dev/null, a terminal.
func device(p string) bool {
	if windows && (strings.EqualFold(p, "nul") || strings.EqualFold(p, "con")) {
		return true
	}
	return p == "/dev/null" || p == "/dev/stdout" || p == "/dev/stderr" || p == "/dev/tty"
}

// commandName is the command of a simple command's words and its arguments: after variables set
// before it (A=1 cmd), sudo, env, command, nice, time and xargs.
func commandName(words []string) (string, []string) {
	for len(words) > 0 {
		w := words[0]
		switch {
		case strings.Contains(w, "=") && !strings.HasPrefix(w, "="):
		case w == "sudo" || w == "env" || w == "command" || w == "nice" || w == "time" || w == "xargs" || w == "exec" || w == "nohup":
		default:
			name := filepath.Base(w)
			if windows {
				name = strings.TrimSuffix(strings.ToLower(name), ".exe") // RM.EXE
			}
			return name, words[1:]
		}
		words = words[1:]
	}
	return "", nil
}

// findPaths are the paths find searches when it deletes what it finds (-delete, -exec rm).
func findPaths(args []string) ([]string, bool) {
	deletes := false
	for i, a := range args {
		if a == "-delete" || (a == "-exec" || a == "-execdir" || a == "-ok") && i+1 < len(args) && changes[filepath.Base(args[i+1])] != "" {
			deletes = true
		}
	}
	var paths []string
	for _, a := range args {
		if strings.HasPrefix(a, "-") || a == "(" || a == "!" {
			break
		}
		paths = append(paths, a)
	}
	if len(paths) == 0 {
		paths = []string{"."}
	}
	return paths, deletes
}

// commands splits a command line into simple commands and their words: quotes kept together and
// taken off, ; && || | & and newlines between commands, > and >> words of their own.
func commands(line string) [][]string {
	var out [][]string
	var words []string
	var w strings.Builder
	inWord := false
	end := func() {
		if inWord {
			words = append(words, w.String())
			w.Reset()
			inWord = false
		}
	}
	next := func() {
		end()
		if len(words) > 0 {
			out = append(out, words)
			words = nil
		}
	}
	rs := []rune(line)
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		switch {
		case r == '\'' || r == '"':
			inWord = true
			j := i + 1
			for j < len(rs) && rs[j] != r {
				if r == '"' && rs[j] == '\\' && j+1 < len(rs) && !windows {
					j++
				}
				w.WriteRune(rs[j])
				j++
			}
			i = j
		case r == '\\' && i+1 < len(rs) && !windows:
			inWord = true
			i++
			w.WriteRune(rs[i])
		case r == ' ' || r == '\t':
			end()
		case r == ';' || r == '\n' || r == '|' || r == '&' && (i+1 >= len(rs) || rs[i+1] != '>'):
			next()
		case r == '>':
			if inWord && w.Len() > 0 && !strings.ContainsAny(w.String()[w.Len()-1:], "12&") {
				end()
			}
			inWord = true
			w.WriteRune(r)
			if i+1 < len(rs) && (rs[i+1] == '>' || rs[i+1] == '|') {
				i++
				w.WriteRune(rs[i])
			}
			end()
		case r == '(' || r == ')' || r == '{' || r == '}':
			next()
		default:
			inWord = true
			w.WriteRune(r)
		}
	}
	next()
	return out
}
