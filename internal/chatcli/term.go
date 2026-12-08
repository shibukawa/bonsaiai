package chatcli

import (
	"fmt"
	"os"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/console"
)

// Read prompts for and reads the next input with the line editor (a history on the arrows; a line
// ending in \ continues on the next). It returns false at the end of the input.
func Read(ed *console.Editor) (string, bool) {
	fmt.Println()
	line, err := ed.Read("> ")
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(line), true
}

// PrintError writes an error of a turn, after which the conversation goes on, in red on a
// terminal.
func PrintError(err error) {
	if console.Colors(os.Stderr) {
		fmt.Fprintf(os.Stderr, "\x1b[31merror:\x1b[0m %v\n", err)
		return
	}
	fmt.Fprintln(os.Stderr, "error:", err)
}

// Dimmed is s in dim on a terminal (the thinking).
func Dimmed(s string) string {
	if !console.Colors(os.Stderr) {
		return s
	}
	return "\x1b[2m" + s + "\x1b[0m"
}
