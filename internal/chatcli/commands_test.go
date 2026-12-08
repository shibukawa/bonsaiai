package chatcli

import (
	"strings"
	"testing"
)

// A line calls a command when it starts with / and a name in lowercase letters; a path does not.
func TestCommandOf(t *testing.T) {
	for _, c := range []struct {
		line, name, arg string
		ok              bool
	}{
		{"/model", "model", "", true},
		{"/model  gemma4:e4b ", "model", "gemma4:e4b", true},
		{"/system You are terse.\nAnswer in a line.", "system", "You are terse.\nAnswer in a line.", true},
		{"/?", "?", "", true},
		{"/tmp is full", "tmp", "is full", true}, // a name: do sends it as a message, not being near a command
		{"/usr/bin/env is a path", "", "", false},
		{"/Users/me/x.go has a bug", "", "", false},
		{"/", "", "", false},
		{"/ model", "", "", false},
		{"/モデル", "", "", false},
		{"hello /model", "", "", false},
	} {
		name, arg, ok := commandOf(c.line)
		if name != c.name || arg != c.arg || ok != c.ok {
			t.Errorf("%q: %q %q %v, want %q %q %v", c.line, name, arg, ok, c.name, c.arg, c.ok)
		}
	}
}

// do runs the command of any of its names, says so for a slip of the keys and for a command
// that is not for the model, and leaves every other line as a message.
func TestCommandsDo(t *testing.T) {
	var ran []string
	not := ""
	cs := Commands{
		{Names: []string{"model", "models"}, Args: "[NAME]", Run: func(arg string) bool { ran = append(ran, "model "+arg); return false }},
		{Names: []string{"reset", "clear", "new"}, Run: func(string) bool { ran = append(ran, "reset"); return false }},
		{Names: []string{"to"}, Unless: func() string { return not }, Run: func(arg string) bool { ran = append(ran, "to "+arg); return false }},
		QuitCommand(),
	}
	for _, c := range []struct {
		line          string
		handled, quit bool
		ran           string
	}{
		{"/model", true, false, "model "},
		{"/models qwen3.5", true, false, "model qwen3.5"},
		{"/clear", true, false, "reset"},
		{"/new", true, false, "reset"},
		{"/to en", true, false, "to en"},
		{"/exit", true, true, ""},
		{"/quit", true, true, ""},
		{"/bye", true, true, ""},
		{"/help", true, false, ""},
		{"/?", true, false, ""},
		{"/modle", true, false, ""},  // a slip of /model: not sent to the model
		{"/rest", true, false, ""},   // of /reset
		{"/hlep", true, false, ""},   // of /help
		{"/exti", true, false, ""},   // of /exit
		{"/hello", false, false, ""}, // two from /help: a message
		{"/static", false, false, ""},
		{"/tmp is full", false, false, ""},
		{"/dev/null", false, false, ""},
		{"/sys", false, false, ""},
		{"/etc", false, false, ""},
		{"hello", false, false, ""},
	} {
		ran = nil
		handled, quit := cs.Do(c.line)
		if handled != c.handled || quit != c.quit || strings.Join(ran, ",") != c.ran {
			t.Errorf("%q: handled %v, quit %v, ran %q; want %v, %v, %q", c.line, handled, quit, ran, c.handled, c.quit, c.ran)
		}
	}
	// a command that is not for the model at hand is said so, and not run
	not, ran = "not a translation model", nil
	if handled, _ := cs.Do("/to en"); !handled || ran != nil {
		t.Errorf("/to for a model that does not translate: handled %v, ran %q", handled, ran)
	}
}
