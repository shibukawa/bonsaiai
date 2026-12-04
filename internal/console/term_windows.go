package console

import (
	"errors"
	"os"
	"syscall"
)

// makeRaw is not implemented on Windows: the editor reads lines as they come.
func makeRaw(int) (func(), error) { return nil, errors.New("console: no raw mode on this system") }

func columns(*os.File) int { return 80 }

func size(*os.File) (cols, rows int) { return 0, 0 }

// tty is whether f is a console: NUL is a character device too (a script's stdin < NUL), which
// is not asked anything.
func tty(f *os.File) bool {
	var mode uint32
	return syscall.GetConsoleMode(syscall.Handle(f.Fd()), &mode) == nil
}
