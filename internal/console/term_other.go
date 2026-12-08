//go:build !linux && !darwin && !windows

package console

import (
	"errors"
	"os"
)

// makeRaw is not implemented here: the editor reads lines as they come.
func makeRaw(int) (func(), error) { return nil, errors.New("console: no raw mode on this system") }

func columns(*os.File) int { return 80 }

func size(*os.File) (cols, rows int) { return 0, 0 }

// tty is true here: Terminal goes by the file's mode alone.
func tty(*os.File) bool { return true }
