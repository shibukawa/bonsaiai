//go:build !windows

package store

import "os"

// openSource opens a file to put for reading (os.Open: others may remove it meanwhile).
func openSource(name string) (*os.File, error) { return os.Open(name) }
