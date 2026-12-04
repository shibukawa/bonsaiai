//go:build !darwin

package experts

import "os"

func openNoCache(string) (*os.File, error) { return nil, nil }
