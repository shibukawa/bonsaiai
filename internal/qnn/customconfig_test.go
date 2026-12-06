//go:build arm64 || amd64

package qnn

import "testing"

// The place of QnnHtpDevice_CustomConfig_t's union, from the headers of QAIRT 2.32 to 2.52
// (whose HTP APIs are 5.32 to 5.52; QAIRT 2.42's is 5.41).
func TestCustomConfigUnionAt(t *testing.T) {
	for _, c := range []struct {
		minor uint32
		at    int
	}{{32, 1}, {33, 1}, {34, 2}, {35, 1}, {41, 1}, {46, 1}, {47, 2}, {48, 2}, {49, 1}, {50, 2}, {52, 2}} {
		if got := customConfigUnionAt(Version{Major: 5, Minor: c.minor}); got != c.at {
			t.Errorf("5.%d: word %d, want %d", c.minor, got, c.at)
		}
	}
}
