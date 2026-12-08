package chat

import "testing"

// The store's marks are every 512 tokens up to 8192, every 4096 up to 32768 and every 16384
// after: 27 for a reading of 131072 tokens.
func TestNextMark(t *testing.T) {
	for _, c := range [][2]int{{0, 512}, {511, 512}, {512, 1024}, {8000, 8192}, {8192, 12288}, {32767, 32768}, {32768, 49152}, {130000, 131072}} {
		if got := nextMark(c[0]); got != c[1] {
			t.Errorf("after %d: %d, want %d", c[0], got, c[1])
		}
	}
	n := 0
	for pos := 0; ; n++ {
		if pos = nextMark(pos); pos >= 131072 {
			break
		}
	}
	if n != 27 {
		t.Errorf("%d marks in 131072 tokens, want 27", n)
	}
}
