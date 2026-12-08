package transcribe

import (
	"fmt"
	"testing"
)

// cohereChunks keeps up to 30 seconds whole and cuts longer audio as CohereAsrFeatureExtractor
// does: chunks of up to 35 seconds, each ending at the start of the quietest 0.1 second window of
// its last 5 seconds.
func TestCohereChunks(t *testing.T) {
	const rate = 16000
	loud := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = 0.5
		}
		return s
	}
	if got := fmt.Sprint(cohereChunks(loud(30 * rate))); got != "[[0 480000]]" {
		t.Errorf("30 s: %s", got)
	}
	// 70 s, a quiet tenth of a second at 32.3 s: the first chunk ends where the quiet window starts
	s := loud(70 * rate)
	quiet := 323 * rate / 10
	for i := quiet; i < quiet+1600; i++ {
		s[i] = 0
	}
	got := cohereChunks(s)
	if len(got) != 3 || got[0] != [2]int{0, quiet} || got[1][0] != quiet || got[2][1] != len(s) {
		t.Fatalf("70 s: %v", got)
	}
	for _, c := range got {
		if c[1]-c[0] > 35*rate {
			t.Errorf("a chunk of %d samples", c[1]-c[0])
		}
	}
	// no quiet point: the first window of the search, 30 s in
	if got := cohereChunks(loud(40 * rate)); got[0] != [2]int{0, 30 * rate} || got[1] != [2]int{30 * rate, 40 * rate} {
		t.Errorf("40 s loud: %v", got)
	}
}

func TestChineseOrJapanese(t *testing.T) {
	for text, want := range map[string]bool{
		"社会化の重要性を示す":    true,
		"Die Stadt ist": false,
		"ロスB数が小さい":      true,
		"AI と ML":       false,
		"":              false,
	} {
		if got := chineseOrJapanese(text); got != want {
			t.Errorf("%q: %v", text, got)
		}
	}
}
