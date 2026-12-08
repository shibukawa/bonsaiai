package aspect

import (
	"slices"
	"testing"
)

func TestValidName(t *testing.T) {
	for name, want := range map[string]bool{"1:1": true, "1:1s": true, "16:9": true, "1:2": true, "21:9": true,
		"": false, "1": false, ":2": false, "1:": false, "a:b": false, "01:2": false, "1:2X": false, "1x2": false} {
		if got := ValidName(name); got != want {
			t.Errorf("%q: %v, want %v", name, got, want)
		}
	}
}

// The eight of All keep All's order (their exports' names and keys), the others follow by name.
func TestSorted(t *testing.T) {
	sizes := map[string][2]int{"1:2": {704, 1408}, "16:9": {1360, 752}, "1:1": {1024, 1024}, "21:9": {1536, 640}}
	var names []string
	for _, a := range Sorted(sizes) {
		names = append(names, a.Name)
	}
	if want := []string{"1:1", "16:9", "1:2", "21:9"}; !slices.Equal(names, want) {
		t.Errorf("%v, want %v", names, want)
	}
	all := map[string][2]int{}
	for _, a := range All {
		all[a.Name] = [2]int{a.Width, a.Height}
	}
	if got := Sorted(all); !slices.Equal(got, All) {
		t.Errorf("All sorted: %v", got)
	}
	if w, h, err := ParseIn("1:2", Sorted(sizes)); err != nil || w != 704 || h != 1408 {
		t.Errorf("1:2: %d %d %v", w, h, err)
	}
}
