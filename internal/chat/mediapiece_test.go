package chat

import "testing"

// A piece of the placed prompt chunk holds one run of each tower's soft tokens: it ends at a
// second image, and at the same image again (sent twice, a video's still frames), whose rows start
// over.
func TestMediaPiece(t *testing.T) {
	a, b, c := &encoded{first: -1}, &encoded{first: -101}, &encoded{first: -201, audio: true}
	media := func(id int32) (*encoded, int, bool) {
		for _, im := range []*encoded{a, b, c} {
			if id <= im.first && id > im.first-3 { // 3 rows each
				return im, int(im.first - id), true
			}
		}
		return nil, 0, false
	}
	run := func(im *encoded) []int32 { return []int32{im.first, im.first - 1, im.first - 2} }
	cat := func(parts ...[]int32) (out []int32) {
		for _, p := range parts {
			out = append(out, p...)
		}
		return out
	}
	for _, tc := range []struct {
		name  string
		toks  []int32
		n     int
		img   *encoded
		from0 int
	}{
		{"an image and text", cat([]int32{5}, run(a), []int32{6}), 5, a, 0},
		{"two images", cat(run(a), []int32{7}, run(b)), 4, a, 0},
		{"the same image twice", cat(run(a), []int32{7}, run(a)), 4, a, 0},
		{"the same image twice, back to back", cat(run(a), run(a)), 3, a, 0},
		{"an image and a clip", cat(run(a), run(c), []int32{8}), 7, a, 0},
		{"a chunk starting inside a run", []int32{a.first - 1, a.first - 2, 9}, 3, a, 1},
	} {
		n, cur, from, err := mediaPiece(tc.toks, media)
		if err != nil || n != tc.n || cur[0] != tc.img || from[0] != tc.from0 {
			t.Errorf("%s: %d tokens, image %v from %d, %v; want %d", tc.name, n, cur[0], from[0], err, tc.n)
		}
	}
	if _, _, _, err := mediaPiece([]int32{-999}, media); err == nil {
		t.Error("an image no longer kept was taken")
	}
}
