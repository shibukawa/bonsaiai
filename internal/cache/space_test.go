package cache

import "testing"

func TestKeepFree(t *testing.T) {
	def := Limits{MinFree: DefaultMinFree}
	for _, c := range []struct {
		name string
		l    Limits
		goos string
		set  bool
		want int64
	}{
		{"linux default", def, "linux", false, DefaultMinFree},
		{"darwin default: macOS's purge line", def, "darwin", false, PurgeFree},
		{"darwin larger limit", Limits{MinFree: 40e9}, "darwin", false, 40e9},
		{"darwin percentage over the purge line", Limits{MinFreePercent: 10}, "darwin", false, 100e9},
		{"darwin set by the user", Limits{MinFree: 5e9}, "darwin", true, 5e9},
		{"darwin set to none", Limits{}, "darwin", true, 0},
	} {
		if got, _ := keepFree(c.l, 1e12, c.goos, c.set); got != c.want {
			t.Errorf("%s: keepFree = %d, want %d", c.name, got, c.want)
		}
	}
}
