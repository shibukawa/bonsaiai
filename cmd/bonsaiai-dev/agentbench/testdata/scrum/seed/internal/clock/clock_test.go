package clock

import (
	"testing"
	"time"
)

func TestFake(t *testing.T) {
	start := time.Date(2025, 3, 10, 9, 0, 0, 0, time.UTC)
	c := NewFake(start)
	if got := c.Now(); !got.Equal(start) {
		t.Fatalf("Now() = %v, want %v", got, start)
	}
	c.Advance(90 * time.Minute)
	if got, want := c.Now(), start.Add(90*time.Minute); !got.Equal(want) {
		t.Fatalf("after Advance, Now() = %v, want %v", got, want)
	}
	later := time.Date(2025, 4, 1, 0, 0, 0, 0, time.FixedZone("JST", 9*3600))
	c.Set(later)
	if got := c.Now(); !got.Equal(later) || got.Location() != time.UTC {
		t.Fatalf("after Set, Now() = %v, want %v in UTC", got, later)
	}
}

func TestSystemIsUTC(t *testing.T) {
	var c Clock = System{}
	if loc := c.Now().Location(); loc != time.UTC {
		t.Fatalf("System clock location = %v, want UTC", loc)
	}
}
