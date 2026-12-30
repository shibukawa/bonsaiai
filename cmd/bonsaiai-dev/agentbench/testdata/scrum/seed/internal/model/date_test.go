package model

import (
	"encoding/json"
	"testing"
	"time"
)

func TestParseDate(t *testing.T) {
	tests := []struct {
		in      string
		want    Date
		wantErr bool
	}{
		{"2025-03-10", Date{2025, time.March, 10}, false},
		{"2024-02-29", Date{2024, time.February, 29}, false},
		{"2025-02-29", Date{}, true},
		{"10/03/2025", Date{}, true},
		{"", Date{}, true},
	}
	for _, tt := range tests {
		got, err := ParseDate(tt.in)
		if (err != nil) != tt.wantErr {
			t.Errorf("ParseDate(%q) error = %v, want error %v", tt.in, err, tt.wantErr)
			continue
		}
		if got != tt.want {
			t.Errorf("ParseDate(%q) = %v, want %v", tt.in, got, tt.want)
		}
	}
}

func TestDateArithmetic(t *testing.T) {
	d := Date{2025, time.January, 30}
	if got, want := d.AddDays(3), (Date{2025, time.February, 2}); got != want {
		t.Errorf("AddDays(3) = %v, want %v", got, want)
	}
	if got := d.DaysUntil(Date{2025, time.February, 9}); got != 10 {
		t.Errorf("DaysUntil = %d, want 10", got)
	}
	if !d.Before(d.AddDays(1)) || d.After(d.AddDays(1)) {
		t.Errorf("Before/After disagree for %v and the next day", d)
	}
	if got := d.End().Sub(d.Start()); got != 24*time.Hour {
		t.Errorf("a day lasts %v, want 24h", got)
	}
}

func TestDateOfUsesUTC(t *testing.T) {
	tokyo := time.FixedZone("JST", 9*3600)
	at := time.Date(2025, 3, 11, 2, 0, 0, 0, tokyo) // still March 10 in UTC
	if got, want := DateOf(at), (Date{2025, time.March, 10}); got != want {
		t.Fatalf("DateOf(%v) = %v, want %v", at, got, want)
	}
}

func TestDateJSON(t *testing.T) {
	type wrapper struct {
		D Date `json:"d"`
	}
	b, err := json.Marshal(wrapper{Date{2025, time.March, 10}})
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != `{"d":"2025-03-10"}` {
		t.Fatalf("Marshal = %s", b)
	}
	var w wrapper
	if err := json.Unmarshal([]byte(`{"d":"2025-12-31"}`), &w); err != nil {
		t.Fatal(err)
	}
	if want := (Date{2025, time.December, 31}); w.D != want {
		t.Fatalf("Unmarshal = %v, want %v", w.D, want)
	}
	for _, in := range []string{`{"d":""}`, `{"d":null}`} {
		w := wrapper{Date{2000, 1, 1}}
		if err := json.Unmarshal([]byte(in), &w); err != nil || !w.D.IsZero() {
			t.Errorf("Unmarshal(%s) = %v, %v; want the zero date", in, w.D, err)
		}
	}
	if err := json.Unmarshal([]byte(`{"d":20250310}`), &w); err == nil {
		t.Error("a number was taken as a date")
	}
}
