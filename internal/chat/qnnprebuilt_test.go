package chat

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// TestQNNPlace: a package's folder is named by the settings that differ from a run's defaults
// and versioned by the model's qnn target (models.NAME.qualcomm.version), whatever the HTP; its
// key holds every setting.
func TestQNNPlace(t *testing.T) {
	m := Model{Name: "M", Repo: "o/m", SHA256: map[string]string{"model.safetensors": "AB"}, Targets: map[string]int{cache.QNNTarget: 2}}
	ctx := WithModel(context.Background(), m)
	base := Setup{Dir: t.TempDir(), Name: "M", Draft: 8, MTP: MTPAuto, Tiers: []int{TierAuto}}
	p, dir, ok := qnnPlace(ctx, base, "v81")
	if !ok {
		t.Fatal("no place")
	}
	if p.entry.Path != "converted/M/qnn-v81/chat/v2" || !strings.HasSuffix(dir, "qnn-v81"+string(filepath.Separator)+"chat") {
		t.Fatalf("place %s, folder %s", p.entry.Path, dir)
	}
	if m.Targets[cache.QNNTarget+"-v81"] != 0 {
		t.Fatal("the model's targets were changed")
	}
	other := base
	other.Format, other.Draft = "int8", 1
	q, _, _ := qnnPlace(ctx, other, "v73")
	if q.entry.Path != "converted/M/qnn-v73/chat-format-int8-draft-1/v2" {
		t.Fatalf("place %s", q.entry.Path)
	}
	if q.entry.Key == p.entry.Key || q.entry.Recipe["run:format"] != "int8" {
		t.Fatalf("keys %s %s, recipe %v", p.entry.Key, q.entry.Key, q.entry.Recipe)
	}
	// without a version: v0-HASH, as the other targets
	m.Targets = nil
	r, _, _ := qnnPlace(WithModel(context.Background(), m), base, "v81")
	if !strings.HasPrefix(r.entry.Path, "converted/M/qnn-v81/chat/v0-") {
		t.Fatalf("place %s", r.entry.Path)
	}
	// a model with encoders: their contexts are in the package, and in its key; one without
	// keeps the key it had
	if _, ok := p.entry.Recipe["encoders"]; ok {
		t.Fatalf("encoders in the key of a model without them: %v", p.entry.Recipe)
	}
	mv := m
	mv.Targets, mv.Features = map[string]int{cache.QNNTarget: 2}, []string{"tools", "vision", "audio"}
	v, _, _ := qnnPlace(WithModel(context.Background(), mv), base, "v81")
	if v.entry.Recipe["encoders"] != "vision+audio" || v.entry.Key == p.entry.Key {
		t.Fatalf("a model with vision and audio: key %s (%s without), recipe %v", v.entry.Key, p.entry.Key, v.entry.Recipe)
	}
	// codes given as a folder: no package
	coded := base
	coded.Codes = "dir"
	if _, _, ok := qnnPlace(ctx, coded, "v81"); ok {
		t.Fatal("a place for codes given as a folder")
	}
}
