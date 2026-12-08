package hfcmd

import (
	"context"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/supertonic"
)

// TestAMDWantsSpeech: Supertonic's export is its own tool's (not LFM3's speech), and the speech
// and transcription models take an export made by hand under the same name when the layers have
// none of the tool's, as their PrepareAMD do.
func TestAMDWantsSpeech(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		model, kind, export string
		imported            bool
	}{
		{"supertonic-3", chat.ExportKind(supertonic.AMDTool), "supertonic-3.amd-npu2", true},
		{"LFM3-Audio-2B-TTS", "iron-lfm3speech", "lfm3-audio-2b-tts.amd-npu2", true},
		{"whisper-large-v3-turbo", "iron-whisper", "whisper-large-v3-turbo.amd-npu2", true},
		{"LFM3-1.7B", "iron-lm", "LFM3-1.7B.amd-npu2", false},
	} {
		m, ok := chat.Lookup(c.model)
		if !ok {
			t.Fatalf("%s is not in the definitions", c.model)
		}
		wants, err := amdWants(ctx, m)
		if err != nil {
			if c.kind == "iron-lm" {
				continue // its commit is not known offline
			}
			t.Fatalf("%s: %v", c.model, err)
		}
		if len(wants) == 0 || wants[0].Kind != c.kind {
			t.Fatalf("%s: wants %+v, not one of kind %s", c.model, wants, c.kind)
		}
		imp, can := amdImported(m, wants[0])
		if can != c.imported {
			t.Fatalf("%s: imported %v, not %v", c.model, can, c.imported)
		}
		if !can {
			continue
		}
		if imp.Kind != chat.ImportKind || imp.Recipe["export"] != c.export || imp.Version != wants[0].Version {
			t.Errorf("%s: imported %s %v v%d, not %s of %s v%d", c.model, imp.Kind, imp.Recipe, imp.Version, chat.ImportKind, c.export, wants[0].Version)
		}
		if want := chat.PlaceEntry(chat.ImportKind, m, "amd-xdna2", c.export, chat.ImportedRecipe(m, "amd-xdna2", c.export)); imp.Key != want.Key || imp.Path != want.Path {
			t.Errorf("%s: imported at %s (%s), not %s (%s)", c.model, imp.Path, imp.Key, want.Path, want.Key)
		}
	}
}

// TestNoAMDRowOnCPU: a model that runs on the CPU beside AMD's NPU (device: {amd: cpu}) and pins
// no export for it has no row of AMD's to make or push, though a recipe of the NPU's names it
// (RTMDet-tiny's, shared with RTMDet-m for --device npu); RTMDet-m, on the NPU, has one.
func TestNoAMDRowOnCPU(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		model string
		amd   bool
	}{{"RTMDet-tiny", false}, {"RTMDet-s", false}, {"swift-f0", false}, {"RTMDet-m", true}, {"LFM3-1.7B", true}} {
		m, ok := chat.Lookup(c.model)
		if !ok {
			t.Fatalf("%s is not in the definitions", c.model)
		}
		got := false
		for _, r := range rows(ctx, nil, -1, m, false) {
			got = got || r.group == groupAMD
		}
		if got != c.amd {
			t.Errorf("%s: a row of AMD's %v, want %v", c.model, got, c.amd)
		}
	}
}

// A model that runs on the CPU from what it holds (a static embedding) has one row, of any (its
// tokenizer's binary file and table of token vectors), and no row of AMD's or the Macs'.
func TestStaticModelRow(t *testing.T) {
	m, ok := chat.Lookup("bekko-static-embedding-v1")
	if !ok || !m.Static() {
		t.Skip("no static embedding in the definitions")
	}
	rs := rows(context.Background(), nil, -1, m, false)
	if len(rs) != 1 || rs[0].group != groupAny {
		var gs []string
		for _, r := range rs {
			gs = append(gs, r.group)
		}
		t.Errorf("rows %v, want [any]", gs)
	}
}
