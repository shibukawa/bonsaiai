package music

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// A package compiled for an HTP is read as the Paths a run opens: its programs the manifests it
// names, the host's files its own, none of the repository's.
func TestReadQNNPackage(t *testing.T) {
	write := func(dir string, pk qnnPackage, leave string) {
		t.Helper()
		for _, f := range amdBundle(dir) {
			if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		for _, rel := range pk.Programs {
			if rel == leave || !filepath.IsLocal(rel) {
				continue
			}
			if err := os.WriteFile(filepath.Join(dir, rel), []byte("{}"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if err := chat.WriteQNNPackFile(dir, qnnPackageFile, pk); err != nil {
			t.Fatal(err)
		}
	}
	whole := func() qnnPackage {
		pk := qnnPackage{Programs: map[string]string{}, QNNPackInfo: chat.QNNPackInfo{Arch: "v81"}}
		names, _ := qnnPrograms(&Paths{})
		for _, n := range names {
			pk.Programs[n] = chat.QNNPackManifest("mrt2-" + n + "-fp16.mlpackage")
		}
		return pk
	}

	dir := t.TempDir()
	write(dir, whole(), "")
	p, err := readQNNPackage(dir, "MODELDIR")
	if err != nil {
		t.Fatal(err)
	}
	if p.Dir != "MODELDIR" || p.Temporal != filepath.Join(dir, "mrt2-temporal-fp16.parts.json") || p.MusicProgram != filepath.Join(dir, "mrt2-music-fp16.parts.json") {
		t.Errorf("programs: %+v", p)
	}
	b := amdBundle(dir)
	if p.Host != b["host"] || p.SPM != b["spm"] || p.TextTable != b["text-table"] || p.MusicPatches != b["music-patches"] || p.Mapper != b["mapper"] {
		t.Errorf("the host's files are not the package's: %+v", p)
	}
	if p.Checkpoint != "" || p.TextEncoder != "" || p.MusicEncoder != "" || p.EncoderWeights != "" {
		t.Errorf("a file of the repository is named: %+v", p)
	}

	for name, c := range map[string]struct {
		change func(*qnnPackage) (leave string)
		after  func(dir string)
		want   string
	}{
		"a program left out":       {change: func(pk *qnnPackage) string { delete(pk.Programs, "decoder"); return "" }, want: "no program decoder"},
		"a program outside":        {change: func(pk *qnnPackage) string { pk.Programs["text"] = "../x.parts.json"; return "" }, want: "no program text inside"},
		"a manifest not held":      {change: func(pk *qnnPackage) string { return pk.Programs["depth"] }, want: "does not hold"},
		"the host's files missing": {change: func(*qnnPackage) string { return "" }, after: func(dir string) { os.Remove(amdBundle(dir)["host"]) }, want: "what the host reads"},
	} {
		dir := t.TempDir()
		pk := whole()
		write(dir, pk, "")
		leave := c.change(&pk)
		if leave != "" {
			os.Remove(filepath.Join(dir, leave))
		}
		if err := chat.WriteQNNPackFile(dir, qnnPackageFile, pk); err != nil {
			t.Fatal(err)
		}
		if c.after != nil {
			c.after(dir)
		}
		if _, err := readQNNPackage(dir, "MODELDIR"); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error with %q", name, err, c.want)
		}
	}
}

// The package's name in the sources tells the language model's format when a run asks for one.
func TestQNNPackName(t *testing.T) {
	if k := qnnPack(chat.Model{}, ""); k.Export != "music" || k.Run["format"] != "" {
		t.Errorf("%+v", k)
	}
	if k := qnnPack(chat.Model{}, "int8"); k.Export != "music-format-int8" || k.Run["format"] != "int8" {
		t.Errorf("%+v", k)
	}
}
