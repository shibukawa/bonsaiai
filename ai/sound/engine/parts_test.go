package engine

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/music"
	"github.com/shibukawa/bonsaiai/internal/notes"
	"github.com/shibukawa/bonsaiai/internal/pitch"
	"github.com/shibukawa/bonsaiai/internal/sfx"
)

// TestPartNames: the programs' names as pitch.Prepare, notes.Prepare and sfx.Prepare give them.
func TestPartNames(t *testing.T) {
	if got := pitch.ProgramName("fp16"); got != fmt.Sprintf("swiftf0-r3-fp16-t%d", pitch.ProgramFrames) {
		t.Errorf("pitch %q", got)
	}
	if got := notes.ProgramName("fp16"); got != "basic-pitch-r2-fp16" {
		t.Errorf("notes %q", got)
	}
	if len(effectFiles) != 3 || effectFiles[sfx.PartText][0] != "text_encoder/model-00001-of-00002.safetensors" || effectFiles[sfx.PartDAC][0] != "vae/vae_128d_48k.pth" {
		t.Errorf("sfx exports' files %+v", effectFiles)
	}
}

// TestMusicProgramParts: the music's Core AI exports here, each once; the programs compiled at
// their first use (the encoder) not at the load; an export missing is converted.
func TestMusicProgramParts(t *testing.T) {
	dir := t.TempDir()
	ps := music.PlannedPrograms(context.Background(), music.Setup{Dir: dir, Backend: llm.BackendCoreAI, Encoder: true}, func() string { return "lut8" })
	for _, p := range ps[:3] {
		write(t, filepath.Join(p.Path, "main.mlirb"))
		write(t, filepath.Dir(p.Path)+".done")
	}
	parts, missing := musicProgramParts(airole.PrepareEnv{Ctx: context.Background()}, ps, true)
	if !missing {
		t.Error("the encoder's export, nowhere: not missing")
	}
	names := map[string]bool{}
	for _, pt := range parts {
		names[pt.Name] = pt.Compile
	}
	if len(parts) != 3 || !names["temporal.aimodel"] || !names["depth.aimodel"] || !names["decoder.aimodel"] {
		t.Errorf("parts %+v", parts)
	}
	write(t, filepath.Join(ps[3].Path, "main.mlirb"))
	write(t, filepath.Dir(ps[3].Path)+".done")
	parts, missing = musicProgramParts(airole.PrepareEnv{Ctx: context.Background()}, ps, true)
	if missing || len(parts) != 4 || parts[3].Name != "encoder.aimodel" || parts[3].Compile {
		t.Errorf("with the encoder: %v %+v", missing, parts)
	}
}

func write(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
}
