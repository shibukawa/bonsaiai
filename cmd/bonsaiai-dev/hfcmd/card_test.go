package hfcmd

import (
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// The card of a model of the built-in models.yaml: what runs it (by the NPUs of its folders),
// its task and content, and the part written by hand kept.
func TestCard(t *testing.T) {
	t.Setenv(chat.ModelsEnv, "")
	if err := chat.LoadModels(nil, true, nil); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { chat.LoadModels(nil, false, nil) })
	m, ok := chat.Lookup("Anima-Turbo")
	if !ok {
		t.Fatal("no Anima-Turbo")
	}
	var man manifest
	man.Bonsaiai.Entries = []manifestEntry{
		{Path: "amd-xdna2/anima-turbo.amd-npu2/v4", Kind: "iron-anima", Target: "amd-xdna2", Bytes: 6.13e9, Made: "2026-12-01T10:00:00Z"},
		{Path: "coreai/anima-turbo.coreai/v5", Kind: chat.CoreAIKind, Target: "coreai", Bytes: 3.07e9},
	}
	old := "---\nlicense: other\n---\n# old\n\n" + keepMark + "\n\nChecked on a Ryzen AI 9 365.\n"
	c := card(m, "0123456789abcdef0123456789abcdef01234567", man, "", kept([]byte(old)))
	if os.Getenv("CARD") != "" {
		t.Log("\n" + c)
	}
	for _, want := range []string{
		"base_model: circlestone-labs/Anima\n",
		"pipeline_tag: text-to-image\n",
		"not-for-all-audiences",
		"run only with [bonsaiai]",
		"bonsaiai-image generate -m Anima-Turbo",
		"| AMD Ryzen AI NPU (XDNA2: Strix Point and later) | Linux (checked); Windows through XRT (not checked yet) | `amd-xdna2` | 8 GB | 3.5 GB | 6.13 GB |",
		"| Apple Neural Engine (every Mac with Core AI) | macOS 27 and later | `coreai`, `coreai-<chip>` | 8 GB | 4.8 GB | 3.07 GB |",
		"| 6.13 GB | 2026-12-01 |",
		keepMark + "\n\nChecked on a Ryzen AI 9 365.\n",
	} {
		if !strings.Contains(c, want) {
			t.Errorf("no %q in the card:\n%s", want, c)
		}
	}
	if strings.Contains(c, "Qualcomm") || strings.Contains(c, "# old") {
		t.Errorf("a folder it lacks, or the old card:\n%s", c)
	}
	// made again from itself: the same
	if again := card(m, "0123456789abcdef0123456789abcdef01234567", man, "", kept([]byte(c))); again != c {
		t.Errorf("made again:\n%s", again)
	}
}
