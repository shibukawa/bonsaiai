package llm

import "testing"

// TestUpgradeMeta reads the keys of a program made while bonsaiai was hwnpu (the Core ML packages
// of the sources keep them) as today's, a key of today's prefix winning.
func TestUpgradeMeta(t *testing.T) {
	old := map[string]string{
		"com.github.shibukawa.hwnpu.arch":         "ppocr-det",
		"com.github.shibukawa.hwnpu.param.frames": "64",
		"com.github.shibukawa.hwnpu.softcap":      "30",
		"com.github.shibukawa.bonsaiai.softcap":   "50",
	}
	m := UpgradeMeta(old)
	if m[MetaArch] != "ppocr-det" || m[MetaParam+"frames"] != "64" || HostSoftcap(m) != 50 {
		t.Fatalf("UpgradeMeta = %v", m)
	}
	if _, ok := old[MetaArch]; ok {
		t.Fatal("UpgradeMeta changed its argument")
	}
	now := map[string]string{MetaArch: "x"}
	if m := UpgradeMeta(now); len(m) != 1 || m[MetaArch] != "x" {
		t.Fatalf("UpgradeMeta(today's) = %v", m)
	}
}
