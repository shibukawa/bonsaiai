package sourcescmd

import (
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// gpt-oss-20b has two exports for AMD's NPU: the 16 GB machines' (16 experts a layer placed)
// and the 24 GB ones' (all of them); LFM3-1.7B two of its context (64512, and 128000 from 16 GB);
// the others one.
func TestAMDForms(t *testing.T) {
	m, ok := chat.Lookup("gpt-oss-20b")
	if !ok {
		t.Fatal("no gpt-oss-20b")
	}
	forms := AMDForms(m)
	if len(forms) != 2 {
		t.Fatalf("%d forms, want 2", len(forms))
	}
	if !strings.Contains(strings.Join(forms[0].AMDExport, " "), "--expert-places") ||
		strings.Contains(strings.Join(forms[1].AMDExport, " "), "--expert-places") {
		t.Errorf("forms %v and %v", forms[0].AMDExport, forms[1].AMDExport)
	}
	if m, ok := chat.Lookup("LFM3-1.7B"); !ok || len(AMDForms(m)) != 2 {
		t.Errorf("LFM3-1.7B: %d forms, want 2", len(AMDForms(m)))
	} else if f := AMDForms(m); !strings.Contains(strings.Join(f[0].AMDExport, " "), "64512") || !strings.Contains(strings.Join(f[1].AMDExport, " "), "128000") {
		t.Errorf("LFM3-1.7B: forms %v and %v", f[0].AMDExport, f[1].AMDExport)
	}
	if m, ok := chat.Lookup("plamo-3-translate-0.8b"); !ok || len(AMDForms(m)) != 1 {
		t.Errorf("plamo-3-translate-0.8b: %d forms, want 1", len(AMDForms(m)))
	}
}
