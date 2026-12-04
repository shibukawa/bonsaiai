package chat

import (
	"testing"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// A repository of hub pins a commit for an HTP (qnn-v81), and a machine of that HTP reads its
// packages at that commit (not apple's or amd-xdna2's).
func TestHubQNNTarget(t *testing.T) {
	if !HubTarget.MatchString("qnn-v81") || HubTarget.MatchString("qnn") || HubTarget.MatchString("qnn-81") {
		t.Error("qnn-vN is the target of an HTP's packages, qnn and qnn-81 are not")
	}
	pins := map[string]string{"apple": "a", "amd-xdna2": "b", "qnn-v81": "c"}
	if got := shared.HubPin(pins, "qnn-v81", ""); got != "c" {
		t.Errorf("qnn-v81 reads %q, want c", got)
	}
	if got := shared.HubPin(pins, "qnn-v79", ""); got != "" {
		t.Errorf("an HTP with no pin reads %q", got)
	}
}
