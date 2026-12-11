package flmdec

import (
	"slices"
	"testing"
)

// TestDraftVocab checks the draft vocabulary bonsaiai holds for Qwen3.5: 65536 ascending ids within
// its 248320 tokens, the stop and thinking tokens among them, and its encoding's round trip.
func TestDraftVocab(t *testing.T) {
	ids, err := DecodeDraftVocab(qwen35DraftVocab)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 65536 || ids[len(ids)-1] >= 248320 || !slices.IsSorted(ids) {
		t.Fatalf("%d ids, last %d", len(ids), ids[len(ids)-1])
	}
	for _, id := range []int32{248044, 248045, 248046, 248068, 248069} { // <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>
		if _, ok := slices.BinarySearch(ids, id); !ok {
			t.Errorf("no %d", id)
		}
	}
	if b := EncodeDraftVocab(ids); string(b) != string(qwen35DraftVocab) {
		t.Error("the encoding does not round-trip")
	}
}
