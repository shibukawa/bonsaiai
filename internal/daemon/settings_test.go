package daemon

import (
	"slices"
	"testing"
)

func TestWritebacks(t *testing.T) {
	got := Writebacks(map[string]string{
		"BONSAIAI_MODEL_SOURCE":   "https://user:xxxxx@nas.local:5006/llm?writeback=true&insecure=true",
		"BONSAIAI_MODEL_SOURCE_1": "file:///mnt/llm",
		"BONSAIAI_MODEL_SOURCE_2": "s3://bucket/bonsaiai?writeback=1",
		"BONSAIAI_MODEL_SOURCE_3": "file:///x?writeback=maybe",
		"BONSAIAI_CACHE":          "/tmp/c?writeback=true",
	})
	if want := []string{"BONSAIAI_MODEL_SOURCE", "BONSAIAI_MODEL_SOURCE_2"}; !slices.Equal(got, want) {
		t.Fatalf("Writebacks = %v, want %v", got, want)
	}
	if got := Writebacks(nil); len(got) != 0 {
		t.Fatalf("Writebacks(nil) = %v", got)
	}
}
