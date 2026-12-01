package ming

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// The prompt's ids in Ming's chat template as Ming's own tokenizer gives them
// (tools/ref/ref_ming_image.py cond writes ids.json), from mllm/tokenizer.json.
func TestTokenize(t *testing.T) {
	root := os.Getenv("BONSAIAI_TEST_MING")
	if root == "" {
		t.Skip("BONSAIAI_TEST_MING names Ming-Image-0.2-Design's folder")
	}
	tok, err := OpenTokenizer(filepath.Join(root, "mllm"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ prompt, ids string }{
		{"A red fox sitting in fresh snow under a pale winter sun, soft light, photorealistic.", "/tmp/ming-img-fox/ids.json"},
		{"一只穿着宇航服的猫在月球上弹吉他，背景是蓝色的地球，赛博朋克风格的霓虹灯光。", "/tmp/ming-img-cat/ids.json"},
	} {
		b, err := os.ReadFile(c.ids)
		if err != nil {
			t.Skip(err)
		}
		var want []int32
		json.Unmarshal(b, &want)
		if got := tok.Prompt(c.prompt); !slices.Equal(got, want) {
			t.Errorf("%q:\n got %v\nwant %v", c.prompt, got, want)
		}
	}
}

// An edit's ids (ref_ming_image.py cond --image writes them from Ming's processor).
func TestEditPrompt(t *testing.T) {
	root := os.Getenv("BONSAIAI_TEST_MING")
	b, err := os.ReadFile("/tmp/ming-edit512/ids.json")
	if root == "" || err != nil {
		t.Skip("BONSAIAI_TEST_MING and an edit's ids.json")
	}
	var want []int32
	json.Unmarshal(b, &want)
	tok, err := OpenTokenizer(filepath.Join(root, "mllm"))
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.EditPrompt("Make the fox wear a red knitted scarf.", 576); !slices.Equal(got, want) {
		t.Errorf("got %d ids %v\nwant %d %v", len(got), got[:30], len(want), want[:30])
	}
}
