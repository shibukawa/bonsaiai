package speech

import "testing"

func TestGuessLanguage(t *testing.T) {
	for _, c := range []struct{ text, want string }{
		{"Hello, how are you?", ""},
		{"こんにちは。今日はいい天気ですね。", "ja"},
		{"東京タワーは Tokyo Tower と呼ばれます。", "ja"},
		{"안녕하세요, 반갑습니다.", "ko"},
		{"你好，今天天气很好。", "zh"},
		{"Use the 関数 here, please, and then call it again from the main loop.", ""},
	} {
		if got := GuessLanguage(c.text); got != c.want {
			t.Errorf("%q: %q, want %q", c.text, got, c.want)
		}
	}
}

func TestSpokenText(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"This is a **hummingbird**.", "This is a hummingbird."},
		{"## Result\n- one *small* bird\n- a `wave`", "Result\none small bird\na wave"},
		{"See [the docs](https://example.com/x) or https://example.com.", "See the docs or"},
		{"Run this:\n```go\nfmt.Println(1)\n```\nthen stop.", "Run this:\n(code)\nthen stop."},
		{"| Card | Color |\n|---|---|\n| 1 | red |", "Card, Color\n1, red"},
		{"> quoted ***both***", "quoted both"},
	} {
		if got := SpokenText(c.in); got != c.want {
			t.Errorf("%q:\n got %q\nwant %q", c.in, got, c.want)
		}
	}
}
