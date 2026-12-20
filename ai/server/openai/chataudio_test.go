package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// saying is a speech model that keeps what it was asked to say: half a second of speech each.
type saying struct {
	mu    sync.Mutex
	texts []string
	opts  []speech.SpeakOptions
}

func (f *saying) Model() string { return "LFM3-Audio-2B" }
func (f *saying) Rate() int     { return 24000 }
func (f *saying) Paces() bool   { return false }
func (f *saying) Speak(ctx context.Context, t string, o speech.SpeakOptions) (speech.Audio, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.texts, f.opts = append(f.texts, t), append(f.opts, o)
	return speech.Audio{Samples: make([]float32, 12000), Rate: 24000}, nil
}

func voicedServer(t *testing.T, answer string) (*fake, *saying, *httptest.Server) {
	chat := &fake{name: "LFM3-Omni-2B", answers: []text.Answer{{Text: answer, Finish: "stop"}, {Text: answer, Finish: "stop"}}}
	sp := &saying{}
	srv := server(t, &Server{},
		&entry{name: "LFM3-Omni-2B", kind: catalog.KindChat, pinned: true, v: chat},
		&entry{name: "LFM3-Audio-2B", kind: catalog.KindSpeech, pinned: true, v: sp})
	return chat, sp, srv
}

// The answer is spoken sentence by sentence, its Markdown left out, in its letters' language;
// the message has the speech as base64 WAV and the answer as its transcript, its content null.
func TestChatAudio(t *testing.T) {
	_, sp, srv := voicedServer(t, "これは**ハチドリ**です。羽が速く動きます。")
	code, out := post(t, srv, "/v1/chat/completions", `{"model": "LFM3-Omni-2B", "messages": [{"role": "user", "content": "何?"}],
		"modalities": ["text", "audio"], "audio": {"voice": "onyx", "format": "wav"}}`)
	if code != 200 {
		t.Fatalf("%d %v", code, out)
	}
	msg := out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	audio, _ := msg["audio"].(map[string]any)
	data, _ := base64.StdEncoding.DecodeString(audio["data"].(string))
	if msg["content"] != nil || audio["transcript"] != "これは**ハチドリ**です。羽が速く動きます。" || !bytes.HasPrefix(data, []byte("RIFF")) ||
		!strings.HasPrefix(audio["id"].(string), "audio_") || audio["expires_at"] == nil {
		t.Errorf("message %v", msg)
	}
	if strings.Join(sp.texts, "|") != "これはハチドリです。|羽が速く動きます。" || sp.opts[0].Language != "ja" || sp.opts[0].Voice != "male" || sp.opts[0].Seed != sp.opts[1].Seed {
		t.Errorf("said %q with %+v", sp.texts, sp.opts)
	}
}

// A stream gives the answer as audio.transcript deltas, then each sentence's speech as pcm16.
func TestChatAudioStream(t *testing.T) {
	_, sp, srv := voicedServer(t, "Hello there. How are you?")
	r, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"messages": [{"role": "user", "content": "hi"}],
		"stream": true, "modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "pcm16"}}`))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	var transcript strings.Builder
	pcm, content, done := 0, "", false
	sc := bufio.NewScanner(r.Body)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		line, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if line == "[DONE]" {
			done = true
			break
		}
		var c struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
					Audio   struct {
						Transcript, Data string
						ExpiresAt        int64 `json:"expires_at"`
					} `json:"audio"`
				} `json:"delta"`
			} `json:"choices"`
		}
		json.Unmarshal([]byte(line), &c)
		for _, ch := range c.Choices {
			content += ch.Delta.Content
			transcript.WriteString(ch.Delta.Audio.Transcript)
			b, _ := base64.StdEncoding.DecodeString(ch.Delta.Audio.Data)
			pcm += len(b)
		}
	}
	if !done || transcript.String() != "Hello there. How are you?" || content != "" || pcm != 2*2*12000 || len(sp.texts) != 2 || sp.opts[0].Language != "" {
		t.Errorf("done %v, transcript %q, content %q, %d bytes of pcm, said %q", done, transcript.String(), content, pcm, sp.texts)
	}
}

// A stream's speech is pcm16; a modality other than text and audio, and a server without a
// speech model, are refused.
func TestChatAudioRefused(t *testing.T) {
	_, _, srv := voicedServer(t, "ok")
	for body, want := range map[string]string{
		`{"messages": [{"role": "user", "content": "hi"}], "stream": true, "modalities": ["text", "audio"], "audio": {"format": "mp3"}}`: "pcm16",
		`{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "image"]}`:                                             "not text or audio",
		`{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"], "audio": {"format": "ogg"}}`:                 "audio.format is",
	} {
		if code, out := post(t, srv, "/v1/chat/completions", body); code != 400 || !strings.Contains(out["error"].(map[string]any)["message"].(string), want) {
			t.Errorf("%s: %d %v", body, code, out)
		}
	}
	plain := server(t, &Server{}, &entry{name: "LFM3-Omni-2B", kind: catalog.KindChat, pinned: true, v: &fake{name: "LFM3-Omni-2B"}})
	if code, out := post(t, plain, "/v1/chat/completions", `{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"]}`); code != 404 ||
		!strings.Contains(out["error"].(map[string]any)["message"].(string), "speech model") {
		t.Errorf("no speech model: %d %v", code, out)
	}
	// text alone is as before
	if code, out := post(t, plain, "/v1/chat/completions", `{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text"]}`); code != 200 ||
		out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"] != "ok" {
		t.Errorf("text: %d %v", code, out)
	}
}

// talker is a chat model that speaks in its own voice: half a second of speech after its text.
type talker struct {
	fake
	spoken []bool
}

func (t *talker) Speaks() bool { return true }
func (t *talker) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	t.spoken = append(t.spoken, o.Speak)
	a, err := t.fake.Reply(ctx, msgs, o, fn)
	if o.Speak {
		a.Audio, a.AudioRate = make([]float32, 12000), 24000
		if fn != nil {
			fn(text.Delta{Audio: make([]float32, 12000)})
		}
	}
	return a, err
}

// A model that speaks says the answer itself when the request names no speech model: no speech
// model is asked, the message's audio is its own; with one named, or with tools, the speech model.
func TestChatAudioOwnVoice(t *testing.T) {
	chat := &talker{fake: fake{name: "LFM3-Omni-2B", answers: []text.Answer{{Text: "Hi.", Finish: "stop"}, {Text: "Hi.", Finish: "stop"}, {Text: "Hi.", Finish: "stop"}}}}
	sp := &saying{}
	srv := server(t, &Server{},
		&entry{name: "LFM3-Omni-2B", kind: catalog.KindChat, pinned: true, v: chat},
		&entry{name: "LFM3-Audio-2B-TTS", kind: catalog.KindSpeech, pinned: true, v: sp})
	code, out := post(t, srv, "/v1/chat/completions", `{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"], "audio": {"format": "wav"}}`)
	msg := out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	audio, _ := msg["audio"].(map[string]any)
	data, _ := base64.StdEncoding.DecodeString(audio["data"].(string))
	if code != 200 || msg["content"] != nil || audio["transcript"] != "Hi." || !bytes.HasPrefix(data, []byte("RIFF")) || len(sp.texts) != 0 || !chat.spoken[0] {
		t.Fatalf("%d %v, said %q", code, msg, sp.texts)
	}
	// the stream's audio.data as the model made it
	r, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"stream": true, "messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"]}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if !strings.Contains(string(body), `"data":"`) || len(sp.texts) != 0 || !chat.spoken[1] {
		t.Errorf("stream %s", body)
	}
	// a speech model named: it says the answer, the model writes text alone
	if code, _ := post(t, srv, "/v1/chat/completions", `{"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"], "audio": {"model": "LFM3-Audio-2B-TTS"}}`); code != 200 || len(sp.texts) != 1 || chat.spoken[2] {
		t.Errorf("a speech model named: %d, said %q, spoken %v", code, sp.texts, chat.spoken)
	}
}
