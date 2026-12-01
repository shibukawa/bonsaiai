package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

type fakeTranscriber struct {
	mu   sync.Mutex
	opts []speech.TranscribeOptions
	pcm  int
}

func (f *fakeTranscriber) Model() string { return "whisper-large-v3-turbo" }
func (f *fakeTranscriber) Transcribe(ctx context.Context, pcm []float32, o speech.TranscribeOptions) (speech.Transcript, error) {
	f.mu.Lock()
	f.opts, f.pcm = append(f.opts, o), len(pcm)
	f.mu.Unlock()
	return speech.Transcript{Text: " Hello there. How are you?", Lang: "en", Segments: []speech.Segment{
		{Start: 0, End: 1500 * time.Millisecond, Text: " Hello there."},
		{Start: 1500 * time.Millisecond, End: 62*time.Second + 5*time.Millisecond, Text: " How are you?"}}}, nil
}

type fakeSpeaker struct {
	mu    sync.Mutex
	paces bool
	opts  []speech.SpeakOptions
}

func (f *fakeSpeaker) Model() string { return "supertonic-3" }
func (f *fakeSpeaker) Rate() int     { return 44100 }
func (f *fakeSpeaker) Paces() bool   { return f.paces }
func (f *fakeSpeaker) Speak(ctx context.Context, text string, o speech.SpeakOptions) (speech.Audio, error) {
	f.mu.Lock()
	f.opts = append(f.opts, o)
	f.mu.Unlock()
	return speech.Audio{Samples: make([]float32, 44100), Rate: 44100}, nil // a second
}

type fakeImager struct {
	mu    sync.Mutex
	edits bool
	opts  []imagegen.Options
}

func (f *fakeImager) Model() string            { return "FLUX.2-klein-4B" }
func (f *fakeImager) Edits() bool              { return f.edits }
func (f *fakeImager) Sizes() []image.Point     { return []image.Point{{1024, 1024}, {512, 512}} }
func (f *fakeImager) EditSizes() []image.Point { return []image.Point{{1024, 1024}} }
func (f *fakeImager) GenerateAll(ctx context.Context, prompts []string, o imagegen.Options) (*imagegen.Pictures, error) {
	f.mu.Lock()
	f.opts = append(f.opts, o)
	f.mu.Unlock()
	p := &imagegen.Pictures{Size: image.Point{8, 8}, Steps: 4}
	for i := range prompts {
		img := image.NewRGBA(image.Rect(0, 0, 8, 8))
		img.Set(1, 1, color.RGBA{255, 0, 0, 255})
		p.Images = append(p.Images, img)
		p.Seeds = append(p.Seeds, uint64(7+i))
	}
	return p, nil
}

// multipartBody is a form with the fields and the files (name: field, then file name).
func multipartBody(t *testing.T, fields map[string]string, files map[string][]byte) (string, *bytes.Buffer) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for k, v := range fields {
		mw.WriteField(k, v)
	}
	for k, data := range files {
		field, name, _ := strings.Cut(k, ":")
		fw, err := mw.CreateFormFile(field, name)
		if err != nil {
			t.Fatal(err)
		}
		fw.Write(data)
	}
	mw.Close()
	return mw.FormDataContentType(), &buf
}

func postForm(t *testing.T, url string, fields map[string]string, files map[string][]byte) (*http.Response, []byte) {
	t.Helper()
	ct, body := multipartBody(t, fields, files)
	r, err := http.Post(url, ct, body)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	return r, b
}

func wav(t *testing.T, seconds float64) []byte {
	t.Helper()
	pcm := make([]float32, int(seconds*16000))
	for i := range pcm {
		pcm[i] = float32(0.3 * math.Sin(float64(i)*0.1))
	}
	var buf bytes.Buffer
	if err := speech.WriteWAV(&buf, pcm, 16000); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// Transcriptions read a WAV file and answer in each format; translations ask for English.
func TestTranscriptions(t *testing.T) {
	f := &fakeTranscriber{}
	srv := server(t, &Server{}, &entry{name: "whisper-large-v3-turbo", kind: catalog.KindTranscribe, pinned: true, v: f})
	clip := wav(t, 2)
	url := srv.URL + "/v1/audio/transcriptions"
	r, b := postForm(t, url, map[string]string{"model": "whisper-1", "language": "en"}, map[string][]byte{"file:a.wav": clip})
	var out map[string]any
	json.Unmarshal(b, &out)
	if r.StatusCode != 200 || out["text"] != "Hello there. How are you?" {
		t.Fatalf("json: %d %s", r.StatusCode, b)
	}
	if f.pcm != 32000 || f.opts[0].Language != "en" || f.opts[0].Translate {
		t.Errorf("asked %d samples with %+v", f.pcm, f.opts[0])
	}
	_, b = postForm(t, url, map[string]string{"response_format": "text"}, map[string][]byte{"file:a.wav": clip})
	if string(b) != "Hello there. How are you?\n" {
		t.Errorf("text %q", b)
	}
	_, b = postForm(t, url, map[string]string{"response_format": "srt"}, map[string][]byte{"file:a.wav": clip})
	if want := "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n00:00:01,500 --> 00:01:02,005\nHow are you?\n\n"; string(b) != want {
		t.Errorf("srt %q", b)
	}
	_, b = postForm(t, url, map[string]string{"response_format": "vtt"}, map[string][]byte{"file:a.wav": clip})
	if !strings.HasPrefix(string(b), "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n") {
		t.Errorf("vtt %q", b)
	}
	_, b = postForm(t, url, map[string]string{"response_format": "verbose_json"}, map[string][]byte{"file:a.wav": clip})
	var v struct {
		Task, Language string
		Duration       float64
		Segments       []struct{ Start, End float64 }
	}
	json.Unmarshal(b, &v)
	if v.Task != "transcribe" || v.Language != "en" || v.Duration != 2 || len(v.Segments) != 2 || v.Segments[1].End != 62.005 {
		t.Errorf("verbose_json %s", b)
	}
	// MP3 and the others are read, and Ogg Opus with the platform's codec; a broken WebM is
	// refused with what is wrong with it
	var mp3 bytes.Buffer
	audiofile.WriteMP3(&mp3, make([]float32, 44100), 44100)
	if r, b := postForm(t, url, nil, map[string][]byte{"file:a.mp3": mp3.Bytes()}); r.StatusCode != 200 || f.pcm < 15000 {
		t.Errorf("mp3: %d %s, %d samples", r.StatusCode, b, f.pcm)
	}
	var opus bytes.Buffer
	if err := audiofile.WriteOpus(&opus, make([]float32, 48000), 48000); err == nil {
		if r, b := postForm(t, url, nil, map[string][]byte{"file:a.opus": opus.Bytes()}); r.StatusCode != 200 {
			t.Errorf("ogg opus: %d %s", r.StatusCode, b)
		}
	} else if !errors.Is(err, audiofile.ErrNoCodec) {
		t.Errorf("WriteOpus: %v", err)
	}
	if r, b := postForm(t, url, nil, map[string][]byte{"file:a.webm": {0x1A, 0x45, 0xDF, 0xA3, 0x01, 0x02}}); r.StatusCode != 400 || !strings.Contains(string(b), "webm") {
		t.Errorf("a broken webm: %d %s", r.StatusCode, b)
	}
	r, _ = postForm(t, srv.URL+"/v1/audio/translations", map[string]string{"language": "ja"}, map[string][]byte{"file:a.wav": clip})
	if r.StatusCode != 200 || !f.opts[len(f.opts)-1].Translate || f.opts[len(f.opts)-1].Language != "" {
		t.Errorf("translation: %d %+v", r.StatusCode, f.opts[len(f.opts)-1])
	}
	for _, c := range []struct {
		fields map[string]string
		files  map[string][]byte
	}{
		{nil, map[string][]byte{"file:a.mp3": []byte("ID3\x03\x00not a wav")}},
		{map[string]string{"timestamp_granularities[]": "word"}, map[string][]byte{"file:a.wav": clip}},
		{map[string]string{"response_format": "xml"}, map[string][]byte{"file:a.wav": clip}},
		{map[string]string{"model": "whisper-1"}, nil},
	} {
		if r, b := postForm(t, url, c.fields, c.files); r.StatusCode != 400 {
			t.Errorf("%v %v: %d %s", c.fields, c.files != nil, r.StatusCode, b)
		}
	}
}

// Speech answers WAV at the model's rate, or PCM at 24 kHz, with the voice and the speed.
func TestSpeech(t *testing.T) {
	f := &fakeSpeaker{paces: true}
	srv := server(t, &Server{}, &entry{name: "supertonic-3", kind: catalog.KindSpeech, pinned: true, v: f})
	r, err := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"model": "tts-1", "input": "Hello.", "voice": "onyx", "speed": 1.25}`))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != 200 || r.Header.Get("Content-Type") != "audio/mpeg" || audiofile.Format(b) != audiofile.MP3 {
		t.Fatalf("mp3 (the default): %d %s %q", r.StatusCode, r.Header.Get("Content-Type"), b[:min(len(b), 40)])
	}
	if pcm, err := audiofile.Read(b, 16000); err != nil || len(pcm) < 15000 {
		t.Errorf("the mp3 read back: %d samples, %v", len(pcm), err)
	}
	for format, check := range map[string]func([]byte) bool{
		"wav":  func(b []byte) bool { return bytes.HasPrefix(b, []byte("RIFF")) },
		"flac": func(b []byte) bool { return audiofile.Format(b) == audiofile.FLAC },
	} {
		r, _ := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input": "Hello.", "response_format": "`+format+`"}`))
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		if r.StatusCode != 200 || !check(b) {
			t.Errorf("%s: %d %q", format, r.StatusCode, b[:min(len(b), 16)])
		}
	}
	if o := f.opts[0]; o.Voice != "male" || o.Speed != 1.25 {
		t.Errorf("options %+v", o)
	}
	r, _ = http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input": "Hello.", "response_format": "pcm", "voice": "alloy"}`))
	b, _ = io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != 200 || len(b) < 2*23990 || len(b) > 2*24010 || f.opts[len(f.opts)-1].Voice != "female" {
		t.Errorf("pcm: %d, %d bytes, %+v", r.StatusCode, len(b), f.opts[len(f.opts)-1])
	}
	// opus and aac with the platform's codecs, 501 without
	for format, want := range map[string]string{"opus": audiofile.Opus, "aac": audiofile.ADTS} {
		r, _ := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input": "Hello.", "response_format": "`+format+`"}`))
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		switch {
		case r.StatusCode == 501 && strings.Contains(string(b), "codec_unavailable"):
		case r.StatusCode != 200 || audiofile.Format(b) != want:
			t.Errorf("%s: %d %q", format, r.StatusCode, b[:min(len(b), 16)])
		}
	}
	for _, body := range []string{`{"input": "x", "response_format": "webm"}`, `{"input": " "}`, `{"input": "x", "stream_format": "sse"}`} {
		if code, _ := post(t, srv, "/v1/audio/speech", body); code != 400 {
			t.Errorf("%s: %d", body, code)
		}
	}
}

func decodePNG(t *testing.T, b64 string) image.Image {
	t.Helper()
	b, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// Generations draw n pictures at the size asked, as base64 or at a URL kept here.
func TestGenerations(t *testing.T) {
	f := &fakeImager{}
	srv := server(t, &Server{}, &entry{name: "FLUX.2-klein-4B", kind: catalog.KindImage, pinned: true, v: f})
	code, out := post(t, srv, "/v1/images/generations", `{"model": "dall-e-3", "prompt": "a red dot", "n": 2, "size": "1536x1024", "seed": 7}`)
	if code != 200 {
		t.Fatalf("%d %v", code, out)
	}
	data := out["data"].([]any)
	if len(data) != 2 || out["size"] != "8x8" {
		t.Fatalf("data %v", out)
	}
	if img := decodePNG(t, data[0].(map[string]any)["b64_json"].(string)); img.Bounds().Dx() != 8 {
		t.Errorf("picture %v", img.Bounds())
	}
	if o := f.opts[0]; o.Width != 1536 || o.Height != 1024 || o.Seed != 7 || o.Batch != 2 || len(o.References) != 0 {
		t.Errorf("options %+v", o)
	}
	code, out = post(t, srv, "/v1/images/generations", `{"prompt": "a red dot", "response_format": "url", "output_format": "jpeg"}`)
	u := out["data"].([]any)[0].(map[string]any)["url"].(string)
	if code != 200 || !strings.HasPrefix(u, srv.URL+"/v1/images/files/") || !strings.HasSuffix(u, ".jpg") {
		t.Fatalf("url %d %v", code, out)
	}
	r, err := http.Get(u)
	if err != nil || r.StatusCode != 200 || r.Header.Get("Content-Type") != "image/jpeg" {
		t.Errorf("GET the picture: %v %v", r, err)
	}
	r.Body.Close()
	for _, body := range []string{`{"prompt": "x", "size": "big"}`, `{"prompt": "x", "n": 11}`, `{"prompt": ""}`, `{"prompt": "x", "output_format": "webp"}`, `{"prompt": "x", "background": "transparent"}`} {
		if code, _ := post(t, srv, "/v1/images/generations", body); code != 400 {
			t.Errorf("%s: %d", body, code)
		}
	}
	// a model that does not edit refuses edits
	var buf bytes.Buffer
	png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	if r, b := postForm(t, srv.URL+"/v1/images/edits", map[string]string{"prompt": "make it blue"}, map[string][]byte{"image:a.png": buf.Bytes()}); r.StatusCode != 400 || !strings.Contains(string(b), "does not draw from pictures") {
		t.Errorf("edit on a model that does not: %d %s", r.StatusCode, b)
	}
}

// Edits draw from the pictures of the form.
func TestEdits(t *testing.T) {
	f := &fakeImager{edits: true}
	srv := server(t, &Server{}, &entry{name: "FLUX.2-klein-4B", kind: catalog.KindImage, pinned: true, v: f})
	var a, b bytes.Buffer
	png.Encode(&a, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	png.Encode(&b, image.NewRGBA(image.Rect(0, 0, 6, 6)))
	r, body := postForm(t, srv.URL+"/v1/images/edits", map[string]string{"prompt": "put image 2 into image 1", "n": "1", "seed": "3", "steps": "2"},
		map[string][]byte{"image[]:a.png": a.Bytes(), "image:b.png": b.Bytes()})
	if r.StatusCode != 200 {
		t.Fatalf("%d %s", r.StatusCode, body)
	}
	if o := f.opts[0]; len(o.References) != 2 || o.Seed != 3 || o.Steps != 2 {
		t.Errorf("options %+v", o)
	}
	if r, _ := postForm(t, srv.URL+"/v1/images/edits", map[string]string{"prompt": "x"}, map[string][]byte{"image:a.png": a.Bytes(), "mask:m.png": a.Bytes()}); r.StatusCode != 400 {
		t.Errorf("a mask: %d", r.StatusCode)
	}
	if r, _ := postForm(t, srv.URL+"/v1/images/edits", map[string]string{"prompt": "x"}, map[string][]byte{"image:a.png": []byte("not a picture")}); r.StatusCode != 400 {
		t.Errorf("not a picture: %d", r.StatusCode)
	}
}

// OpenAI's own names of one kind go to the default of that kind; of another, they are unknown.
func TestOpenAINames(t *testing.T) {
	s := &Server{}
	s.list = []*entry{{name: "FLUX.2-klein-4B", kind: catalog.KindImage, pinned: true, v: &fakeImager{}},
		{name: "Anima-Turbo", kind: catalog.KindImage, get: func(context.Context) (any, error) { return &fakeImager{}, nil }},
		{name: "supertonic-3", kind: catalog.KindSpeech, pinned: true, v: &fakeSpeaker{}}}
	s.once.Do(func() {})
	if en, _, _, _ := s.find("gpt-image-1", catalog.KindImage); en == nil || en.name != "FLUX.2-klein-4B" {
		t.Errorf("gpt-image-1: %+v", en)
	}
	if en, _, _, _ := s.find("tts-1-hd", catalog.KindSpeech); en == nil || en.name != "supertonic-3" {
		t.Errorf("tts-1-hd: %+v", en)
	}
	if en, code, _, _ := s.find("whisper-1", catalog.KindImage); en != nil || code != 404 {
		t.Errorf("whisper-1 for a picture: %+v %d", en, code)
	}
	if en, code, _, msg := s.find("supertonic-3", catalog.KindImage); en != nil || code != 400 || !strings.Contains(msg, "/v1/audio/speech") {
		t.Errorf("a speech model for a picture: %d %s", code, msg)
	}
}

// fullImager fails as AMD's NPU does when its columns are taken, until room is made.
type fullImager struct {
	fakeImager
	full *atomic.Bool
}

func (f *fullImager) GenerateAll(ctx context.Context, prompts []string, o imagegen.Options) (*imagegen.Pictures, error) {
	if f.full.Load() {
		return nil, errors.New("anima: step 0: iron: dit_out_n1024: CREATE_HWCTX: invalid argument")
	}
	return f.fakeImager.GenerateAll(ctx, prompts, o)
}

// When the NPU has no room for a model's programs, the models not in use that can be loaded
// again are let go and the call runs once more.
func TestMakeRoom(t *testing.T) {
	var full atomic.Bool
	full.Store(true)
	released := 0
	speechModel := &entry{name: "supertonic-3", kind: catalog.KindSpeech, pinned: true, v: &fakeSpeaker{},
		get:     func(context.Context) (any, error) { return &fakeSpeaker{}, nil },
		release: func() error { released++; full.Store(false); return nil }}
	chat := &entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: &fake{name: "LFM3-1.7B"}} // cannot be loaded again
	srv := server(t, &Server{}, chat, speechModel, &entry{name: "Anima-Turbo", kind: catalog.KindImage, pinned: true, v: &fullImager{full: &full}})
	code, out := post(t, srv, "/v1/images/generations", `{"prompt": "an apple"}`)
	if code != 200 || released != 1 {
		t.Fatalf("%d %v, %d released", code, out, released)
	}
	if speechModel.loaded() != nil || chat.loaded() == nil {
		t.Error("the speech model was kept, or the chat model let go")
	}
	// the speech model is loaded again at its next request
	if code, _ := post(t, srv, "/v1/audio/speech", `{"input": "hi"}`); code != 200 || speechModel.loaded() == nil {
		t.Errorf("speech after: %d", code)
	}
}
