package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The config gives OpenCode the media tool's server when there is one, its calls up to 10 minutes.
func TestOpenCodeConfigMCP(t *testing.T) {
	b, err := openCodeConfig("http://127.0.0.1:31234/v1", "http://127.0.0.1:31234/mcp", []openModel{{"LFM3-Omni-2B", 128000, "", true, true}})
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		MCP map[string]struct {
			Type, URL string
			Enabled   bool
			OAuth     bool `json:"oauth"`
			Timeout   int
		} `json:"mcp"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	m := c.MCP["bonsaiai"]
	if m.Type != "remote" || m.URL != "http://127.0.0.1:31234/mcp" || !m.Enabled || m.OAuth || m.Timeout != 600000 {
		t.Errorf("mcp %s", b)
	}
	if b, _ := openCodeConfig("http://127.0.0.1:31234/v1", "", []openModel{{"LFM3-1.7B", 64512, "", false, false}}); strings.Contains(string(b), `"mcp"`) {
		t.Errorf("a text model's config has the tool: %s", b)
	}
}

// rpc posts one JSON-RPC request to h and decodes its answer.
func rpc(t *testing.T, h http.Handler, method string, params any) map[string]any {
	t.Helper()
	b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(b)))
	var out map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatalf("%s: %v (%s)", method, err, w.Body)
	}
	return out
}

// The server answers initialize and lists the tool by what the model reads; a notification is
// accepted with no answer.
func TestMediaToolList(t *testing.T) {
	tool := &mediaTool{model: "m", images: true}
	init := rpc(t, tool, "initialize", map[string]any{"protocolVersion": "2025-03-26"})
	if r := init["result"].(map[string]any); r["protocolVersion"] != "2025-03-26" || r["capabilities"].(map[string]any)["tools"] == nil {
		t.Errorf("initialize %v", init)
	}
	list := rpc(t, tool, "tools/list", nil)
	tools := list["result"].(map[string]any)["tools"].([]any)
	d := tools[0].(map[string]any)["description"].(string)
	if len(tools) != 1 || !strings.Contains(d, "HEIC") || strings.Contains(d, "audio") {
		t.Errorf("tools %v", tools)
	}
	if d := (&mediaTool{audio: true}).description(); !strings.Contains(d, "MP3") || strings.Contains(d, "HEIC") {
		t.Errorf("a model of audio alone: %s", d)
	}
	w := httptest.NewRecorder()
	tool.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(`{"jsonrpc":"2.0","method":"notifications/initialized"}`)))
	if w.Code != http.StatusAccepted || w.Body.Len() != 0 {
		t.Errorf("a notification: %d %q", w.Code, w.Body)
	}
	if (&mediaTool{}).offered() {
		t.Error("a text model offered the tool")
	}
}

// A picture comes back as JPEG (OpenCode attaches it); a file of neither kind is the call's error.
func TestMediaToolPicture(t *testing.T) {
	dir := t.TempDir()
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	img.Set(1, 1, color.RGBA{255, 0, 0, 255})
	var b bytes.Buffer
	png.Encode(&b, img)
	os.WriteFile(filepath.Join(dir, "a.png"), b.Bytes(), 0o644)
	os.WriteFile(filepath.Join(dir, "a.bin"), []byte{0, 1, 2, 3, 4, 5, 6, 7}, 0o644)
	tool := &mediaTool{model: "m", images: true}
	res := rpc(t, tool, "tools/call", map[string]any{"name": "media", "arguments": map[string]any{"path": filepath.Join(dir, "a.png")}})["result"].(map[string]any)
	content := res["content"].([]any)
	pic := content[1].(map[string]any)
	data, _ := base64.StdEncoding.DecodeString(pic["data"].(string))
	if res["isError"] != nil || len(content) != 2 || pic["type"] != "image" || pic["mimeType"] != "image/jpeg" || !bytes.HasPrefix(data, []byte{0xff, 0xd8, 0xff}) ||
		!strings.Contains(content[0].(map[string]any)["text"].(string), "a.png is an image, image/png") {
		t.Errorf("a PNG: %v", content)
	}
	res = rpc(t, tool, "tools/call", map[string]any{"name": "media", "arguments": map[string]any{"path": filepath.Join(dir, "a.bin")}})["result"].(map[string]any)
	if res["isError"] != true || !strings.Contains(res["content"].([]any)[0].(map[string]any)["text"].(string), "not a picture, a video or an audio file") {
		t.Errorf("a binary file: %v", res)
	}
}

// A clip is sent to the model as input_audio with the request to write down what is said; its
// answer is the tool's text.
func TestMediaToolClip(t *testing.T) {
	var got map[string]any
	chat := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		json.Unmarshal(b, &got)
		io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":" Front, center. "}}]}`)
	}))
	defer chat.Close()
	dir := t.TempDir()
	// a WAV of a few samples
	wav := []byte("RIFF\x2c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x08\x00\x00\x00\x00\x00\x01\x00\x02\x00\x03\x00")
	os.WriteFile(filepath.Join(dir, "a.wav"), wav, 0o644)
	tool := &mediaTool{model: "LFM3-Omni-2B", audio: true, chatURL: chat.URL, client: chat.Client()}
	res := rpc(t, tool, "tools/call", map[string]any{"name": "media", "arguments": map[string]any{"path": filepath.Join(dir, "a.wav")}})["result"].(map[string]any)
	text := res["content"].([]any)[0].(map[string]any)["text"].(string)
	if res["isError"] != nil || text != "What LFM3-Omni-2B heard in a.wav (wav):\nFront, center." {
		t.Errorf("the tool's result %v", res)
	}
	parts := got["messages"].([]any)[0].(map[string]any)["content"].([]any)
	audio := parts[0].(map[string]any)["input_audio"].(map[string]any)["data"].(string)
	if got["model"] != "LFM3-Omni-2B" || audio != base64.StdEncoding.EncodeToString(wav) || parts[1].(map[string]any)["text"] != listenPrompt {
		t.Errorf("the request %v", got)
	}
	// a model that reads no audio is not asked
	if res := rpc(t, &mediaTool{model: "x", images: true}, "tools/call", map[string]any{"name": "media", "arguments": map[string]any{"path": filepath.Join(dir, "a.wav")}})["result"].(map[string]any); res["isError"] != true {
		t.Errorf("a model of images alone: %v", res)
	}
}
