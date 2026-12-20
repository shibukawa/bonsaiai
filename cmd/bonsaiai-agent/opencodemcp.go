package main

// The media tool opencode gives OpenCode: a Model Context Protocol server (streamable HTTP, the
// JSON answers alone) at /mcp beside the models, for the files OpenCode's read refuses. OpenCode
// 1.19.6 attaches PNG, JPEG, GIF, WebP and PDF alone, of read, of a file attached (-f) and of an
// MCP tool's result: a clip, a HEIC or AVIF picture and a video are "Cannot read binary file".
// The tool shows a picture as JPEG and a video as pictures spread over it, which OpenCode attaches
// to its result; a clip it gives the model OpenCode runs on to listen to (the server's
// /v1/chat/completions, the clip as input_audio), and returns what the model heard as text, since
// OpenCode passes no audio of a tool to the model. It is offered for what that model reads.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/mediafile"
)

// mcpProtocol is the version of the protocol the server answers with when the client asks for
// one it does not know.
const mcpProtocol = "2025-06-18"

// maxMediaFile is the most bytes of a file the media tool reads.
const maxMediaFile = 64 << 20

// mediaTool is the MCP server of the media tool for model (the one OpenCode starts on), whose
// chat completions are at chatURL.
type mediaTool struct {
	model         string
	images, audio bool
	chatURL       string
	client        *http.Client
}

// offered reports whether the model reads anything the tool gives.
func (t *mediaTool) offered() bool { return t.images || t.audio }

// description is the tool's, by what the model reads.
func (t *mediaTool) description() string {
	var what []string
	if t.images {
		what = append(what, "a picture in HEIC or AVIF, or a video (MP4, MOV, WebM: you are shown pictures spread over it)")
	}
	if t.audio {
		what = append(what, "an audio file (WAV, MP3, FLAC, Ogg, M4A, AAC: you are given what is said and heard in it, as text)")
	}
	return "Look at or listen to a file that the read tool cannot open (\"Cannot read binary file\"): " +
		strings.Join(what, ", or ") + ". Give its path."
}

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
}

func (t *mediaTool) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		// no stream of the server's own messages (GET) and no session to end (DELETE)
		w.Header().Set("Allow", "POST")
		http.Error(w, "POST JSON-RPC messages", http.StatusMethodNotAllowed)
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	var req rpcRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeRPC(w, nil, nil, &rpcError{-32700, "parse error: " + err.Error()})
		return
	}
	if len(req.ID) == 0 {
		w.WriteHeader(http.StatusAccepted) // a notification (initialized, cancelled)
		return
	}
	result, rerr := t.handle(r.Context(), req.Method, req.Params)
	writeRPC(w, req.ID, result, rerr)
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func writeRPC(w http.ResponseWriter, id json.RawMessage, result any, rerr *rpcError) {
	if id == nil {
		id = json.RawMessage("null")
	}
	out := map[string]any{"jsonrpc": "2.0", "id": id}
	if rerr != nil {
		out["error"] = rerr
	} else {
		out["result"] = result
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(out)
}

func (t *mediaTool) handle(ctx context.Context, method string, params json.RawMessage) (any, *rpcError) {
	switch method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		json.Unmarshal(params, &p)
		v := mcpProtocol
		switch p.ProtocolVersion {
		case "2025-03-26", "2025-06-18", "2025-11-25":
			v = p.ProtocolVersion
		}
		return map[string]any{
			"protocolVersion": v,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": "bonsaiai", "version": "1"},
		}, nil
	case "ping":
		return map[string]any{}, nil
	case "tools/list":
		return map[string]any{"tools": []any{map[string]any{
			"name":        "media",
			"description": t.description(),
			"inputSchema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"path": map[string]any{"type": "string", "description": "The file's path"}},
				"required":   []string{"path"},
			},
		}}}, nil
	case "tools/call":
		var p struct {
			Name      string `json:"name"`
			Arguments struct {
				Path string `json:"path"`
			} `json:"arguments"`
		}
		if err := json.Unmarshal(params, &p); err != nil {
			return nil, &rpcError{-32602, err.Error()}
		}
		if p.Name != "media" {
			return nil, &rpcError{-32602, fmt.Sprintf("no tool %q (media)", p.Name)}
		}
		content, err := t.call(ctx, p.Arguments.Path)
		if err != nil {
			return map[string]any{"content": []any{textContent(err.Error())}, "isError": true}, nil
		}
		return map[string]any{"content": content}, nil
	}
	return nil, &rpcError{-32601, "method not found: " + method}
}

func textContent(s string) map[string]any { return map[string]any{"type": "text", "text": s} }

func imageContent(jpg []byte) map[string]any {
	return map[string]any{"type": "image", "mimeType": "image/jpeg", "data": base64.StdEncoding.EncodeToString(jpg)}
}

// audioExt are the extensions of the clips told by a frame sync alone (MP3, ADTS), which other
// binary files start with too.
var audioExt = map[string]bool{".mp3": true, ".aac": true, ".adts": true}

// call is the tool's content for the file at path: its pictures, or what the model heard.
func (t *mediaTool) call(ctx context.Context, path string) ([]any, error) {
	if path == "" {
		return nil, errors.New("path is required")
	}
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a file", path)
	}
	if fi.Size() > maxMediaFile {
		return nil, fmt.Errorf("%s is %d MB: at most %d MB are read", path, fi.Size()>>20, maxMediaFile>>20)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	name := filepath.Base(path)
	if mime := mediafile.ImageMIME(data); mime != "" || mediafile.Video(data) != "" {
		if !t.images {
			return nil, fmt.Errorf("%s reads no images or videos", t.model)
		}
		pics, what, err := mediafile.Pictures(ctx, data, 0)
		if err != nil && !errors.Is(err, mediafile.ErrNoVideo) {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if err == nil {
			out := []any{textContent(name + " is " + what + "; the pictures follow.")}
			for _, p := range pics {
				jpg, err := asJPEG(p)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", name, err)
				}
				out = append(out, imageContent(jpg))
			}
			return out, nil
		}
		// a container of sound alone (an MP4 of AAC): heard below
	}
	f := audiofile.Format(data)
	if f == audiofile.Unknown || (f == audiofile.MP3 || f == audiofile.ADTS) && !audioExt[strings.ToLower(filepath.Ext(path))] {
		return nil, fmt.Errorf("%s is not a picture, a video or an audio file read here", name)
	}
	if !t.audio {
		return nil, fmt.Errorf("%s reads no audio", t.model)
	}
	heard, err := t.listen(ctx, data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return []any{textContent(fmt.Sprintf("What %s heard in %s (%s):\n%s", t.model, name, f, heard))}, nil
}

// asJPEG is a picture as JPEG: a JPEG as it is, another (HEIC, AVIF, PNG, GIF) decoded and encoded.
func asJPEG(p []byte) ([]byte, error) {
	if mediafile.ImageMIME(p) == "image/jpeg" {
		return p, nil
	}
	img, _, err := image.Decode(bytes.NewReader(p))
	if err != nil {
		return nil, err
	}
	var b bytes.Buffer
	if err := jpeg.Encode(&b, img, &jpeg.Options{Quality: 90}); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

// listenPrompt is what the model is asked of a clip.
const listenPrompt = "Write down word for word what is said in this recording. Then, in one sentence, say what else is heard (music, noises, the voices), if anything."

// listen asks the model what is in the clip, by the server's chat completions.
func (t *mediaTool) listen(ctx context.Context, clip []byte) (string, error) {
	off := false
	req := map[string]any{
		"model": t.model,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": base64.StdEncoding.EncodeToString(clip)}},
			map[string]any{"type": "text", "text": listenPrompt},
		}}},
		"temperature":          0,
		"max_tokens":           1024,
		"chat_template_kwargs": map[string]any{"enable_thinking": &off},
	}
	b, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, t.chatURL, bytes.NewReader(b))
	if err != nil {
		return "", err
	}
	hr.Header.Set("Content-Type", "application/json")
	resp, err := t.client.Do(hr)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", fmt.Errorf("the model's answer: %w", err)
	}
	if out.Error != nil {
		return "", errors.New(out.Error.Message)
	}
	if len(out.Choices) == 0 {
		return "", errors.New("the model gave no answer")
	}
	return strings.TrimSpace(out.Choices[0].Message.Content), nil
}
