package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// TestMain runs the test binary as a fake server when MCP_FAKE is set.
func TestMain(m *testing.M) {
	if os.Getenv("MCP_FAKE") != "" {
		fake()
		return
	}
	os.Exit(m.Run())
}

// fake is a server of three tools over two pages: echo, fail and wait (which answers only
// when cancelled). It pings the client after initialization and wants the answer.
func fake() {
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1<<20), 1<<20)
	send := func(v any) { b, _ := json.Marshal(v); fmt.Println(string(b)) }
	for in.Scan() {
		var m struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params struct {
				Cursor    string         `json:"cursor"`
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
			Result json.RawMessage `json:"result"`
		}
		json.Unmarshal(in.Bytes(), &m)
		res := func(v any) { send(map[string]any{"jsonrpc": "2.0", "id": m.ID, "result": v}) }
		switch m.Method {
		case "initialize":
			res(map[string]any{"protocolVersion": ProtocolVersion, "serverInfo": map[string]any{"name": "fake"}, "capabilities": map[string]any{"tools": map[string]any{}}, "instructions": "be kind"})
		case "notifications/initialized":
			send(map[string]any{"jsonrpc": "2.0", "id": "p1", "method": "ping"})
		case "tools/list":
			if m.Params.Cursor == "" {
				res(map[string]any{"tools": []any{map[string]any{"name": "echo", "description": "Echo it", "inputSchema": map[string]any{"type": "object"}, "annotations": map[string]any{"readOnlyHint": true}}}, "nextCursor": "2"})
			} else {
				res(map[string]any{"tools": []any{map[string]any{"name": "fail"}, map[string]any{"name": "wait.long"}}})
			}
		case "tools/call":
			switch m.Params.Name {
			case "echo":
				res(map[string]any{"content": []any{map[string]any{"type": "text", "text": fmt.Sprint(m.Params.Arguments["text"])}, map[string]any{"type": "image", "mimeType": "image/png", "data": "AA"},
					map[string]any{"type": "resource", "resource": map[string]any{"uri": "file:///a.wav", "mimeType": "audio/wav", "blob": "UklG"}},
					map[string]any{"type": "resource", "resource": map[string]any{"uri": "file:///a.zip", "mimeType": "application/zip", "blob": "UEs="}}}})
			case "fail":
				res(map[string]any{"content": []any{map[string]any{"type": "text", "text": "no"}}, "isError": true})
			case "wait.long": // answered when cancelled
			}
		case "notifications/cancelled":
			fmt.Fprintln(os.Stderr, "cancelled")
		case "":
			if string(m.ID) == `"p1"` && string(m.Result) != "{}" {
				fmt.Fprintln(os.Stderr, "the ping was not answered")
				os.Exit(1)
			}
		}
	}
}

func start(t *testing.T) (*Client, *strings.Builder) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	var log strings.Builder
	c, err := Start(context.Background(), Server{Name: "my files", Command: exe, Env: []string{"MCP_FAKE=1"}}, &syncWriter{b: &log})
	if err != nil {
		t.Fatal(err)
	}
	return c, &log
}

// The client starts the server, lists its tools over the pages, calls them and closes it.
func TestClient(t *testing.T) {
	c, log := start(t)
	if c.Name != "my files" || c.Instructions != "be kind" {
		t.Errorf("client %q %q", c.Name, c.Instructions)
	}
	ctx := context.Background()
	ts, err := c.Tools(ctx)
	if err != nil || len(ts) != 3 || !ts[0].ReadOnly || ts[1].ReadOnly {
		t.Fatalf("tools %+v, %v", ts, err)
	}
	out, failed, err := c.Call(ctx, "echo", map[string]any{"text": "hi"})
	if err != nil || failed || out != "hi\n[image image/png]\nfile:///a.wav [audio/wav]\nfile:///a.zip [application/zip, not shown]" {
		t.Errorf("echo: %q %v %v", out, failed, err)
	}
	// the image and the clip kept, for a model that reads them; the zip only named
	r, err := c.CallMedia(ctx, "echo", map[string]any{"text": "hi"})
	if err != nil || len(r.Media) != 2 || r.Media[0].Audio || string(r.Media[0].Data) != "\x00" || !r.Media[1].Audio || string(r.Media[1].Data) != "RIF" {
		t.Errorf("echo's media: %+v, %v", r.Media, err)
	}
	if out, failed, err := c.Call(ctx, "fail", nil); err != nil || !failed || out != "no" {
		t.Errorf("fail: %q %v %v", out, failed, err)
	}
	wctx, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	if _, _, err := c.Call(wctx, "wait.long", nil); err == nil {
		t.Error("a call cancelled")
	}
	if err := c.Close(); err != nil {
		t.Errorf("close: %v (%s)", err, log)
	}
	if !strings.Contains(log.String(), "cancelled") {
		t.Errorf("the server was not told of the cancel: %q", log)
	}
}

// The server's tools are the coding agent's: named after the server, writing unless read only.
func TestCodingTools(t *testing.T) {
	c, _ := start(t)
	defer c.Close()
	ts, err := c.CodingTools(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, tool := range ts {
		names = append(names, fmt.Sprint(tool.Name, " ", tool.Writes))
	}
	if strings.Join(names, ",") != "my_files_echo false,my_files_fail true,my_files_wait_long true" {
		t.Errorf("tools %v", names)
	}
	if !strings.HasPrefix(ts[0].Decl.Description, "(my files) Echo it") {
		t.Errorf("description %q", ts[0].Decl.Description)
	}
	o := ts[1].Run(context.Background(), nil)
	if !o.Failed || o.Text != "no" {
		t.Errorf("outcome %+v", o)
	}
	if got := ToolName("x", strings.Repeat("a", 80)); len(got) != 64 {
		t.Errorf("long name %d", len(got))
	}
}

// syncWriter is a strings.Builder written by the server's standard error and read by the test.
type syncWriter struct {
	b *strings.Builder
}

func (w *syncWriter) Write(p []byte) (int, error) { return w.b.Write(p) }
