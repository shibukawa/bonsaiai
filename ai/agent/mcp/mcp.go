// Package mcp is a client of Model Context Protocol servers (modelcontextprotocol.io) over
// stdio: it starts a server's command, lists its tools and calls them, and makes them tools of
// the coding agent (ai/agent/coding), as an editor passes its servers to an agent (ai/server/acp).
//
//	c, err := mcp.Start(ctx, mcp.Server{Name: "files", Command: "npx", Args: []string{"-y", "@modelcontextprotocol/server-filesystem", dir}}, os.Stderr)
//	tools, err := c.CodingTools(ctx)  // files_read_file, files_list_directory, ...
//	cfg.Extra = append(cfg.Extra, tools...)
//	defer c.Close()
//
// Messages are JSON-RPC 2.0, one a line. The client asks for no capability of its own: a
// server's requests are answered "method not found" but ping; its notifications are dropped.
// Only tools are used (not resources, prompts or sampling).
package mcp

import (
	"bufio"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// ProtocolVersion is the version of the protocol the client asks for.
const ProtocolVersion = "2025-06-18"

// Server is a server to start: a command and its arguments, run in Dir with the process's
// environment and Env (KEY=VALUE) over it.
type Server struct {
	Name    string
	Command string
	Args    []string
	Env     []string
	Dir     string
}

// Client is a server started and initialized.
type Client struct {
	// Name is the server's, as it was given (Server.Name), else as it calls itself.
	Name string
	// Instructions are what the server says about using it ("" for none).
	Instructions string

	cmd  *exec.Cmd
	in   io.WriteCloser
	wmu  sync.Mutex
	mu   sync.Mutex
	next int64
	wait map[int64]chan reply
	done chan struct{} // closed when the server's output ends
	err  error         // why it ended
}

type reply struct {
	Result json.RawMessage `json:"result"`
	Error  *rpcError       `json:"error"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string { return fmt.Sprintf("mcp: %s (%d)", e.Message, e.Code) }

// message is any message of the server: a reply (ID and Result or Error), a request (ID and
// Method) or a notification (Method).
type message struct {
	ID     *json.RawMessage `json:"id"`
	Method string           `json:"method"`
	reply
}

// Start starts the server and initializes it (within a minute), with its standard error going
// to log (nil: dropped).
func Start(ctx context.Context, s Server, log io.Writer) (*Client, error) {
	if s.Command == "" {
		return nil, errors.New("mcp: no command")
	}
	cmd := exec.Command(s.Command, s.Args...)
	cmd.Dir = s.Dir
	cmd.Env = append(os.Environ(), s.Env...)
	if log != nil {
		cmd.Stderr = log
	}
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("mcp: %s: %w", s.Command, err)
	}
	c := &Client{Name: s.Name, cmd: cmd, in: in, wait: map[int64]chan reply{}, done: make(chan struct{})}
	go c.read(out)
	ictx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	var init struct {
		ServerInfo struct {
			Name string `json:"name"`
		} `json:"serverInfo"`
		Instructions string `json:"instructions"`
	}
	err = c.call(ictx, "initialize", map[string]any{
		"protocolVersion": ProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]any{"name": "bonsaiai", "version": "1"},
	}, &init)
	if err == nil {
		err = c.notify("notifications/initialized", nil)
	}
	if err != nil {
		c.Close()
		return nil, fmt.Errorf("mcp: %s: initialize: %w", s.Command, err)
	}
	if c.Name == "" {
		c.Name = init.ServerInfo.Name
	}
	c.Instructions = init.Instructions
	return c, nil
}

// read takes the server's messages until its output ends.
func (c *Client) read(out io.Reader) {
	r := bufio.NewReaderSize(out, 1<<16)
	var err error
	for {
		var line []byte
		line, err = r.ReadBytes('\n')
		if len(strings.TrimSpace(string(line))) > 0 {
			var m message
			if json.Unmarshal(line, &m) == nil {
				c.take(m)
			}
		}
		if err != nil {
			break
		}
	}
	c.mu.Lock()
	c.err = fmt.Errorf("mcp: the server's output ended: %w", err)
	for id, ch := range c.wait {
		close(ch)
		delete(c.wait, id)
	}
	c.mu.Unlock()
	close(c.done)
}

// take hands a reply to its call and answers a request of the server.
func (c *Client) take(m message) {
	switch {
	case m.ID != nil && m.Method != "": // a request of the server's
		ans := map[string]any{"jsonrpc": "2.0", "id": m.ID}
		if m.Method == "ping" {
			ans["result"] = map[string]any{}
		} else {
			ans["error"] = rpcError{Code: -32601, Message: "method not found: " + m.Method}
		}
		c.write(ans)
	case m.ID != nil:
		var id int64
		if json.Unmarshal(*m.ID, &id) != nil {
			return
		}
		c.mu.Lock()
		ch := c.wait[id]
		delete(c.wait, id)
		c.mu.Unlock()
		if ch != nil {
			ch <- m.reply
		}
	}
}

func (c *Client) write(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	c.wmu.Lock()
	defer c.wmu.Unlock()
	_, err = c.in.Write(append(b, '\n'))
	return err
}

func (c *Client) notify(method string, params any) error {
	m := map[string]any{"jsonrpc": "2.0", "method": method}
	if params != nil {
		m["params"] = params
	}
	return c.write(m)
}

// call sends a request and decodes its result into out (nil: dropped). When ctx ends first, the
// server is told the request is cancelled.
func (c *Client) call(ctx context.Context, method string, params, out any) error {
	c.mu.Lock()
	if c.err != nil {
		err := c.err
		c.mu.Unlock()
		return err
	}
	c.next++
	id := c.next
	ch := make(chan reply, 1)
	c.wait[id] = ch
	c.mu.Unlock()
	if err := c.write(map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params}); err != nil {
		return err
	}
	select {
	case r, ok := <-ch:
		if !ok {
			c.mu.Lock()
			defer c.mu.Unlock()
			return c.err
		}
		if r.Error != nil {
			return r.Error
		}
		if out != nil {
			return json.Unmarshal(r.Result, out)
		}
		return nil
	case <-ctx.Done():
		c.mu.Lock()
		delete(c.wait, id)
		c.mu.Unlock()
		c.notify("notifications/cancelled", map[string]any{"requestId": id, "reason": "the task was stopped"})
		return ctx.Err()
	}
}

// Tool is a tool of the server.
type Tool struct {
	Name, Description string
	// InputSchema is the JSON Schema of its arguments.
	InputSchema json.RawMessage
	// ReadOnly is the server's hint that it changes nothing (annotations.readOnlyHint).
	ReadOnly bool
}

// Tools lists the server's tools, all of their pages.
func (c *Client) Tools(ctx context.Context) ([]Tool, error) {
	var out []Tool
	cursor := ""
	for {
		params := map[string]any{}
		if cursor != "" {
			params["cursor"] = cursor
		}
		var page struct {
			Tools []struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				InputSchema json.RawMessage `json:"inputSchema"`
				Annotations struct {
					ReadOnly bool `json:"readOnlyHint"`
				} `json:"annotations"`
			} `json:"tools"`
			NextCursor string `json:"nextCursor"`
		}
		if err := c.call(ctx, "tools/list", params, &page); err != nil {
			return nil, err
		}
		for _, t := range page.Tools {
			out = append(out, Tool{Name: t.Name, Description: t.Description, InputSchema: t.InputSchema, ReadOnly: t.Annotations.ReadOnly})
		}
		if page.NextCursor == "" || page.NextCursor == cursor {
			return out, nil
		}
		cursor = page.NextCursor
	}
}

// Call calls a tool with its arguments, and returns the text of its result (each content of
// text, and a word for each of the others) and whether the tool says it failed.
func (c *Client) Call(ctx context.Context, name string, args map[string]any) (string, bool, error) {
	r, err := c.CallMedia(ctx, name, args)
	return r.Text, r.Failed, err
}

// Result is what a tool call returned: the text of its result, its images and clips (image and
// audio contents, and embedded blobs of an image or audio type), each also a word in the text
// where it was, and whether the tool says it failed.
type Result struct {
	Text   string
	Media  []text.Media
	Failed bool
}

// CallMedia calls a tool with its arguments as Call does, keeping its images and clips.
func (c *Client) CallMedia(ctx context.Context, name string, args map[string]any) (Result, error) {
	if args == nil {
		args = map[string]any{}
	}
	var r struct {
		Content []struct {
			Type     string `json:"type"`
			Text     string `json:"text"`
			Data     string `json:"data"`
			MimeType string `json:"mimeType"`
			URI      string `json:"uri"`
			Resource struct {
				URI      string `json:"uri"`
				Text     string `json:"text"`
				Blob     string `json:"blob"`
				MimeType string `json:"mimeType"`
			} `json:"resource"`
		} `json:"content"`
		Structured json.RawMessage `json:"structuredContent"`
		IsError    bool            `json:"isError"`
	}
	if err := c.call(ctx, "tools/call", map[string]any{"name": name, "arguments": args}, &r); err != nil {
		return Result{Failed: true}, err
	}
	var out Result
	var parts []string
	// media keeps data of an image or audio type: true when it did
	media := func(data, mime string) bool {
		isAudio := strings.HasPrefix(mime, "audio/")
		if data == "" || !isAudio && !strings.HasPrefix(mime, "image/") {
			return false
		}
		raw, err := base64.StdEncoding.DecodeString(data)
		if err != nil {
			// without its padding, as some servers write it
			if raw, err = base64.RawStdEncoding.DecodeString(data); err != nil {
				return false
			}
		}
		out.Media = append(out.Media, text.Media{Audio: isAudio, Data: raw})
		return true
	}
	for _, p := range r.Content {
		switch p.Type {
		case "text":
			parts = append(parts, p.Text)
		case "resource":
			if p.Resource.Blob != "" {
				if media(p.Resource.Blob, p.Resource.MimeType) {
					parts = append(parts, fmt.Sprintf("%s [%s]", p.Resource.URI, p.Resource.MimeType))
				} else {
					parts = append(parts, fmt.Sprintf("%s [%s, not shown]", p.Resource.URI, cmp.Or(p.Resource.MimeType, "binary")))
				}
				continue
			}
			parts = append(parts, strings.TrimSpace(p.Resource.URI+"\n"+p.Resource.Text))
		case "resource_link":
			parts = append(parts, p.URI)
		default: // an image, audio: shown to a model that reads it (coding.Outcome.Media)
			if media(p.Data, p.MimeType) {
				parts = append(parts, fmt.Sprintf("[%s %s]", p.Type, p.MimeType))
			} else {
				parts = append(parts, fmt.Sprintf("[%s %s, not shown]", p.Type, cmp.Or(p.MimeType, "of no type")))
			}
		}
	}
	if len(parts) == 0 && len(r.Structured) > 0 && string(r.Structured) != "null" {
		parts = append(parts, string(r.Structured))
	}
	out.Text, out.Failed = strings.Join(parts, "\n"), r.IsError
	return out, nil
}

// Close ends the server: its input is closed, and it is killed when it has not exited within
// two seconds.
func (c *Client) Close() error {
	c.in.Close()
	select {
	case <-c.done:
	case <-time.After(2 * time.Second):
		c.cmd.Process.Kill()
		<-c.done // its output ends with it
	}
	exited := make(chan error, 1)
	go func() { exited <- c.cmd.Wait() }()
	select {
	case err := <-exited:
		return err
	case <-time.After(2 * time.Second):
		c.cmd.Process.Kill()
		return <-exited
	}
}
