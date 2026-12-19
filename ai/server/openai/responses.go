package openai

// POST /v1/responses: the Responses API, the one Codex CLI and the OpenAI Agents SDK speak, on
// the chat models. Of its fields it reads model, input (a text, or a list of items: messages of
// the system, developer, user and assistant roles with input_text, input_image, input_audio and
// output_text parts, function_call, function_call_output and reasoning), instructions, tools (of
// type function; the others, such as web_search, are left out and logged), tool_choice (none
// drops the tools), stream, max_output_tokens (none: until the cache is full), temperature,
// top_p, reasoning.effort (as reasoning_effort), text.format (json_object, json_schema: checked,
// not constrained), previous_response_id and store, besides the fields of the chat completions
// that say how the tokens are drawn (top_k, repetition_penalty, seed, stop).
//
// The output is a reasoning item (its text as reasoning_text content, when the model thought),
// a message of output_text, and a function_call for each call; status is incomplete with
// incomplete_details.reason max_output_tokens when the answer was cut. Streamed, it is the
// events response.created, response.in_progress, response.output_item.added and .done,
// response.reasoning_text.delta and .done, response.content_part.added and .done,
// response.output_text.delta and .done, response.function_call_arguments.delta and .done, and
// response.completed (response.incomplete, response.failed).
//
// A response is kept in memory (the latest 64, unless store is false), for
// previous_response_id, which continues its conversation (its instructions are not carried
// over, as in OpenAI's), and for GET /v1/responses/{id}.

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

type responsesRequest struct {
	Model              string            `json:"model"`
	Input              json.RawMessage   `json:"input"`
	Instructions       string            `json:"instructions"`
	Tools              []json.RawMessage `json:"tools"`
	ToolChoice         json.RawMessage   `json:"tool_choice"`
	Stream             bool              `json:"stream"`
	MaxOutputTokens    int               `json:"max_output_tokens"`
	PreviousResponseID string            `json:"previous_response_id"`
	Store              *bool             `json:"store"`
	Metadata           json.RawMessage   `json:"metadata"`
	ParallelToolCalls  *bool             `json:"parallel_tool_calls"`
	generation
	Reasoning *struct {
		Effort string `json:"effort"`
	} `json:"reasoning"`
	Text *struct {
		Format *struct {
			Type   string          `json:"type"`
			Schema json.RawMessage `json:"schema"`
		} `json:"format"`
	} `json:"text"`
}

// item is an item of a request's input.
type item struct {
	Type      string          `json:"type"`
	Role      string          `json:"role"`
	Content   json.RawMessage `json:"content"`
	CallID    string          `json:"call_id"`
	Name      string          `json:"name"`
	Arguments string          `json:"arguments"`
	Output    json.RawMessage `json:"output"`
	Summary   []struct {
		Text string `json:"text"`
	} `json:"summary"`
}

// part is a part of an item's content.
type part struct {
	Type     string          `json:"type"`
	Text     string          `json:"text"`
	Refusal  string          `json:"refusal"`
	ImageURL json.RawMessage `json:"image_url"` // a URL (Responses), or {"url": ...} (chat completions)
	Input    *struct {
		Data string `json:"data"`
	} `json:"input_audio"`
}

// parts reads a content: a text, or a list of parts.
func parts(raw json.RawMessage) ([]part, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return []part{{Type: "input_text", Text: s}}, nil
	}
	var ps []part
	if err := json.Unmarshal(raw, &ps); err != nil {
		return nil, fmt.Errorf("content is neither a text nor a list of parts: %w", err)
	}
	return ps, nil
}

// joined is the text of the parts, of whatever text type.
func joined(ps []part) string {
	var sb strings.Builder
	for _, p := range ps {
		sb.WriteString(p.Text + p.Refusal)
	}
	return sb.String()
}

// conversation is the request's input as messages, after those of the previous response (prev,
// without its system message), with the instructions and the system and developer messages in
// one system message first.
func conversation(instructions string, input json.RawMessage, prev []text.Message) ([]text.Message, error) {
	var items []item
	var one string
	switch {
	case len(input) == 0 || string(input) == "null":
		return nil, fmt.Errorf("input is empty")
	case json.Unmarshal(input, &one) == nil:
		items = []item{{Type: "message", Role: "user", Content: input}}
	default:
		if err := json.Unmarshal(input, &items); err != nil {
			return nil, fmt.Errorf("input is neither a text nor a list of items: %w", err)
		}
	}
	var system []string
	if strings.TrimSpace(instructions) != "" {
		system = append(system, instructions)
	}
	msgs := append([]text.Message{}, prev...)
	reasoning := "" // the thinking of the assistant's next message
	names := map[string]string{}
	for _, m := range prev {
		for _, tc := range m.ToolCalls {
			names[tc.ID] = tc.Name
		}
	}
	// assistant is the assistant message the next output item goes in: the last one, unless a
	// tool's output or a new thinking came after it
	assistant := func() *text.Message {
		if n := len(msgs); n > 0 && msgs[n-1].Role == "assistant" && reasoning == "" {
			return &msgs[n-1]
		}
		msgs = append(msgs, text.Message{Role: "assistant", Reasoning: reasoning})
		reasoning = ""
		return &msgs[len(msgs)-1]
	}
	for i, it := range items {
		switch it.Type {
		case "message", "":
			ps, err := parts(it.Content)
			if err != nil {
				return nil, fmt.Errorf("input %d: %w", i, err)
			}
			switch it.Role {
			case "system", "developer":
				if t := joined(ps); strings.TrimSpace(t) != "" {
					system = append(system, t)
				}
			case "user":
				m := text.Message{Role: "user", Parts: []text.Part{}}
				for _, p := range ps {
					switch p.Type {
					case "input_text", "text", "output_text":
						m.Parts = append(m.Parts, text.Part{Text: p.Text})
					case "input_image", "image_url":
						var url string
						if json.Unmarshal(p.ImageURL, &url) != nil {
							var u struct {
								URL string `json:"url"`
							}
							json.Unmarshal(p.ImageURL, &u)
							url = u.URL
						}
						if url == "" {
							return nil, fmt.Errorf("input %d: an image without image_url (file_id is not taken)", i)
						}
						m.Parts = append(m.Parts, text.Part{Media: &text.Media{URL: url}})
					case "input_audio":
						if p.Input == nil {
							return nil, fmt.Errorf("input %d: input_audio without its data", i)
						}
						m.Parts = append(m.Parts, text.Part{Media: &text.Media{Audio: true, URL: p.Input.Data}})
					default:
						return nil, fmt.Errorf("input %d: a part of type %q is not taken", i, p.Type)
					}
				}
				if len(m.Parts) == 1 && m.Parts[0].Media == nil {
					m.Text, m.Parts = m.Parts[0].Text, nil
				}
				msgs = append(msgs, m)
			case "assistant":
				a := assistant()
				a.Text += joined(ps)
			default:
				return nil, fmt.Errorf("input %d: a message of role %q", i, it.Role)
			}
		case "reasoning":
			var sb strings.Builder
			if ps, err := parts(it.Content); err == nil {
				sb.WriteString(joined(ps))
			}
			if sb.Len() == 0 {
				for _, s := range it.Summary {
					sb.WriteString(s.Text)
				}
			}
			reasoning += sb.String()
		case "function_call":
			a := assistant()
			a.ToolCalls = append(a.ToolCalls, text.ToolCall{ID: it.CallID, Name: it.Name, Arguments: it.Arguments})
			names[it.CallID] = it.Name
		case "function_call_output":
			out := ""
			if json.Unmarshal(it.Output, &out) != nil {
				ps, err := parts(it.Output)
				if err != nil {
					return nil, fmt.Errorf("input %d: output: %w", i, err)
				}
				out = joined(ps)
			}
			msgs = append(msgs, text.Message{Role: "tool", ToolCallID: it.CallID, Name: names[it.CallID], Text: out})
		default:
			return nil, fmt.Errorf("input %d: an item of type %q is not taken", i, it.Type)
		}
	}
	if len(system) > 0 {
		msgs = append([]text.Message{{Role: "system", Text: strings.Join(system, "\n\n")}}, msgs...)
	}
	return msgs, nil
}

// functions are the request's tools of type function, as the chat completions' tools; the
// others are named in skipped.
func functions(raws []json.RawMessage) (out []json.RawMessage, skipped []string, err error) {
	for _, raw := range raws {
		var t struct {
			Type        string          `json:"type"`
			Name        string          `json:"name"`
			Description string          `json:"description"`
			Parameters  json.RawMessage `json:"parameters"`
		}
		if err := json.Unmarshal(raw, &t); err != nil {
			return nil, nil, fmt.Errorf("a tool is not an object: %w", err)
		}
		if t.Type != "function" {
			skipped = append(skipped, t.Type)
			continue
		}
		f := map[string]any{"name": t.Name}
		if t.Description != "" {
			f["description"] = t.Description
		}
		if len(t.Parameters) > 0 {
			f["parameters"] = t.Parameters
		}
		b, _ := json.Marshal(map[string]any{"type": "function", "function": f})
		out = append(out, b)
	}
	return out, skipped, nil
}

// responses are the responses kept: their objects, and the conversations they continue.
type responses struct {
	mu    sync.Mutex
	order []string
	byID  map[string]storedResponse
}

type storedResponse struct {
	obj  map[string]any
	msgs []text.Message // the conversation with the answer, without the system message
}

const keptResponses = 64

func (r *responses) put(id string, sr storedResponse) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.byID == nil {
		r.byID = map[string]storedResponse{}
	}
	r.byID[id] = sr
	r.order = append(r.order, id)
	for len(r.order) > keptResponses {
		delete(r.byID, r.order[0])
		r.order = r.order[1:]
	}
}

func (r *responses) get(id string) (storedResponse, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	sr, ok := r.byID[id]
	return sr, ok
}

func (s *Server) getResponse(w http.ResponseWriter, r *http.Request) {
	sr, ok := s.stored.get(r.PathValue("id"))
	if !ok {
		apiError(w, http.StatusNotFound, "invalid_request_error", "not_found", "no response "+r.PathValue("id")+" is kept here")
		return
	}
	writeJSON(w, http.StatusOK, sr.obj)
}

// events writes the server-sent events of a streamed response, numbered.
type events struct {
	w     io.Writer
	flush func()
	seq   int
}

func (e *events) send(typ string, fields map[string]any) {
	fields["type"], fields["sequence_number"] = typ, e.seq
	e.seq++
	b, _ := json.Marshal(fields)
	fmt.Fprintf(e.w, "event: %s\ndata: %s\n\n", typ, b)
}

func (s *Server) responses(w http.ResponseWriter, r *http.Request) {
	var req responsesRequest
	body, ok := readJSON(w, r, &req)
	if !ok {
		return
	}
	var prev []text.Message
	if req.PreviousResponseID != "" {
		sr, ok := s.stored.get(req.PreviousResponseID)
		if !ok {
			apiError(w, http.StatusNotFound, "invalid_request_error", "previous_response_not_found",
				fmt.Sprintf("previous_response_id %s is not kept here (the latest %d responses are, unless store is false)", req.PreviousResponseID, keptResponses))
			return
		}
		prev = sr.msgs
	}
	msgs, err := conversation(req.Instructions, req.Input, prev)
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	fns, skipped, err := functions(req.Tools)
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	en, v, ok := s.use(w, r, req.Model, catalog.KindChat)
	if !ok {
		return
	}
	defer s.done(en)
	c, ok := as[chatter](w, en, v)
	if !ok {
		return
	}
	effort := ""
	if req.Reasoning != nil {
		effort = req.Reasoning.Effort
	}
	think := s.thinks(c, effort, nil)
	o, err := s.generating(c, req.generation, req.MaxOutputTokens, think)
	if err == nil {
		o.Tools, err = tools(fns, req.ToolChoice)
	}
	if err == nil && req.Text != nil && req.Text.Format != nil {
		o.Format, err = format(req.Text.Format.Type, req.Text.Format.Schema)
	}
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	msgs = s.keepMedia(msgs)
	n, ok := count(w, r, c, msgs, o)
	if !ok {
		return
	}

	seq := s.n.Add(1)
	id := fmt.Sprintf("resp_%d%d", time.Now().Unix(), seq)
	created := time.Now().Unix()
	ignored := ""
	if len(skipped) > 0 {
		ignored = ", tools left out: " + strings.Join(skipped, ", ")
	}
	s.logf("%s: %s, %d tokens of prompt, %d messages, %d tools, seed %d%s", id, c.Name(), n, len(msgs), len(o.Tools), o.Seed, ignored)
	store := req.Store == nil || *req.Store
	obj := func(status string, output []map[string]any) map[string]any {
		m := map[string]any{"id": id, "object": "response", "created_at": created, "status": status, "model": c.Name(),
			"output": output, "error": nil, "incomplete_details": nil, "instructions": nil, "metadata": map[string]any{},
			"parallel_tool_calls": req.ParallelToolCalls == nil || *req.ParallelToolCalls, "tool_choice": "auto",
			"tools": req.Tools, "temperature": o.Sampling.Temperature, "top_p": o.Sampling.TopP, "store": store,
			"text": map[string]any{"format": map[string]any{"type": "text"}}, "truncation": "disabled", "seed": o.Seed}
		if req.Tools == nil {
			m["tools"] = []any{}
		}
		if len(req.ToolChoice) > 0 {
			m["tool_choice"] = req.ToolChoice
		}
		if req.Instructions != "" {
			m["instructions"] = req.Instructions
		}
		if len(req.Metadata) > 0 && string(req.Metadata) != "null" {
			m["metadata"] = req.Metadata
		}
		if req.MaxOutputTokens > 0 {
			m["max_output_tokens"] = req.MaxOutputTokens
		}
		if req.PreviousResponseID != "" {
			m["previous_response_id"] = req.PreviousResponseID
		}
		if req.Reasoning != nil {
			m["reasoning"] = map[string]any{"effort": req.Reasoning.Effort, "summary": nil}
		}
		if req.Text != nil && req.Text.Format != nil {
			m["text"] = map[string]any{"format": map[string]any{"type": req.Text.Format.Type}}
		}
		return m
	}
	rsID, msgID := fmt.Sprintf("rs_%d", seq), fmt.Sprintf("msg_%d", seq)
	reasoningItem := func(t string) map[string]any {
		content := []map[string]any{}
		if t != "" {
			content = append(content, map[string]any{"type": "reasoning_text", "text": t})
		}
		return map[string]any{"type": "reasoning", "id": rsID, "summary": []any{}, "content": content}
	}
	textPart := func(t string) map[string]any {
		return map[string]any{"type": "output_text", "text": t, "annotations": []any{}}
	}
	messageItem := func(status string, content []map[string]any) map[string]any {
		return map[string]any{"type": "message", "id": msgID, "status": status, "role": "assistant", "content": content}
	}

	var fn func(text.Delta) bool
	var ev *events
	index := 0                 // the output item's index
	thinking, saying := -1, -1 // the indexes of the reasoning and the message items open (-1: none)
	var thought, said strings.Builder
	closeReasoning := func() {}
	if req.Stream {
		ev = &events{w: w, flush: stream(w)}
		ev.send("response.created", map[string]any{"response": obj("in_progress", []map[string]any{})})
		ev.send("response.in_progress", map[string]any{"response": obj("in_progress", []map[string]any{})})
		ev.flush()
		closeReasoning = func() {
			if thinking < 0 {
				return
			}
			ev.send("response.reasoning_text.done", map[string]any{"item_id": rsID, "output_index": thinking, "content_index": 0, "text": thought.String()})
			ev.send("response.output_item.done", map[string]any{"output_index": thinking, "item": reasoningItem(thought.String())})
			thinking = -2
		}
		fn = func(d text.Delta) bool {
			if d.Reasoning != "" && saying < 0 {
				if thinking == -1 {
					thinking, index = index, index+1
					ev.send("response.output_item.added", map[string]any{"output_index": thinking, "item": reasoningItem("")})
				}
				if thinking >= 0 {
					thought.WriteString(d.Reasoning)
					ev.send("response.reasoning_text.delta", map[string]any{"item_id": rsID, "output_index": thinking, "content_index": 0, "delta": d.Reasoning})
				}
			}
			if d.Text != "" {
				closeReasoning()
				if saying < 0 {
					saying, index = index, index+1
					ev.send("response.output_item.added", map[string]any{"output_index": saying, "item": messageItem("in_progress", []map[string]any{})})
					ev.send("response.content_part.added", map[string]any{"item_id": msgID, "output_index": saying, "content_index": 0, "part": textPart("")})
				}
				said.WriteString(d.Text)
				ev.send("response.output_text.delta", map[string]any{"item_id": msgID, "output_index": saying, "content_index": 0, "delta": d.Text, "logprobs": []any{}})
			}
			ev.flush()
			return true
		}
	}
	a, err := c.Reply(r.Context(), msgs, o, fn)
	if err != nil {
		code, typ, ecode := replyError(err)
		s.logf("%s: %v", id, err)
		if req.Stream {
			f := obj("failed", []map[string]any{})
			f["error"] = map[string]any{"code": ecode, "message": err.Error()}
			ev.send("response.failed", map[string]any{"response": f})
			ev.flush()
			return
		}
		apiError(w, code, typ, ecode, err.Error())
		return
	}
	s.finished(id, c, body, a)

	// the output, as the stream gave it and the answer ends it
	var output []map[string]any
	if think && a.Reasoning != "" {
		output = append(output, reasoningItem(a.Reasoning))
	}
	if a.Text != "" || len(a.ToolCalls) == 0 {
		output = append(output, messageItem("completed", []map[string]any{textPart(a.Text)}))
	}
	var calls []map[string]any
	for i, tc := range a.ToolCalls {
		callID := tc.ID
		if callID == "" {
			callID = fmt.Sprintf("call_%d_%d", seq, i)
			a.ToolCalls[i].ID = callID
		}
		calls = append(calls, map[string]any{"type": "function_call", "id": fmt.Sprintf("fc_%d_%d", seq, i), "call_id": callID,
			"name": tc.Name, "arguments": tc.Arguments, "status": "completed"})
	}
	output = append(output, calls...)
	status := "completed"
	final := obj(status, output)
	if a.Finish == "length" {
		status = "incomplete"
		final["status"], final["incomplete_details"] = status, map[string]any{"reason": "max_output_tokens"}
	}
	final["usage"] = map[string]any{"input_tokens": a.Stats.Prompt, "input_tokens_details": map[string]any{"cached_tokens": a.Stats.Reused},
		"output_tokens": a.Stats.Generated, "total_tokens": a.Stats.Prompt + a.Stats.Generated}
	if store {
		kept := msgs
		if len(kept) > 0 && kept[0].Role == "system" {
			kept = kept[1:]
		}
		answer := text.Message{Role: "assistant", Text: a.Text, ToolCalls: a.ToolCalls}
		if think {
			answer.Reasoning = a.Reasoning
		}
		s.stored.put(id, storedResponse{obj: final, msgs: append(append([]text.Message{}, kept...), answer)})
	}
	if !req.Stream {
		writeJSON(w, http.StatusOK, final)
		return
	}
	closeReasoning()
	if saying >= 0 {
		ev.send("response.output_text.done", map[string]any{"item_id": msgID, "output_index": saying, "content_index": 0, "text": a.Text, "logprobs": []any{}})
		ev.send("response.content_part.done", map[string]any{"item_id": msgID, "output_index": saying, "content_index": 0, "part": textPart(a.Text)})
		ev.send("response.output_item.done", map[string]any{"output_index": saying, "item": messageItem("completed", []map[string]any{textPart(a.Text)})})
	} else if len(a.ToolCalls) == 0 {
		// an empty answer: its message all the same, as the output has it
		saying, index = index, index+1
		ev.send("response.output_item.added", map[string]any{"output_index": saying, "item": messageItem("in_progress", []map[string]any{})})
		ev.send("response.output_item.done", map[string]any{"output_index": saying, "item": messageItem("completed", []map[string]any{textPart("")})})
	}
	for _, call := range calls {
		i := index
		index++
		added := map[string]any{}
		for k, v := range call {
			added[k] = v
		}
		added["arguments"], added["status"] = "", "in_progress"
		ev.send("response.output_item.added", map[string]any{"output_index": i, "item": added})
		ev.send("response.function_call_arguments.delta", map[string]any{"item_id": call["id"], "output_index": i, "delta": call["arguments"]})
		ev.send("response.function_call_arguments.done", map[string]any{"item_id": call["id"], "output_index": i, "arguments": call["arguments"]})
		ev.send("response.output_item.done", map[string]any{"output_index": i, "item": call})
	}
	if status == "incomplete" {
		ev.send("response.incomplete", map[string]any{"response": final})
	} else {
		ev.send("response.completed", map[string]any{"response": final})
	}
	ev.flush()
}
