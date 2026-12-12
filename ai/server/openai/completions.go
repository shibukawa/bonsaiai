package openai

// POST /v1/completions: the legacy completions API, a chat model continuing a text as it is,
// without its chat format (text.ChatOptions.Raw: the model's beginning of sequence alone goes
// before it, and it does not think). Of its fields it reads model, prompt (a text, or a list of
// one), max_tokens (16 when not given, as in OpenAI's; -1: until the cache is full), stream and
// stream_options.include_usage, echo, temperature, top_p, top_k, repetition_penalty, seed and
// stop. suffix (filling in the middle), n and best_of above 1, and logprobs are refused.

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

type completionRequest struct {
	Model         string          `json:"model"`
	Prompt        json.RawMessage `json:"prompt"`
	Suffix        string          `json:"suffix"`
	MaxTokens     *int            `json:"max_tokens"`
	Stream        bool            `json:"stream"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	Echo     bool            `json:"echo"`
	N        int             `json:"n"`
	BestOf   int             `json:"best_of"`
	Logprobs json.RawMessage `json:"logprobs"`
	generation
}

// prompt is the request's one prompt.
func (req *completionRequest) prompt() (string, error) {
	var one string
	if json.Unmarshal(req.Prompt, &one) == nil {
		return one, nil
	}
	var list []string
	if err := json.Unmarshal(req.Prompt, &list); err != nil {
		return "", fmt.Errorf("prompt is neither a text nor a list of texts (token ids are not taken)")
	}
	if len(list) != 1 {
		return "", fmt.Errorf("prompt is a list of %d texts; one is taken", len(list))
	}
	return list[0], nil
}

func (s *Server) completions(w http.ResponseWriter, r *http.Request) {
	var req completionRequest
	body, ok := readJSON(w, r, &req)
	if !ok {
		return
	}
	prompt, err := req.prompt()
	switch {
	case err != nil:
	case req.Suffix != "":
		err = fmt.Errorf("suffix (filling in the middle) is not supported")
	case req.N > 1 || req.BestOf > 1:
		err = fmt.Errorf("one completion a request: n and best_of above 1 are not supported")
	case len(req.Logprobs) > 0 && string(req.Logprobs) != "null" && string(req.Logprobs) != "0":
		err = fmt.Errorf("logprobs are not supported")
	}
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
	maxTokens := 16
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens // -1 and 0: until the cache is full
	}
	o, err := s.generating(c, req.generation, maxTokens, false)
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	o.Raw = true
	msgs := []text.Message{{Role: "user", Text: prompt}}
	n, ok := count(w, r, c, msgs, o)
	if !ok {
		return
	}

	id := fmt.Sprintf("cmpl-%d-%d", time.Now().Unix(), s.n.Add(1))
	created := time.Now().Unix()
	s.logf("%s: %s, %d tokens of prompt (raw), seed %d", id, c.Name(), n, o.Seed)
	chunk := func(t string, finish any) map[string]any {
		return map[string]any{"id": id, "object": "text_completion", "created": created, "model": c.Name(), "seed": o.Seed,
			"choices": []map[string]any{{"text": t, "index": 0, "logprobs": nil, "finish_reason": finish}}}
	}
	var fn func(text.Delta) bool
	flush := func() {}
	if req.Stream {
		flush = stream(w)
		if req.Echo {
			sse(w, chunk(prompt, nil))
			flush()
		}
		fn = func(d text.Delta) bool {
			if d.Text != "" {
				sse(w, chunk(d.Text, nil))
				flush()
			}
			return true
		}
	}
	a, err := c.Reply(r.Context(), msgs, o, fn)
	if err != nil {
		code, typ, ecode := replyError(err)
		s.logf("%s: %v", id, err)
		if req.Stream {
			sse(w, map[string]any{"error": map[string]any{"message": err.Error(), "type": typ, "code": ecode}})
			flush()
			return
		}
		apiError(w, code, typ, ecode, err.Error())
		return
	}
	s.finished(id, c, body, a)
	usage := map[string]any{"prompt_tokens": a.Stats.Prompt, "completion_tokens": a.Stats.Generated, "total_tokens": a.Stats.Prompt + a.Stats.Generated}
	if !req.Stream {
		t := a.Text
		if req.Echo {
			t = prompt + t
		}
		out := chunk(t, a.Finish)
		out["usage"] = usage
		writeJSON(w, http.StatusOK, out)
		return
	}
	sse(w, chunk("", a.Finish))
	if req.StreamOptions.IncludeUsage {
		sse(w, map[string]any{"id": id, "object": "text_completion", "created": created, "model": c.Name(), "choices": []any{}, "usage": usage})
	}
	io.WriteString(w, "data: [DONE]\n\n")
	flush()
}
