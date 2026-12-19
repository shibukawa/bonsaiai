package coding

import (
	"context"
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// DefaultContextLimit is Config.ContextLimit's default: a conversation of 32K tokens, though the
// model reads more (gpt-oss-20b 131072 on AMD from 24 GB), which it does slowly.
const DefaultContextLimit = 32768

// maxCompactions is the most compactions of one task: a task that fills its context again and
// again is cut (text.ErrContext) rather than summarized without end.
const maxCompactions = 4

// compactAsk is the request for the notes that take the place of the earlier rounds.
const compactAsk = `The conversation has grown too long, so the messages before your last call will be replaced by notes you write now. Write the notes you need to go on with the task without them:
- the task and what it asks for, point by point
- the files you created or changed, and what is in them now
- what you learned about the code that you still need: names, types, function signatures, file paths
- what works, and what fails with its last error
- what is left to do, in order
Plain text, at most 400 words. Do not call a tool.`

// window is the tokens the conversation may take: the model's context, at most ContextLimit.
func (s *Session) window() int {
	w := s.m.Context()
	if l := s.cfg.ContextLimit; l > 0 && (w <= 0 || l < w) {
		w = l
	}
	return w
}

// compact replaces the rounds of the task before its latest call (and the earlier tasks of the
// conversation) by notes the model writes on them: the system prompt, the task's request with
// the notes after it, then the latest call and its results. n is the tokens the conversation
// takes now. It reports whether it compacted: not when there is nothing before the latest call
// or the task has been compacted maxCompactions times.
func (s *Session) compact(ctx context.Context, n int) (bool, error) {
	if s.compacted >= maxCompactions {
		return false, nil
	}
	tail := -1 // the latest assistant message of the task: it and what follows are kept
	for i := len(s.msgs) - 1; i > s.taskAt; i-- {
		if s.msgs[i].Role == "assistant" {
			tail = i
			break
		}
	}
	if tail <= s.taskAt+1 {
		return false, nil
	}
	// the request: everything before the kept tail and the ask. The model's own context bounds
	// it, not ContextLimit; the task's oldest rounds go first where even that is too little
	req := append(append([]text.Message(nil), s.msgs[:tail]...), text.Message{Role: "user", Text: compactAsk})
	room := s.m.Context() - 1024
	for first := s.taskAt + 1; ; {
		c, err := s.m.Count(ctx, req, s.options(nil))
		if err != nil {
			return false, err
		}
		if c <= room || first >= tail-1 {
			break
		}
		// a round: an assistant message and the tool results after it
		end := first + 1
		for end < tail && req[end].Role == "tool" {
			end++
		}
		req = append(req[:first], req[end:]...)
		tail -= end - first
	}
	think := false
	o := text.ChatOptions{Think: &think, MaxTokens: 1024, Sampling: &s.cfg.Sampling}
	a, err := s.m.Reply(ctx, req, o, nil)
	if err != nil {
		return false, err
	}
	s.dump(a)
	notes := strings.TrimSpace(a.Text)
	if notes == "" {
		return false, nil
	}
	s.compacted++
	var kept []text.Message
	if len(s.msgs) > 0 && s.msgs[0].Role == "system" {
		kept = append(kept, s.msgs[0])
	}
	taskAt := len(kept)
	kept = append(kept, text.Message{Role: "user", Text: s.taskMsg +
		"\n\nNotes on the work so far (the earlier rounds were replaced by them to fit the context):\n" + notes,
		Media: s.msgs[s.taskAt].Media}) // the task's images and clips go on with it
	// the tail from the original messages (req's tail index moved where rounds were dropped)
	for i := len(s.msgs) - 1; i > s.taskAt; i-- {
		if s.msgs[i].Role == "assistant" {
			kept = append(kept, s.msgs[i:]...)
			break
		}
	}
	s.msgs, s.taskAt, s.folded = kept, taskAt, map[int]bool{}
	if s.note != nil {
		after, _ := s.Count(ctx)
		s.note(fmt.Sprintf("the conversation (%d tokens) compacted into notes: %d tokens now", n, after))
	}
	return true, nil
}
