package ming

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// SystemPrompt is Ming's (processing_bailingmm2.py SYSTEM_PROMPT_LINGV2_FLASH_NOTHINK).
const SystemPrompt = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"

// Tokenizer turns a prompt into Ling's ids in Ming's chat template.
type Tokenizer struct {
	t   *tokenizer.Tokenizer
	eos string
}

// OpenTokenizer reads dir's tokenizer.json and special_tokens_map.json (Ming's mllm/, or the
// derived checkpoint).
func OpenTokenizer(dir string) (*Tokenizer, error) {
	t, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(filepath.Join(dir, "special_tokens_map.json"))
	if err != nil {
		return nil, err
	}
	var m struct {
		EOS json.RawMessage `json:"eos_token"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	var eos string
	if json.Unmarshal(m.EOS, &eos) != nil {
		var o struct {
			Content string `json:"content"`
		}
		if err := json.Unmarshal(m.EOS, &o); err != nil || o.Content == "" {
			return nil, fmt.Errorf("ming: %s/special_tokens_map.json: no eos_token", dir)
		}
		eos = o.Content
	}
	return &Tokenizer{t: t, eos: eos}, nil
}

// Prompt is the ids of prompt as Ming's processor makes them for text to image: the system
// prompt, the prompt as the HUMAN's turn, the ASSISTANT's role (apply_chat_template, no special
// tokens added).
func (t *Tokenizer) Prompt(prompt string) []int32 {
	return t.t.Encode(SystemPrompt + t.eos + "<role>HUMAN</role>" + prompt + t.eos + "<role>ASSISTANT</role>")
}

// EditPrompt is the ids of an edit's prompt as Ming's processor makes them: the HUMAN's turn
// holds the image (its start token, imageTokens patch tokens, its end token and a line break:
// _expand_image_tokens of <IMAGE>) before the prompt.
func (t *Tokenizer) EditPrompt(prompt string, imageTokens int) []int32 {
	img := "<image>" + strings.Repeat("<imagePatch>", imageTokens) + "</image>\n"
	return t.t.Encode(SystemPrompt + t.eos + "<role>HUMAN</role>" + img + prompt + t.eos + "<role>ASSISTANT</role>")
}
