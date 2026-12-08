package modelimport

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// view is what the small files of a repository at a revision say: its structure, its tokenizer,
// its chat template and its special tokens. Each part is read once, when asked.
type view struct {
	hub       *Hub
	repo, rev string

	once      sync.Once
	arch      *llm.Arch
	model     llm.Model
	archErr   error // config.json's model_type and architectures name no structure bonsaiai runs
	configErr error // the structure's config parser refused it

	tokOnce sync.Once
	tok     *tokenizer.Tokenizer
	tokFile string
	tokErr  error

	tplOnce  sync.Once
	template string

	specOnce sync.Once
	specials map[string]int32
}

func (h *Hub) view(repo, rev string) *view { return &view{hub: h, repo: repo, rev: rev} }

// structure reads config.json.
func (v *view) structure(ctx context.Context) (*llm.Arch, llm.Model, error) {
	v.once.Do(func() {
		raw, err := v.hub.Read(ctx, v.repo, v.rev, "config.json")
		if err != nil {
			v.archErr = err
			return
		}
		if v.arch, err = llm.Detect(raw); err != nil {
			v.archErr = err
			return
		}
		if v.model, err = v.arch.LoadConfig(raw); err != nil {
			v.configErr = err
		}
	})
	return v.arch, v.model, errors.Join(v.archErr, v.configErr)
}

// tokenizer reads tokenizer.json, or PLaMo's tokenizer.jsonl.
func (v *view) tokenizer(ctx context.Context) (*tokenizer.Tokenizer, error) {
	v.tokOnce.Do(func() {
		for _, name := range []string{"tokenizer.json", "tokenizer.jsonl"} {
			p, err := v.hub.File(ctx, v.repo, v.rev, name)
			if notFound(err) {
				continue
			}
			if err != nil {
				v.tokErr = err
				return
			}
			v.tokFile = name
			v.tok, v.tokErr = tokenizer.Load(p)
			return
		}
		v.tokErr = errors.New("no tokenizer.json or tokenizer.jsonl")
	})
	return v.tok, v.tokErr
}

// chatTemplate is the chat template: tokenizer_config.json's chat_template (its default when it
// has several), else chat_template.jinja; "" for none.
func (v *view) chatTemplate(ctx context.Context) string {
	v.tplOnce.Do(func() {
		if raw, err := v.hub.Read(ctx, v.repo, v.rev, "tokenizer_config.json"); err == nil {
			var c struct {
				ChatTemplate any `json:"chat_template"`
			}
			if json.Unmarshal(raw, &c) == nil {
				switch t := c.ChatTemplate.(type) {
				case string:
					v.template = t
				case []any:
					for _, x := range t {
						if m, ok := x.(map[string]any); ok {
							if s, _ := m["template"].(string); s != "" && (v.template == "" || m["name"] == "default") {
								v.template = s
							}
						}
					}
				}
			}
		}
		if v.template == "" {
			if raw, err := v.hub.Read(ctx, v.repo, v.rev, "chat_template.jinja"); err == nil {
				v.template = string(raw)
			}
		}
		v.template = strings.TrimSpace(v.template)
	})
	return v.template
}

// specialTokens are the special tokens tokenizer.json adds, by their text.
func (v *view) specialTokens(ctx context.Context) map[string]int32 {
	v.specOnce.Do(func() {
		v.specials = map[string]int32{}
		raw, err := v.hub.Read(ctx, v.repo, v.rev, "tokenizer.json")
		if err != nil {
			return
		}
		var t struct {
			Added []struct {
				ID      int32  `json:"id"`
				Content string `json:"content"`
				Special bool   `json:"special"`
			} `json:"added_tokens"`
		}
		if json.Unmarshal(raw, &t) != nil {
			return
		}
		for _, a := range t.Added {
			if a.Special {
				v.specials[a.Content] = a.ID
			}
		}
	})
	return v.specials
}

// texts are what the tokenizers are compared and checked on: several scripts, code, emoji and
// runs of spaces, where tokenizers differ.
var texts = []string{
	"Hello, world! How are you today?",
	"The quick brown fox jumps over the lazy dog. 1234567890",
	"今日はいい天気ですね。散歩に行きましょう。",
	"東京特許許可局、すもももももももものうち。カタカナとひらがなと漢字。",
	"我们今天去公园散步，好吗？",
	"안녕하세요, 반갑습니다.",
	"Привет, как дела?",
	"func main() {\n\tfmt.Println(\"hi\")\n}\n",
	"def f(x):\n    return [i ** 2 for i in range(x)]  # squares\n",
	"    four spaces,\ttab, and\n\nnew lines   ",
	"emoji 😀👍🏽🇯🇵 and symbols ©®™ → ∑∫√",
	"https://example.com/path?query=1&b=two#frag",
}

// idsDigest is the SHA-256 of the ids t gives the texts: two tokenizers of the same digest
// tokenize the same.
func idsDigest(t *tokenizer.Tokenizer) string {
	h := sha256.New()
	for _, s := range texts {
		for _, id := range t.Encode(s) {
			fmt.Fprintf(h, "%d,", id)
		}
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// firstDifference is the first text t and base tokenize differently, and the index of the first
// token that differs; ok false when they agree on every text.
func firstDifference(t, base *tokenizer.Tokenizer) (text string, at int, ok bool) {
	for _, s := range texts {
		a, b := t.Encode(s), base.Encode(s)
		if slices.Equal(a, b) {
			continue
		}
		i := 0
		for i < len(a) && i < len(b) && a[i] == b[i] {
			i++
		}
		return s, i, true
	}
	return "", 0, false
}

// roundTrip are the texts t does not decode back to themselves.
func roundTrip(t *tokenizer.Tokenizer) []string {
	var bad []string
	for _, s := range texts {
		if got := t.Decode(t.Encode(s), false); got != s {
			bad = append(bad, s)
		}
	}
	return bad
}

// specialDifference says how the special tokens a and base differ: the texts with another id, or
// only in one of them; "" when they are the same.
func specialDifference(a, base map[string]int32) string {
	var out []string
	for _, k := range slices.Sorted(maps.Keys(a)) {
		if id, ok := base[k]; !ok {
			out = append(out, fmt.Sprintf("%s (%d) not in it", k, a[k]))
		} else if id != a[k] {
			out = append(out, fmt.Sprintf("%s %d, %d in it", k, a[k], id))
		}
	}
	for _, k := range slices.Sorted(maps.Keys(base)) {
		if _, ok := a[k]; !ok {
			out = append(out, fmt.Sprintf("%s (%d) only in it", k, base[k]))
		}
	}
	if len(out) > 6 {
		out = append(out[:6], fmt.Sprintf("and %d more", len(out)-6))
	}
	return strings.Join(out, "; ")
}

// templateDifference is the first line where template a and base differ, "" when they are the
// same.
func templateDifference(a, base string) string {
	if a == base {
		return ""
	}
	la, lb := strings.Split(a, "\n"), strings.Split(base, "\n")
	for i := range max(len(la), len(lb)) {
		var x, y string
		if i < len(la) {
			x = la[i]
		}
		if i < len(lb) {
			y = lb[i]
		}
		if x != y {
			return fmt.Sprintf("line %d: %q, %q in it", i+1, cut(x, 80), cut(y, 80))
		}
	}
	return ""
}

func cut(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

// headerWeights are a checkpoint's tensors as its headers list them, for llm.Inventory.
type headerWeights map[string]Tensor

func (w headerWeights) Get(string) ([]float32, []int, error) {
	return nil, nil, errors.New("only the headers were read")
}
func (w headerWeights) Rows(string, int, int) ([]float32, error) {
	return nil, errors.New("only the headers were read")
}
func (w headerWeights) Source() string                  { return "the headers" }
func (w headerWeights) Close() error                    { return nil }
func (w headerWeights) Names() []string                 { return slices.Sorted(maps.Keys(w)) }
func (w headerWeights) Shape(name string) ([]int, bool) { t, ok := w[name]; return t.Shape, ok }

// params is the number of the elements of the tensors a conversion reads (want: Model.Tensors),
// not of those it leaves (an output layer tied to the embeddings, a pooler).
func (w headerWeights) params(want map[string][]int) int64 {
	var n int64
	for name, t := range w {
		if _, ok := want[name]; !ok {
			continue
		}
		p := int64(1)
		for _, d := range t.Shape {
			p *= int64(d)
		}
		n += p
	}
	return n
}

// checkpointFiles are the safetensors files bonsaiai reads of a repository (chat.FetchWeights):
// model.safetensors, else those model.safetensors.index.json names.
func (h *Hub) checkpointFiles(ctx context.Context, info Info) ([]string, error) {
	if _, ok := info.File("model.safetensors"); ok {
		return []string{"model.safetensors"}, nil
	}
	if _, ok := info.File("model.safetensors.index.json"); !ok {
		return nil, errors.New("no model.safetensors or model.safetensors.index.json (the checkpoint bonsaiai reads)")
	}
	raw, err := h.Read(ctx, info.Repo, info.Commit, "model.safetensors.index.json")
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("model.safetensors.index.json: %w", err)
	}
	files := slices.Sorted(maps.Values(idx.WeightMap))
	return slices.Compact(files), nil
}

// headers are the tensors of the checkpoint's files, read by their headers.
func (h *Hub) headers(ctx context.Context, info Info, files []string) (headerWeights, error) {
	w := headerWeights{}
	for _, f := range files {
		ts, err := h.Header(ctx, info.Repo, info.Commit, f)
		if err != nil {
			return nil, err
		}
		maps.Copy(w, ts)
	}
	return w, nil
}
