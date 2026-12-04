package modelimport

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
)

// tinyQwen3 is a config.json of qwen3, small.
const tinyQwen3 = `{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "attention_bias": false,
 "head_dim": 32, "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 128, "max_position_embeddings": 4096,
 "num_attention_heads": 2, "num_hidden_layers": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-06,
 "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true,
 "use_sliding_window": false, "vocab_size": 300, "bos_token_id": 0, "eos_token_id": 1}`

// tinyTokenizer is a tokenizer.json of byte fallback: every text decodes back.
func tinyTokenizer(specials map[string]int) string {
	vocab := map[string]int{"▁": 4, "a": 2, "b": 3, "ab": 5}
	var added []string
	for s, id := range specials {
		vocab[s] = id
		added = append(added, fmt.Sprintf(`{"id": %d, "content": %q, "special": true}`, id, s))
	}
	for b := range 256 {
		vocab[fmt.Sprintf("<0x%02X>", b)] = 10 + b
	}
	vj, _ := json.Marshal(vocab)
	return `{"added_tokens": [` + strings.Join(added, ",") + `],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
  "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
  "model": {"type": "BPE", "byte_fallback": true, "ignore_merges": false, "vocab": ` + string(vj) + `, "merges": [["a", "b"]]}}`
}

// checkpoint is a model.safetensors of config's tensors, its header alone (the hub reads no
// more).
func checkpoint(t *testing.T, config string) []byte {
	a, err := llm.Detect([]byte(config))
	if err != nil {
		t.Fatal(err)
	}
	m, err := a.LoadConfig([]byte(config))
	if err != nil {
		t.Fatal(err)
	}
	h := map[string]any{}
	for name, shape := range m.Tensors() {
		h[name] = map[string]any{"dtype": "BF16", "shape": shape, "data_offsets": []int{0, 0}}
	}
	raw, _ := json.Marshal(h)
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(raw)))
	return append(out, raw...)
}

// repo is a repository of the fake hub.
type repo struct {
	files map[string][]byte
	card  map[string]any
}

// fakeHub serves /api/models and /resolve of repos, with Range.
func fakeHub(t *testing.T, repos map[string]repo) *Hub {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := strings.TrimPrefix(r.URL.Path, "/")
		if rest, ok := strings.CutPrefix(p, "api/models/"); ok {
			name, _, _ := strings.Cut(rest, "/revision/")
			rp, ok := repos[name]
			if !ok {
				http.NotFound(w, r)
				return
			}
			var sib []map[string]any
			for f, b := range rp.files {
				s := map[string]any{"rfilename": f, "size": len(b)}
				if strings.HasSuffix(f, ".safetensors") {
					s["lfs"] = map[string]any{"sha256": strings.Repeat("ab", 32), "size": len(b)}
				}
				sib = append(sib, s)
			}
			json.NewEncoder(w).Encode(map[string]any{"sha": strings.Repeat("c", 40), "siblings": sib, "cardData": rp.card})
			return
		}
		parts := strings.SplitN(p, "/", 5) // OWNER NAME resolve REV FILE
		if len(parts) < 5 || parts[2] != "resolve" {
			http.NotFound(w, r)
			return
		}
		b, ok := repos[parts[0]+"/"+parts[1]].files[parts[4]]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if rg := r.Header.Get("Range"); rg != "" {
			var from, to int
			fmt.Sscanf(rg, "bytes=%d-%d", &from, &to)
			w.Header().Set("Content-Range", "bytes "+strconv.Itoa(from)+"-"+strconv.Itoa(to)+"/"+strconv.Itoa(len(b)))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(b[from : to+1])
			return
		}
		w.Write(b)
	}))
	t.Cleanup(srv.Close)
	return &Hub{Endpoint: srv.URL, Dir: t.TempDir()}
}

// isolated reads the built-in definitions alone, and again when the test ends.
func isolated(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("LOCALAPPDATA", t.TempDir())
	t.Setenv(chat.ModelsEnv, "")
	t.Setenv(chat.RecipesEnv, "")
	t.Setenv(chat.PolicyEnv, "")
	old := chat.SystemModelsFile
	chat.SystemModelsFile = func() string { return "" }
	t.Cleanup(func() {
		chat.SystemModelsFile = old
		if err := chat.LoadModels(nil, false, nil); err != nil {
			t.Fatal(err)
		}
	})
	if err := chat.LoadModels(nil, true, nil); err != nil {
		t.Fatal(err)
	}
}

// qwen3Definition is Qwen3-0.6B as the built-in models.yaml defined it before it was removed.
const qwen3Definition = `version: 1
models:
  Qwen3-0.6B:
    family: qwen3
    tag: 0.6b
    kind: chat
    from: hf:Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca
    license: {id: apache-2.0, url: "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE", class: open}
    machine: 8
    memory: 1.3
    features: [tools, thinking]
`

func qwenRepo(t *testing.T, template string, specials map[string]int, card map[string]any) repo {
	tc, _ := json.Marshal(map[string]any{"chat_template": template})
	return repo{card: card, files: map[string][]byte{
		"config.json":           []byte(tinyQwen3),
		"tokenizer.json":        []byte(tinyTokenizer(specials)),
		"tokenizer_config.json": tc,
		"model.safetensors":     checkpoint(t, tinyQwen3),
	}}
}

// qwen3Base is a definitions file of a model of qwen3's structure for the repository the tests'
// cards name as their base: the built-in definitions have none since their Qwen3 models were
// dropped (b6d98e88), and the tests should not depend on what the catalog holds.
const qwen3Base = `version: 1
models:
  Qwen3-0.6B:
    family: qwen3
    tag: 0.6b
    kind: chat
    from: hf:Qwen/Qwen3-0.6B
    license: {id: apache-2.0, url: "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE", class: open}
    machine: 8
    memory: 1.3
    features: [tools, thinking]
    about: "a model of qwen3's structure for the tests"
`

// withQwen3Base loads the definitions with qwen3Base as the user's file (isolated first).
func withQwen3Base(t *testing.T) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen3.yaml")
	if err := os.WriteFile(path, []byte(qwen3Base), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv(chat.ModelsEnv, path)
	if err := chat.LoadModels(nil, true, nil); err != nil {
		t.Fatal(err)
	}
}

// A repository of a structure bonsaiai runs, as the model of the definitions its card names:
// a definition is enough, and that model is the likest; written and read back, then verified.
func TestInspectNewVerify(t *testing.T) {
	isolated(t)
	// a Qwen3 of the definitions, the likest to the repositories below (the built-in models.yaml
	// has none since its Qwen3s were removed, 2026-12-04): a file of the user's
	defs := filepath.Join(t.TempDir(), "models.yaml")
	if err := os.WriteFile(defs, []byte(qwen3Definition), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv(chat.ModelsEnv, defs)
	if err := chat.LoadModels(nil, true, nil); err != nil {
		t.Fatal(err)
	}
	specials := map[string]int{"<|im_start|>": 0, "<|im_end|>": 1}
	tpl := "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
	h := fakeHub(t, map[string]repo{
		"Qwen/Qwen3-0.6B":       qwenRepo(t, tpl, specials, nil),
		"acme/qwen3-ja-distill": qwenRepo(t, tpl, specials, map[string]any{"license": "apache-2.0", "base_model": []any{"Qwen/Qwen3-0.6B"}}),
		"acme/other-template":   qwenRepo(t, tpl+"!", specials, nil),
		"acme/nope":             {files: map[string][]byte{"config.json": []byte(`{"model_type": "nope", "architectures": ["NopeForCausalLM"]}`)}},
	})
	ctx := context.Background()

	r, err := Inspect(ctx, h, Ref{Repo: "acme/qwen3-ja-distill"}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != Definition || r.Base != "Qwen3-0.6B" || r.Arch != "qwen3" || r.Params == 0 {
		var b strings.Builder
		r.Print(&b)
		t.Fatalf("inspect: %s, base %q\n%s", r.Verdict, r.Base, b.String())
	}
	if !strings.Contains(strings.Join(r.Like[0].Why, ","), "base_model") {
		t.Errorf("why: %v", r.Like[0].Why)
	}

	if r, err := Inspect(ctx, h, Ref{Repo: "acme/other-template"}, Options{}); err != nil || r.Verdict != Differs || r.Verdict.ExitCode() != 3 {
		t.Errorf("another template: %v %v", r.Verdict, err)
	}
	if r, err := Inspect(ctx, h, Ref{Repo: "acme/nope"}, Options{}); err != nil || r.Verdict != NeedsCode || r.Verdict.ExitCode() != 2 {
		t.Errorf("another structure: %v %v", r.Verdict, err)
	}
	if _, err := Inspect(ctx, h, Ref{Repo: "acme/qwen3-ja-distill"}, Options{Extends: "whisper-large-v3-turbo"}); err == nil {
		t.Error("extends a model of another structure")
	}

	entry, name, err := Scaffold(r, ScaffoldOptions{Today: "2026-12-02"})
	if err != nil {
		t.Fatal(err)
	}
	if name != "qwen3-ja-distill" || !strings.Contains(entry, "    extends: Qwen3-0.6B\n") ||
		!strings.Contains(entry, "from: hf:acme/qwen3-ja-distill@"+strings.Repeat("c", 40)) ||
		!strings.Contains(entry, strings.Repeat("ab", 32)) || strings.Contains(entry, "tag:") || strings.Contains(entry, "license:") {
		t.Errorf("entry:\n%s", entry)
	}
	file := filepath.Join(t.TempDir(), "mine.yaml")
	os.WriteFile(file, []byte("version: 1\n# mine\nmodels:\n  a:\n    extends: Qwen3-0.6B\n\n# the aliases\naliases: {}\n"), 0o644)
	if err := AddEntry(file, name, entry, nil); err != nil {
		t.Fatal(err)
	}
	text, _ := os.ReadFile(file)
	if !strings.Contains(string(text), "    extends: Qwen3-0.6B\n  qwen3-ja-distill:\n") || !strings.HasSuffix(string(text), "\n# the aliases\naliases: {}\n") {
		t.Errorf("the file:\n%s", text)
	}
	if m, ok := chat.Lookup(name); !ok || m.Repo != "acme/qwen3-ja-distill" || m.Kind != chat.KindChat {
		t.Errorf("read back: %+v %v", m, ok)
	}
	if err := AddEntry(file, name, entry, nil); err == nil {
		t.Error("the same model added twice")
	}
	// an entry the definitions refuse leaves the file as it was
	before, _ := os.ReadFile(file)
	if err := AddEntry(file, "bad", "  bad:\n    extends: no-such-model\n", nil); err == nil {
		t.Error("a bad entry added")
	}
	if after, _ := os.ReadFile(file); string(after) != string(before) {
		t.Errorf("the file changed:\n%s", after)
	}

	v, err := Verify(ctx, h, name, VerifyOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !v.OK() || v.Base != "Qwen3-0.6B" {
		var b strings.Builder
		v.Print(&b)
		t.Errorf("verify:\n%s", b.String())
	}
}

func TestInsertModel(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"version: 1\n", "version: 1\nmodels:\n  x:\n"},
		{"version: 1\nmodels:\n  a: {}\n", "version: 1\nmodels:\n  a: {}\n  x:\n"},
		{"version: 1\nmodels:\n  a: {}\n\naliases:\n  b: a\n", "version: 1\nmodels:\n  a: {}\n  x:\n\naliases:\n  b: a\n"},
		{"version: 1\nmodels: # mine\n  a: {}", "version: 1\nmodels: # mine\n  a: {}\n  x:\n"},
	} {
		got, err := insertModel(c.in, "  x:\n")
		if err != nil || got != c.want {
			t.Errorf("%q: %q %v", c.in, got, err)
		}
	}
	if _, err := insertModel("models: {a: {}}\n", "  x:\n"); err == nil {
		t.Error("models on one line")
	}
}

func TestParseRef(t *testing.T) {
	if r, err := ParseRef("hf:acme/x-1.7B@abc"); err != nil || r.Repo != "acme/x-1.7B" || r.Rev != "abc" || r.Name() != "x-1.7B" || r.String() != "hf:acme/x-1.7B@abc" {
		t.Errorf("%+v %v", r, err)
	}
	for in, want := range map[string]Ref{
		"https://huggingface.co/acme/x-1.7B":                              {Repo: "acme/x-1.7B"},
		"https://huggingface.co/acme/x-1.7B/":                             {Repo: "acme/x-1.7B"},
		"https://huggingface.co/acme/x-1.7B?library=transformers":         {Repo: "acme/x-1.7B"},
		"https://huggingface.co/acme/x-1.7B/tree/main":                    {Repo: "acme/x-1.7B", Rev: "main"},
		"https://huggingface.co/acme/x-1.7B/blob/0a1b2c/config.json":      {Repo: "acme/x-1.7B", Rev: "0a1b2c"},
		"https://huggingface.co/acme/x-1.7B/resolve/refs%2Fpr%2F3/x.json": {Repo: "acme/x-1.7B", Rev: "refs/pr/3"},
		"https://hf.co/acme/x-1.7B":                                       {Repo: "acme/x-1.7B"},
		"https://huggingface.co/acme/x-1.7B/discussions":                  {Repo: "acme/x-1.7B"},
		"  https://huggingface.co/acme/x-1.7B/commit/abcdef  ":            {Repo: "acme/x-1.7B", Rev: "abcdef"},
	} {
		if r, err := ParseRef(in); err != nil || r != want {
			t.Errorf("%q: %+v %v", in, r, err)
		}
	}
	for _, bad := range []string{"acme", "hf:/x", "a/b/c", "", "https://example.com/acme/x", "https://huggingface.co/datasets/acme/x",
		"https://huggingface.co/acme", "https://huggingface.co/spaces/acme/x"} {
		if _, err := ParseRef(bad); err == nil {
			t.Errorf("%q read", bad)
		}
	}
}
