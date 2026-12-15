package cohereasr

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Vocab decodes the checkpoint's token ids: tokenizer.json's BPE with byte fallback, whose
// normalizer (a SentencePiece Precompiled charsmap) internal/tokenizer does not read. Encoding is
// not needed: the decoder's prompt is special tokens, looked up by ID.
type Vocab struct {
	pieces  []string
	special []bool
	ids     map[string]int32
}

// LoadVocab reads tokenizer.json, or the part of it an export for AMD's NPU holds (vocab.json of
// tools/amd/iron_cohere_asr.py: the model's type, vocab and byte_fallback, the added tokens and
// the decoder).
//
// The binary file beside it (tokenizer.tok: WriteVocabBinary) stands for it, read first.
func LoadVocab(path string) (*Vocab, error) {
	if bin := VocabBinaryPath(path); bin == path || exists(bin) {
		return loadVocabBinary(bin)
	}
	return loadVocabText(path)
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func loadVocabText(path string) (*Vocab, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f struct {
		Model struct {
			Type         string           `json:"type"`
			Vocab        map[string]int32 `json:"vocab"`
			ByteFallback bool             `json:"byte_fallback"`
		} `json:"model"`
		Added []struct {
			ID      int32  `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
		Decoder json.RawMessage `json:"decoder"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, fmt.Errorf("cohereasr: %s: %w", path, err)
	}
	if f.Model.Type != "BPE" || !f.Model.ByteFallback {
		return nil, fmt.Errorf("cohereasr: %s: model %s, byte fallback %v (a BPE with byte fallback)", path, f.Model.Type, f.Model.ByteFallback)
	}
	var dec struct {
		Type     string `json:"type"`
		Decoders []struct {
			Type    string `json:"type"`
			Content string `json:"content"`
			Start   int    `json:"start"`
			Stop    int    `json:"stop"`
			Pattern struct {
				String string `json:"String"`
			} `json:"pattern"`
		} `json:"decoders"`
	}
	if err := json.Unmarshal(f.Decoder, &dec); err != nil {
		return nil, fmt.Errorf("cohereasr: %s: decoder: %w", path, err)
	}
	var steps []string
	for _, d := range dec.Decoders {
		steps = append(steps, d.Type)
	}
	// ▁ to a space, the byte tokens to their bytes, joined, the first space stripped
	if dec.Type != "Sequence" || strings.Join(steps, ",") != "Replace,ByteFallback,Fuse,Strip" ||
		dec.Decoders[0].Pattern.String != "▁" || dec.Decoders[0].Content != " " ||
		dec.Decoders[3].Content != " " || dec.Decoders[3].Start != 1 || dec.Decoders[3].Stop != 0 {
		return nil, fmt.Errorf("cohereasr: %s: decoder %s is not supported", path, f.Decoder)
	}
	n := int32(0)
	for _, id := range f.Model.Vocab {
		n = max(n, id+1)
	}
	for _, a := range f.Added {
		n = max(n, a.ID+1)
	}
	v := &Vocab{pieces: make([]string, n), special: make([]bool, n), ids: map[string]int32{}}
	for s, id := range f.Model.Vocab {
		v.pieces[id] = s
		v.ids[s] = id
	}
	for _, a := range f.Added {
		v.pieces[a.ID] = a.Content
		v.special[a.ID] = a.Special
		v.ids[a.Content] = a.ID
	}
	return v, nil
}

// ID is a token's id.
func (v *Vocab) ID(token string) (int32, bool) {
	id, ok := v.ids[token]
	return id, ok
}

// Decode turns ids into text as tokenizers' decode does, the special tokens left out when skip
// is set.
func (v *Vocab) Decode(ids []int32, skip bool) string {
	var b []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(v.pieces) || skip && v.special[id] {
			continue
		}
		p := v.pieces[id]
		if len(p) == 6 && strings.HasPrefix(p, "<0x") && p[5] == '>' {
			if x, err := strconv.ParseUint(p[3:5], 16, 8); err == nil {
				b = append(b, byte(x))
				continue
			}
		}
		b = append(b, strings.ReplaceAll(p, "▁", " ")...)
	}
	return strings.TrimPrefix(strings.ToValidUTF8(string(b), "�"), " ")
}
