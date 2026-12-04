package tokenizer

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"

	"github.com/shibukawa/bonsaiai/internal/mapped"
)

// WordPiece is a Hugging Face tokenizer.json of a WordPiece model as BERT's: the BertNormalizer
// (control characters dropped, whitespace made spaces, each CJK ideograph a word of its own,
// accents stripped after NFD, lowercased), the BertPreTokenizer (words split at whitespace and
// at each punctuation character), and each word split greedily into the longest pieces of the
// vocabulary, those after the first with "##" (the whole word [UNK] when it cannot be). Encode
// gives the tokens of the text alone, without the post-processor's [CLS] and [SEP]: what
// Sentence Transformers' StaticEmbedding reads. Its vocabulary is a flat table (flat.go), mapped
// from its binary file (tokenizer.tok) as the other tokenizers' are.
type WordPiece struct {
	vocab *strTable // token → id
	wordPieceMeta
	file *mapped.File // the binary file the table is in (nil: built from the tokenizer.json)
}

// wordPieceMeta is a WordPiece's settings, the binary file's meta.
type wordPieceMeta struct {
	Unk     int32  `json:"unk"`
	Prefix  string `json:"prefix"`   // continuing_subword_prefix
	MaxChar int    `json:"max_char"` // max_input_chars_per_word: a longer word is [UNK]
	// the normalizer's options
	Clean   bool `json:"clean"`
	Chinese bool `json:"chinese"`
	Strip   bool `json:"strip"`
	Lower   bool `json:"lower"`
	// MaxTokens is the truncation's max_length (0: none).
	MaxTokens int `json:"max_tokens"`
}

// LoadWordPiece reads a WordPiece tokenizer.json, or the binary file that stands for it (as Load:
// tokenizer.tok beside it, else the one the cache keeps of it).
func LoadWordPiece(path string) (*WordPiece, error) {
	if t, err, ok := openBeside(path, loadWordPieceBinary); ok {
		return t, err
	}
	return cachedLoad(path, loadWordPieceText, (*WordPiece).WriteBinary, loadWordPieceBinary)
}

func loadWordPieceText(path string) (*WordPiece, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := parseWordPiece(raw)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %s: %w", path, err)
	}
	return t, nil
}

func parseWordPiece(raw []byte) (*WordPiece, error) {
	var f struct {
		AddedTokens []struct {
			Content string `json:"content"`
		} `json:"added_tokens"`
		Normalizer *struct {
			Type         string `json:"type"`
			CleanText    bool   `json:"clean_text"`
			ChineseChars bool   `json:"handle_chinese_chars"`
			StripAccents *bool  `json:"strip_accents"`
			Lowercase    bool   `json:"lowercase"`
		} `json:"normalizer"`
		PreTokenizer *struct {
			Type string `json:"type"`
		} `json:"pre_tokenizer"`
		Truncation *struct {
			MaxLength int `json:"max_length"`
		} `json:"truncation"`
		Model struct {
			Type     string           `json:"type"`
			Unk      string           `json:"unk_token"`
			Prefix   string           `json:"continuing_subword_prefix"`
			MaxChars int              `json:"max_input_chars_per_word"`
			Vocab    map[string]int32 `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, err
	}
	m := f.Model
	switch {
	case m.Type != "WordPiece":
		return nil, fmt.Errorf("a %q model, not WordPiece", m.Type)
	case f.Normalizer == nil || f.Normalizer.Type != "BertNormalizer":
		return nil, fmt.Errorf("not the BertNormalizer")
	case f.PreTokenizer == nil || f.PreTokenizer.Type != "BertPreTokenizer":
		return nil, fmt.Errorf("not the BertPreTokenizer")
	case len(f.AddedTokens) > 0:
		// added tokens would be matched in the raw text first, which Encode does not do
		return nil, fmt.Errorf("%d added tokens, which a WordPiece tokenizer here does not take", len(f.AddedTokens))
	}
	unk, ok := m.Vocab[m.Unk]
	if !ok {
		return nil, fmt.Errorf("no unknown token %q in the vocabulary", m.Unk)
	}
	n := f.Normalizer
	t := newWordPiece(m.Vocab, wordPieceMeta{Unk: unk, Prefix: m.Prefix, MaxChar: m.MaxChars,
		Clean: n.CleanText, Chinese: n.ChineseChars, Lower: n.Lowercase, Strip: n.Lowercase})
	if n.StripAccents != nil { // none: as lowercase
		t.Strip = *n.StripAccents
	}
	if t.MaxChar <= 0 {
		t.MaxChar = 100
	}
	if f.Truncation != nil {
		t.MaxTokens = f.Truncation.MaxLength
	}
	return t, nil
}

// newWordPiece builds the flat table of vocab (token → id).
func newWordPiece(vocab map[string]int32, m wordPieceMeta) *WordPiece {
	strs := make([]string, 0, len(vocab))
	ids := make([]int32, 0, len(vocab))
	for s, id := range vocab {
		strs = append(strs, s)
		ids = append(ids, id)
	}
	sort.Sort(byID{strs, ids})
	return &WordPiece{vocab: newStrTable(strs, ids, true), wordPieceMeta: m}
}

type byID struct {
	strs []string
	ids  []int32
}

func (b byID) Len() int           { return len(b.ids) }
func (b byID) Less(i, j int) bool { return b.ids[i] < b.ids[j] }
func (b byID) Swap(i, j int) {
	b.strs[i], b.strs[j] = b.strs[j], b.strs[i]
	b.ids[i], b.ids[j] = b.ids[j], b.ids[i]
}

// WriteBinary writes the WordPiece to path (BinaryPath of its file).
func (t *WordPiece) WriteBinary(path string) error {
	defer runtime.KeepAlive(t)
	var w tokbinWriter
	w.strs("vocab", t.vocab)
	return w.write(path, kindWordPiece, t.wordPieceMeta)
}

// loadWordPieceBinary opens a binary file of a WordPiece.
func loadWordPieceBinary(path string) (*WordPiece, error) {
	r, err := openTokbin(path)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*WordPiece, error) {
		r.f.Close()
		return nil, fmt.Errorf("tokenizer: %s: %w", path, err)
	}
	if r.head.Kind != kindWordPiece {
		return fail(fmt.Errorf("a %s file is no WordPiece", r.head.Kind))
	}
	t := &WordPiece{file: r.f, vocab: r.strs("vocab")}
	if err := json.Unmarshal(r.head.Meta, &t.wordPieceMeta); err != nil {
		return fail(err)
	}
	if r.err != nil {
		return fail(r.err)
	}
	if t.vocab.slots == nil || t.vocab.val == nil {
		return fail(errors.New("the vocabulary has no index"))
	}
	if t.Unk < 0 || t.MaxChar <= 0 {
		return fail(errors.New("the settings are not well formed"))
	}
	runtime.AddCleanup(t, func(f *mapped.File) { f.Close() }, r.f)
	return t, nil
}

// VocabSize is the number of tokens.
func (t *WordPiece) VocabSize() int { return t.vocab.n() }

// ID is the id of a token.
func (t *WordPiece) ID(token string) (int32, bool) {
	defer runtime.KeepAlive(t)
	return t.vocab.find(token)
}

// Encode returns the tokens of text, without special tokens.
func (t *WordPiece) Encode(text string) []int32 {
	defer runtime.KeepAlive(t) // the mapped table
	var ids []int32
	for _, w := range bertWords(t.normalize(text)) {
		ids = t.appendWord(ids, w)
	}
	return ids
}

// normalize is the BertNormalizer's, in its order: clean, Chinese characters, accents, case.
func (t *WordPiece) normalize(s string) string {
	var b strings.Builder
	if t.Clean || t.Chinese {
		b.Grow(len(s))
		for _, c := range s {
			switch {
			case t.Clean && (c == 0 || c == utf8.RuneError || bertControl(c)):
			case t.Clean && bertSpace(c):
				b.WriteByte(' ')
			case t.Chinese && chineseChar(c):
				b.WriteByte(' ')
				b.WriteRune(c)
				b.WriteByte(' ')
			default:
				b.WriteRune(c)
			}
		}
		s = b.String()
	}
	if t.Strip {
		s = norm.NFD.String(s)
		b.Reset()
		for _, c := range s {
			if !bertMark(c) {
				b.WriteRune(c)
			}
		}
		s = b.String()
	}
	if t.Lower {
		s = lowerFull(s)
	}
	return s
}

// lowerFull lowercases each character as Rust's char::to_lowercase (the tokenizers' lowercase):
// Go's simple mapping but for the one unconditional mapping of SpecialCasing to more than one
// character, İ to i and a dot above. Σ is σ everywhere, as it is character by character.
func lowerFull(s string) string {
	return strings.ToLower(strings.ReplaceAll(s, "İ", "i\u0307"))
}

// bertWords is the BertPreTokenizer's split: whitespace separates words and is dropped, each
// punctuation character is a word of its own.
func bertWords(s string) []string {
	var words []string
	start := -1
	for i, c := range s {
		switch {
		case bertSpace(c):
			if start >= 0 {
				words = append(words, s[start:i])
			}
			start = -1
		case bertPunct(c):
			if start >= 0 {
				words = append(words, s[start:i])
			}
			words = append(words, s[i:i+utf8.RuneLen(c)])
			start = -1
		default:
			if start < 0 {
				start = i
			}
		}
	}
	if start >= 0 {
		words = append(words, s[start:])
	}
	return words
}

// appendWord appends a word's pieces: the longest in the vocabulary first, from the start; the
// word is [UNK] when a part of it is no piece, or when it is over maxChar characters.
func (t *WordPiece) appendWord(ids []int32, w string) []int32 {
	if utf8.RuneCountInString(w) > t.MaxChar {
		return append(ids, t.Unk)
	}
	n := len(ids)
	for start := 0; start < len(w); {
		end := len(w)
		found := false
		for end > start {
			piece := w[start:end]
			if start > 0 {
				piece = t.Prefix + piece
			}
			if id, ok := t.vocab.find(piece); ok {
				ids = append(ids, id)
				found = true
				break
			}
			_, size := utf8.DecodeLastRuneInString(w[start:end])
			end -= size
		}
		if !found {
			return append(ids[:n], t.Unk)
		}
		start = end
	}
	return ids
}

// bertSpace is Rust's char::is_whitespace (the White_Space property), which has \t, \n and \r.
func bertSpace(c rune) bool { return unicode.Is(unicode.White_Space, c) }

// bertControl is the BertNormalizer's is_control: a character of the categories Cc, Cf, Co or
// Cs, but \t, \n and \r (an unassigned one, Cn, is kept in practice), as the tokenizers
// library's tables have them (wpOverrides).
func bertControl(c rune) bool {
	if c == '\t' || c == '\n' || c == '\r' {
		return false
	}
	if k, ok := wpOverride(c); ok {
		return k == wpControl
	}
	return unicode.In(c, unicode.Cc, unicode.Cf, unicode.Co, unicode.Cs)
}

// bertMark is a nonspacing mark (Mn), which strip_accents drops.
func bertMark(c rune) bool {
	if k, ok := wpOverride(c); ok {
		return k == wpMark
	}
	return unicode.Is(unicode.Mn, c)
}

// bertPunct is the BertPreTokenizer's punctuation: ASCII's, and the category P.
func bertPunct(c rune) bool {
	if c < 0x80 {
		return c >= '!' && c <= '/' || c >= ':' && c <= '@' || c >= '[' && c <= '`' || c >= '{' && c <= '~'
	}
	if k, ok := wpOverride(c); ok {
		return k == wpPunct
	}
	return unicode.In(c, unicode.P)
}

// The classes of wpOverrides.
const (
	wpOrdinary = iota
	wpPunct
	wpMark
	wpControl
)

type wpRange struct {
	lo, hi rune
	class  uint8
}

// wpOverride is c's class in wpOverrides, with ok, when it has one.
func wpOverride(c rune) (class uint8, ok bool) {
	if c < 0x300 {
		return 0, false
	}
	i, j := 0, len(wpOverrides)
	for i < j {
		h := (i + j) / 2
		switch r := wpOverrides[h]; {
		case c < r.lo:
			j = h
		case c > r.hi:
			i = h + 1
		default:
			return r.class, true
		}
	}
	return 0, false
}

// chineseChar is the BertNormalizer's CJK ideograph: the blocks of CJK Unified Ideographs, their
// extensions A to E and the compatibility ideographs.
func chineseChar(c rune) bool {
	return c >= 0x4E00 && c <= 0x9FFF || c >= 0x3400 && c <= 0x4DBF || c >= 0x20000 && c <= 0x2A6DF ||
		c >= 0x2A700 && c <= 0x2B73F || c >= 0x2B740 && c <= 0x2B81F || c >= 0x2B920 && c <= 0x2CEAF ||
		c >= 0xF900 && c <= 0xFAFF || c >= 0x2F800 && c <= 0x2FA1F
}
