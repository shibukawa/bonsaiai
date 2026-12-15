package cohereasr

import (
	"encoding/binary"

	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// The vocabulary as a binary file beside its tokenizer.json (tokenizer.tok, as internal/tokenizer
// names the binary file of a tokenizer file), which a ggml-hexagon package holds in place of the
// JSON: the pieces by id and their special marks.
//
//	"BONSAICV"  u32 version  u32 n  n times: u8 special, u32 length, the piece's bytes

const (
	vocabMagic   = "BONSAICV"
	vocabVersion = 1
)

// VocabBinaryPath is the binary file that stands for the tokenizer file at path.
func VocabBinaryPath(path string) string {
	if strings.HasSuffix(path, ".tok") {
		return path
	}
	return strings.TrimSuffix(path, filepath.Ext(path)) + ".tok"
}

// WriteVocabBinary reads the tokenizer.json at src (LoadVocab's) and writes its vocabulary as a
// binary file at dst (VocabBinaryPath(src) when dst is ""), checked to read back the same.
func WriteVocabBinary(src, dst string) error {
	if dst == "" {
		dst = VocabBinaryPath(src)
	}
	v, err := loadVocabText(src)
	if err != nil {
		return err
	}
	b := []byte(vocabMagic)
	b = binary.LittleEndian.AppendUint32(b, vocabVersion)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(v.pieces)))
	for i, p := range v.pieces {
		s := byte(0)
		if v.special[i] {
			s = 1
		}
		b = append(b, s)
		b = binary.LittleEndian.AppendUint32(b, uint32(len(p)))
		b = append(b, p...)
	}
	if err := os.WriteFile(dst, b, 0o644); err != nil {
		return err
	}
	w, err := loadVocabBinary(dst)
	if err != nil {
		return err
	}
	if len(w.pieces) != len(v.pieces) {
		return fmt.Errorf("cohereasr: %s reads back %d pieces of %d", dst, len(w.pieces), len(v.pieces))
	}
	for i := range v.pieces {
		if w.pieces[i] != v.pieces[i] || w.special[i] != v.special[i] {
			return fmt.Errorf("cohereasr: %s reads back piece %d otherwise", dst, i)
		}
	}
	return nil
}

func loadVocabBinary(path string) (*Vocab, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	bad := fmt.Errorf("cohereasr: %s is not a vocabulary file of version %d", path, vocabVersion)
	if len(b) < 16 || string(b[:8]) != vocabMagic || binary.LittleEndian.Uint32(b[8:]) != vocabVersion {
		return nil, bad
	}
	n := int(binary.LittleEndian.Uint32(b[12:]))
	v := &Vocab{pieces: make([]string, n), special: make([]bool, n), ids: make(map[string]int32, n)}
	p := 16
	for i := range n {
		if p+5 > len(b) {
			return nil, bad
		}
		v.special[i] = b[p] != 0
		l := int(binary.LittleEndian.Uint32(b[p+1:]))
		p += 5
		if p+l > len(b) {
			return nil, bad
		}
		v.pieces[i] = string(b[p : p+l])
		p += l
		if v.pieces[i] != "" {
			v.ids[v.pieces[i]] = int32(i)
		}
	}
	return v, nil
}
