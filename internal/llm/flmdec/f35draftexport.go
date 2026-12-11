package flmdec

import (
	"bytes"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// The DFlash2 drafter in an export (the finish step flm qwen35 with the recipe's drafter): the
// directory DraftDir beside the target's files holds what F35.UseDrafter reads, and nothing of the
// drafter's release (1.3 GB) besides: its config.json, its device image (DraftImageFile: every
// matrix in the draft overlay's units), the host's tensors (DraftHostFile: the norms, the
// convolutions' base kernels, the candidate selector's projection and codebooks) and the draft
// vocabulary (DraftVocabFile).

const (
	// DraftDir is the drafter's directory in an export.
	DraftDir = "draft"
	// DraftImageFile is the drafter's device image.
	DraftImageFile = "draft.bin"
	// DraftHostFile is the drafter's tensors the host reads.
	DraftHostFile = "draft.safetensors"
	// DraftVocabFile is the draft vocabulary (EncodeDraftVocab's).
	DraftVocabFile = "draft-vocab.bin"
)

// qwen35DraftVocab is the draft vocabulary of Qwen3.5's tokenizer (248320 tokens) bonsaiai holds:
// 65536 ids, the most frequent over a corpus of English and Japanese prose and Go first, the chat
// template's, thinking's and tool calls' tokens always, the rest by ascending id. Made by
//
//	go run ./tools/amd/flmdec f35vocab TOKENIZER.json internal/llm/flmdec/qwen35-draft-vocab.bin docs testdata/texts internal cmd
//
// (TOKENIZER.json: a Qwen3.5 release's tokenizer.json).
//
//go:embed qwen35-draft-vocab.bin
var qwen35DraftVocab []byte

// EncodeDraftVocab writes ascending token ids as their count and the gaps between them, each an
// unsigned varint.
func EncodeDraftVocab(ids []int32) []byte {
	b := binary.AppendUvarint(nil, uint64(len(ids)))
	prev := int32(-1)
	for _, id := range ids {
		b = binary.AppendUvarint(b, uint64(id-prev))
		prev = id
	}
	return b
}

// DecodeDraftVocab reads EncodeDraftVocab's ids.
func DecodeDraftVocab(b []byte) ([]int32, error) {
	r := bytes.NewReader(b)
	n, err := binary.ReadUvarint(r)
	if err != nil || n > 1<<20 {
		return nil, errors.New("flmdec: not a draft vocabulary")
	}
	ids := make([]int32, n)
	prev := int64(-1)
	for i := range ids {
		d, err := binary.ReadUvarint(r)
		if err != nil || d == 0 {
			return nil, errors.New("flmdec: a draft vocabulary cut off or not ascending")
		}
		prev += int64(d)
		ids[i] = int32(prev)
	}
	return ids, nil
}

// draftHostTensors are the drafter's tensors the host reads.
func draftHostTensors() []string {
	names := []string{"hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight",
		"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
	for l := 0; l < dfNL; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		for _, n := range []string{"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
			"self_attn.k_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel"} {
			names = append(names, p+n)
		}
	}
	return names
}

// writeDraft writes the drafter's directory of an export (out) from its release (src: config.json,
// model.safetensors) for the target whose token embeddings embed are (bf16 rows of vocab).
func writeDraft(out, src string, embed []byte, vocab int) error {
	d, err := openDrafter(src, embed, vocab)
	if err != nil {
		return err
	}
	defer d.close()
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	put := func(name string, b []byte) error {
		tmp := filepath.Join(out, name+".tmp")
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		return os.Rename(tmp, filepath.Join(out, name))
	}
	img := make([]byte, d.g.wtBytes)
	if err := d.weights(img); err != nil {
		return err
	}
	if err := put(DraftImageFile, img); err != nil {
		return err
	}
	img = nil
	var ts []safetensors.Out
	for _, n := range draftHostTensors() {
		info, ok := d.f.Lookup(n)
		if !ok {
			return fmt.Errorf("flmdec: the drafter has no %s", n)
		}
		b, err := d.f.Map(n)
		if err != nil {
			return err
		}
		ts = append(ts, safetensors.Out{Name: n, DType: info.DType, Shape: info.Shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	if err := safetensors.Write(filepath.Join(out, DraftHostFile), ts, nil); err != nil {
		return err
	}
	if err := put(DraftVocabFile, EncodeDraftVocab(d.vids)); err != nil {
		return err
	}
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	return put("config.json", cfg)
}
