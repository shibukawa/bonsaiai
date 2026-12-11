package main

import (
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// f35Vocab writes the DFlash2 drafter's draft vocabulary to out (flmdec.EncodeDraftVocab's: bonsaiai's
// internal/llm/flmdec/qwen35-draft-vocab.bin for Qwen3.5's tokenizer): 65536 token
// ids of the target's tokenizer at tok, the most frequent over the corpus (the files under roots:
// Markdown, Go and plain text, English and Japanese) first, the chat template's and thinking's
// tokens always, the rest by ascending id (a BPE's earlier merges are its more frequent).
func f35Vocab(tok, out string, roots []string) {
	tk, err := tokenizer.Load(tok)
	if err != nil {
		log.Fatal(err)
	}
	const n = 65536
	count := map[int32]int{}
	files := 0
	for _, root := range roots {
		filepath.WalkDir(root, func(p string, e fs.DirEntry, err error) error {
			if err != nil || e.IsDir() {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(p))
			if ext != ".md" && ext != ".go" && ext != ".txt" && ext != "" {
				return nil
			}
			b, err := os.ReadFile(p)
			if err != nil || len(b) > 4<<20 {
				return nil
			}
			files++
			for _, id := range tk.Encode(string(b)) {
				count[id]++
			}
			return nil
		})
	}
	keep := map[int32]bool{}
	for _, s := range []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"} {
		if id, ok := tk.ID(s); ok {
			keep[id] = true
		}
	}
	for _, id := range []int32{248044, 248046} {
		keep[id] = true
	}
	ranked := make([]int32, 0, len(count))
	for id := range count {
		ranked = append(ranked, id)
	}
	sort.Slice(ranked, func(i, j int) bool {
		if count[ranked[i]] != count[ranked[j]] {
			return count[ranked[i]] > count[ranked[j]]
		}
		return ranked[i] < ranked[j]
	})
	for _, id := range ranked {
		if len(keep) >= n {
			break
		}
		keep[id] = true
	}
	seen := len(keep)
	for id := int32(0); len(keep) < n; id++ {
		keep[id] = true
	}
	ids := make([]int32, 0, n)
	for id := range keep {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	if err := os.WriteFile(out, flmdec.EncodeDraftVocab(ids), 0o644); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%d files, %d distinct tokens seen, %d ids (%d from the corpus and the specials)\n", files, len(count), len(ids), seen)
}
