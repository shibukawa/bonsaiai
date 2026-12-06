// Command minghidden runs Ming-Image's language model exported by tools/amd/iron_export_lm.py
// bailing (iron_bailing.py) on an AMD NPU through bonsaiai, and writes the hidden states each prompt's
// chunks wrote (bonsaiai_hidden<i>) for comparing with Ming's own code.
//
//	go run ./tools/amd/dev/minghidden DIR IDS.json OUT
//
// IDS.json is a list of prompts' token ids; OUT gets p<k>-hidden<i>.f32 (rows × hidden float32) for
// each prompt k and hidden state i, and the times.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
)

func main() {
	if len(os.Args) != 4 {
		log.Fatal("usage: minghidden DIR IDS.json OUT")
	}
	dir, idsPath, out := os.Args[1], os.Args[2], os.Args[3]
	var prompts [][]int32
	b, err := os.ReadFile(idsPath)
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(b, &prompts); err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	t0 := time.Now()
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	m, err := iron.Open(ctx, dev, dir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	log.Printf("opened in %.1f s", time.Since(t0).Seconds())
	var names []string
	layer := map[string]int{}
	for name := range m.Buffers("prompt") {
		if i, err := strconv.Atoi(strings.TrimPrefix(name, "bonsaiai_hidden")); err == nil && strings.HasPrefix(name, "bonsaiai_hidden") {
			names = append(names, name)
			layer[name] = i
		}
	}
	sort.Slice(names, func(a, b int) bool { return layer[names[a]] < layer[names[b]] })
	if len(names) == 0 {
		log.Fatalf("%s writes no hidden states (bonsaiai_hidden<i>): export it with iron_export_lm.py iron_bailing:Bailing", dir)
	}
	hidden := m.Manifest.Config.HiddenSize
	for k, ids := range prompts {
		got := map[string][]float32{}
		m.ChunkDone = func(start, rows int) error {
			for _, name := range names {
				buf, _, err := m.Buffer("prompt", name)
				if err != nil {
					return err
				}
				for i := 0; i < rows*hidden; i++ {
					got[name] = append(got[name], math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[2*i:]))<<16))
				}
			}
			return nil
		}
		t := time.Now()
		if _, err := m.Prompt(ctx, ids, 0); err != nil {
			log.Fatal(err)
		}
		el := time.Since(t)
		for _, name := range names {
			f := filepath.Join(out, fmt.Sprintf("p%d-hidden%d.f32", k, layer[name]))
			bs := make([]byte, 4*len(got[name]))
			for i, x := range got[name] {
				binary.LittleEndian.PutUint32(bs[4*i:], math.Float32bits(x))
			}
			if err := os.WriteFile(f, bs, 0o644); err != nil {
				log.Fatal(err)
			}
		}
		hits, misses, _ := m.PoolStats()
		log.Printf("prompt %d: %d tokens in %.2f s (pool %d hits %d misses)", k, len(ids), el.Seconds(), hits, misses)
	}
}
