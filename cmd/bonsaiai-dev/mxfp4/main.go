// Command bonsaiai-dev mxfp4 writes a checkpoint of a Qwen3.5-MoE model (Qwen3.6-35B-A3B), or of a
// Qwen4-MoE one (Qwen4-35B-A3B, with its n-gram table beside it: qwen4.DeriveMXFP4), whose
// experts are MXFP4, which bonsaiai runs on the CPU from the checkpoint mapped into memory
// (qwen35.DeriveMXFP4): the release's experts are bf16, 64 GB of its 72, and as MXFP4 17 GB. The
// source is read a layer at a time, from a Hugging Face repository with Range requests (no copy
// of the release on the disk) or from a directory; a run cut off goes on where it stopped.
//
//	bonsaiai-dev mxfp4 -o DIR hf:Qwen/Qwen3.6-35B-A3B
//	bonsaiai-dev mxfp4 -o DIR ~/models/Qwen3.6-35B-A3B
//
// A Nemotron-H checkpoint (Nemotron-Labs-Cascade-3-30B-A3B: an expert's up and down projections a
// tensor each, bf16) gets its layers' experts stacked in MXFP4 (nemotronh.DeriveMXFP4).
//
// A gpt-oss checkpoint saved with its experts unpacked to bf16 (a fine-tune, 41.8 GB for the 20b)
// is packed again as the release holds them (gptoss.DeriveMXFP4):
//
//	bonsaiai-dev mxfp4 -o DIR ~/models/gpt-oss-20b-finetune
//
// Then convert from DIR as from any checkpoint (bonsaiai-dev convert -config DIR/config.json
// -weights DIR/model.safetensors.index.json -backend coreai ..., or bonsaiai-chat -model DIR).
package mxfp4

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/gptoss"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

func Main() {
	out := flag.String("o", "", "the directory to write the checkpoint into")
	rev := flag.String("revision", "", "the repository's revision (hf: sources; default main)")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "usage: bonsaiai-dev mxfp4 -o DIR hf:OWNER/NAME | DIR")
		flag.PrintDefaults()
	}
	flag.Parse()
	if *out == "" || flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	from := flag.Arg(0)
	var src qwen35.Source
	if repo, ok := strings.CutPrefix(from, "hf:"); ok {
		s := qwen35.NewHTTPSource(ctx, repo)
		s.Revision = *rev
		src = s
	} else {
		src = qwen35.DirSource(from)
	}
	derive := qwen35.DeriveMXFP4
	if raw, err := src.ReadFile("config.json"); err == nil && qwen4.IsConfig(raw) {
		// Qwen4-MoE: its n-gram table too (qwen4.DeriveMXFP4)
		derive = qwen4.DeriveMXFP4
		if repo, ok := strings.CutPrefix(from, "hf:"); ok {
			src = qwen4.NewHTTPSource(ctx, repo, *rev)
		}
	}
	if raw, err := src.ReadFile("config.json"); err == nil && nemotronh.IsConfig(raw) {
		derive = nemotronh.DeriveMXFP4
		if repo, ok := strings.CutPrefix(from, "hf:"); ok {
			src = qwen4.NewHTTPSource(ctx, repo, *rev)
		}
	}
	if raw, err := src.ReadFile("config.json"); err == nil && gptoss.ExpertsUnpacked(raw) {
		// gpt-oss saved with its experts unpacked (a fine-tune): packed again as the release's
		derive = gptoss.DeriveMXFP4
	}
	if err := derive(src, from, *out, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "bonsaiai-dev mxfp4:", err)
		os.Exit(1)
	}
}
