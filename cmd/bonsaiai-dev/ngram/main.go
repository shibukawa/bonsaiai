// Command bonsaiai-dev ngram writes the n-gram embedding table of a Qwen4-MoE checkpoint
// (Qwen4-35B-A3B: 160M rows of 128, 41 GB in bf16) in 4 bit MXFP4 rows (10.9 GB), the file
// bonsaiai maps and reads a token's 16 rows from (qwen4.WriteNGramTable). The source is read a
// piece at a time, from a Hugging Face repository with Range requests (no copy of the release on
// the disk) or from a directory; what it holds is a few pieces, about 50 MB.
//
//	bonsaiai-dev ngram -o DIR/ngram.safetensors hf:Qwen/Qwen4-35B-A3B
//	bonsaiai-dev ngram -o DIR/ngram.safetensors ~/models/Qwen4-35B-A3B
package ngram

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

func Main() {
	out := flag.String("o", "", "the file to write ("+qwen4.NGramFile+")")
	rev := flag.String("revision", "", "the repository's revision (hf: sources; default main)")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "usage: bonsaiai-dev ngram -o FILE hf:OWNER/NAME | DIR")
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
		s := qwen4.NewHTTPSource(ctx, repo, *rev)
		src = s
	} else {
		src = qwen35.DirSource(from)
	}
	if err := qwen4.WriteNGramTable(src, *out, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "bonsaiai-dev ngram:", err)
		os.Exit(1)
	}
}
