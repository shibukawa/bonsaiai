// Command bonsaiai-dev lowbit writes a pack of a model's experts (experts.WritePack's: those the
// CPU runs) with the layers a plan names in internal/lowbit's formats of 2 and 3 bits (llama.cpp's
// K quants), for a model whose experts in MXFP4 do not fit in memory (Qwen4-35B-A3B's 17 GB on
// 16 GB). The values are the release's (bf16, its directory in the cache) or, with -from pack,
// those of the model's pack in MXFP4 (rounded twice: for trying plans quickly); each expert's
// rows rounded with the importance of their columns where -stats gives it (BONSAIAI_DEV=
// moe.stats=FILE sums it over a run).
//
//	BONSAIAI_DEV=moe.stats=/tmp/q4.stats bonsaiai-dev formats -use Qwen4-35B-A3B -ref none -formats lut8
//	bonsaiai-dev lowbit -use Qwen4-35B-A3B -plan 0-23:q2k/q3k,24-39:q3k/q3k -stats /tmp/q4.stats -o /tmp/q4-ud
//	bonsaiai-dev formats -use Qwen4-35B-A3B -ref lut8 -formats lut8 -experts /tmp/q4-ud/experts.safetensors
package lowbit

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

func Main() {
	use := flag.String("use", "Qwen4-35B-A3B", "the chat model (its pack of experts made: bonsaiai-chat prepare)")
	plan := flag.String("plan", "0-23:q2k/q3k,24-39:q3k/q3k", "the layers' formats: FIRST-LAST:GATEUP/DOWN,… (q2k, q3k, mxfp4); those not named stay MXFP4")
	stats := flag.String("stats", "", "the importance of the experts' columns (BONSAIAI_DEV=moe.stats=FILE), none when empty")
	from := flag.String("from", "release", "release (the bf16 release in the cache) or pack (the model's pack in MXFP4)")
	out := flag.String("o", "", "the directory to write the pack into")
	reuse := flag.String("reuse", "", "packs (comma separated) whose matrices in the plan's formats are copied rather than encoded again (of the same release and statistics)")
	flag.Parse()
	if *out == "" {
		flag.Usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *use, *plan, *stats, *from, *out, *reuse); err != nil {
		fmt.Fprintln(os.Stderr, "bonsaiai-dev lowbit:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, use, planText, statsPath, from, out, reuse string) error {
	m, err := chat.Resolve(ctx, use, os.Stderr)
	if err != nil {
		return err
	}
	src := chat.RepoDir(m.Source())
	_, model, err := llm.LoadConfig(filepath.Join(src, "config.json"), "")
	if err != nil {
		return err
	}
	hm, ok := model.(llm.HostRouted)
	if !ok {
		return fmt.Errorf("%s's experts are not the host's", m.Name)
	}
	plan, err := experts.ParseLowbitPlan(planText)
	if err != nil {
		return err
	}
	var st *experts.Stats
	if statsPath != "" {
		if st, err = experts.LoadStats(statsPath); err != nil {
			return err
		}
	}
	pack := filepath.Join(chat.ExpertsDir(m.Source()), experts.PackFile)
	rec := &experts.HostRecord{Checkpoint: pack, Layers: map[int]experts.MXFP4{}, Act: hm.ExpertAct()}
	for _, l := range hm.RoutedLayers() {
		rec.Layers[l] = hm.HostExperts(l)
	}
	sh := hm.ExpertShape()
	var rows experts.ExpertRows
	switch from {
	case "release":
		r, err := qwen4.OpenReleaseExperts(src)
		if err != nil {
			return fmt.Errorf("the release (%s): %w", src, err)
		}
		defer r.Close()
		rows = r
	case "pack":
		h, err := experts.OpenHostWith(rec, sh, experts.Placement{Unwired: true})
		if err != nil {
			return err
		}
		defer h.Close()
		rows = experts.MXFP4Rows(h)
	default:
		return fmt.Errorf("-from %q: release or pack", from)
	}
	fmt.Fprintf(os.Stderr, "writing %s's experts as %s from the %s into %s\n", m.Name, plan, from, out)
	var log io.Writer = os.Stderr
	if err := experts.WriteLowbitPack(rec, sh, rows, plan, st, out, log, splitList(reuse)...); err != nil {
		return err
	}
	fi, err := os.Stat(filepath.Join(out, experts.PackFile))
	if err == nil {
		fmt.Fprintf(os.Stderr, "%s: %.2f GB\n", filepath.Join(out, experts.PackFile), float64(fi.Size())/1e9)
	}
	return err
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}
