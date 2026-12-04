package llm

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
)

// ConvertRoutedGraph writes a mixture of experts model (Routed) split at its attention
// (Options.Paged) for an NPU whose driver compiles whole graphs (GraphNPU: the Hexagon NPU), where
// its experts run on the host's CPU: the parts PlanRouted gives, out.partN.mlpackage (cut where a
// layer's experts begin and end, as Core AI's), the attention and mass programs of convertPaged,
// and the experts of every layer in MXFP4 at expertsPath (experts.WriteMXFP4File), unless a file
// is there already (the programs of one model share it) or the checkpoint holds them so
// (HostRouted: gpt-oss), all listed by out.parts.json, which it
// returns, its experts as experts.HostRecord.
//
// It is not ConvertTiers' path, which takes a mixture of experts for Core AI alone: that file is
// one the Core AI versions hash (model-recipes.yaml apple.code), which a change for another NPU
// must leave as it is (internal/llm/backends.go). On a Snapdragon X2 Plus the HTP took LFM2-8B-A1B's
// 4 experts of a layer as inputs in 2.45 ms a token (int8 weights, 16 bit activations; fp16 5.2
// ms; held in the graph, 0.92 ms for the 4 but every expert a graph), the CPU in MXFP4 0.37 ms
// (internal/qnn TestDynamicExperts, docs/design/moe.md).
func ConvertRoutedGraph(a *Arch, model Model, w Weights, out, expertsPath, targetName string, opts Options, log io.Writer) (string, error) {
	rm, ok := model.(Routed)
	if !ok {
		return "", fmt.Errorf("llm: %s has no mixture of experts layers", a.Title)
	}
	pm, ok := model.(Paged)
	if !ok || opts.Paged <= 0 {
		return "", fmt.Errorf("llm: %s's experts on the host take a model split at its attention (-paged)", a.Title)
	}
	g, ok := GraphNPUOf(opts.Backend)
	switch {
	case !ok || opts.Backend == BackendIntel:
		return "", fmt.Errorf("llm: the experts on the host are for the Hexagon NPU's programs (Core ML's, lowered), not %q", opts.Backend)
	case checkBackend(opts) != nil:
		return "", checkBackend(opts)
	case opts.Cache <= 0:
		return "", fmt.Errorf("llm: -paged needs -cache, the longest sequence")
	case opts.Seq < 1 || opts.Seq > opts.Paged:
		return "", fmt.Errorf("llm: -paged %d takes 1 to %d tokens per call, not %d", opts.Paged, opts.Paged, opts.Seq)
	case opts.Start != 0 || opts.Layers != 0:
		return "", fmt.Errorf("llm: -paged converts the whole model")
	}
	var target Target
	budget := int64(math.MaxInt64)
	if targetName != "none" {
		var err error
		if target, err = LookupTargetFor(opts.Backend, targetName); err != nil {
			return "", err
		}
		budget = int64(SplitMargin * float64(target.MaxBytes))
	}
	plan, err := PlanRouted(model, opts, budget)
	if err != nil {
		return "", err
	}
	base := strings.TrimSuffix(out, ".mlpackage")
	man := Manifest{Model: a.Title, Source: w.Source(), Format: opts.Format, Seq: opts.Seq, Cache: opts.Cache, Target: target.Name, MaxBytes: target.MaxBytes, Paged: opts.Paged}
	for i, p := range plan {
		path := fmt.Sprintf("%s.part%d.mlpackage", base, i+1)
		o := opts
		o.Start, o.Layers = p.Start, p.Layers
		rec, err := convertPart(a, model, w, path, o, log)
		if err != nil {
			return "", err
		}
		if target.MaxBytes > 0 && rec.WeightBytes >= target.MaxBytes {
			return "", fmt.Errorf("%s: weights of %.3f GiB are over the %s limit of %.3f GiB", path, float64(rec.WeightBytes)/(1<<30), target.Name, float64(target.MaxBytes)/(1<<30))
		}
		man.Parts = append(man.Parts, rec)
	}
	form := "grouped"
	apath := base + ".attn.mlpackage"
	desc := fmt.Sprintf("%s attention over a chunk of %d cached tokens, %d per call, %s (bonsaiai-dev convert)", a.Title, opts.Paged, opts.Seq, form)
	ins, outs, err := paged.Write(apath, pm.PagedShape(), form, opts.Seq, opts.Paged, desc)
	if err != nil {
		return "", err
	}
	man.Attention = &PartRecord{Path: apath, Inputs: records(ins...), Output: records(outs[0])[0], State: records(outs[1:]...)}
	man.AttnVersion, man.AttnOutScale = paged.Version, pm.PagedShape().OutScale
	if man.Mass, err = writeMass(base, ".mlpackage", pm.PagedShape(), form, opts.Seq, opts.Paged, a.Title); err != nil {
		return "", err
	}
	rec, err := hostExperts(rm, w, expertsPath, a.Title, log)
	if err != nil {
		return "", err
	}
	expertsPath = rec.Checkpoint
	man.Experts = &ExpertsRecord{Layers: rm.RoutedLayers(), Shape: rm.ExpertShape(), Routing: rm.Routing(), Host: rec}
	if err := WriteManifest(base+".parts.json", &man); err != nil {
		return "", err
	}
	if HasSinks(&man) {
		if err := writeSinkSmaller(base, &man, pm.PagedShape(), opts, g.ShortestChunk); err != nil {
			return "", err
		}
	}
	fmt.Fprintf(log, "%s: %d parts for %s, cut at the experts of layers %v (run on the CPU from %s) and at the attention of layers %v, which the host runs over its cache of up to %d tokens in chunks of %d\n",
		filepath.Base(base+".parts.json"), len(plan), g.Name, rm.RoutedLayers(), filepath.Base(expertsPath), pm.PagedLayers(), opts.Cache, opts.Paged)
	return base + ".parts.json", nil
}

// hostExperts writes every routed layer's experts in MXFP4 at path unless the file is there
// (safetensors.Write renames it into place whole), and returns the host's record of them; a
// model whose experts run from its checkpoint as it is (HostRouted) has them read from there.
func hostExperts(rm Routed, w Weights, path, title string, log io.Writer) (*experts.HostRecord, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	layers := rm.RoutedLayers()
	if hm, ok := rm.(HostRouted); ok {
		// the checkpoint's own MXFP4 (gpt-oss's; Qwen3.6's derived checkpoint), as Core AI's
		// conversion names them: nothing written
		cp, ok := w.(CheckpointPath)
		if !ok {
			return nil, fmt.Errorf("llm: %s's experts run from the checkpoint, and %s is not a file", title, w.Source())
		}
		if abs, err = filepath.Abs(cp.Path()); err != nil {
			return nil, err
		}
		rec := &experts.HostRecord{Checkpoint: abs, Layers: map[int]experts.MXFP4{}, Act: hm.ExpertAct()}
		for _, l := range layers {
			rec.Layers[l] = hm.HostExperts(l)
		}
		return rec, nil
	}
	rec := &experts.HostRecord{Checkpoint: abs, Layers: map[int]experts.MXFP4{}, Act: experts.Act{Kind: experts.ActSiLU}}
	if _, err := os.Stat(abs); err == nil {
		for _, l := range layers {
			rec.Layers[l] = experts.MXFP4Names(l, rm.ExpertNames(l).Bias != "")
		}
		return rec, nil
	}
	start := time.Now()
	stop := console.Spin(log, filepath.Base(abs))
	rec.Layers, err = experts.WriteMXFP4File(abs, rm.ExpertShape(), layers, rm.ExpertNames, func(name string) ([]float32, error) {
		v, _, err := w.Get(name)
		return v, err
	})
	stop()
	if err != nil {
		io.WriteString(log, "\n")
		return nil, err
	}
	sh := rm.ExpertShape()
	fmt.Fprintf(log, ": %s's experts of %d layers in MXFP4 for the CPU, %.2f GiB, %.0fs\n", title, len(layers), float64(len(layers)*sh.Experts*3*sh.Hidden*sh.Inter)*17/32/(1<<30), time.Since(start).Seconds())
	return rec, nil
}

// SinkSmallerExt ends the name of the file beside a manifest (base.parts.json: base.sinks.json)
// that lists the attention programs over shorter chunks for a model whose heads have sinks
// (gpt-oss), which take the sinks inside (paged.BuildSingleSink): the session adds a sink to the
// softmax with each chunk's maximum and sum of exps (paged.Merge.AddSink), which the form of the
// Hexagon NPU's shorter chunks (paged.Single, Manifest.Smaller) does not give. Over chunks of 8192 alone, gpt-oss-20b's full
// attention took 12 × 1.6-2.0 ms a token on a Snapdragon X2 Plus. Beside the manifest, not in it:
// the manifest's fields are in what the Core AI versions hash (model-recipes.yaml apple.code).
const SinkSmallerExt = ".sinks.json"

// HasSinks reports whether the parts of man output attention sinks (attn_sink_N: gpt-oss).
func HasSinks(man *Manifest) bool {
	for _, p := range man.Parts {
		for _, f := range append([]FeatureRecord{p.Output}, p.State...) {
			if strings.HasPrefix(f.Name, "attn_sink_") {
				return true
			}
		}
	}
	return false
}

type sinkSmaller struct {
	Smaller []PartRecord `json:"smaller"`
}

// writeSinkSmaller writes the attention programs over chunks of shortest, twice as many... for a
// model with sinks and lists them in base.sinks.json, their paths relative to it. A program of
// several tokens a call (a prompt's) takes chunks up to the manifest's, each for a sequence its
// chunk holds whole with the heads' sinks inside (base.attnN-sinksingleV.mlpackage,
// paged.BuildSingleSink): on a Snapdragon X2 Plus gpt-oss-20b's 128 rows over 2048 keys took
// 3.9 ms against the grouped form's 50.6, over 8192 22.4 against 112.6. One of a token a call
// takes chunks below the manifest's in the grouped form (base.attnN-sinks.mlpackage), with m and
// l for the session's sinks: there the sink as a key of its own copies the keys every call (2048
// keys 1.29 ms against 0.67).
func writeSinkSmaller(base string, man *Manifest, sh paged.Shape, opts Options, shortest int) error {
	var recs []PartRecord
	for c := shortest; shortest > 0 && c <= opts.Paged; c *= 2 {
		if c < opts.Seq || opts.Paged%c != 0 || opts.Seq == 1 && c == opts.Paged {
			continue
		}
		var rec *PartRecord
		if opts.Seq > 1 {
			path := fmt.Sprintf("%s.attn%d-sinksingle%d.mlpackage", base, c, paged.SingleSinkVersion)
			desc := fmt.Sprintf("%s attention over a chunk of %d cached tokens that holds the whole sequence, %d per call, the heads' sinks inside (bonsaiai-dev convert)", man.Model, c, opts.Seq)
			ins, outs, err := paged.WriteSingleSink(path, sh, opts.Seq, c, desc)
			if err != nil {
				return err
			}
			rec = &PartRecord{Path: path, Inputs: records(ins...), Output: records(outs[0])[0], State: records(outs[1:]...)}
		} else {
			var err error
			if rec, err = writeAttention(fmt.Sprintf("%s.attn%d-sinks", base, c), "", sh, "grouped", opts.Seq, c, man.Model); err != nil {
				return err
			}
		}
		rec.Path = filepath.Base(rec.Path)
		recs = append(recs, *rec)
	}
	b, err := json.MarshalIndent(sinkSmaller{Smaller: recs}, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(base+SinkSmallerExt, b, 0o644)
}

// ReadSinkSmaller reads the attention programs over shorter chunks of a model with sinks
// (SinkSmallerExt) beside its attention program at attnPath (base.attn.mlpackage), their paths
// made whole; none when the file is not there.
func ReadSinkSmaller(attnPath string) ([]PartRecord, error) {
	base := strings.TrimSuffix(strings.TrimSuffix(attnPath, filepath.Ext(attnPath)), ".attn")
	b, err := os.ReadFile(base + SinkSmallerExt)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var s sinkSmaller
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("llm: %s: %w", base+SinkSmallerExt, err)
	}
	for i := range s.Smaller {
		s.Smaller[i].Path = filepath.Join(filepath.Dir(base), s.Smaller[i].Path)
	}
	return s.Smaller, nil
}
