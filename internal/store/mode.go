package store

import "context"

// How a context reaches the sources, set by the ai package (Plan.Run, Runtime): a model is
// prepared from the sources (bonsaiai models prepare), then runs from this machine alone. These
// live here, not in internal/llm, so that the clients of bonsaiaid, which link the store but not the
// engine, set them for the engine they ask.

type (
	offlineKey      struct{}
	fetchOnlyKey    struct{}
	noCheckpointKey struct{}
	inputsAheadKey  struct{}
	exportSeenKey   struct{}
)

// WithExportSeen is ctx in which each export a preparing looks for (here, else in the sources:
// llm.FetchExport, chat's converted) is told to fn: ai.Plan.Run learns from them the parts of a
// model whose role tells none ahead (airole.Role.Parts), once its download ahead has looked
// (2026-12-01).
func WithExportSeen(ctx context.Context, fn func(export string)) context.Context {
	return context.WithValue(ctx, exportSeenKey{}, fn)
}

// ExportSeen tells ctx's WithExportSeen of export, if any.
func ExportSeen(ctx context.Context, export string) {
	if fn, ok := ctx.Value(exportSeenKey{}).(func(string)); ok {
		fn(export)
	}
}

// WithInputsAhead is a ctx of WithFetchOnly in which what a conversion would read (a checkpoint)
// is downloaded, though nothing is converted: ai.Plan.Run's download of a model ahead, on a
// machine that converts, while another compiles, so that its build after finds them here (the
// download of DA3-BASE stood at 0 of 500 MB through FLUX.2 klein's compile and its checkpoint
// came only at its build, 2026-11-30). Not with NoCheckpoint.
func WithInputsAhead(ctx context.Context) context.Context {
	return context.WithValue(ctx, inputsAheadKey{}, true)
}

// InputsAhead reports whether ctx downloads what a conversion would read (WithInputsAhead).
func InputsAhead(ctx context.Context) bool {
	b, _ := ctx.Value(inputsAheadKey{}).(bool)
	return b && !NoCheckpoint(ctx)
}

// WithOffline is ctx in which no source is reached: neither the sources of the environment nor
// Hugging Face, only this machine's cache and the folders installed with the application
// (SetBundles). A run of a prepared model goes on in it: what it reads is here, and anything
// else is not found rather than downloaded (docs/cache-sharing.md, "Prepare, then run").
func WithOffline(ctx context.Context) context.Context {
	return context.WithValue(ctx, offlineKey{}, true)
}

// Offline reports whether ctx reaches no source (WithOffline).
func Offline(ctx context.Context) bool { b, _ := ctx.Value(offlineKey{}).(bool); return b }

// WithFetchOnly is ctx in which nothing is converted: what is neither here nor in the sources is
// not made (llm.MayConvert says so), while the files a conversion would read are still fetched
// unless NoCheckpoint (bonsaiai-dev models fetch; a prepare on a machine that writes back to no
// source).
func WithFetchOnly(ctx context.Context) context.Context {
	return context.WithValue(ctx, fetchOnlyKey{}, true)
}

// FetchOnly reports whether ctx converts nothing (WithFetchOnly).
func FetchOnly(ctx context.Context) bool { b, _ := ctx.Value(fetchOnlyKey{}).(bool); return b }

// WithNoCheckpoint is ctx in which no checkpoint is downloaded: what would be converted from one
// is listed as not in the sources instead, and a checkpoint a run would read beside its
// conversions is not taken in its place (bonsaiai-dev models fetch --no-checkpoint, a prepare).
func WithNoCheckpoint(ctx context.Context) context.Context {
	return context.WithValue(ctx, noCheckpointKey{}, true)
}

// NoCheckpoint reports whether ctx downloads no checkpoint (WithNoCheckpoint).
func NoCheckpoint(ctx context.Context) bool { b, _ := ctx.Value(noCheckpointKey{}).(bool); return b }

// Builder reports whether this machine converts what the sources lack: a source is written back
// to (?writeback=true), so what it makes goes there for the others. Elsewhere a model is
// prepared from the sources alone and run without them.
func Builder() bool { return len(Writebacks()) > 0 }

// reachable reports whether s may be read in ctx: in an offline one, only a folder installed
// with the application (SetBundles) is.
func reachable(ctx context.Context, s Source) bool {
	if !Offline(ctx) {
		return true
	}
	d, ok := s.Store.(Dir)
	return ok && d.InPlace
}

// HuggingFaceAt reports whether Hugging Face is read after the sources in ctx: not in an offline
// one (WithOffline).
func HuggingFaceAt(ctx context.Context) bool { return HuggingFace() && !Offline(ctx) }
