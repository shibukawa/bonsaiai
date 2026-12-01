package ai

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/daemon"
	"github.com/shibukawa/bonsaiai/internal/envfile"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// Prepare, then run (docs/cache-sharing.md): a model is made ready from the sources once (Plan.Run,
// "models prepare"), and its runs need no network after, neither the sources nor Hugging Face.
// A builder, a machine with a source written back to (?writeback=true, store.Builder), still
// converts what the sources lack and puts it there, as before.

// prepareContext is the context Plan.Run prepares in: on a machine that is no builder, what the
// sources hold is taken and nothing is converted, nor a checkpoint downloaded.
func prepareContext(ctx context.Context) context.Context {
	if shared.Builder() {
		return ctx
	}
	return shared.WithFetchOnly(shared.WithNoCheckpoint(ctx))
}

// RunContext is the context a prepared model is loaded and run in: on a machine that is no
// builder, no source is reached and nothing converted; what is missing is an error. bonsaiaid
// gives it to every call of a session whose Runtime is open (its models' calls).
func RunContext(ctx context.Context) context.Context { return runContext(ctx) }

func runContext(ctx context.Context) context.Context {
	if shared.Builder() {
		return ctx
	}
	return shared.WithOffline(shared.WithFetchOnly(shared.WithNoCheckpoint(ctx)))
}

// localContext is the context a Plan of Local prepares in, on any machine: no source is reached,
// nothing converted and no checkpoint downloaded.
func localContext(ctx context.Context) context.Context {
	return shared.WithOffline(shared.WithFetchOnly(shared.WithNoCheckpoint(ctx)))
}

// NotInSourcesError is a model's file that a prepare on a machine that writes back to no source
// did not find in the sources: it converts nothing, so the model is not ready until a builder
// (bonsaiai-dev models package, or a source written back to) puts it there.
type NotInSourcesError struct {
	What string // the file or export, as the preparing said it
	Err  error
}

func (e *NotInSourcesError) Error() string {
	return fmt.Sprintf("%v; this machine converts nothing, as it writes back to no source: a builder puts it in the sources (bonsaiai-dev models package, or a source with ?writeback=true)", e.Err)
}

func (e *NotInSourcesError) Unwrap() error { return e.Err }

// Is makes a NotInSourcesError ErrNotInSources, which crosses bonsaiaid's socket (the error itself
// does not: its Err is of the engine's types).
func (e *NotInSourcesError) Is(target error) bool { return target == ErrNotInSources }

// ErrNotInSources is what a NotInSourcesError is (errors.Is), here and through bonsaiaid.
var ErrNotInSources = errors.New("ai: not in the sources, and this machine converts nothing")

// bonsaiaidSourcesHint is err with what to do when bonsaiaid is no builder while this process would be:
// a source written back to set only in the shell (~/.zprofile), which launchd and systemd do
// not read. bonsaiaid's settings are its own (docs/design/bonsaiaid.md, Settings), so the way is to
// give it the source, not to send this one.
func bonsaiaidSourcesHint(err error, c *daemon.Client) error {
	if err == nil || c == nil || !errors.Is(err, ErrNotInSources) {
		return err
	}
	if len(daemon.Writebacks(c.Server.Settings)) > 0 {
		return err
	}
	here := daemon.Writebacks(daemon.LocalSettings())
	if len(here) == 0 {
		return err
	}
	files := c.Server.Files
	if len(files) == 0 {
		files = []string{envfile.UserFile()}
	}
	return fmt.Errorf("%w\nbonsaiaid prepares the models, and it writes back to no source; %s with ?writeback=true is set here, not in bonsaiaid (it reads %s, not the shell's profile): bonsaiai config add model-source URL gives it the source (the WebDAV password: bonsaiai config set webdav-password), and \"models env\" shows the settings of both",
		err, strings.Join(here, ", "), strings.Join(files, ", "))
}

// notFetched is the error of internal/llm's MayConvert in a context that converts nothing,
// matched by its method set: the ai package does not link the engine.
type notFetched interface {
	error
	NotFetched() string
}

// NotHereError is a model's file that a Plan of Local did not find on this machine (the sources
// are not asked there).
type NotHereError struct {
	What string // the file or export
	err  error  // as the preparing said it (not sent to bonsaiaid's clients)
}

func (e *NotHereError) Error() string { return filepath.Base(e.What) + " is not here" }

func (e *NotHereError) Unwrap() error { return e.err }

// notHere is err, or a NotHereError when it says a file was not found (in a context that reaches
// no source: here).
func notHere(err error) error {
	var nf notFetched
	if errors.As(err, &nf) {
		return &NotHereError{What: nf.NotFetched(), err: err}
	}
	return err
}

// notInSources is err, or a NotInSourcesError when it says a file is in no source.
func notInSources(err error) error {
	var nf notFetched
	if errors.As(err, &nf) {
		return &NotInSourcesError{What: nf.NotFetched(), Err: err}
	}
	return err
}
