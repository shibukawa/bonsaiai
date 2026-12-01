package syncx

import (
	"context"
	"fmt"
	"io"
	"sync"
	"time"
)

// Turn is a lock that knows who holds it: what one request at a time does (bonsaiaid's loads and
// runs of every client), with the next told who it waits for rather than waiting without a word.
// The zero Turn is unlocked.
type Turn struct {
	once sync.Once
	sem  chan struct{}

	mu     sync.Mutex
	holder Holder
}

// Holder is who holds a Turn and what for.
type Holder struct {
	Who   string    // the client: "bonsaiai-image (pid 92875)"
	What  string    // what it does: "preparing anima-turbo"
	Since time.Time // when it took the turn
}

// String says h as a waiter is told it: "bonsaiai-image (pid 92875) has been preparing anima-turbo
// for 35m12s".
func (h Holder) String() string {
	who := h.Who
	if who == "" {
		who = "another client"
	}
	what := h.What
	if what == "" {
		what = "busy"
	}
	return fmt.Sprintf("%s has been %s for %s", who, what, time.Since(h.Since).Round(time.Second))
}

func (t *Turn) init() { t.once.Do(func() { t.sem = make(chan struct{}, 1) }) }

// Lock takes the turn for who doing what, waiting until it is free or ctx ends (its error then).
// When it has to wait, wait (nil: none) is told once who holds it (waiting(Holder)), and again
// when another takes it first. It returns the function that lets it go.
func (t *Turn) Lock(ctx context.Context, who, what string, waiting func(Holder)) (func(), error) {
	t.init()
	select {
	case t.sem <- struct{}{}:
		return t.took(who, what), nil
	default:
	}
	var told Holder
	tell := func() {
		if h, ok := t.Holder(); ok && waiting != nil && h != told {
			told = h
			waiting(h)
		}
	}
	tell()
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case t.sem <- struct{}{}:
			return t.took(who, what), nil
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-tick.C:
			tell()
		}
	}
}

func (t *Turn) took(who, what string) func() {
	t.mu.Lock()
	t.holder = Holder{Who: who, What: what, Since: time.Now()}
	t.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			t.mu.Lock()
			t.holder = Holder{}
			t.mu.Unlock()
			<-t.sem
		})
	}
}

// Holder is who holds the turn now; false when no one does.
func (t *Turn) Holder() (Holder, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.holder, !t.holder.Since.IsZero()
}

// Tell is a waiting function of Lock that writes "waiting for NAME: HOLDER" on w (nil: none).
func Tell(w io.Writer, name string) func(Holder) {
	if w == nil {
		return nil
	}
	return func(h Holder) { fmt.Fprintf(w, "waiting for %s: %s\n", name, h) }
}
