package syncx

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSyncMap(t *testing.T) {
	var m SyncMap[string, int]
	if _, ok := m.Load("a"); ok {
		t.Fatal("unexpected key")
	}
	m.Store("a", 42)
	if v, ok := m.Load("a"); !ok || v != 42 {
		t.Fatalf("got %v, %v", v, ok)
	}
	if v, loaded := m.LoadOrStore("a", 99); !loaded || v != 42 {
		t.Fatalf("got %v, %v", v, loaded)
	}
	if v, loaded := m.LoadAndDelete("a"); !loaded || v != 42 {
		t.Fatalf("got %v, %v", v, loaded)
	}
	if _, ok := m.Load("a"); ok {
		t.Fatal("expected deleted")
	}
}

func TestPool(t *testing.T) {
	var p Pool[[]byte]
	if p.Get() != nil {
		t.Fatal("expected nil when New is nil")
	}
	s := make([]byte, 16)
	p.Put(&s)
	got := p.Get()
	if got == nil || len(*got) != 16 {
		t.Fatalf("unexpected pooled slice: %v", got)
	}

	p2 := Pool[int]{New: func() *int { v := 7; return &v }}
	if v := p2.Get(); v == nil || *v != 7 {
		t.Fatalf("unexpected New value: %v", v)
	}
}

func TestForEach(t *testing.T) {
	var sum atomic.Int64
	items := []int{1, 2, 3, 4, 5, 6}
	if err := ForEach(context.Background(), 2, items, func(_ context.Context, v int) error {
		sum.Add(int64(v))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if sum.Load() != 21 {
		t.Fatalf("sum = %d, want 21", sum.Load())
	}

	wantErr := errors.New("boom")
	var ran atomic.Int64
	err := ForEachAll(context.Background(), 2, items, func(_ context.Context, v int) error {
		ran.Add(1)
		if v == 3 {
			return wantErr
		}
		return nil
	})
	if !errors.Is(err, wantErr) || ran.Load() != int64(len(items)) {
		t.Fatalf("err=%v ran=%d", err, ran.Load())
	}

	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	ran.Store(0)
	if err := ForEachAll(cctx, 2, items, func(_ context.Context, _ int) error {
		ran.Add(1)
		return nil
	}); err != nil || ran.Load() != int64(len(items)) {
		t.Fatalf("canceled ForEachAll: err=%v ran=%d", err, ran.Load())
	}
}

func TestTurnTellsTheHolder(t *testing.T) {
	var turn Turn
	unlock, err := turn.Lock(context.Background(), "bonsaiai-image (pid 1)", "preparing anima-turbo", nil)
	if err != nil {
		t.Fatal(err)
	}
	if h, ok := turn.Holder(); !ok || h.Who != "bonsaiai-image (pid 1)" || h.What != "preparing anima-turbo" {
		t.Fatalf("Holder = %+v, %v", h, ok)
	}
	told := make(chan Holder, 4)
	got := make(chan error, 1)
	go func() {
		u, err := turn.Lock(context.Background(), "bonsaiai (pid 2)", "bonsaiai outdated", func(h Holder) { told <- h })
		if err == nil {
			defer u()
			if h, _ := turn.Holder(); h.Who != "bonsaiai (pid 2)" {
				err = errors.New("the waiter does not hold the turn after it")
			}
		}
		got <- err
	}()
	if h := <-told; h.Who != "bonsaiai-image (pid 1)" {
		t.Fatalf("told %+v", h)
	}
	unlock()
	unlock() // twice is once
	if err := <-got; err != nil {
		t.Fatal(err)
	}
	if _, ok := turn.Holder(); ok {
		t.Fatal("held after both let it go")
	}
}

func TestTurnCancelled(t *testing.T) {
	var turn Turn
	unlock, _ := turn.Lock(context.Background(), "a", "x", nil)
	defer unlock()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := turn.Lock(ctx, "b", "y", nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestTurnLockForTellsTheCaller(t *testing.T) {
	var turn Turn
	first := WithCaller(context.Background(), Caller{Who: "bonsaiai-audio (pid 1)"})
	unlock, err := turn.LockFor(first, "MOSS-SoundEffect-v2.0", "generating a sound effect")
	if err != nil {
		t.Fatal(err)
	}
	var log syncBuffer
	got := make(chan error, 1)
	go func() {
		u, err := turn.LockFor(WithCaller(context.Background(), Caller{Who: "bonsaiai-audio (pid 2)", Log: &log}), "MOSS-SoundEffect-v2.0", "generating a sound effect")
		if err == nil {
			u()
		}
		got <- err
	}()
	for !strings.Contains(log.String(), "\n") {
		time.Sleep(time.Millisecond)
	}
	unlock()
	if err := <-got; err != nil {
		t.Fatal(err)
	}
	want := "waiting for MOSS-SoundEffect-v2.0: bonsaiai-audio (pid 1) has been generating a sound effect for 0s\n"
	if s := log.String(); s != want {
		t.Fatalf("told %q, want %q", s, want)
	}
	// a call with no Caller (in the app's own process) waits too, telling no one
	unlock, _ = turn.LockFor(context.Background(), "x", "y")
	unlock()
}

type syncBuffer struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}
