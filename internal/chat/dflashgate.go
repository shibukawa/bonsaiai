package chat

import (
	"strconv"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
)

// dflashLookupMatch is the prompt's lookup match, in tokens, from which its drafts are taken over
// the block drafter's: a copy of what the prompt has (Lottolabs' runtime takes the lookup's from 3
// tokens; on LFM3-1.7B, a Japanese answer 63.4 tokens/s with the lookup, 51.9 with the drafter).
const dflashLookupMatch = 3

// dflashGateContext is the context, in rows, the drafter's blocks must have read for the gate to
// weigh their checks: before, a drafter whose context starts with the answer (Gemma 4 E2B's,
// dflash.prompt) guesses from a few rows only, and a story's first checks held it back for 64
// chances (35.0 tokens/s against 40.7 without the gate).
const dflashGateContext = 32

// The gate's constants: the checks of the drafter's drafts a trial sees before it judges (8 held
// Gemma 4 E2B's drafter back on an English answer it paid on: 37.8 tokens/s against 50.1, a check
// advancing 0 to 7 tokens), the share of the lookup's speed under which the drafter is held back
// (where it loses clearly: a pause on a text it pays on costs more than a trial on one it does
// not), the drafting chances it then leaves to the lookup, and the weight of the latest check in
// its means.
const (
	dflashWarm     = 16
	dflashMargin   = 0.9
	dflashPause    = 64
	dflashPauseMax = 512
	dflashAlpha    = 1.0 / 16
)

// dflashCatchUp is the most rows of the context the drafter reads before a block: the last of
// those pending (BONSAIAI_DEV=dflash.catchup=N). A call reads 8 rows: a prompt of 2020 tokens read
// whole took Gemma 4 E2B's drafter 322 calls before its first block.
func dflashCatchUp() int {
	if v, err := strconv.Atoi(devenv.Value("dflash.catchup")); err == nil && v > 0 {
		return v
	}
	return 128
}

// dflashGate holds the block drafter back where its drafts do not pay against the prompt's lookup,
// which costs nothing to guess: a check of the drafter's drafts costs the check and the drafter,
// one of the lookup's the check alone (on Core AI a check of 8 rows costs about a step of 1:
// LFM3-1.7B 22.5 against 22.0 ms, Gemma 4 E2B 33.8 against 32.0). At each of the drafter's chances
// the lookup's drafts are known too, and after the check how far they would have gone. The means of
// the tokens each advanced and of the drafter's share of the time decide, after dflashWarm checks:
// the drafter goes on while adv / (check + drafter) beats dflashMargin of look / check. Below, the
// next chances take the lookup alone, then the drafter is tried again, a trial of dflashWarm checks
// judged on its own (a story's first lines, hard to guess, held Gemma 4 E2B's drafter back for the
// rest of the answer while later trials carried their means: 33.5 tokens/s against 40.7 without the
// gate), and only once its context has dflashGateContext rows: dflashPause chances, twice as many
// after each trial that fails up to dflashPauseMax, dflashPause again after one that passes. A
// request (Engine.Generate) starts it anew. LFM3-1.7B on a Japanese answer: the drafter 1.55 tokens
// a check at 28.8 ms, the lookup 1.44 at 22.7.
type dflashGate struct {
	adv, look, need float64 // the means: tokens a check of the drafter's advanced, of the lookup's would have, and 1 + the drafter's time over the check's
	seen            bool    // whether the means have a check
	n               int     // checks since the gate last judged against the drafter (its means go on)
	pause           int     // drafting chances left to the lookup
	next            int     // the pause after the next trial that fails
	off             bool    // BONSAIAI_DEV=dflash.gate=0: the drafter's drafts every time
}

func newDFlashGate() *dflashGate {
	return &dflashGate{next: dflashPause, off: devenv.IsOff("dflash.gate")}
}

// allow reports whether this drafting chance may take the drafter's drafts.
func (g *dflashGate) allow() bool {
	if g.off || g.pause == 0 {
		return true
	}
	g.pause--
	return false
}

// checked takes a check of the drafter's drafts: it advanced adv tokens (the drafts kept and the
// one picked after them), the lookup's drafts at that chance would have advanced look, the
// drafter took draft and the check took check.
func (g *dflashGate) checked(adv, look int, draft, check time.Duration) {
	if check <= 0 {
		return
	}
	need := 1 + draft.Seconds()/check.Seconds()
	if !g.seen {
		g.adv, g.look, g.need, g.seen = float64(adv), float64(look), need, true
	} else {
		g.adv += dflashAlpha * (float64(adv) - g.adv)
		g.look += dflashAlpha * (float64(look) - g.look)
		g.need += dflashAlpha * (need - g.need)
	}
	g.n++
	switch {
	case g.n < dflashWarm:
	case g.adv < dflashMargin*g.look*g.need:
		// held back; the next trial is judged on its own checks
		g.pause, g.n, g.seen = max(g.next, dflashPause), 0, false
		g.next = min(2*g.pause, dflashPauseMax)
	case g.n == dflashWarm:
		g.next = dflashPause // a trial that passes
	}
}
