package chatcli

import (
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"

	"github.com/ebitengine/oto/v3"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/flow"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// SpeakFlags say the answers aloud: a speech model (speech.Speak: Supertonic 3, LFM3-Audio-2B-TTS)
// speaks each answer once it is written, sentence by sentence, its Markdown left out
// (speech.SpokenText), in the language its letters are of (speech.GuessLanguage); a chat model
// that speaks in its own voice (text.Chatter.Speaks: LFM3-Audio-2B, LFM3-Omni-2B on AMD's NPU)
// says it itself while it writes it, when --speech names no speech model.
type SpeakFlags struct {
	Speak    bool   `group:"Speech" help:"Say each answer through the speakers once it is written (Ctrl-C stops it)."`
	SpeakOut string `group:"Speech" type:"path" placeholder:"FILE" help:"Write the answer's speech to FILE, in the format of its extension (.wav, .mp3, .flac, .ogg, .aac, .m4a; in a conversation, each answer's in turn)."`
	Speech   string `group:"Speech" placeholder:"NAME" help:"The speech model that says the answers (--speak, --speak-out): a name, a use or a family (speech: Supertonic 3 below 16 GB, LFM3-Audio-2B-TTS from there). Default: the chat model's own voice when it has one (LFM3-Audio-2B, LFM3-Omni-2B on AMD's NPU: said while it is written), else speech."`
	Voice    string `group:"Speech" enum:"female,male" default:"female" help:"The voice: female or male."`
}

// On reports whether the answers are spoken.
func (f *SpeakFlags) On() bool { return f.Speak || f.SpeakOut != "" }

// Voice is a speech model loaded, what says the answers; or, own, the chat model's own voice
// (no speech model: Play and Done take its speech).
type Voice struct {
	flags  *SpeakFlags
	own    bool
	rt     *ai.Runtime
	sp     *speech.Speaker
	player *player // nil until the first answer played (--speak)
}

// OpenVoice loads the speech model of the flags, from the store of lf (nil when the answers are
// not spoken); with speaks (the chat model speaks in its own voice) and no --speech, none: the
// model's own voice. The caller closes it.
func OpenVoice(ctx context.Context, lf *LoadFlags, f *SpeakFlags, speaks bool) (*Voice, error) {
	if !f.On() {
		return nil, nil
	}
	if speaks && f.Speech == "" {
		console.Notef("[the answers are said in the model's own voice]\n")
		return &Voice{flags: f, own: true}, nil
	}
	st, _, err := lf.Prepare(ctx)
	if err != nil {
		return nil, err
	}
	name := cmp.Or(f.Speech, "speech")
	u := speech.Speak(name)
	app := ai.NewApp(Name, u)
	app.Store = st
	rt, err := OpenAfter(ctx, app, nil, nil, Options(lf, nil, "speech")...)
	if err != nil {
		return nil, fmt.Errorf("the speech model %s: %w", name, err)
	}
	sp, err := u.Get(ctx, rt)
	if err != nil {
		rt.Close()
		return nil, fmt.Errorf("the speech model %s: %w", name, err)
	}
	console.Notef("[the answers are said by %s]\n", sp.Model())
	return &Voice{flags: f, rt: rt, sp: sp}, nil
}

// Close unloads the speech model (nothing for nil).
func (v *Voice) Close() {
	if v == nil {
		return
	}
	if v.player != nil {
		v.player.close()
	}
	if v.rt != nil {
		v.rt.Close()
	}
}

// OwnRate is the rate of a chat model's own speech (LFM3-Audio's and LFM3-Omni's codec: 24 kHz).
const OwnRate = 24000

// Own reports whether the answers are said in the chat model's own voice (text.ChatOptions.Speak):
// its speech goes to Play as it comes, and the whole to Done.
func (v *Voice) Own() bool { return v != nil && v.own }

// Play plays the chat model's own speech as it comes (--speak), at rate samples a second.
func (v *Voice) Play(pcm []float32, rate int) error {
	if !v.flags.Speak || len(pcm) == 0 {
		return nil
	}
	if v.player == nil {
		p, err := newPlayer(rate)
		if err != nil {
			return fmt.Errorf("no sound output (%w): --speak-out FILE writes the speech", err)
		}
		v.player = p
	}
	v.player.write(pcm)
	return nil
}

// Done waits for the chat model's own speech to be played (ctx ends it: Ctrl-C) and writes it
// whole (--speak-out).
func (v *Voice) Done(ctx context.Context, all []float32, rate int) error {
	if v.player != nil {
		v.player.drain(ctx)
	}
	if v.flags.SpeakOut != "" && len(all) > 0 {
		return writeSpeech(v.flags.SpeakOut, all, rate)
	}
	return nil
}

// Say speaks an answer: played as each sentence is made (--speak), written whole (--speak-out).
// ctx ends it (Ctrl-C): what was made is still written.
func (v *Voice) Say(ctx context.Context, answer string) error {
	parts := flow.SplitSentences(speech.SpokenText(answer))
	o := speech.SpeakOptions{Voice: v.flags.Voice, Language: speech.GuessLanguage(answer)}
	var all []float32
	rate := v.sp.Rate()
	if v.flags.Speak && v.player == nil {
		p, err := newPlayer(rate)
		if err != nil {
			return fmt.Errorf("no sound output (%w): --speak-out FILE writes the speech", err)
		}
		v.player = p
	}
	var err error
	for _, t := range parts {
		if t = strings.TrimSpace(t); t == "" {
			continue
		}
		var a speech.Audio
		if a, err = v.sp.Speak(ctx, t, o); err != nil {
			break
		}
		o.Seed = a.Stats.Seed // one voice for the whole answer
		rate = a.Rate
		all = append(all, a.Samples...)
		if v.player != nil {
			v.player.write(a.Samples)
		}
	}
	if v.player != nil {
		v.player.drain(ctx)
	}
	if v.flags.SpeakOut != "" && len(all) > 0 {
		if werr := writeSpeech(v.flags.SpeakOut, all, rate); werr != nil && err == nil {
			err = werr
		}
	}
	if errors.Is(err, context.Canceled) {
		return nil // stopped
	}
	return err
}

// writeSpeech writes mono samples to path in the format of its extension.
func writeSpeech(path string, x []float32, rate int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := audiofile.Write(f, audiofile.FormatOfPath(path), audiofile.Audio{Samples: x, Rate: rate, Channels: 1}); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	console.Notef("[the speech: %s, %.1f seconds]\n", path, float64(len(x))/float64(rate))
	return nil
}

// player plays mono speech through the default sound output as it is made (oto): the samples go
// into a buffer the player reads.
type player struct {
	mu    sync.Mutex
	buf   []byte
	p     *oto.Player
	empty chan struct{} // signalled when the buffer runs out
}

var otoOnce struct {
	once sync.Once
	ctx  *oto.Context
	rate int
	err  error
}

func newPlayer(rate int) (*player, error) {
	otoOnce.once.Do(func() {
		var ready chan struct{}
		otoOnce.ctx, ready, otoOnce.err = oto.NewContext(&oto.NewContextOptions{SampleRate: rate, ChannelCount: 1, Format: oto.FormatSignedInt16LE})
		otoOnce.rate = rate
		if otoOnce.err == nil {
			<-ready
		}
	})
	if otoOnce.err != nil {
		return nil, otoOnce.err
	}
	if otoOnce.rate != rate {
		return nil, fmt.Errorf("the sound output is open at %d Hz, the speech is %d Hz", otoOnce.rate, rate)
	}
	pl := &player{empty: make(chan struct{}, 1)}
	pl.p = otoOnce.ctx.NewPlayer(pl)
	return pl, nil
}

func (p *player) write(x []float32) {
	b := make([]byte, 2*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(math.Round(math.Max(-1, math.Min(1, float64(v)))*32767))))
	}
	p.mu.Lock()
	p.buf = append(p.buf, b...)
	p.mu.Unlock()
	p.p.Play()
}

// Read gives the player what is buffered: nothing while the next sentence is made (oto reads
// again a moment later).
func (p *player) Read(b []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.buf) == 0 {
		select {
		case p.empty <- struct{}{}:
		default:
		}
		return 0, nil
	}
	n := copy(b, p.buf)
	p.buf = p.buf[n:]
	return n, nil
}

// drain waits until what was written has been played, or ctx ends (what is left is dropped).
func (p *player) drain(ctx context.Context) {
	for {
		p.mu.Lock()
		left := len(p.buf)
		p.mu.Unlock()
		if left == 0 {
			// what oto holds of it: its own buffer plays out
			for p.p.BufferedSize() > 0 && ctx.Err() == nil {
				select {
				case <-p.empty:
				case <-ctx.Done():
				}
			}
			break
		}
		select {
		case <-p.empty:
		case <-ctx.Done():
		}
		if ctx.Err() != nil {
			break
		}
	}
	if ctx.Err() != nil {
		p.mu.Lock()
		p.buf = nil
		p.mu.Unlock()
		p.p.Pause()
	}
}

func (p *player) close() {
	p.p.Pause()
	p.p.Close()
}
