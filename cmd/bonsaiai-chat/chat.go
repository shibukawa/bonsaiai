package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcli"
	"github.com/shibukawa/bonsaiai/internal/mediafile"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcmd"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/mem"
)

// ChatCmd is "bonsaiai-chat [chat]": the answer to the prompt given on standard output, or a
// conversation in the terminal without one.
type ChatCmd struct {
	Prompt string   `arg:"" optional:"" help:"What to ask; without it, a conversation in the terminal."`
	Model  string   `short:"m" default:"LFM3-1.7B" placeholder:"NAME|EXPORT" help:"The chat model: a name of bonsaiai-chat models, a use or a family picked for the machine's memory (chat, translate, plamo3translate) or with a tag (plamo3translate:2b, chat:16g), a Hugging Face repository OWNER/NAME, or an export's directory (AMD: of tools/amd/iron_export_lm.py)."`
	System string   `placeholder:"TEXT" help:"The system message."`
	N      int      `short:"n" placeholder:"TOKENS" help:"Most tokens of an answer (0: until the cache is full)."`
	Seed   uint64   `placeholder:"N" help:"Random seed of the sampling, the same for every answer (0: a new one for each answer, shown after it)."`
	Image  []string `type:"existingfile" placeholder:"FILE" help:"An image to send with the prompt: PNG, JPEG, GIF, or HEIC and AVIF with a hardware decoder (a model that reads images: LFM3-VL-2B, LFM3-Omni-2B)."`
	Video  []string `type:"existingfile" placeholder:"FILE" help:"A video to send with the prompt as --frames pictures spread over it: MP4 or MOV of H.264, HEVC or AV1, or WebM of AV1, with a hardware decoder (a model that reads images). Its sound is not sent: --audio FILE sends it."`
	Frames int      `default:"4" placeholder:"N" help:"The pictures of a video (--video, /video) sent."`
	Audio  []string `type:"existingfile" placeholder:"FILE" help:"A clip to send with the prompt: WAV, MP3, FLAC or Ogg Vorbis; Ogg Opus, WebM, M4A or AAC with the system's codecs (a model that reads audio: LFM3-Audio-2B, LFM3-Omni-2B)."`
	To     string   `placeholder:"LANG" help:"The language a translation model (PLaMo 3 Translate) translates into, a lowercase code: en, ja, zh-hans, ko, ja(easy)... (default: English for a text with Japanese characters, else Japanese)."`
	From   string   `placeholder:"LANG" help:"The language of the texts a translation model translates (default: the model finds it)."`
	Form   string   `enum:"polite,plain," default:"" help:"polite or plain: the style of a translation into Japanese."`
	chatcli.LoadFlags
	chatcli.ConvertFlags
	chatcli.SamplingFlags
	chatcli.EncoderFlags
	chatcli.SpeakFlags
}

// Run loads the model and answers the prompt, or talks.
func (c *ChatCmd) Run(ctx context.Context, stop context.CancelFunc) error {
	if c.Prompt == "" && (len(c.Image) > 0 || len(c.Audio) > 0 || len(c.Video) > 0) {
		return errors.New("--image, --audio and --video go with a prompt (in the terminal: /image FILE, /audio FILE, /video FILE)")
	}
	st, cat, err := c.LoadFlags.Prepare(ctx)
	if err != nil {
		return err
	}
	cm, err := chatcli.ChatModelOf(st, cat, c.Model, &c.ConvertFlags, &c.EncoderFlags)
	if err != nil {
		return err
	}
	run, err := c.start(ctx, cm, nil, nil) // a model that is not here: its sizes shown and asked about
	if err != nil {
		return err
	}
	t := &talker{cmd: c, st: st, cat: cat, maxNew: c.N, flags: c.SamplingFlags, seed: c.Seed, thinkGiven: c.Think, thinkBudget: c.ThinkBudget,
		system: c.System, tr: text.TranslateOptions{To: c.To, From: c.From, Form: c.Form}}
	t.use(run)
	defer func() { t.run.close() }() // the model at the end, which /model may have changed
	if t.voice, err = chatcli.OpenVoice(ctx, &c.LoadFlags, &c.SpeakFlags, run.c != nil && run.c.Speaks()); err != nil {
		return err
	}
	defer t.voice.Close()
	chatcli.Prepared(run.rt)
	cm.Keep(ctx)
	stop() // Ctrl-C stops an answer, not the chat
	return c.converse(t)
}

// chatRun is a chat model loaded: the model --model or /model named, its Runtime and what
// answers.
type chatRun struct {
	cm chatcli.ChatModel
	rt *ai.Runtime
	c  *text.Chatter    // nil for a translation model
	tl *text.Translator // a translation model, in place of c
}

// close unloads the model (nothing for none).
func (r *chatRun) close() {
	if r != nil && r.rt != nil {
		r.rt.Close()
	}
}

// start makes the model cm ready and loads it. before is called when it is not here, before
// it is downloaded and converted (its error ends start: OpenAfter); ready, when not nil, once
// it is ready, before it is loaded.
func (c *ChatCmd) start(ctx context.Context, cm chatcli.ChatModel, before func(*ai.Plan) error, ready func()) (*chatRun, error) {
	rt, err := chatcli.OpenAfter(ctx, cm.App(), before, ready, chatcli.Options(&c.LoadFlags, &c.ConvertFlags, "chat")...)
	if err != nil {
		return nil, err
	}
	r := &chatRun{cm: cm, rt: rt}
	if cm.Translate != nil {
		r.tl, err = cm.Translate.Get(ctx, rt)
	} else {
		r.c, err = cm.Chat.Get(ctx, rt)
	}
	if err != nil {
		rt.Close()
		return nil, err
	}
	return r, nil
}

// flagsFor are the flags the model /model names runs with: the command line's, without the
// files made by hand for the model it named (--package, --config, --weights, --tokenizer,
// --codes, --format-for and the encoders), which are that model's alone. Named as on the
// command line, the model takes them all again.
func (c *ChatCmd) flagsFor(name string) (*chatcli.ConvertFlags, *chatcli.EncoderFlags) {
	if strings.EqualFold(strings.TrimSpace(name), strings.TrimSpace(c.Model)) {
		return &c.ConvertFlags, &c.EncoderFlags
	}
	cf := c.ConvertFlags
	cf.Package, cf.Config, cf.Weights, cf.Tokenizer, cf.Codes, cf.FormatFor = "", "", "", "", "", ""
	return &cf, &chatcli.EncoderFlags{}
}

func (c *ChatCmd) converse(t *talker) error {
	t.reset()
	if c.Prompt == "" {
		return t.talk()
	}
	console.Running() // the times of a conversation in the terminal are not told
	msg := text.Message{Role: "user", Text: c.Prompt}
	for _, f := range c.Image {
		m, err := chatcli.MediaFile(f, false)
		if err != nil {
			return err
		}
		msg.Media = append(msg.Media, m)
	}
	for _, f := range c.Video {
		ms, what, err := chatcli.VideoFile(context.Background(), f, c.Frames)
		if err != nil {
			return err
		}
		console.Notef("[%s: %s]\n", f, what)
		msg.Media = append(msg.Media, ms...)
	}
	for _, f := range c.Audio {
		m, err := chatcli.MediaFile(f, true)
		if err != nil {
			return err
		}
		msg.Media = append(msg.Media, m)
	}
	return t.answer(msg)
}

// talker holds a conversation with a chat model, or a translation model's history.
type chatter interface {
	Reply(context.Context, []text.Message, text.ChatOptions, func(text.Delta) bool) (text.Answer, error)
	Count(context.Context, []text.Message, text.ChatOptions) (int, error)
	Context() int
	Images() bool
	Audio() bool
	Translates() bool
	Speaks() bool
	Sampling() text.Sampling
}

type talker struct {
	// cmd is the command, st and cat where its models come from: what /model loads another
	// with. run is the model loaded (nil when /model lost it), c and tl what answers of it.
	cmd *ChatCmd
	st  ai.Store
	cat *ai.Catalog
	run *chatRun
	ed  *console.Editor // the terminal's (nil with a prompt on the command line)

	c      chatter
	tl     *text.Translator // a translation model, in place of c
	system string           // the system message ("" for none)
	msgs   []text.Message
	pairs  []text.Pair // the translations so far (tl)
	// last is the message sent last and lastAt how long the conversation (msgs, or pairs) was
	// before it, for /retry; sent is false when there is none.
	last   text.Message
	lastAt int
	sent   bool

	think       bool
	thinkGiven  *bool // --think or /think, which the next model keeps (nil: each model's own)
	thinkBudget int
	maxNew      int
	flags       chatcli.SamplingFlags // the sampling flags, over the model's own (sampling)
	seed        uint64
	tr          text.TranslateOptions
	voice       *chatcli.Voice // what says the answers (--speak, --speak-out; nil for none)
}

// use makes r the model that answers (nil: none).
func (t *talker) use(r *chatRun) {
	t.run, t.c, t.tl = r, nil, nil
	if r == nil {
		return
	}
	t.tl = r.tl
	if r.c != nil {
		t.c = r.c
		t.think = r.c.Thinks() // unless its definition turns the thinking off
	}
	if t.thinkGiven != nil {
		t.think = *t.thinkGiven
	}
}

// name is the name of the model that answers: its name in the definitions, or its export's.
func (t *talker) name() string {
	if t.run == nil {
		return "no model"
	}
	return cmp.Or(t.run.cm.Export, t.run.cm.Base)
}

// at reports whether the model of the definitions named name is the one that answers.
func (t *talker) at(name string) bool {
	return t.run != nil && t.run.cm.Export == "" && strings.EqualFold(name, t.run.cm.Base)
}

// translator reports whether the model translates each text.
func (t *talker) translator() bool {
	return t.tl != nil || (t.c != nil && t.c.Translates())
}

// reset starts the conversation again, with the system message.
func (t *talker) reset() {
	t.msgs, t.pairs, t.sent = t.msgs[:0], nil, false
	if t.system != "" {
		t.msgs = append(t.msgs, text.Message{Role: "system", Text: t.system})
	}
}

// sampling is the sampling of an answer: the flags given, over the chat model's own (a
// translator's: over text.DefaultSampling).
func (t *talker) sampling() text.Sampling {
	if t.tl != nil || t.c == nil {
		return t.flags.Sampling()
	}
	return t.flags.SamplingFor(t.c)
}

// options are the options of an answer of a chat model.
func (t *talker) options() text.ChatOptions {
	maxNew := t.maxNew
	if maxNew <= 0 {
		maxNew = text.Unlimited
	}
	sm := t.sampling()
	o := text.ChatOptions{MaxTokens: maxNew, Think: &t.think, ThinkBudget: chatcli.SamplingFlags{ThinkBudget: t.thinkBudget}.Budget(),
		Sampling: &sm, Seed: t.seed}
	if t.c != nil && t.c.Translates() {
		o.Translation = &t.tr
	}
	return o
}

// answer sends a message and writes the answer: the thinking to standard error in dim, the
// answer to standard output, a line of statistics to standard error in gray. On an error the
// message is taken back.
func (t *talker) answer(msg text.Message) error {
	if t.c == nil && t.tl == nil {
		return errors.New("no model is loaded (/model NAME loads one)")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	thought, answered := false, false
	// the model's own voice: its speech played as it comes (chatcli.Voice.Own)
	own := t.voice.Own() && t.c != nil && t.tl == nil && t.c.Speaks()
	if t.voice.Own() && !own && t.tl == nil {
		console.Notef("[%s does not speak in its own voice: --speech NAME names a speech model]\n", t.name())
	}
	var playErr error
	show := func(d text.Delta) bool {
		if own && len(d.Audio) > 0 && playErr == nil {
			playErr = t.voice.Play(d.Audio, chatcli.OwnRate)
		}
		if d.Reasoning != "" {
			fmt.Fprint(os.Stderr, chatcli.Dimmed(d.Reasoning))
			thought = true
		}
		if d.Text != "" {
			if !answered && thought {
				fmt.Fprint(os.Stderr, "\n\n")
			}
			fmt.Print(d.Text)
			answered = true
		}
		return true
	}
	var st text.Stats
	var err error
	var ownAudio []float32
	ownRate := chatcli.OwnRate
	said := "" // the answer, to be spoken
	t.last, t.sent = msg, true
	if t.tl != nil {
		t.lastAt = len(t.pairs)
		o := t.tr
		o.History, o.MaxTokens, o.Sampling, o.Seed = t.pairs, t.options().MaxTokens, t.options().Sampling, t.seed
		var tr text.Translation
		tr, err = t.tl.Reply(ctx, msg.Text, o, show)
		st, said = tr.Stats, tr.Text
		if err == nil || errors.Is(err, context.Canceled) {
			t.pairs = append(t.pairs, text.Pair{Source: msg.Text, Target: tr.Text})
		}
	} else {
		t.lastAt = len(t.msgs)
		var a text.Answer
		msgs := append(t.msgs, msg)
		// the conversation keeps its latest images and clips, as many as a prompt holds
		if kept, n := text.KeepMedia(msgs, text.MaxMedia); n > 0 {
			console.Notef("[%d older images and clips are no longer shown to the model: it holds %d]\n", n, text.MaxMedia)
			msgs = kept
		}
		o := t.options()
		o.Speak = own
		a, err = t.c.Reply(ctx, msgs, o, show)
		st, said = a.Stats, a.Text
		if own && err == nil {
			ownAudio, ownRate = a.Audio, a.AudioRate
		}
		if err == nil || errors.Is(err, context.Canceled) {
			t.msgs = append(msgs, text.Message{Role: "assistant", Text: a.Text, Reasoning: a.Reasoning})
		}
	}
	stop()
	if answered || thought {
		fmt.Println()
	}
	if err != nil && !errors.Is(err, context.Canceled) {
		return err
	}
	cut := ""
	if st.ThinkCut {
		cut = fmt.Sprintf("; thinking cut at %d tokens", t.thinkBudget)
	}
	if st.ThinkLooped {
		cut = "; thinking cut going round in circles"
	}
	if st.Looped {
		cut += "; stopped repeating itself"
	}
	if st.Drafted > 0 {
		cut += fmt.Sprintf("; %d of %d drafts accepted", st.Accepted, st.Drafted)
	}
	if sm := t.sampling(); sm.Temperature > 0 && st.Seed != 0 {
		cut += fmt.Sprintf("; temperature %g, seed %d", sm.Temperature, st.Seed)
	}
	if errors.Is(err, context.Canceled) {
		cut += "; stopped"
	}
	console.Notef("[prompt %d tokens, %d new in %.1fs; %d tokens at %.1f tokens/s%s]\n",
		st.Prompt, st.Prompt-st.Reused, st.Prefill.Seconds(), st.Generated, st.TokensPerSecond(), cut)
	switch {
	case own && err == nil:
		// the model's own speech played to its end, written whole; Ctrl-C stops it
		sctx, sstop := signal.NotifyContext(context.Background(), os.Interrupt)
		serr := t.voice.Done(sctx, ownAudio, ownRate)
		sstop()
		if serr = cmp.Or(playErr, serr); serr != nil {
			return serr
		}
	case t.voice != nil && !t.voice.Own() && err == nil && strings.TrimSpace(said) != "":
		// the answer said once it is written; Ctrl-C stops the speech
		sctx, sstop := signal.NotifyContext(context.Background(), os.Interrupt)
		serr := t.voice.Say(sctx, said)
		sstop()
		if serr != nil {
			return serr
		}
	}
	if console.Profile {
		// the steps' profile is of the process that ran them: bonsaiaid's (chatcmd.Profile)
		if err := chatcmd.Profile(context.Background(), os.Stderr); err != nil {
			fmt.Fprintln(os.Stderr, "profile:", err)
		}
		if b, ok := mem.NPUWired(); ok {
			fmt.Fprintf(os.Stderr, "profile: the Neural Engine holds %.2f GiB\n", float64(b)/(1<<30))
		}
		if pm, ok := mem.ProcessMemory(); ok {
			fmt.Fprintf(os.Stderr, "profile: process footprint %.2f GiB (peak %.2f GiB, external %.2f GiB, neural_nofp %.2f GiB)\n",
				float64(pm.PhysFootprint)/(1<<30), float64(pm.PeakFootprint)/(1<<30),
				float64(pm.External)/(1<<30), float64(pm.NeuralNoFootprint)/(1<<30))
		}
	}
	return nil
}

// retry answers the message sent last again: what it added to the conversation is taken back
// first. After /model it is the same question asked of another model.
func (t *talker) retry() {
	if !t.sent {
		console.Notef("[nothing to answer again yet]\n")
		return
	}
	if what := t.unread(t.last); what != "" && (t.c != nil || t.tl != nil) {
		// after /model: the message of the model before it
		console.Notef("[the last message has %s, which %s does not read]\n", what, t.name())
		return
	}
	if t.tl != nil {
		t.pairs = t.pairs[:min(t.lastAt, len(t.pairs))]
	} else {
		t.msgs = t.msgs[:min(t.lastAt, len(t.msgs))]
	}
	if err := t.answer(t.last); err != nil {
		chatcli.PrintError(err)
	}
}

// hints says what the model at hand takes besides texts, for the notes of the start and of
// /model: the images and clips it reads, the language it translates into.
func (t *talker) hints() string {
	h := ""
	if t.c != nil && t.c.Images() {
		h += "/image FILE [text] sends an image, /video FILE [text] pictures of a video, "
	}
	if t.c != nil && t.c.Audio() {
		h += "/audio FILE [text] sends a clip, "
	}
	if t.translator() {
		to := cmp.Or(t.tr.To, "English for Japanese text, else Japanese")
		h += fmt.Sprintf("each text is translated into %s, the earlier ones kept as its history; /to LANG changes the language and clears the history (/to alone: by the text), ", to)
	}
	return h
}

// commands are the commands of the conversation in the terminal (/help lists them).
func (t *talker) commands() chatcli.Commands {
	reads := func(feature, what string, has func() bool) func() string {
		return func() string {
			if has() {
				return ""
			}
			why := fmt.Sprintf("%s does not read %s", t.name(), what)
			var can []string
			for _, m := range t.cat.OfKind(string(catalog.KindChat)) {
				if slices.Contains(m.Features, feature) {
					can = append(can, m.Name)
				}
			}
			if len(can) > 0 {
				why += " (/model picks one that does: " + strings.Join(can, ", ") + ")"
			}
			return why
		}
	}
	media := func(kind string) func(string) bool {
		return func(arg string) bool {
			frames := mediafile.DefaultFrames
			if t.cmd != nil && t.cmd.Frames > 0 {
				frames = t.cmd.Frames
			}
			after, ms, err := chatcli.MediaCommand(context.Background(), arg, kind, frames)
			if err != nil {
				chatcli.PrintError(err)
				return false
			}
			t.say(text.Message{Role: "user", Text: after, Media: ms})
			return false
		}
	}
	return chatcli.Commands{
		{Names: []string{"model", "models"}, Args: "[NAME]", About: "choose the model from the list of them, or load NAME (a name, a family or a use, as --model); the conversation goes on with it",
			Run: func(arg string) bool { t.model(arg); return false }},
		{Names: []string{"reset", "clear", "new"}, About: "clear the conversation", Run: func(string) bool {
			t.reset()
			console.Notef("[conversation cleared]\n")
			return false
		}},
		{Names: []string{"retry", "regen"}, About: "answer the last message again (after /model: by the other model)", Run: func(string) bool { t.retry(); return false }},
		{Names: []string{"system"}, Args: "[TEXT|none]", About: "show the system message, or set it and clear the conversation (none: without one)",
			Unless: func() string {
				if t.tl != nil {
					return t.name() + " is a translation model, which takes no system message"
				}
				return ""
			},
			Run: func(arg string) bool {
				switch arg {
				case "":
					if t.system == "" {
						console.Notef("[no system message]\n")
					} else {
						console.Notef("[system message: %s]\n", t.system)
					}
					return false
				case "none":
					arg = ""
				}
				t.system = arg
				t.reset()
				if arg == "" {
					console.Notef("[no system message; conversation cleared]\n")
				} else {
					console.Notef("[system message set; conversation cleared]\n")
				}
				return false
			}},
		{Names: []string{"think"}, Args: "on|off", About: "let the model think before it answers, or not", Run: func(arg string) bool {
			t.think = arg != "off"
			t.thinkGiven = &t.think
			console.Notef("[thinking %s]\n", onOff(t.think))
			return false
		}},
		{Names: []string{"to"}, Args: "[LANG]", About: "the language to translate into, clearing the history (alone: by the text)",
			Unless: func() string {
				if !t.translator() {
					return t.name() + " is not a translation model (/model translate picks one)"
				}
				return ""
			},
			Run: func(arg string) bool {
				// the history's translations are labelled with the target language: start again
				t.tr.To = arg
				t.reset()
				console.Notef("[translating into %s; history cleared]\n", cmp.Or(t.tr.To, "the language by the text"))
				return false
			}},
		{Names: []string{"image"}, Args: "FILE [text]", About: "send an image, with a text",
			Unless: reads("vision", "images", func() bool { return t.c != nil && t.c.Images() }), Run: media("image")},
		{Names: []string{"video"}, Args: "FILE [text]", About: "send pictures of a video (--frames of them), with a text",
			Unless: reads("vision", "images", func() bool { return t.c != nil && t.c.Images() }), Run: media("video")},
		{Names: []string{"audio"}, Args: "FILE [text]", About: "send a clip (or the sound of a video), with a text",
			Unless: reads("audio", "audio", func() bool { return t.c != nil && t.c.Audio() }), Run: media("audio")},
		{Names: []string{"status", "info"}, About: "the model, the length of the conversation and the settings", Run: func(string) bool { t.status(); return false }},
		chatcli.QuitCommand(),
	}
}

// say sends a message and writes an error as one of the turn: the conversation goes on.
func (t *talker) say(msg text.Message) {
	if err := t.answer(msg); err != nil {
		chatcli.PrintError(err)
	}
}

// status writes the model at hand, how long the conversation is and how the model answers.
func (t *talker) status() {
	if t.run == nil {
		console.Notef("[no model is loaded: /model NAME loads one]\n")
		return
	}
	line := t.name()
	if t.tl != nil {
		line += fmt.Sprintf(": a translation model, %d texts in its history", len(t.pairs))
	} else {
		turns := 0
		for _, m := range t.msgs {
			if m.Role == "user" {
				turns++
			}
		}
		line += fmt.Sprintf(": context %d tokens; %d messages sent", t.c.Context(), turns)
		if len(t.msgs) > 0 {
			if n, err := t.c.Count(context.Background(), t.msgs, t.options()); err == nil {
				line += fmt.Sprintf(", %d tokens", n)
			}
		}
		line += "; thinking " + onOff(t.think)
		if t.system != "" {
			line += "; system message: " + oneLine(t.system)
		}
	}
	if t.translator() {
		line += "; translating into " + cmp.Or(t.tr.To, "the language by the text")
	}
	console.Notef("[%s]\n", line)
}

// onOff is a setting as the commands write it.
func onOff(on bool) string {
	if on {
		return "on"
	}
	return "off"
}

// talk is the conversation in the terminal.
func (t *talker) talk() error {
	console.Notef("%s: %s/help lists the commands (/model picks another model, /reset clears the conversation, /exit or Ctrl-D quits); Ctrl-C stops an answer, ↑ ↓ go through what was typed\n", t.name(), t.hints())
	t.ed = console.NewEditor("chat")
	cs := t.commands()
	for {
		line, ok := chatcli.Read(t.ed)
		if !ok {
			return nil
		}
		if line == "" {
			continue
		}
		if handled, quit := cs.Do(line); handled {
			if quit {
				return nil
			}
			continue
		}
		t.say(text.Message{Role: "user", Text: line})
	}
}
