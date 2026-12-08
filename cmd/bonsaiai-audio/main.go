// bonsaiai-audio runs audio models on an NPU: music and sound effects made, speech spoken and
// transcribed, and the pitch and the notes of recordings.
//
//	bonsaiai-audio generate "disco funk"                                    # music, played through the speakers
//	bonsaiai-audio generate -o out.wav --duration 10s "disco funk"
//	bonsaiai-audio generate -o out.wav "jazz piano@2" "bossa nova@1"       # a mix of styles, weighted
//	bonsaiai-audio generate -o out.wav song.wav                             # the style of a recording
//	bonsaiai-audio generate -o out.wav --continue intro.wav "disco funk"    # the clip, then where it goes
//	bonsaiai-audio generate -o out.wav --notes melody.mid "string quartet"  # playing the MIDI file's notes
//	bonsaiai-audio generate --play -o out.wav "lo-fi"                       # both
//	bonsaiai-audio generate -o - --duration 2m "lo-fi" | ffplay -           # a WAV to stdout as it comes
//	bonsaiai-audio generate -m sfx "A dog barking loudly in a park."       # a sound effect
//	bonsaiai-audio generate -m moss-soundeffect:8gb -o rain.wav "Heavy rain on a tin roof"
//	bonsaiai-audio tts --lang ja -o out.wav こんにちは                       # speech (LFM3-Audio-2B)
//	bonsaiai-audio transcribe speech.wav                                    # text (Cohere Transcribe 2)
//	bonsaiai-audio transcribe -l ja --timestamps a.wav b.wav
//	bonsaiai-audio pitch voice.wav                                          # CSV: the pitch every 16 ms (SwiftF0)
//	bonsaiai-audio notes --midi song.mid song.wav                           # CSV and MIDI: the notes (Basic Pitch)
//	bonsaiai-audio models [music|sfx|speech|transcribe|pitch|notes]
//
// --model takes a name, a family or a use of models.yaml (music, magenta-realtime-2; sfx,
// moss-soundeffect; speech; transcribe, cohere-transcribe:2.0-nano, whisper; pitch; notes): a family alone
// picks for the machine's memory as bonsaiai-chat's --model, a tag of memory (moss-soundeffect:8gb, 16G)
// for that machine's. Each model is downloaded and converted the first time. Without -o, generate
// plays the sound.
//
// Music is Magenta RealTime 2 small (google/magenta-realtime-2): 48 kHz stereo in the style of
// texts or of audio, following a MIDI file's notes, going on from a clip, as it is generated.
// The model (about 1.7 GB; the audio side of the style 0.4 GB more) is downloaded and converted
// the first time. Its weights are CC-BY 4.0: credit "Magenta RealTime 2 by Google DeepMind" where
// the music is used.
//
// Sound effects are MOSS-SoundEffect v2.0 (OpenMOSS-Team/MOSS-SoundEffect-v2.0, Apache-2.0): up
// to 30 seconds of 48 kHz mono from an English or Chinese description (sfx.go).
//
// The commands run the models of ai/sound (music, sound effects, pitch, notes) and ai/speech
// (speech, transcription) as an app would (app.go); what is theirs alone is reading and
// writing the files, playing the sound, and the log.
//
// On a Mac bonsaiai-audio runs on Apple's Neural Engine through Core AI (macOS 27) alone: each
// model is converted for Core AI (exports NAME.coreai beside the checkpoint, as bonsaiai-chat's and
// bonsaiai-image's, llm.CoreAIExport) and kept compiled in Core AI's own cache. Core ML is not used on the Neural Engine; --cpu runs Core ML exports with the CPU
// interpreter, as do pitch and notes on the CPU without ONNX Runtime.
//
// tts (TTSCmd), transcribe (TranscribeCmd), pitch (PitchCmd) and notes (NotesCmd) are described
// at their commands.
package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"io"
	"math"
	"os"
	"time"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/cli/konghelper"

	"github.com/shibukawa/bonsaiai/ai/sound"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/console"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

type cli struct {
	Generate   GenerateCmd   `cmd:"" help:"Make music from styles (Magenta RealTime 2), or a sound effect from a description (-m sfx: MOSS-SoundEffect v2.0)."`
	TTS        TTSCmd        `cmd:"" name:"tts" help:"Speak a text into a WAV file (LFM3-Audio-2B; Apple's Neural Engine)."`
	Transcribe TranscribeCmd `cmd:"" help:"Turn speech in WAV files into text (Cohere Transcribe 2, or Whisper by name)."`
	Pitch      PitchCmd      `cmd:"" help:"The pitch (F0) of a voice or an instrument every 16 ms, as CSV (SwiftF0)."`
	Notes      NotesCmd      `cmd:"" help:"The notes of music, as CSV and MIDI (Basic Pitch)."`
	Models     ModelsCmd     `cmd:"" help:"The models: the required one and the optional ones (models), made ready ahead of their runs: prepare [MODEL...] takes them from the sources and compiles them for this machine's NPU (download [MODEL...]: without compiling), the required one when none is named; a run needs no network after, and a model not prepared is an error."`

	Yes bool `short:"y" help:"Download a model that is not here without being asked: what it takes to download and on the disk is shown first, and a terminal is asked whether to go on."`
}

// yes is --yes: a model that is not here is downloaded without asking.
var yes bool

func main() {
	ctx, stop := console.Interrupt() // Ctrl-C ends the command, and the process when the command does not return
	defer stop()
	var c cli
	k := kong.Parse(&c,
		kong.Name("bonsaiai-audio"),
		kong.Description("Audio models on an NPU: music, sound effects, speech, transcription, pitch and notes."),
		kong.UsageOnError(),
		kong.Vars{
			"models_usage": catalog.ModelsUsage,
			"onset":        fmt.Sprint(sound.DefaultNotesOptions.Onset),
			"frame":        fmt.Sprint(sound.DefaultNotesOptions.Frame),
			"min_note":     fmt.Sprint(sound.DefaultNotesOptions.MinNoteMS),
			"melodia":      fmt.Sprint(!sound.DefaultNotesOptions.NoMelodia),
		},
		kong.BindTo(ctx, (*context.Context)(nil)),
		kong.Bind(ai.NewApp("bonsaiai-audio")))
	yes = c.Yes
	console.MeasureEnergy(console.Log(os.Stderr)) // BONSAIAI_ENERGY: the idle power, then each phase's energy in the last lines
	console.RecordRun()                           // for bonsaiai issue: the arguments, the log and how it ended
	err := console.EndInterrupted(k.Run())
	if err == nil {
		console.Done(console.Log(os.Stderr)) // the times, when the command said console.Running; BONSAIAI_PROFILE's profile
	}
	shared.Wait(console.Log(os.Stderr)) // what was made here goes in the sources written back to (after the times)
	k.FatalIfErrorf(err)
}

// GenerateCmd is "bonsaiai-audio generate": music, or with a sound effects model a sound effect.
type GenerateCmd struct {
	Args     []string       `arg:"" optional:"" name:"STYLE|DESCRIPTION" help:"Music: texts or audio files of the style (WAV, MP3, FLAC, Ogg, WebM, M4A, AAC), each with an optional weight after @ (\"jazz@2\"), mixed. Sound effects: the description."`
	Model    string         `short:"m" default:"music" placeholder:"NAME" help:"The model: a name, a family or a use of models.yaml (music; sfx, moss-soundeffect; a family alone picks for the machine's memory, or for the memory a tag names: moss-soundeffect:8gb)."`
	Out      string         `short:"o" placeholder:"FILE" help:"The file to write, in the format of its extension: .wav, .mp3, .flac, .ogg or .opus (Opus), .aac, .m4a, .webm (-: WAV to stdout); without it the sound plays through the speakers."`
	Play     bool           `help:"Play through the speakers (music: as it is generated) besides writing --out."`
	Duration *time.Duration `placeholder:"10s" help:"How long: 10s, 2m, 1m30s (default 10s; music with --notes: the MIDI file's length; sound effects up to 1m: over 30s from a longer window, whose first load compiles a while; 30s on Intel's NPU, the CPU and an AMD export without the window)."`
	Fade     *time.Duration `placeholder:"2s" help:"Fade out over the last part (music: 2s by default, 0 to stop where the generation does; sound effects: none by default)."`
	Seed     uint64         `placeholder:"N" help:"The random seed (0: a new one)."`
	CPU      bool           `name:"cpu" help:"Run the programs with the CPU interpreter instead of the NPU (slow)."`
	OffNPU   bool           `name:"allow-off-npu" help:"Go on when part of a program runs off the NPU (on the GPU or the CPU; that has made a Mac sluggish and failed)."`

	Codes       string  `group:"Music" placeholder:"C,..." help:"MusicCoCa's 12 codes of the style, comma separated, instead of texts or audio."`
	Continue    string  `group:"Music" type:"existingfile" placeholder:"FILE" help:"An audio file to go on from (WAV, MP3, FLAC, Ogg, WebM, M4A, AAC): the music is the clip, then what follows it (its last 20 seconds count)."`
	NewOnly     bool    `group:"Music" help:"With --continue, write what follows the clip alone."`
	Notes       string  `group:"Music" type:"existingfile" placeholder:"MIDI" help:"A MIDI file whose notes the music plays (the drums' channel 10 left out)."`
	Onsets      bool    `group:"Music" help:"With --notes, tell the notes' starts (otherwise the model decides where a held note starts again)."`
	NoteWidth   int     `group:"Music" placeholder:"N" help:"With --notes, also say that the pitches within this many semitones of a sounding note are silent (127: all)."`
	Drums       string  `group:"Music" enum:"auto,on,off" default:"auto" help:"Drums: auto (the model decides), on or off."`
	Temperature float64 `group:"Music" default:"1.3" help:"Sampling temperature."`
	TopK        int     `group:"Music" name:"top-k" default:"40" help:"Sample from the k most likely tokens."`
	CFGStyle    float64 `group:"Music" name:"cfg-style" default:"3" help:"How strongly the style guides (-1 to 7)."`
	CFGNotes    float64 `group:"Music" name:"cfg-notes" default:"5" help:"How strongly the notes guide (-1 to 7)."`
	CFGDrums    float64 `group:"Music" name:"cfg-drums" default:"1" help:"How strongly the drums setting guides (-1 to 7)."`
	Format      string  `group:"Music" placeholder:"FORMAT" help:"The language model's weight format (lut8 by default; fp16, lut6)."`

	Steps      int     `group:"Sound effects" placeholder:"N" help:"Flow-matching steps (default 100 up to 30s, 50 up to 1m, which take about as long; each two calls of the DiT: fewer is faster and rougher)."`
	CFG        float64 `group:"Sound effects" name:"cfg" default:"4" help:"How strongly the description guides (classifier-free guidance)."`
	Shift      float64 `group:"Sound effects" default:"5" help:"The sigma schedule's shift."`
	TextFormat string  `group:"Sound effects" placeholder:"FORMAT" help:"The text encoder's weight format, fp16 or lut8 (default: the model's, by its machine)."`
	DitFormat  string  `group:"Sound effects" placeholder:"FORMAT" help:"The DiT's weight format, lut8 (default) or fp16."`
}

// required are the models bonsaiai-audio runs when none is named: generate's --model (main_test
// checks they agree), which a bare "models prepare" makes ready.
var required = []string{"music"}

// ModelsCmd is "bonsaiai-audio models": the required model and every audio model of the
// definitions (models list), made ready ahead of their runs (prepare, download).
type ModelsCmd struct {
	Brief    ModelsBriefCmd      `cmd:"" default:"withargs" hidden:"" help:"A line a model: the required one and the optional ones, their tags, kinds, downloads and the uses that pick them here; then the commands that follow (the command when none is named)."`
	List     ModelsListCmd       `cmd:"" help:"The required model (what generate runs when none is named: here or not, what it takes to download and compile) and the optional ones: the audio models of the definitions, whether they are downloaded and what each use and family picks for a machine's memory."`
	Prepare  ModelsPrepareCmd    `cmd:"" aliases:"compile" help:"Make the models named ready, the required one when none is: take them from the sources, then load each once on this machine's NPU, which compiles its programs; they run without the network after."`
	Download ModelsDownloadCmd   `cmd:"" help:"Take the models named from the sources, the required one when none is, without loading them (no NPU needed); their first run compiles them."`
	Outdated konghelper.Outdated `cmd:"" help:"Which conversions of the cache this BonsaiAI would not take as they are (an earlier version, lowering or commit of what they are made from), of every command's models, and whether the sources hold the current ones. Changes nothing."`
	Update   konghelper.Update   `cmd:"" help:"Make the outdated conversions current (only those of the models named, when some are): remove them and prepare their models again (from the sources; on a builder, converted where the sources lack them). One the sources do not hold is kept on a machine that is no builder."`
}

// ModelsPrepareCmd is models prepare [MODEL...]: konghelper's, the required model when none is named.
type ModelsPrepareCmd struct{ konghelper.PrepareByName }

func (c ModelsPrepareCmd) Run(ctx context.Context, app *ai.App) error {
	return c.RunFor(ctx, app, required...)
}

// ModelsDownloadCmd is models download [MODEL...]: konghelper's, the required model when none is named.
type ModelsDownloadCmd struct{ konghelper.DownloadByName }

func (c ModelsDownloadCmd) Run(ctx context.Context, app *ai.App) error {
	return c.RunFor(ctx, app, required...)
}

// kinds are the kinds of the models of bonsaiai-audio's commands.
var kinds = []string{string(catalog.KindMusic), string(catalog.KindSFX), string(catalog.KindSpeech), string(catalog.KindTranscribe),
	string(catalog.KindPitch), string(catalog.KindNotes)}

// ModelsBriefCmd is "bonsaiai-audio models [KIND]": a line a model, the required one first
// (konghelper.ListBrief), then the commands that follow.
type ModelsBriefCmd struct {
	Kind string `arg:"" optional:"" enum:"music,sfx,speech,transcribe,pitch,notes," default:"" help:"Only music, sfx, speech, transcribe, pitch or notes models."`
}

// Run lists the models.
func (c *ModelsBriefCmd) Run(app *ai.App) error {
	cat, err := (ai.Store{}).Catalog()
	if err != nil {
		return err
	}
	ks := kinds
	if c.Kind != "" {
		ks = []string{c.Kind}
	}
	konghelper.ListBrief(os.Stdout, app, cat, required, ks...)
	return nil
}

// ModelsListCmd is "bonsaiai-audio models list [KIND]": the required model as its plan shows it
// (konghelper.ListRequired), then the audio models of the definitions (models.yaml), whether
// they are downloaded, and what each use and family picks for each machine's memory.
type ModelsListCmd struct {
	Kind string `arg:"" optional:"" enum:"music,sfx,speech,transcribe,pitch,notes," default:"" help:"Only music, sfx, speech, transcribe, pitch or notes models (and not the required one)."`
}

// Run lists the models of the definitions the commands' store reads (ai.Store.Catalog), as
// bonsaiai-chat models shows them.
func (c *ModelsListCmd) Run(ctx context.Context, app *ai.App) error {
	ks := kinds
	if c.Kind != "" {
		ks = []string{c.Kind}
	} else if err := konghelper.ListRequired(ctx, app, os.Stdout, required...); err != nil {
		return err
	}
	if err := cachecmd.List(ctx, os.Stdout, nil, ks...); err != nil {
		return err
	}
	konghelper.Next(os.Stdout, app, false, required...)
	return nil
}

// wavWriter writes the 48 kHz stereo sound to a file in the format of its extension
// (audiofile.FormatOfPath). A WAV is written as samples come, its sizes set at the end when the
// file can seek (a stream to stdout says it goes on), and after each write so that a run that
// fails leaves a WAV of what was done; another format is kept and encoded at the end.
type wavWriter struct {
	w      io.Writer
	f      *os.File
	frames int
	gain   float64 // 0.5 for music (the reference's int16 conversion), 1 for sound effects
	format string  // audiofile's; WAV is written as it comes
	kept   []float32
}

func newWAVWriter(path string) (*wavWriter, error) {
	w := &wavWriter{gain: 0.5, format: audiofile.WAV}
	if path != "-" {
		w.format = audiofile.FormatOfPath(path)
		if err := audiofile.CanWrite(w.format); err != nil { // before the sound is made
			return nil, fmt.Errorf("%s: %w", path, err)
		}
	}
	if path == "-" {
		w.w = os.Stdout
	} else {
		f, err := os.Create(path)
		if err != nil {
			return nil, err
		}
		w.w, w.f = f, f
	}
	if w.format != audiofile.WAV {
		return w, nil
	}
	h := make([]byte, 44)
	copy(h, "RIFF")
	binary.LittleEndian.PutUint32(h[4:], 0xffffffff)
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], 16)
	binary.LittleEndian.PutUint16(h[20:], 1)
	binary.LittleEndian.PutUint16(h[22:], 2)
	binary.LittleEndian.PutUint32(h[24:], sound.MusicRate)
	binary.LittleEndian.PutUint32(h[28:], 4*sound.MusicRate)
	binary.LittleEndian.PutUint16(h[32:], 4)
	binary.LittleEndian.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], 0xffffffff)
	_, err := w.w.Write(h)
	return w, err
}

// write writes interleaved stereo samples at the writer's gain.
func (w *wavWriter) write(pcm []float32) error {
	if w.format != audiofile.WAV {
		for _, v := range pcm {
			w.kept = append(w.kept, float32(math.Max(-1, math.Min(1, w.gain*float64(v)))))
		}
		w.frames += len(pcm) / 2
		return nil
	}
	b := make([]byte, 2*len(pcm))
	for i, v := range pcm {
		x := math.Round(math.Max(-1, math.Min(1, w.gain*float64(v))) * 32767)
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(x)))
	}
	w.frames += len(pcm) / 2
	if _, err := w.w.Write(b); err != nil {
		return err
	}
	return w.sizes()
}

func (w *wavWriter) sizes() error {
	if w.f == nil || w.format != audiofile.WAV {
		return nil
	}
	size := uint32(4 * w.frames)
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], 36+size)
	if _, err := w.f.WriteAt(b[:], 4); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(b[:], size)
	_, err := w.f.WriteAt(b[:], 40)
	return err
}

func (w *wavWriter) close() error {
	if w.f == nil {
		return nil
	}
	if w.format != audiofile.WAV {
		err := audiofile.Write(w.f, w.format, audiofile.Audio{Samples: w.kept, Rate: sound.MusicRate, Channels: 2})
		if cerr := w.f.Close(); err == nil {
			err = cerr
		}
		return err
	}
	if err := w.sizes(); err != nil {
		w.f.Close()
		return err
	}
	return w.f.Close()
}
