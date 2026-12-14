// Package engine runs ai/speech's models in this process: the transcription models of
// internal/transcribe and the speech models of internal/speech and internal/supertonic.
// ai/engine imports it; ai/speech alone is their client through bonsaiaid (docs/design/bonsaiaid.md,
// "Clients without the engine").
package engine

import (
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"io"

	"github.com/shibukawa/bonsaiai/ai/speech/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
	"github.com/shibukawa/bonsaiai/internal/speechwire"
)

// speechwire.TranscribeRate (speech.TranscribeRate) is whisper's: this does not compile when they
// differ.
var _ = [1]struct{}{}[speechwire.TranscribeRate-whisper.SampleRate]

func init() {
	t := bridge.Roles["transcribe"]
	t.Prepare, t.Load, t.Parts, t.Usable = prepareTranscribe, loadTranscribe, partsTranscribe, chat.GGMLRecordUsable
	s := bridge.Roles["speak"]
	s.Prepare, s.Load, s.Parts, s.Usable = prepareSpeak, loadSpeak, partsSpeak, chat.GGMLRecordUsable
}

// first is the first of ps, "" for none.
func first(ps []string) string {
	if len(ps) == 0 {
		return ""
	}
	return ps[0]
}

// logf writes lines to w (nil for nowhere).
func logf(w io.Writer) func(string, ...any) {
	return func(format string, args ...any) {
		if w != nil {
			fmt.Fprintf(w, format+"\n", args...)
		}
	}
}
