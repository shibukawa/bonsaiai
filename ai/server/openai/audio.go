package openai

// The audio endpoints, on the transcription models (Cohere Transcribe, Whisper: speech.Transcribe) and the speech
// models (speech.Speak):
//
// POST /v1/audio/transcriptions and /v1/audio/translations (English text whatever the speech's
// language) take a multipart form: file (WAV, MP3, FLAC or Ogg Vorbis, read in Go; Opus in WebM
// or Ogg and AAC in M4A or ADTS, the browsers' and phones' recordings, read with the platform's
// codecs, 501 codec_unavailable on a machine without them; any rate and channels), model, language
// (transcriptions), response_format (json, text, verbose_json with the segments, srt, vtt) and
// timestamp_granularities[] (segment; word is refused). prompt and temperature are not read.
//
// POST /v1/audio/speech takes model, input, voice (OpenAI's voices are a female or a male one:
// echo, onyx, fable, ash, ballad and verse are male), response_format (mp3, the default as in
// OpenAI's; opus in Ogg and aac in ADTS with the platform's codecs, 501 codec_unavailable
// without; wav and flac at the model's rate; pcm: 16 bit little endian mono at 24 kHz, as
// OpenAI's), speed (by a model that paces its speech, Supertonic) and, besides OpenAI's,
// language and seed.

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/speechwire"
)

// maxUpload is the most bytes of a request with a file (an audio clip, pictures).
const maxUpload = 64 << 20

func (s *Server) transcriptions(w http.ResponseWriter, r *http.Request) { s.transcribe(w, r, false) }
func (s *Server) translations(w http.ResponseWriter, r *http.Request)   { s.transcribe(w, r, true) }

// form reads a request's multipart form; on false the error is answered.
func form(w http.ResponseWriter, r *http.Request) bool {
	r.Body = http.MaxBytesReader(w, r.Body, maxUpload)
	if err := r.ParseMultipartForm(16 << 20); err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "a multipart form is wanted: "+err.Error())
		return false
	}
	return true
}

func (s *Server) transcribe(w http.ResponseWriter, r *http.Request, translate bool) {
	if !form(w, r) {
		return
	}
	bad := func(msg string) { apiError(w, http.StatusBadRequest, "invalid_request_error", "", msg) }
	f, hdr, err := r.FormFile("file")
	if err != nil {
		bad("file is required: the audio, as a WAV file")
		return
	}
	data, err := io.ReadAll(f)
	f.Close()
	if err != nil {
		bad(err.Error())
		return
	}
	format := r.FormValue("response_format")
	switch format {
	case "":
		format = "json"
	case "json", "text", "verbose_json", "srt", "vtt":
	default:
		bad("response_format is one of json, text, verbose_json, srt and vtt")
		return
	}
	if g := append(r.MultipartForm.Value["timestamp_granularities[]"], r.MultipartForm.Value["timestamp_granularities"]...); slices.Contains(g, "word") {
		bad("timestamp_granularities: word is not supported (segment is)")
		return
	}
	pcm, err := audiofile.Read(data, speech.TranscribeRate)
	if err != nil {
		switch {
		case errors.Is(err, audiofile.ErrNoCodec):
			apiError(w, http.StatusNotImplemented, "server_error", "codec_unavailable", fmt.Sprintf("%s (%s): %v", hdr.Filename, audiofile.Format(data), err))
		case errors.Is(err, audiofile.ErrFormat):
			bad(fmt.Sprintf("%s is no audio file read here: send WAV, MP3, FLAC, Ogg (Vorbis or Opus), WebM, M4A or AAC", hdr.Filename))
		default:
			bad(fmt.Sprintf("%s: %v", hdr.Filename, err))
		}
		return
	}
	en, v, ok := s.use(w, r, r.FormValue("model"), catalog.KindTranscribe)
	if !ok {
		return
	}
	defer s.done(en)
	t, ok := as[transcriber](w, en, v)
	if !ok {
		return
	}
	o := speech.TranscribeOptions{Translate: translate}
	if !translate {
		o.Language = r.FormValue("language")
	}
	id := fmt.Sprintf("audio-%d-%d", time.Now().Unix(), s.n.Add(1))
	seconds := float64(len(pcm)) / speech.TranscribeRate
	s.logf("%s: %s, %.1f seconds of speech, translate %v", id, en.name, seconds, translate)
	var res speech.Transcript
	err = s.roomy(en, func() (err error) { res, err = t.Transcribe(r.Context(), pcm, o); return })
	if err != nil {
		if r.Context().Err() == nil {
			s.logf("%s: %v", id, err)
			apiError(w, http.StatusInternalServerError, "server_error", "", err.Error())
		}
		return
	}
	s.logf("%s: %s, %d characters in %.1fs", id, res.Lang, len(res.Text), res.Took.Seconds())
	text := strings.TrimSpace(res.Text)
	usage := map[string]any{"type": "duration", "seconds": int(math.Ceil(seconds))}
	switch format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, text+"\n")
	case "srt", "vtt":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, subtitles(res.Segments, format == "vtt"))
	case "verbose_json":
		task := "transcribe"
		if translate {
			task = "translate"
		}
		segs := []map[string]any{}
		for i, sg := range res.Segments {
			segs = append(segs, map[string]any{"id": i, "seek": 0, "start": sg.Start.Seconds(), "end": sg.End.Seconds(),
				"text": strings.TrimSpace(sg.Text), "tokens": []int{}, "temperature": 0, "avg_logprob": 0, "compression_ratio": 0, "no_speech_prob": 0})
		}
		lang := res.Lang
		if translate {
			lang = "en"
		}
		writeJSON(w, http.StatusOK, map[string]any{"task": task, "language": lang, "duration": seconds, "text": text, "segments": segs, "usage": usage})
	default:
		writeJSON(w, http.StatusOK, map[string]any{"text": text, "usage": usage})
	}
}

// subtitles are the segments as SubRip (srt) or WebVTT (vtt).
func subtitles(segs []speech.Segment, vtt bool) string {
	stamp := func(d time.Duration) string {
		ms := d.Milliseconds()
		sep := ","
		if vtt {
			sep = "."
		}
		return fmt.Sprintf("%02d:%02d:%02d%s%03d", ms/3600000, ms/60000%60, ms/1000%60, sep, ms%1000)
	}
	var sb strings.Builder
	if vtt {
		sb.WriteString("WEBVTT\n\n")
	}
	for i, sg := range segs {
		if !vtt {
			fmt.Fprintf(&sb, "%d\n", i+1)
		}
		fmt.Fprintf(&sb, "%s --> %s\n%s\n\n", stamp(sg.Start), stamp(sg.End), strings.TrimSpace(sg.Text))
	}
	return sb.String()
}

type speechRequest struct {
	Model          string  `json:"model"`
	Input          string  `json:"input"`
	Voice          string  `json:"voice"`
	ResponseFormat string  `json:"response_format"`
	Speed          float64 `json:"speed"`
	Instructions   string  `json:"instructions"`
	StreamFormat   string  `json:"stream_format"`
	// besides OpenAI's
	Language string `json:"language"`
	Seed     uint64 `json:"seed"`
}

// voice is OpenAI's voice as SpeakOptions takes it: female or male ("" for the model's own).
func voice(v string) string {
	switch strings.ToLower(v) {
	case "male", "echo", "onyx", "fable", "ash", "ballad", "verse":
		return "male"
	case "female", "alloy", "nova", "shimmer", "coral", "sage":
		return "female"
	}
	return ""
}

func (s *Server) speech(w http.ResponseWriter, r *http.Request) {
	var req speechRequest
	if _, ok := readJSON(w, r, &req); !ok {
		return
	}
	bad := func(msg string) { apiError(w, http.StatusBadRequest, "invalid_request_error", "", msg) }
	switch {
	case strings.TrimSpace(req.Input) == "":
		bad("input is empty")
		return
	case req.StreamFormat != "" && req.StreamFormat != "audio":
		bad("stream_format: only audio (the whole file) is supported")
		return
	}
	format := req.ResponseFormat
	switch format {
	case "":
		format = "mp3" // OpenAI's
	case "mp3", "wav", "flac", "pcm":
	case "opus", "aac":
		f := map[string]string{"opus": audiofile.Opus, "aac": audiofile.ADTS}[format]
		if err := audiofile.CanWrite(f); err != nil {
			apiError(w, http.StatusNotImplemented, "server_error", "codec_unavailable", format+": "+err.Error()+"; use mp3, wav, flac or pcm")
			return
		}
	default:
		bad("response_format is mp3, opus, aac, flac, wav or pcm")
		return
	}
	en, v, ok := s.use(w, r, req.Model, catalog.KindSpeech)
	if !ok {
		return
	}
	defer s.done(en)
	sp, ok := as[speaker](w, en, v)
	if !ok {
		return
	}
	o := speech.SpeakOptions{Language: req.Language, Voice: voice(req.Voice), Seed: req.Seed}
	id := fmt.Sprintf("speech-%d-%d", time.Now().Unix(), s.n.Add(1))
	if req.Speed != 0 && req.Speed != 1 {
		if sp.Paces() {
			o.Speed = req.Speed
		} else {
			s.logf("%s: %s does not pace its speech: speed %g left out", id, en.name, req.Speed)
		}
	}
	s.logf("%s: %s, %d characters, voice %s", id, en.name, len([]rune(req.Input)), cmpOr(o.Voice, "the model's"))
	var a speech.Audio
	err := s.roomy(en, func() (err error) { a, err = sp.Speak(r.Context(), req.Input, o); return })
	if err != nil {
		if r.Context().Err() == nil {
			s.logf("%s: %v", id, err)
			apiError(w, http.StatusInternalServerError, "server_error", "", err.Error())
		}
		return
	}
	s.logf("%s: %.1f seconds of speech in %.1fs, seed %d", id, float64(len(a.Samples))/float64(a.Rate), a.Stats.Took.Seconds(), a.Stats.Seed)
	data, ctype, err := encodeSpeech(format, a)
	if err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", "", err.Error())
		return
	}
	w.Header().Set("Content-Type", ctype)
	w.Write(data)
}

// encodeSpeech is speech in a response_format (mp3, opus, aac, flac, wav, pcm: 16 bit little
// endian mono at 24 kHz, as OpenAI's) and its content type.
func encodeSpeech(format string, a speech.Audio) ([]byte, string, error) {
	var buf bytes.Buffer
	var err error
	ctype := ""
	switch format {
	case "pcm", "pcm16":
		buf.Write(pcm16(a))
		ctype = "audio/pcm"
	case "mp3":
		err = audiofile.WriteMP3(&buf, a.Samples, a.Rate)
		ctype = "audio/mpeg"
	case "flac":
		err = audiofile.WriteFLAC(&buf, a.Samples, a.Rate)
		ctype = "audio/flac"
	case "opus":
		err = audiofile.WriteOpus(&buf, a.Samples, a.Rate)
		ctype = "audio/ogg"
	case "aac":
		err = audiofile.WriteAAC(&buf, a.Samples, a.Rate)
		ctype = "audio/aac"
	default:
		err = speech.WriteWAV(&buf, a.Samples, a.Rate)
		ctype = "audio/wav"
	}
	return buf.Bytes(), ctype, err
}

// pcm16 is speech as 16 bit little endian mono samples at 24 kHz (OpenAI's pcm and pcm16).
func pcm16(a speech.Audio) []byte {
	pcm := speechwire.Resample(a.Samples, a.Rate, 24000)
	b := make([]byte, 2*len(pcm))
	for i, x := range pcm {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(math.Round(float64(max(-1, min(1, x)))*32767))))
	}
	return b
}

func cmpOr(s, def string) string {
	if s == "" {
		return def
	}
	return s
}
