package coding

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/mediafile"
	"github.com/shibukawa/hwmediacodec"
)

// shownMedia are the images and clips a call returned: at is its result's message, file the path
// it was called with ("" for none).
type shownMedia struct {
	at    int
	tool  string
	file  string
	media []text.Media
}

// pathArg is the path argument of a call's arguments, "" when they have none.
func pathArg(arguments string) string {
	var a struct {
		Path string `json:"path"`
	}
	json.Unmarshal([]byte(arguments), &a)
	return a.Path
}

// shownText says what a message of shown media holds, by file: the model tells which picture is
// which by it, also once older ones are notes (text.KeepMedia) and the order alone would mislead it
// (an agent that had read 18 cards gave card01 the third's number, 2026-12-20).
func shownText(sms []shownMedia) string {
	var tools, what []string
	for _, sm := range sms {
		if !slices.Contains(tools, sm.tool) {
			tools = append(tools, sm.tool)
		}
		w := "the " + mediaWords(sm.media)
		if sm.file != "" {
			w += " of " + sm.file
		}
		what = append(what, w)
	}
	return "Above: " + strings.Join(what, ", ") + " that " + strings.Join(tools, " and ") + " returned."
}

// show puts the images and clips of a round's calls in a user message after the round's results:
// the engine takes media in user messages alone, and a tool's result holds none. Before the next
// request the conversation is counted, which reads them as the request will: those the model does
// not read (text.ErrMedia, which names the models that do, or a file its decoders refuse) are taken
// out, and each result whose media are out says why. Nothing turns them into text for the model.
// The latest are shown over the oldest (text.KeepMedia): a 17th image read is shown, the first
// becomes a note, rather than the 17th refused for there being more than text.MaxMedia.
func (s *Session) show(ctx context.Context, shown []shownMedia, ev Events) {
	var ok []shownMedia
	// try shows sms (keep) or only counts the conversation with them (the conversation as it was
	// after); an error of text.ErrMedia leaves it as it was either way
	try := func(sms []shownMedia, keep bool) error {
		var media []text.Media
		for _, sm := range sms {
			media = append(media, sm.media...)
		}
		before := s.msgs
		msgs, dropped := text.KeepMedia(append(slices.Clip(s.msgs), text.Message{Role: "user", Media: media, Text: shownText(sms)}), text.MaxMedia)
		s.msgs = msgs
		_, err := s.Count(ctx)
		if errors.Is(err, text.ErrMedia) || !keep {
			s.msgs = before
			if errors.Is(err, text.ErrMedia) {
				return err
			}
			return nil
		}
		if dropped > 0 {
			s.warn("%d older images and clips are no longer shown to the model (it holds %d)", dropped, text.MaxMedia)
		}
		return nil // shown (another error, of the context, is fit's to handle)
	}
	if try(shown, true) == nil {
		return
	}
	// one by one: a file the model cannot read leaves the others shown
	for _, sm := range shown {
		if err := try([]shownMedia{sm}, false); err != nil {
			why := strings.TrimPrefix(err.Error(), text.ErrMedia.Error()+": ")
			s.msgs[sm.at].Text += "\n(Not shown to you: " + why + ". Tell the user so.)"
			if ev.Note != nil {
				ev.Note("what " + sm.tool + " returned is not shown to the model: " + why)
			}
			continue
		}
		ok = append(ok, sm)
	}
	if len(ok) > 0 {
		try(ok, true)
	}
}

// keepMedia keeps the images and clips of the conversation under text.MaxMedia, the latest
// (text.KeepMedia): an agent that reads pictures task after task would hold more than a prompt
// takes. The older ones become notes in their messages' text.
func (s *Session) keepMedia() {
	msgs, n := text.KeepMedia(s.msgs, text.MaxMedia)
	if n > 0 {
		s.msgs = msgs
		s.warn("%d older images and clips are no longer shown to the model (it holds %d)", n, text.MaxMedia)
	}
}

// mediaWords says what media are: an image, images, a clip, clips, images and clips.
func mediaWords(media []text.Media) string {
	images, clips := 0, 0
	for _, m := range media {
		if m.Audio {
			clips++
		} else {
			images++
		}
	}
	switch {
	case images > 0 && clips > 0:
		return "images and clips"
	case images > 1:
		return "images"
	case clips > 1:
		return "clips"
	case clips == 1:
		return "clip"
	}
	return "image"
}

// mediaOf is a file read as an image (PNG, JPEG, GIF, HEIC, AVIF by its first bytes:
// internal/mediafile.ImageMIME), a video (MP4 or MOV of H.264, HEVC or AV1, WebM of AV1: frames
// pictures spread over it, its sound left out) or a clip (WAV, MP3, FLAC, Ogg, M4A, WebM, AAC, an
// MP4 of sound alone: by its first bytes, and for an ambiguous few by its extension), with what it
// is in words; false for any other. A video whose codec this machine has no hardware decoder of is
// an error that says so.
func mediaOf(ctx context.Context, path string, data []byte, frames int) ([]text.Media, string, bool, error) {
	if mime := mediafile.ImageMIME(data); mime != "" {
		return []text.Media{{Data: data}}, "an image, " + mime, true, nil
	}
	notVideo := false // a container of a video whose pictures are not read here
	if mediafile.Video(data) != "" {
		pics, what, err := mediafile.Pictures(ctx, data, frames)
		switch {
		case err == nil:
			var out []text.Media
			for _, p := range pics {
				out = append(out, text.Media{Data: p})
			}
			return out, what + " (its sound is not shown)", true, nil
		case errors.Is(err, hwmediacodec.ErrUnsupported):
			return nil, "", false, err
		}
		// no video read here (VP9, H.264 in Matroska, sound alone): its sound, when it has one
		// read here; another file of the containers' first bytes (a camera's raw picture) is none
		if !errors.Is(err, mediafile.ErrNoVideo) || !mediafile.HasSound(data) {
			return nil, "", false, nil
		}
		notVideo = true
	}
	f := audiofile.Format(data)
	if f == audiofile.Unknown || (f == audiofile.MP3 || f == audiofile.ADTS) && !audioExt[strings.ToLower(filepath.Ext(path))] {
		// MP3 and ADTS are told by a frame sync of 2 bytes, which other binary files start with too
		return nil, "", false, nil
	}
	what := "a clip, " + f
	if notVideo {
		what += " (the sound of the file: pictures of it, if any, are not read here)"
	}
	return []text.Media{{Audio: true, Data: data}}, what, true, nil
}

var (
	imageExt = map[string]bool{".png": true, ".jpg": true, ".jpeg": true, ".gif": true, ".heic": true, ".heif": true, ".avif": true}
	videoExt = map[string]bool{".mp4": true, ".mov": true, ".m4v": true, ".webm": true, ".mkv": true}
	audioExt = map[string]bool{".wav": true, ".mp3": true, ".flac": true, ".ogg": true, ".oga": true, ".opus": true,
		".m4a": true, ".aac": true, ".webm": true, ".weba": true}
)

// MediaPath reports whether a file's name says it is an image, a video or a clip, which read
// shows the model as such: a Files that reads text through an editor reads such a file from the
// disk.
func MediaPath(path string) bool {
	ext := strings.ToLower(filepath.Ext(path))
	return imageExt[ext] || videoExt[ext] || audioExt[ext]
}

// reads is what of images and audio the model reads, in words for read's declaration and for its
// rule ("" for neither): a model that says (text.Chatter's Images and Audio).
func (s *Session) reads() (what, see string) {
	m, ok := s.m.(interface {
		Images() bool
		Audio() bool
	})
	switch {
	case !ok:
		return "", ""
	case m.Images() && m.Audio():
		return "an image (PNG, JPEG, HEIC, ...), a video (MP4, MOV, WebM: pictures of it) or an audio clip (WAV, MP3, FLAC, ...)", "look at an image or a video or listen to a clip"
	case m.Images():
		return "an image (PNG, JPEG, HEIC, ...) or a video (MP4, MOV, WebM: pictures of it)", "look at an image or a video"
	case m.Audio():
		return "an audio clip (WAV, MP3, FLAC, ...)", "listen to a clip"
	}
	return "", ""
}
