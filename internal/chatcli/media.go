package chatcli

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/mediafile"
)

// MediaFile reads an image file (PNG, JPEG, GIF, HEIC, AVIF) or, with isAudio, an audio file (WAV,
// MP3, FLAC, Ogg, M4A, WebM, AAC: those but WAV, MP3, FLAC and Ogg Vorbis decoded with the system's
// codecs; the sound of an MP4 or MOV video, AAC or Opus, or of a WebM, Opus) to send to a chat model.
func MediaFile(path string, isAudio bool) (text.Media, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return text.Media{}, err
	}
	if isAudio {
		switch {
		case mediafile.ImageMIME(raw) != "":
			return text.Media{}, fmt.Errorf("%s is an image, not a clip (--image, /image)", path)
		case mediafile.Video(raw) != "" && !mediafile.HasSound(raw):
			// audiofile takes any MP4 for an M4A: one without a sound track read here is none
			return text.Media{}, fmt.Errorf("%s has no sound track read here (AAC or Opus in MP4 and MOV, Opus in WebM)", path)
		case audiofile.Format(raw) == audiofile.Unknown:
			return text.Media{}, fmt.Errorf("%s: %w", path, audiofile.ErrFormat)
		}
		return text.Media{Audio: true, Data: raw}, nil
	}
	if mediafile.ImageMIME(raw) == "" {
		hint := ""
		if mediafile.Video(raw) != "" {
			hint = " (a video: --video, /video)"
		}
		return text.Media{}, fmt.Errorf("%s is %s, not an image (PNG, JPEG, GIF, HEIC, AVIF)%s", path, http.DetectContentType(raw), hint)
	}
	return text.Media{Data: raw}, nil
}

// VideoFile reads a video file (MP4 or MOV of H.264, HEVC or AV1; WebM of AV1) as frames pictures
// spread over it (mediafile.Frames: the machine's hardware decoder; frames <= 0: 4), and says what
// they are. Its sound is not sent: MediaFile with isAudio reads it.
func VideoFile(ctx context.Context, path string, frames int) ([]text.Media, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	if mediafile.Video(raw) == "" {
		return nil, "", fmt.Errorf("%s is %s, not a video (MP4, MOV, WebM)", path, http.DetectContentType(raw))
	}
	pics, what, err := mediafile.Pictures(ctx, raw, frames)
	if err != nil {
		return nil, "", fmt.Errorf("%s: %w", path, err)
	}
	var out []text.Media
	for _, p := range pics {
		out = append(out, text.Media{Data: p})
	}
	return out, what, nil
}

// MediaCommand is what /image FILE [text], /audio FILE [text] and /video FILE [text] send: the
// file (a video's frames) and the text after it. kind is image, audio or video.
func MediaCommand(ctx context.Context, arg, kind string, frames int) (string, []text.Media, error) {
	file, after, _ := strings.Cut(strings.TrimSpace(arg), " ")
	if file == "" {
		return "", nil, fmt.Errorf("a file to send: /%s FILE [text]", kind)
	}
	after = strings.TrimSpace(after)
	file = ExpandHome(file)
	if kind == "video" {
		media, what, err := VideoFile(ctx, file, frames)
		if err == nil {
			fmt.Fprintf(os.Stderr, "[%s: %s]\n", file, what)
		}
		return after, media, err
	}
	m, err := MediaFile(file, kind == "audio")
	if err != nil {
		return "", nil, err
	}
	return after, []text.Media{m}, nil
}
