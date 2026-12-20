// Package mediafile tells what an image or video file a chat model is given is, and turns a video
// into the pictures a vision encoder reads (github.com/shibukawa/hwmediacodec: the platform's
// hardware decoders, loaded at run time, no cgo).
//
// Images: PNG, JPEG and GIF (Go's own decoders), HEIC/HEIF (HEVC pictures) and AVIF (AV1
// pictures) with the hardware decoder, which hwmediacodec/image registers with the image package
// (internal/vision imports this package for it). Videos: MP4 and MOV of H.264, HEVC or AV1, and
// WebM or Matroska of AV1 (hwmediacodec's WebM demuxer takes V_AV1 alone). WebP, VP8 and VP9 are
// not read: hwmediacodec has no codec of them. An MP4's rotation (its track's matrix) is not read
// either: a phone's portrait video comes out on its side.
package mediafile

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/shibukawa/hwmediacodec"
	_ "github.com/shibukawa/hwmediacodec/image/avif" // image.Decode reads AVIF
	_ "github.com/shibukawa/hwmediacodec/image/heif" // and HEIC/HEIF
	"github.com/shibukawa/hwmediacodec/mediaformat"
	"github.com/shibukawa/hwmediacodec/mediaformat/mp4"
	"github.com/shibukawa/hwmediacodec/mediaformat/webm"
)

// brand is the major brand of an ISOBMFF file (its ftyp box), "" for another file.
func brand(data []byte) string {
	if len(data) < 12 || string(data[4:8]) != "ftyp" {
		return ""
	}
	return string(data[8:12])
}

// ImageMIME is the type of an image file by its first bytes: image/png, image/jpeg, image/gif,
// image/heic, image/heif or image/avif; "" for another file (WebP among them).
func ImageMIME(data []byte) string {
	switch b := brand(data); b {
	case "heic", "heix", "heim", "heis", "hevc", "hevx", "hevm", "hevs":
		return "image/heic"
	case "mif1", "msf1":
		return "image/heif" // the generic brand: its pictures' codec says (hwmediacodec/image)
	case "avif", "avis":
		return "image/avif"
	}
	switch mime := http.DetectContentType(data); mime {
	case "image/png", "image/jpeg", "image/gif":
		return mime
	}
	return ""
}

// Video names the container of a possible video file by its first bytes: "mp4" (an ISOBMFF file
// that is not an image or an M4A: MP4, MOV, M4V, and also an MP4 of sound alone, in which Frames
// finds no video track, ErrNoVideo), "webm" (WebM, Matroska), "" for another.
func Video(data []byte) string {
	switch b := brand(data); {
	case b == "":
	case ImageMIME(data) != "", b == "M4A ", b == "M4B ":
		return ""
	default:
		return "mp4"
	}
	if len(data) >= 4 && data[0] == 0x1A && data[1] == 0x45 && data[2] == 0xDF && data[3] == 0xA3 {
		return "webm"
	}
	return ""
}

// ErrNoVideo is the error of a file without a video track that hwmediacodec decodes: an MP4 or MOV
// without H.264, HEVC or AV1, a WebM or Matroska without AV1 (VP8, VP9, H.264 in Matroska), or a
// file of sound alone.
var ErrNoVideo = errors.New("mediafile: no video track read here (MP4 or MOV of H.264, HEVC or AV1; WebM of AV1)")

// Frame is a picture of a video and its time from the start.
type Frame struct {
	Image *image.RGBA
	At    time.Duration
}

// track is what Frames reads of a video track of MP4 or WebM.
type track struct {
	codec     mediaformat.Codec
	timeScale int32
	length    time.Duration
	keyframe  func(time.Duration) int
	packet    func(int) (mediaformat.Packet, error)
	at        func(pts int64) time.Duration
}

// Frames decodes n pictures of a video file spread over its length: the keyframes at or before
// the starts of n equal parts (fewer when keyframes are fewer). Only those keyframes are decoded,
// one decode each. A machine without a hardware decoder of the track's codec is an error that
// wraps hwmediacodec.ErrUnsupported.
func Frames(ctx context.Context, data []byte, n int) ([]Frame, error) {
	if n <= 0 {
		return nil, fmt.Errorf("mediafile: %d frames asked for", n)
	}
	var t track
	switch Video(data) {
	case "mp4":
		d, err := mp4.NewDemuxer(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		defer d.Close()
		v := d.Video()
		if v == nil {
			return nil, ErrNoVideo
		}
		t = track{codec: v.Codec, timeScale: int32(v.TimeScale), length: v.PresentationLength(),
			keyframe: v.KeyframeAtOrBefore, packet: v.Packet, at: v.PresentationTime}
	case "webm":
		d, err := webm.NewDemuxer(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		defer d.Close()
		v := d.Video()
		if v == nil {
			return nil, ErrNoVideo
		}
		ts := v.TimeScale() // the unit of its packets' PTS: the file's ticks, or nanoseconds
		t = track{codec: v.Codec, timeScale: ts, length: v.Length(),
			keyframe: v.KeyframeAtOrBefore, packet: v.Packet,
			at: func(pts int64) time.Duration { return time.Duration(pts) * time.Second / time.Duration(ts) }}
	default:
		return nil, errors.New("mediafile: not a video file (MP4, MOV, WebM)")
	}
	var picks []int
	for i := range n {
		k := t.keyframe(t.length * time.Duration(i) / time.Duration(n))
		if k >= 0 && (len(picks) == 0 || k != picks[len(picks)-1]) {
			picks = append(picks, k)
		}
	}
	if len(picks) == 0 {
		return nil, ErrNoVideo
	}
	if t.length <= 0 {
		return nil, fmt.Errorf("mediafile: a video of no length")
	}
	// a sequence of keyframes decodes in its order, each frame as soon as it is decoded
	dec, err := hwmediacodec.NewDecoder(ctx, t.codec, hwmediacodec.WithOutputFormat(hwmediacodec.RGBA),
		hwmediacodec.WithDecodeOrder(), hwmediacodec.WithTimeScale(t.timeScale))
	if err != nil {
		return nil, fmt.Errorf("mediafile: %s video: %w", t.codec, err)
	}
	defer dec.Close()
	frames := hwmediacodec.NewDecodeReader(dec, &keyframes{t: &t, picks: picks})
	var out []Frame
	for {
		f, err := frames.ReadFrame(ctx)
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		img, err := f.RGBAImage()
		pts := f.PTS
		f.Release()
		if err != nil {
			return out, err
		}
		out = append(out, Frame{Image: img, At: t.at(pts)})
	}
}

// keyframes reads the chosen keyframes of a track as packets.
type keyframes struct {
	t     *track
	picks []int
	next  int
}

func (k *keyframes) Codec() hwmediacodec.Codec { return k.t.codec }
func (k *keyframes) TimeScale() int32          { return k.t.timeScale }

func (k *keyframes) ReadPacket() (hwmediacodec.Packet, error) {
	if k.next >= len(k.picks) {
		return hwmediacodec.Packet{}, io.EOF
	}
	i := k.picks[k.next]
	k.next++
	p, err := k.t.packet(i)
	if err != nil {
		return p, fmt.Errorf("mediafile: keyframe %d: %w", i, err)
	}
	return p, nil
}

// DefaultFrames is how many pictures of a video a chat model is shown when the caller does not say.
const DefaultFrames = 4

// Pictures are the pictures of an image or a video file for a chat model, with what the file is in
// words: an image as it is ("an image, image/heic"); a video as frames spread over it
// (Frames; frames <= 0: DefaultFrames), each a JPEG ("a video: 4 frames at 0.0, 3.0, 6.0 and 9.0
// s"). A file of neither is an error.
func Pictures(ctx context.Context, data []byte, frames int) ([][]byte, string, error) {
	if mime := ImageMIME(data); mime != "" {
		return [][]byte{data}, "an image, " + mime, nil
	}
	if Video(data) == "" {
		return nil, "", errors.New("mediafile: not an image (PNG, JPEG, GIF, HEIC, AVIF) or a video (MP4, MOV, WebM)")
	}
	if frames <= 0 {
		frames = DefaultFrames
	}
	fs, err := Frames(ctx, data, frames)
	if err != nil {
		return nil, "", err
	}
	if len(fs) == 0 {
		return nil, "", ErrNoVideo // the decoder gave no picture
	}
	var out [][]byte
	var at []string
	for _, f := range fs {
		var b bytes.Buffer
		if err := jpeg.Encode(&b, f.Image, &jpeg.Options{Quality: 90}); err != nil {
			return nil, "", err
		}
		out = append(out, b.Bytes())
		at = append(at, fmt.Sprintf("%.1f", f.At.Seconds()))
	}
	what := fmt.Sprintf("a video: %d frame at %s s", len(fs), at[0])
	if len(fs) > 1 {
		what = fmt.Sprintf("a video: %d frames at %s and %s s", len(fs), strings.Join(at[:len(at)-1], ", "), at[len(at)-1])
	}
	return out, what, nil
}

// HasSound reports whether an MP4, MOV or WebM file has a sound track hwmediacodec reads (AAC or
// Opus in MP4, Opus in WebM); false for any other file.
func HasSound(data []byte) bool {
	switch Video(data) {
	case "mp4":
		d, err := mp4.NewDemuxer(bytes.NewReader(data))
		if err != nil {
			return false
		}
		defer d.Close()
		return d.Audio() != nil
	case "webm":
		d, err := webm.NewDemuxer(bytes.NewReader(data))
		if err != nil {
			return false
		}
		defer d.Close()
		return d.Audio() != nil
	}
	return false
}
