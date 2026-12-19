package mediafile

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/hwmediacodec"
	"github.com/shibukawa/hwmediacodec/image/heif"
	"github.com/shibukawa/hwmediacodec/mediaformat/mp4"
)

func ftyp(brand string) []byte {
	return append([]byte{0, 0, 0, 24}, []byte("ftyp"+brand+"\x00\x00\x00\x00mif1isom")...)
}

// Files are told apart by their first bytes: HEIC, AVIF and an MP4 all start with ftyp.
func TestKinds(t *testing.T) {
	var p bytes.Buffer
	png.Encode(&p, image.NewRGBA(image.Rect(0, 0, 2, 2)))
	for _, c := range []struct {
		name        string
		data        []byte
		mime, video string
	}{
		{"png", p.Bytes(), "image/png", ""},
		{"heic", ftyp("heic"), "image/heic", ""},
		{"heif", ftyp("mif1"), "image/heif", ""},
		{"avif", ftyp("avif"), "image/avif", ""},
		{"mp4", ftyp("isom"), "", "mp4"},
		{"mov", ftyp("qt  "), "", "mp4"},
		{"m4a", ftyp("M4A "), "", ""},
		{"webm", []byte{0x1A, 0x45, 0xDF, 0xA3, 0x9F}, "", "webm"},
		{"webp", []byte("RIFF\x10\x00\x00\x00WEBPVP8 "), "", ""},
		{"text", []byte("hello"), "", ""},
	} {
		if m, v := ImageMIME(c.data), Video(c.data); m != c.mime || v != c.video {
			t.Errorf("%s: %q, %q; want %q, %q", c.name, m, v, c.mime, c.video)
		}
	}
	if _, _, err := Pictures(context.Background(), []byte("hello"), 4); err == nil {
		t.Error("text taken for a picture")
	}
}

// solid is a picture of one colour.
func solid(w, h int, c color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i], img.Pix[i+1], img.Pix[i+2], img.Pix[i+3] = c.R, c.G, c.B, 255
	}
	return img
}

// skipUnsupported skips a test on a machine without the hardware codec.
func skipUnsupported(t *testing.T, err error) {
	t.Helper()
	if errors.Is(err, hwmediacodec.ErrUnsupported) {
		t.Skipf("no hardware codec here: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
}

// A HEIC picture decodes through image.Decode; a video's frames are spread over it, each the
// picture shown then: red for the first 2 seconds, blue for the next 2. Needs a hardware HEVC
// and H.264 encoder and decoder; skipped without.
func TestHardware(t *testing.T) {
	ctx := context.Background()
	red, blue := solid(256, 256, color.RGBA{R: 220}), solid(256, 256, color.RGBA{B: 220})
	var h bytes.Buffer
	skipUnsupported(t, heif.Encode(&h, red, nil))
	img, format, err := image.Decode(bytes.NewReader(h.Bytes()))
	skipUnsupported(t, err)
	if r, _, b, _ := img.At(128, 128).RGBA(); format != "heic" || r>>8 < 150 || b>>8 > 60 {
		t.Errorf("HEIC: %s, %v", format, img.At(128, 128))
	}

	path := filepath.Join(t.TempDir(), "v.mp4")
	f, err := mp4.CreateVideoFile(path, hwmediacodec.H264, uint32(hwmediacodec.DefaultTimeScale))
	if err != nil {
		t.Fatal(err)
	}
	enc, err := hwmediacodec.NewEncoder(ctx, hwmediacodec.H264, 256, 256, hwmediacodec.WithInputFormat(hwmediacodec.RGBA),
		hwmediacodec.WithFrameRate(10), hwmediacodec.WithKeyframeInterval(10))
	skipUnsupported(t, err)
	defer enc.Close()
	drain := func() {
		for {
			p, err := enc.Receive(ctx)
			if errors.Is(err, hwmediacodec.ErrAgain) || err == io.EOF {
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := f.WritePacket(p); err != nil {
				t.Fatal(err)
			}
		}
	}
	for i := range 40 {
		pic := red
		if i >= 20 {
			pic = blue
		}
		err := enc.Send(ctx, &hwmediacodec.Frame{Width: 256, Height: 256, Format: hwmediacodec.RGBA, Planes: [][]byte{pic.Pix},
			Strides: []int{pic.Stride}, PTS: int64(i) * int64(hwmediacodec.DefaultTimeScale) / 10})
		if err != nil {
			t.Fatal(err)
		}
		drain()
	}
	if err := enc.Flush(ctx); err != nil {
		t.Fatal(err)
	}
	drain()
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	pics, what, err := Pictures(ctx, data, 4)
	skipUnsupported(t, err)
	if len(pics) != 4 || what != "a video: 4 frames at 0.0, 1.0, 2.0 and 3.0 s" {
		t.Fatalf("%d pictures, %q", len(pics), what)
	}
	for i, p := range pics {
		img, _, err := image.Decode(bytes.NewReader(p))
		if err != nil {
			t.Fatal(err)
		}
		r, _, b, _ := img.At(128, 128).RGBA()
		if wantRed := i < 2; (r>>8 > b>>8) != wantRed {
			t.Errorf("frame %d: %v, want red %v", i, img.At(128, 128), wantRed)
		}
	}
}
