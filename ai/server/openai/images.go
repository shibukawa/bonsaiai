package openai

// The image endpoints, on the picture models (imagegen.Generate: FLUX.2 klein, FLUX.3 klein,
// Anima):
//
// POST /v1/images/generations takes model, prompt, n (up to 10, drawn together where the model
// does), size (WIDTHxHEIGHT, drawn at the model's size nearest it in shape, or auto),
// response_format (b64_json, the default here, or url: the picture kept here for an hour, the
// latest 32, at /v1/images/files/NAME), output_format (png or jpeg; webp is refused) and
// output_compression (jpeg's quality), and besides OpenAI's seed, steps, negative_prompt and
// guidance. quality, style, background and moderation are not read.
//
// POST /v1/images/edits takes the same as a multipart form, with the pictures to edit or compose
// from in image (or image[], up to 4: "image 1", "image 2", ... in the prompt), by a model that
// edits (FLUX.2 klein); mask is refused.

import (
	"bytes"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"image"
	_ "image/gif" // the edits read GIF too
	"image/jpeg"

	"image/png"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	_ "github.com/shibukawa/bonsaiai/internal/mediafile" // image.Decode reads HEIC and AVIF
)

type imageRequest struct {
	Model             string `json:"model"`
	Prompt            string `json:"prompt"`
	N                 int    `json:"n"`
	Size              string `json:"size"`
	ResponseFormat    string `json:"response_format"`
	OutputFormat      string `json:"output_format"`
	OutputCompression *int   `json:"output_compression"`
	Background        string `json:"background"`
	// besides OpenAI's
	Seed           uint64  `json:"seed"`
	Steps          int     `json:"steps"`
	NegativePrompt string  `json:"negative_prompt"`
	Guidance       float64 `json:"guidance"`
}

func (s *Server) generations(w http.ResponseWriter, r *http.Request) {
	var req imageRequest
	if _, ok := readJSON(w, r, &req); !ok {
		return
	}
	s.draw(w, r, req, nil)
}

func (s *Server) edits(w http.ResponseWriter, r *http.Request) {
	if !form(w, r) {
		return
	}
	bad := func(msg string) { apiError(w, http.StatusBadRequest, "invalid_request_error", "", msg) }
	if _, _, err := r.FormFile("mask"); err == nil {
		bad("mask is not supported: say in the prompt what to change")
		return
	}
	var refs []image.Image
	for _, key := range []string{"image", "image[]"} {
		for _, fh := range r.MultipartForm.File[key] {
			f, err := fh.Open()
			if err != nil {
				bad(err.Error())
				return
			}
			img, _, err := image.Decode(f)
			f.Close()
			if err != nil {
				bad(fmt.Sprintf("%s: a PNG, a JPEG or a GIF is wanted (HEIC and AVIF with a hardware decoder): %v", fh.Filename, err))
				return
			}
			refs = append(refs, img)
		}
	}
	switch {
	case len(refs) == 0:
		bad("image is required: the picture to edit")
		return
	case len(refs) > 4:
		bad(fmt.Sprintf("%d pictures: up to 4 are taken", len(refs)))
		return
	}
	req := imageRequest{Model: r.FormValue("model"), Prompt: r.FormValue("prompt"), Size: r.FormValue("size"),
		ResponseFormat: r.FormValue("response_format"), OutputFormat: r.FormValue("output_format"),
		NegativePrompt: r.FormValue("negative_prompt"), Background: r.FormValue("background")}
	var err error
	num := func(key string, set func(string) error) {
		if v := r.FormValue(key); v != "" && err == nil {
			if e := set(v); e != nil {
				err = fmt.Errorf("%s: %v", key, e)
			}
		}
	}
	num("n", func(v string) (e error) { req.N, e = strconv.Atoi(v); return })
	num("seed", func(v string) (e error) { req.Seed, e = strconv.ParseUint(v, 10, 64); return })
	num("steps", func(v string) (e error) { req.Steps, e = strconv.Atoi(v); return })
	num("guidance", func(v string) (e error) { req.Guidance, e = strconv.ParseFloat(v, 64); return })
	num("output_compression", func(v string) error {
		q, e := strconv.Atoi(v)
		req.OutputCompression = &q
		return e
	})
	if err != nil {
		bad(err.Error())
		return
	}
	s.draw(w, r, req, refs)
}

// size reads a request's size: WIDTHxHEIGHT, or none for the model's own (auto).
func size(spec string) (int, int, error) {
	if spec == "" || spec == "auto" {
		return 0, 0, nil
	}
	ws, hs, ok := strings.Cut(strings.ToLower(spec), "x")
	wd, err1 := strconv.Atoi(ws)
	ht, err2 := strconv.Atoi(hs)
	if !ok || err1 != nil || err2 != nil || wd <= 0 || ht <= 0 {
		return 0, 0, fmt.Errorf("size is WIDTHxHEIGHT (1024x1024) or auto, not %q", spec)
	}
	return wd, ht, nil
}

// sizeNames are sizes as WIDTHxHEIGHT.
func sizeNames(ps []image.Point) []string {
	out := []string{}
	for _, p := range ps {
		out = append(out, fmt.Sprintf("%dx%d", p.X, p.Y))
	}
	return out
}

// draw draws the request's pictures, from refs when there are any (an edit), and answers them.
func (s *Server) draw(w http.ResponseWriter, r *http.Request, req imageRequest, refs []image.Image) {
	bad := func(msg string) { apiError(w, http.StatusBadRequest, "invalid_request_error", "", msg) }
	wd, ht, err := size(req.Size)
	switch {
	case strings.TrimSpace(req.Prompt) == "":
		bad("prompt is empty")
		return
	case err != nil:
		bad(err.Error())
		return
	case req.N < 0 || req.N > 10:
		bad("n is from 1 to 10")
		return
	case req.Background == "transparent":
		bad("background: transparent is not supported (the pictures are opaque)")
		return
	}
	n := max(req.N, 1)
	out := strings.ToLower(req.OutputFormat)
	switch out {
	case "", "png":
		out = "png"
	case "jpeg", "jpg":
		out = "jpeg"
	default:
		bad("output_format is png or jpeg")
		return
	}
	rf := req.ResponseFormat
	switch rf {
	case "":
		rf = "b64_json"
	case "b64_json", "url":
	default:
		bad("response_format is b64_json or url")
		return
	}
	en, v, ok := s.use(w, r, req.Model, catalog.KindImage)
	if !ok {
		return
	}
	defer s.done(en)
	g, ok := as[imager](w, en, v)
	if !ok {
		return
	}
	if len(refs) > 0 && !g.Edits() {
		bad(en.name + " does not draw from pictures: use a model that edits (FLUX.2 klein)")
		return
	}
	prompts := make([]string, n)
	for i := range prompts {
		prompts[i] = req.Prompt
	}
	o := imagegen.Options{References: refs, Width: wd, Height: ht, Seed: req.Seed, Steps: req.Steps,
		Negative: req.NegativePrompt, Guidance: req.Guidance, Batch: n}
	id := fmt.Sprintf("img-%d-%d", time.Now().Unix(), s.n.Add(1))
	s.logf("%s: %s, %d pictures, %d references, size %s", id, en.name, n, len(refs), cmpOr(req.Size, "auto"))
	var p *imagegen.Pictures
	err = s.roomy(en, func() (err error) { p, err = g.GenerateAll(r.Context(), prompts, o); return })
	if err != nil {
		if r.Context().Err() == nil {
			s.logf("%s: %v", id, err)
			code, typ := http.StatusInternalServerError, "server_error"
			if strings.Contains(err.Error(), "refuse") || strings.Contains(err.Error(), "size") {
				code, typ = http.StatusBadRequest, "invalid_request_error"
			}
			apiError(w, code, typ, "", err.Error())
		}
		return
	}
	s.logf("%s: %dx%d, %d steps, seeds %v, in %.1fs", id, p.Size.X, p.Size.Y, p.Steps, p.Seeds, p.Took.Seconds())
	data := []map[string]any{}
	for i, img := range p.Images {
		var buf bytes.Buffer
		if out == "jpeg" {
			q := 90
			if req.OutputCompression != nil {
				q = max(1, min(100, *req.OutputCompression))
			}
			err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: q})
		} else {
			err = png.Encode(&buf, img)
		}
		if err != nil {
			apiError(w, http.StatusInternalServerError, "server_error", "", err.Error())
			return
		}
		d := map[string]any{"revised_prompt": req.Prompt}
		if i < len(p.Seeds) {
			d["seed"] = p.Seeds[i]
		}
		if rf == "url" {
			name := randomName() + "." + map[string]string{"png": "png", "jpeg": "jpg"}[out]
			s.images.put(name, buf.Bytes())
			d["url"] = baseURL(r) + "/v1/images/files/" + name
		} else {
			d["b64_json"] = base64.StdEncoding.EncodeToString(buf.Bytes())
		}
		data = append(data, d)
	}
	writeJSON(w, http.StatusOK, map[string]any{"created": time.Now().Unix(), "data": data,
		"size": fmt.Sprintf("%dx%d", p.Size.X, p.Size.Y), "output_format": out})
}

// randomName is a picture's name at its URL: random, so that the URL alone is what lets one see
// it (it is served without an API key, Open).
func randomName() string {
	b := make([]byte, 16)
	rand.Read(b)
	return "img-" + hex.EncodeToString(b)
}

// baseURL is the server's address as the request reached it.
func baseURL(r *http.Request) string {
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	if p := r.Header.Get("X-Forwarded-Proto"); p == "http" || p == "https" {
		scheme = p
	}
	return scheme + "://" + r.Host
}

// pictures are the pictures kept for their URLs: the latest keptPictures, for an hour.
type pictures struct {
	mu    sync.Mutex
	order []string
	byKey map[string]kept
}

type kept struct {
	data []byte
	at   time.Time
}

const (
	keptPictures = 32
	keptFor      = time.Hour
)

func (p *pictures) put(name string, data []byte) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.byKey == nil {
		p.byKey = map[string]kept{}
	}
	p.byKey[name] = kept{data, time.Now()}
	p.order = append(p.order, name)
	for len(p.order) > keptPictures || len(p.order) > 0 && time.Since(p.byKey[p.order[0]].at) > keptFor {
		delete(p.byKey, p.order[0])
		p.order = p.order[1:]
	}
}

func (p *pictures) get(name string) ([]byte, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	k, ok := p.byKey[name]
	if !ok || time.Since(k.at) > keptFor {
		return nil, false
	}
	return k.data, true
}

func (s *Server) imageFile(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	data, ok := s.images.get(name)
	if !ok {
		apiError(w, http.StatusNotFound, "invalid_request_error", "not_found", "no picture "+name+" is kept here (the latest 32 are, for an hour)")
		return
	}
	ct := "image/png"
	if strings.HasSuffix(name, ".jpg") {
		ct = "image/jpeg"
	}
	w.Header().Set("Content-Type", ct)
	w.Write(data)
}
