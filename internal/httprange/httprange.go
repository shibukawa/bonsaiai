// Package httprange reads a file over HTTP by ranges (io.ReaderAt), as the writers that read a
// checkpoint from its repository without storing it whole (a GGUF of tens of GB) need.
package httprange

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Piece and Jobs are a read's pieces and how many go at once.
const (
	Piece = 32 << 20
	Jobs  = 8
)

// Reader reads URL's bytes by ranges.
type Reader struct {
	Ctx context.Context
	URL string
}

// IsURL reports whether p is an http(s) URL.
func IsURL(p string) bool { return strings.HasPrefix(p, "https://") || strings.HasPrefix(p, "http://") }

// ReadAt reads len(p) bytes at off: in pieces of Piece, Jobs at once, each tried 5 times.
func (r *Reader) ReadAt(p []byte, off int64) (int, error) {
	ctx := r.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	n := (len(p) + Piece - 1) / Piece
	errs := make([]error, n)
	next := make(chan int)
	var wg sync.WaitGroup
	for range min(Jobs, n) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				b := p[i*Piece : min(len(p), (i+1)*Piece)]
				from := off + int64(i*Piece)
				for try := range 5 {
					body, err := Get(ctx, r.URL, from, from+int64(len(b))-1)
					if err == nil {
						_, err = io.ReadFull(body, b)
						body.Close()
					}
					if errs[i] = err; err == nil || try == 4 {
						break
					}
				}
			}
		}()
	}
	for i := range n {
		next <- i
	}
	close(next)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return 0, fmt.Errorf("httprange: %s at %d: %w", r.URL, off, err)
		}
	}
	return len(p), nil
}

// Get is the body of bytes from to to (to < 0: to the end) of url, tried 6 times.
func Get(ctx context.Context, url string, from, to int64) (io.ReadCloser, error) {
	var last error
	for try := range 6 {
		req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
		if err != nil {
			return nil, err
		}
		if to >= 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, to))
		} else {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", from))
		}
		resp, err := http.DefaultClient.Do(req)
		if err == nil && resp.StatusCode == http.StatusPartialContent {
			return resp.Body, nil
		}
		if err == nil {
			resp.Body.Close()
			err = fmt.Errorf("%s", resp.Status)
		}
		last = err
		time.Sleep(time.Duration(try+1) * 2 * time.Second)
	}
	return nil, fmt.Errorf("httprange: %s: %w", url, last)
}
