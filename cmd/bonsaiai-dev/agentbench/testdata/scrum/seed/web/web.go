// Package web holds the page the service serves at /: plain HTML, CSS and JavaScript that
// talk to the API.
package web

import (
	"embed"
	"net/http"
)

//go:embed index.html app.js style.css
var files embed.FS

// Handler serves the page and its files.
func Handler() http.Handler {
	return http.FileServerFS(files)
}
