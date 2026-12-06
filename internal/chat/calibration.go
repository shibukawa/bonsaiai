package chat

import (
	"context"
	"fmt"
	"io"
	"strings"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// CalibrationRole is the role of a model's activation statistics in models.yaml: the repository
// (with: {calibration: hf:OWNER/NAME}), the file in it (files: {calibration: [FILE]}) and its
// SHA-256 (sha256: {calibration/FILE: DIGEST}). The statistics (E[x^2] of each matrix's inputs,
// tools/ref --stats) are what a conversion fits a DiT's lut8 tables to: a file of bonsaiai's in
// the sources, not on Hugging Face. A model that defines none has its tables spaced evenly, and
// its exports' names say so (no "x2"): the definitions decide, not what a machine holds.
const CalibrationRole = "calibration"

// Calibration is model name's activation statistics as models.yaml defines them (CalibrationRole,
// of the model ctx is for, else the definitions' of that name): the repository, the file and its
// SHA-256; ok false when it defines none.
func Calibration(ctx context.Context, name string) (repo, file, sum string, ok bool) {
	m, found := ModelIn(ctx)
	if !found || m.Name != name {
		if m, found = Lookup(name); !found {
			return "", "", "", false
		}
	}
	repo, fs := m.With[CalibrationRole], m.RepoFiles[CalibrationRole]
	if repo == "" || len(fs) == 0 {
		return "", "", "", false
	}
	return repo, fs[0], strings.ToLower(m.SHA256[CalibrationRole+"/"+fs[0]]), true
}

// FetchCalibration is the path of model name's activation statistics (Calibration), fetched from
// the sources: "" when the definitions give none, an error when they give one no source has or of
// another SHA-256 (an export named as fitted would not be).
func FetchCalibration(ctx context.Context, name string) (string, error) {
	repo, file, sum, ok := Calibration(ctx, name)
	if !ok {
		return "", nil
	}
	p, err := Fetch(ctx, repo, file, io.Discard)
	if err != nil {
		return "", fmt.Errorf("chat: %s's activation statistics (%s of %s, models.yaml with: %s): %w", name, file, repo, CalibrationRole, err)
	}
	if sum == "" {
		return "", fmt.Errorf("chat: models.yaml pins no sha256 of %s's activation statistics (sha256: %s/%s)", name, CalibrationRole, file)
	}
	got, err := shared.FileSHA256(p)
	if err != nil {
		return "", err
	}
	if got != sum {
		return "", fmt.Errorf("chat: %s of %s is not the activation statistics models.yaml pins for %s (SHA-256 %s, want %s)", file, repo, name, got, sum)
	}
	return p, nil
}
