package music

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// On Qualcomm's Hexagon NPU a music model runs from one package compiled for its HTP
// (chat.QNNPack, as the chat models' packages): the contexts of its six programs (the language
// model's two, SpectroStream's decoder and encoder, MusicCoCa's text and music sides), compiled
// offline, each behind a manifest of its one part, and what the host reads of the repository as
// an export for AMD's NPU holds it (writeAMDBundle: the checkpoint's tensors, MusicCoCa's host
// models as part files, the SentencePiece model, the text's table, the music's patches). A
// Snapdragon that takes it from a source downloads no file of the repository, converts nothing
// and compiles nothing; without one it converts and compiles as before (Prepare's programs in
// Dir/qnn). bonsaiai-dev models package MODEL/qnn makes it (PackQNN). This file is not hashed as
// the model's conversion (model-recipes.yaml leaves it out): it changes no program.

// qnnPackageFile describes a package: its programs' manifests, by the names of qnnPrograms.
const qnnPackageFile = "package.json"

// qnnPackage is what qnnPackageFile holds.
type qnnPackage struct {
	Programs map[string]string `json:"programs"`
	chat.QNNPackInfo
}

// qnnPrograms are the programs of a package, in the order they are compiled, by their names in
// qnnPackageFile, and the path of Paths each stands for.
func qnnPrograms(p *Paths) (names []string, at map[string]*string) {
	return []string{"temporal", "depth", "decoder", "encoder", "text", "music"},
		map[string]*string{"temporal": &p.Temporal, "depth": &p.Depth, "decoder": &p.Decoder, "encoder": &p.Encoder,
			"text": &p.TextProgram, "music": &p.MusicProgram}
}

// qnnPack names the package of model m with the language model in format ("": the recipe's).
func qnnPack(m chat.Model, format string) chat.QNNPack {
	export := "music"
	if format != "" {
		export += "-format-" + format
	}
	return chat.QNNPack{Model: m, Export: export, Run: map[string]string{"format": format}}
}

// readQNNPackage is the Paths of the package at pkg, of the model whose directory is dir: its
// programs the manifests of their contexts, the host's files the package's.
func readQNNPackage(pkg, dir string) (Paths, error) {
	raw, err := os.ReadFile(filepath.Join(pkg, qnnPackageFile))
	if err != nil {
		return Paths{}, err
	}
	var pk qnnPackage
	if err := json.Unmarshal(raw, &pk); err != nil {
		return Paths{}, fmt.Errorf("%s: %w", qnnPackageFile, err)
	}
	p := Paths{Dir: dir}
	names, at := qnnPrograms(&p)
	for _, name := range names {
		rel := pk.Programs[name]
		if rel == "" || !filepath.IsLocal(filepath.FromSlash(rel)) {
			return Paths{}, fmt.Errorf("%s names no program %s inside the package (%q)", qnnPackageFile, name, rel)
		}
		path := filepath.Join(pkg, filepath.FromSlash(rel))
		if _, err := os.Stat(path); err != nil {
			return Paths{}, fmt.Errorf("%s names %s, which the package does not hold", qnnPackageFile, rel)
		}
		*at[name] = path
	}
	if !AMDWhole(pkg) {
		return Paths{}, fmt.Errorf("%s does not hold what the host reads of the repository", filepath.Base(pkg))
	}
	UseAMDBundle(pkg, &p)
	return p, nil
}

// TakeQNN is the Paths of the package of model m (s: its directory and the language model's
// format) compiled for this machine's HTP: here, else from the first source that has it. false
// when there is none this machine's driver takes (Prepare then converts as before).
func TakeQNN(ctx context.Context, m chat.Model, s Setup) (Paths, bool) {
	pkg, ok := chat.TakeQNNPack(ctx, qnnPack(m, s.Format), s.Dir, func(pkg string) error {
		_, err := readQNNPackage(pkg, s.Dir)
		return err
	}, s.Log)
	if !ok {
		return Paths{}, false
	}
	p, err := readQNNPackage(pkg, s.Dir)
	return p, err == nil
}

// QNNParts are the parts of TakeQNN's package for a plan: here or in a source, nil for neither.
func QNNParts(ctx context.Context, m chat.Model, s Setup) []airole.Part {
	return chat.QNNPackParts(ctx, qnnPack(m, s.Format), s.Dir)
}

// PackQNN makes the package of model m for the HTP's architecture arch from what Prepare made
// ready as p for the Hexagon NPU (s: its Setup, with the text side, the audio style and the
// encoder; the repository's files are here, as Prepare downloaded them to convert), and puts it
// in the sources written back to. It returns the package's folder.
func PackQNN(ctx context.Context, m chat.Model, s Setup, p Paths, arch string) (string, error) {
	names, at := qnnPrograms(&p)
	pk := qnnPackage{Programs: map[string]string{}}
	var programs []string
	for _, name := range names {
		prog := *at[name]
		if filepath.Ext(prog) != ".mlpackage" {
			return "", fmt.Errorf("music: %s: the program %s (%q) is no Core ML package to compile for the HTP", m.Name, name, prog)
		}
		programs = append(programs, prog)
		pk.Programs[name] = chat.QNNPackManifest(prog)
	}
	checkpoint := s.Checkpoint()
	if checkpoint == "" {
		return "", fmt.Errorf("music: models.yaml gives model %s no files: checkpoint (its checkpoint in %s)", s.Name, s.Repo)
	}
	return chat.MakeQNNPack(ctx, qnnPack(m, s.Format), s.Dir, arch, programs, func(pkg string, info chat.QNNPackInfo) error {
		if err := writeAMDBundle(chat.RepoDir(s.Repo), checkpoint, pkg); err != nil {
			return err
		}
		pk.QNNPackInfo = info
		return chat.WriteQNNPackFile(pkg, qnnPackageFile, pk)
	}, s.Log)
}
