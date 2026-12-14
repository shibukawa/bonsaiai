package chat

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The package of any other model compiled for an HTP (chat.QNNPack): what its role's Prepare
// made, as a folder that runs alone. Every role prepares through airole.Around on the Hexagon
// NPU (aroundQNN): a model whose recipe gives its packages a version (models.NAME.qualcomm.version)
// is taken from its package, here or in a source, in place of being prepared (no file of its
// repository downloaded, nothing converted, nothing compiled); bonsaiai-dev models package
// MODEL/qnn-ARCH prepares it as before and packs what that made (packQNNFiles):
//
//   - a program among the files (NAME.mlpackage) is compiled offline into a context behind a
//     manifest of its one part, which the loaders open as they open a program (runner.Open,
//     chain.Open: llm.ReadManifest); a manifest of several parts (NAME.parts.json) is retargeted
//     to its parts' contexts
//   - an export's folder is kept as it is laid out, each program in it compiled where it sits
//     (its loader builds NAME.mlpackage and finds the manifest beside: llm.ReadManifest takes
//     NAME.parts.json where no NAME.mlpackage is), its marks kept
//   - a file is kept; one of the model's repository comes with the small files beside it (the
//     configurations a run reads by their names), never its weights
//
// and package.json says where each of the role's files is in it. The chat models and the music
// models have packages of their own make (qnnprebuilt.go, internal/music qnn.go).

// qnnFilesFile describes a package of a role's files.
const qnnFilesFile = "package.json"

// qnnFilesLimit is the largest file of a model's repository a package takes beside the files a
// role names: its configurations and tokenizers, not its weights (which only a conversion reads).
var qnnFilesLimit int64 = 48 << 20

// qnnFiles is what qnnFilesFile holds: the files of the model's first role (Role), their paths
// relative to the package, and those of its other roles by their names (Roles: FLUX.2 klein's
// edits beside its pictures; the files of one export, held once).
type qnnFiles struct {
	Role   string              `json:"role"`
	Paths  map[string][]string `json:"paths"`
	Values map[string]string   `json:"values,omitempty"`
	Roles  map[string]qnnRole  `json:"roles,omitempty"`
	QNNPackInfo
}

// qnnRole is the files of another role of the model in a package.
type qnnRole struct {
	Paths  map[string][]string `json:"paths"`
	Values map[string]string   `json:"values,omitempty"`
}

func init() { airole.Around = aroundQNN }

// qnnFilesKinds are the kinds whose models are packaged as their role's files; the chat models'
// and the music models' packages are their own.
func qnnFilesModel(m Model) bool {
	return m.Targets[cache.QNNTarget] > 0 && m.Kind != KindChat && m.Kind != KindMusic
}

// aroundQNN is a role's Prepare on the Hexagon NPU for a model packaged as its files: the package
// compiled for this machine's HTP when there is one, else the role's own Prepare, whose files are
// packed when a package is being made (WithQNNPackage).
func aroundQNN(r *airole.Role, e airole.PrepareEnv) (airole.Files, error) {
	if e.NPU.Format != llm.BackendQNN || !qnnFilesModel(e.Base) || e.NPU.CPU(e.Model) {
		return r.Prepare(e)
	}
	// one package of the model for every role that runs it (airole.Every), named by the first's
	roles := airole.Every(e.Model)
	if len(roles) == 0 {
		roles = []*airole.Role{r}
	}
	k := qnnFilesPack(roles[0].Name, e.Model, e.Base)
	if len(roles) > 1 {
		// the roles it holds, in its key: a package of the first role's files alone (FLUX.2
		// klein's version 1) is not taken for the others'
		var names []string
		for _, o := range roles {
			names = append(names, o.Name)
		}
		k.Run["roles"] = strings.Join(names, " ")
	}
	arch, packing := packingQNN(e.Ctx)
	if !packing && GGMLRecipeOf(e.Base) != nil && GGMLHere() {
		// its text model on ggml's graphs (qualcomm.ggml): the role prepares it, taking what
		// else it needs from this package (QNNPackageFiles)
		return r.Prepare(e)
	}
	if !packing {
		if f, ok := takeQNNFiles(e.Ctx, k, r.Name, e.Dir, e.Log); ok {
			if f.Values["name"] == "" {
				f.SetValue("name", e.Base.Name) // the model's, for GGMLRecordUsable
			}
			return f, nil
		}
		return r.Prepare(e)
	}
	// each role prepared (the first's files are what this call returns), then packed together
	files := map[string]airole.Files{}
	var f airole.Files
	for _, o := range roles {
		of, err := o.Prepare(e)
		if err != nil {
			return f, fmt.Errorf("%s (%s): %w", e.Model.Name, o.Name, err)
		}
		files[o.Name] = of
		if o.Name == r.Name {
			f = of
		}
	}
	if _, ok := files[r.Name]; !ok {
		var err error
		if f, err = r.Prepare(e); err != nil {
			return f, err
		}
		files[r.Name] = f
	}
	if _, err := packQNNFiles(e.Ctx, k, roles[0].Name, e.Dir, arch, files, e.Log); err != nil {
		return f, err
	}
	return f, nil
}

// QNNPackageFiles is role's files of the package compiled for this machine's HTP of the model e
// prepares (aroundQNN's), here or from a source; false when there is none. A role whose model
// runs on ggml's graphs takes its encoders from it.
func QNNPackageFiles(e airole.PrepareEnv, role string) (airole.Files, bool) {
	if e.NPU.Format != llm.BackendQNN || !qnnFilesModel(e.Base) {
		return airole.Files{}, false
	}
	roles := airole.Every(e.Model)
	if len(roles) == 0 {
		return airole.Files{}, false
	}
	k := qnnFilesPack(roles[0].Name, e.Model, e.Base)
	if len(roles) > 1 {
		var names []string
		for _, o := range roles {
			names = append(names, o.Name)
		}
		k.Run["roles"] = strings.Join(names, " ")
	}
	return takeQNNFiles(e.Ctx, k, role, e.Dir, e.Log)
}

// qnnFilesPack names the package of role's files of model m, made by an app of the definitions'
// base (m itself for a model of the definitions): the role, and for a model of other settings
// than the definitions' a hash of them.
func qnnFilesPack(role string, m, base Model) QNNPack {
	run := map[string]string{"role": role}
	export := role
	if m.Name != base.Name || !maps.Equal(m.Settings, base.Settings) {
		raw, _ := json.Marshal(m.Settings) // a map's keys in order
		h := sha256.Sum256(append([]byte(m.Name+"\n"), raw...))
		run["model"], run["settings"] = m.Name, string(raw)
		export += "-" + hex.EncodeToString(h[:4])
	}
	return QNNPack{Model: base, Export: export, Run: run}
}

// readQNNFiles is role's files of the package at pkg, their paths in it.
func readQNNFiles(pkg, role string) (airole.Files, error) {
	var f airole.Files
	raw, err := os.ReadFile(filepath.Join(pkg, qnnFilesFile))
	if err != nil {
		return f, err
	}
	var pk qnnFiles
	if err := json.Unmarshal(raw, &pk); err != nil {
		return f, fmt.Errorf("%s: %w", qnnFilesFile, err)
	}
	paths, values := pk.Paths, pk.Values
	if role != pk.Role {
		o, ok := pk.Roles[role]
		if !ok {
			return f, fmt.Errorf("%s holds no files of the role %s", qnnFilesFile, role)
		}
		paths, values = o.Paths, o.Values
	}
	if len(paths) == 0 {
		return f, fmt.Errorf("%s names no files", qnnFilesFile)
	}
	for name, rels := range paths {
		var paths []string
		for _, rel := range rels {
			if !filepath.IsLocal(filepath.FromSlash(rel)) {
				return f, fmt.Errorf("%s: %q is not a path inside the package", qnnFilesFile, rel)
			}
			p := filepath.Join(pkg, filepath.FromSlash(rel))
			if !exists(p) && !exists(tokenizer.BinaryPath(p)) {
				return f, fmt.Errorf("%s names %s, which the package does not hold", qnnFilesFile, rel)
			}
			paths = append(paths, p)
		}
		f.Set(name, paths...)
	}
	for k, v := range values {
		f.SetValue(k, v)
	}
	return f, nil
}

// takeQNNFiles is the role's files of the package k compiled for this machine's HTP, here or
// from the first source that has it (TakeQNNPack).
func takeQNNFiles(ctx context.Context, k QNNPack, role, dir string, log io.Writer) (airole.Files, bool) {
	pkg, ok := TakeQNNPack(ctx, k, dir, func(pkg string) error { _, err := readQNNFiles(pkg, role); return err }, log)
	if !ok {
		return airole.Files{}, false
	}
	f, err := readQNNFiles(pkg, role)
	return f, err == nil
}

// packQNNFiles makes the package k of the files the roles' Prepare made for the Hexagon NPU (by
// the roles' names; role, the first, names the package), for the HTP's architecture arch, and
// puts it in the sources written back to (makeQNNPack). A path two roles name is held once. It
// returns the package's folder.
func packQNNFiles(ctx context.Context, k QNNPack, role, dir, arch string, files map[string]airole.Files, log io.Writer) (string, error) {
	pk := qnnFiles{Role: role}
	original := cache.Sub("original")
	return makeQNNPack(ctx, k, dir, arch, func(pkg string, add func(program, manifest string) error) error {
		l := &qnnLayout{pkg: pkg, add: add, original: original, placed: map[string]string{}, used: map[string]bool{}, log: log}
		for _, rn := range slices.Sorted(maps.Keys(files)) {
			f := files[rn]
			paths := map[string][]string{}
			for _, name := range slices.Sorted(maps.Keys(f.Paths)) {
				for _, p := range f.Paths[name] {
					rel, err := l.place(p)
					if err != nil {
						return fmt.Errorf("chat: %s: packing %s's %s (%s): %w", k.Model.Name, rn, name, p, err)
					}
					paths[name] = append(paths[name], rel)
				}
			}
			if rn == role {
				pk.Paths, pk.Values = paths, f.Values
				continue
			}
			if pk.Roles == nil {
				pk.Roles = map[string]qnnRole{}
			}
			pk.Roles[rn] = qnnRole{Paths: paths, Values: f.Values}
		}
		if pk.Paths == nil {
			return fmt.Errorf("chat: %s: no files of the role %s to pack", k.Model.Name, role)
		}
		return nil
	}, func(pkg string, info QNNPackInfo) error {
		pk.QNNPackInfo = info
		return WriteQNNPackFile(pkg, qnnFilesFile, pk)
	}, log)
}

// qnnLayout lays a role's files out in a package being made.
type qnnLayout struct {
	pkg      string
	add      func(program, manifest string) error
	original string            // the cache's folder of the models' repositories
	placed   map[string]string // a path here, and its place in the package
	used     map[string]bool   // the places taken at the package's top
	log      io.Writer
}

// top is a name not yet taken at the package's top for base.
func (l *qnnLayout) top(base string) string {
	name := base
	for i := 2; l.used[strings.ToLower(name)]; i++ {
		name = fmt.Sprintf("%d-%s", i, base)
	}
	l.used[strings.ToLower(name)] = true
	return name
}

// place puts the path p of a role's files in the package and returns where (relative, with
// slashes): a program compiled, a manifest retargeted, a folder kept as it is laid out with its
// programs compiled, a file kept.
func (l *qnnLayout) place(p string) (string, error) {
	p = filepath.Clean(p)
	if rel, ok := l.placed[p]; ok {
		return rel, nil
	}
	fi, err := os.Stat(p)
	if err != nil {
		// a tokenizer named by the file it was made from, of which only the binary file is here
		// (tokenizer.BinaryPath: what a run maps): the binary file, under the same name
		bin := tokenizer.BinaryPath(p)
		if bin == p || !exists(bin) {
			return "", err
		}
		at := "files/" + l.top(filepath.Base(filepath.Dir(p)))
		if err := linkOrCopy(bin, filepath.Join(l.pkg, filepath.FromSlash(at), filepath.Base(bin)), filepath.Base(bin), nil); err != nil {
			return "", err
		}
		rel := at + "/" + filepath.Base(p)
		l.placed[p] = rel
		return rel, nil
	}
	var rel string
	switch {
	case fi.IsDir() && filepath.Ext(p) == ".mlpackage":
		rel = "programs/" + l.top(QNNPackManifest(p))
		err = l.add(p, rel)
	case !fi.IsDir() && strings.HasSuffix(p, ".parts.json"):
		rel, err = l.manifest(p)
	case fi.IsDir():
		rel, err = l.folder(p)
	default:
		rel, err = l.file(p)
	}
	if err != nil {
		return "", err
	}
	l.placed[p] = rel
	return rel, nil
}

// manifest retargets the manifest of several parts at p to its parts' contexts, each compiled
// once (a part two manifests share is one context).
func (l *qnnLayout) manifest(p string) (string, error) {
	rel := "programs/" + l.top(filepath.Base(p))
	ctxOf := func(prog string) string {
		prog = filepath.Clean(prog)
		at, ok := l.placed[prog]
		if !ok {
			at = "programs/" + l.top(QNNPackManifest(prog))
			l.placed[prog] = at
		}
		return strings.TrimSuffix(filepath.Join(l.pkg, filepath.FromSlash(at)), ".parts.json") + ".qnn"
	}
	dst := filepath.Join(l.pkg, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	progs, err := llm.RetargetManifest(p, dst, ctxOf)
	if err != nil {
		return "", err
	}
	for _, prog := range progs {
		if err := l.add(prog, l.placed[filepath.Clean(prog)]); err != nil {
			return "", err
		}
	}
	return rel, nil
}

// folder keeps the folder p as it is laid out, under a name of its own at the package's top:
// each program in it (NAME.mlpackage) compiled where it sits, a mark (NAME.done) kept empty (it
// names the folder it was written for), the other files kept; of a model's repository only the
// small ones (qnnFilesLimit). A mark beside the folder is kept beside it.
func (l *qnnLayout) folder(p string) (string, error) {
	rel := "folders/" + l.top(filepath.Base(p))
	root := filepath.Join(l.pkg, filepath.FromSlash(rel))
	if err := os.MkdirAll(root, 0o755); err != nil {
		return "", err
	}
	small := l.inOriginal(p)
	err := filepath.WalkDir(p, func(src string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		sub, err := filepath.Rel(p, src)
		if err != nil || sub == "." {
			return err
		}
		dst := filepath.Join(root, sub)
		at := rel + "/" + filepath.ToSlash(sub)
		switch {
		case d.IsDir() && filepath.Ext(src) == ".mlpackage":
			man := strings.TrimSuffix(at, ".mlpackage") + ".parts.json"
			l.placed[filepath.Clean(src)] = man
			if err := l.add(src, man); err != nil {
				return err
			}
			return filepath.SkipDir
		case d.IsDir():
			if strings.HasSuffix(src, ".new") || strings.HasSuffix(src, ".part") || strings.HasPrefix(d.Name(), cache.QNNTarget+"-") {
				return filepath.SkipDir // what is being written, and the packages made here
			}
			return os.MkdirAll(dst, 0o755)
		case strings.HasSuffix(src, ".done"):
			return os.WriteFile(dst, nil, 0o644)
		case strings.HasSuffix(src, ".part") || strings.HasSuffix(src, ".tmp") || strings.HasSuffix(src, ".etag"):
			return nil
		}
		if small {
			if fi, err := d.Info(); err != nil || fi.Size() > qnnFilesLimit {
				return err
			}
		}
		l.placed[filepath.Clean(src)] = at
		return linkOrCopy(src, dst, filepath.Base(src), nil)
	})
	if err != nil {
		return "", err
	}
	if exists(p + ".done") {
		if err := os.WriteFile(root+".done", nil, 0o644); err != nil {
			return "", err
		}
	}
	return rel, nil
}

// inOriginal reports whether p is in a model's repository here (original/OWNER/NAME).
func (l *qnnLayout) inOriginal(p string) bool {
	rel, err := filepath.Rel(l.original, p)
	return err == nil && filepath.IsLocal(rel)
}

// repository is the folder of the model's repository p is in (original/OWNER/NAME), "" for a
// path elsewhere.
func (l *qnnLayout) repository(p string) string {
	rel, err := filepath.Rel(l.original, p)
	if err != nil || !filepath.IsLocal(rel) {
		return ""
	}
	parts := strings.Split(filepath.ToSlash(rel), "/")
	if len(parts) < 3 {
		return ""
	}
	return filepath.Join(l.original, parts[0], parts[1])
}

// file keeps the file p: one of a model's repository in that repository's folder kept as folder
// keeps it (its small files with it: a run reads the configurations beside the one it is given by
// their names), another under a folder of its own.
func (l *qnnLayout) file(p string) (string, error) {
	if repo := l.repository(p); repo != "" {
		at, err := l.place(repo)
		if err != nil {
			return "", err
		}
		sub, err := filepath.Rel(repo, p)
		if err != nil {
			return "", err
		}
		rel := at + "/" + filepath.ToSlash(sub)
		if _, ok := l.placed[p]; !ok {
			// larger than the repository's small files, but named by the role: kept
			if err := linkOrCopy(p, filepath.Join(l.pkg, filepath.FromSlash(rel)), filepath.Base(p), nil); err != nil {
				return "", err
			}
		}
		return rel, nil
	}
	rel := "files/" + l.top(filepath.Base(p))
	return rel, linkOrCopy(p, filepath.Join(l.pkg, filepath.FromSlash(rel)), filepath.Base(p), nil)
}
