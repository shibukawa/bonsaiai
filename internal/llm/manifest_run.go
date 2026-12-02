package llm

// What reads an export's manifest and programs to run them, apart from manifest.go, which is in
// every model's Core AI CodeHash (model-recipes.yaml apple.code): a change here changes no export.

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/ovir"
)

// ReadManifest reads the parts of a model: a manifest (out.parts.json), or one package, which is
// then its only part. The parts' paths are returned relative to the working directory, and the
// experts' checkpoint is this machine's (localCheckpoint).
func ReadManifest(path string) (*Manifest, error) {
	m, err := readManifest(path)
	if err != nil {
		return nil, err
	}
	if e := m.Experts; e != nil && e.Host != nil && filepath.IsAbs(e.Host.Checkpoint) {
		e.Host.Checkpoint = localCheckpoint(e.Host.Checkpoint)
	}
	return m, nil
}

// SplitFunction splits a program's path PATH.aimodel#NAME (a function of a Core AI program with
// several, WriteAIFunctions) into the program's path and the function's name, or returns path and
// "" for any other.
func SplitFunction(path string) (string, string) {
	if i := strings.LastIndexByte(path, '#'); i > 0 && strings.EqualFold(filepath.Ext(path[:i]), ".aimodel") && i+1 < len(path) {
		return path[:i], path[i+1:]
	}
	return path, ""
}

// ReadMeta returns the metadata of a model's parts (MetaArch, MetaParam...): the manifest's, or
// else the first part's own, a package's user defined metadata or an IR's rt_info.
func ReadMeta(m *Manifest) (map[string]string, error) {
	if len(m.Meta) > 0 {
		return UpgradeMeta(m.Meta), nil
	}
	parts := m.Tiered()[0].Parts
	if len(parts) == 0 {
		return nil, errors.New("llm: no parts")
	}
	path, _ := SplitFunction(parts[0].Path)
	if strings.EqualFold(filepath.Ext(path), ".xml") {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		rt, err := ovir.ReadRTInfo(raw)
		if err != nil {
			return nil, err
		}
		meta := map[string]string{}
		for k, v := range rt {
			if strings.HasPrefix(k, metaPrefix) || strings.HasPrefix(k, legacyMetaPrefix) {
				meta[k] = v
			}
		}
		return UpgradeMeta(meta), nil
	}
	if strings.EqualFold(filepath.Ext(path), ".aimodel") {
		meta := map[string]string{}
		raw, err := os.ReadFile(filepath.Join(path, MetaFile))
		if errors.Is(err, os.ErrNotExist) {
			return meta, nil
		}
		if err == nil {
			err = json.Unmarshal(raw, &meta)
		}
		return UpgradeMeta(meta), err
	}
	pkg, err := mlpackage.ReadModel(path)
	if err != nil {
		return nil, err
	}
	return UpgradeMeta(pkg.GetDescription().GetMetadata().GetUserDefined()), nil
}

// The prefix of the metadata keys (MetaArch...), and the one of the programs made while bonsaiai
// was hwnpu: the sources and Hugging Face keep those as they were made (pinned by their bytes).
const (
	metaPrefix       = "com.github.shibukawa.bonsaiai."
	legacyMetaPrefix = "com.github.shibukawa.hwnpu."
)

// UpgradeMeta returns meta with each key of legacyMetaPrefix also under metaPrefix (a key of
// metaPrefix wins), so that a program made before the rename reads the same. meta itself is not
// changed.
func UpgradeMeta(meta map[string]string) map[string]string {
	var out map[string]string
	for k, v := range meta {
		rest, ok := strings.CutPrefix(k, legacyMetaPrefix)
		if !ok {
			continue
		}
		if out == nil {
			out = make(map[string]string, len(meta))
			for k2, v2 := range meta {
				out[k2] = v2
			}
		}
		if _, has := meta[metaPrefix+rest]; !has {
			out[metaPrefix+rest] = v
		}
	}
	if out == nil {
		return meta
	}
	return out
}

// ProgramBytes is the size on disk of the programs that loading the model at path loads (a
// manifest's first tier with its attention programs, or a single package): what a load's bar
// goes by (console.NewLoadBar). 0 when the manifest cannot be read.
func ProgramBytes(path string) int64 {
	m, err := ReadManifest(path)
	if err != nil {
		return 0
	}
	var n int64
	for _, p := range m.Tiered()[0].Parts {
		n += PartBytes(p.Path)
	}
	for _, r := range []*PartRecord{m.Attention, m.Mass} {
		if r != nil {
			n += PartBytes(r.Path)
		}
	}
	for _, r := range m.Smaller {
		n += PartBytes(r.Path)
	}
	if e := m.Experts; e != nil && e.Host == nil {
		n += PartBytes(e.Program.Path)
		for _, r := range e.Rows {
			n += PartBytes(r.Path)
		}
		if fi, err := os.Stat(e.Weights); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// PartBytes is the size on disk of one program: a package's or an .aimodel's files (of all its
// functions, for PROGRAM.aimodel#NAME), or an IR's .xml with its .bin.
func PartBytes(path string) int64 {
	path, _ = SplitFunction(path)
	var n int64
	filepath.WalkDir(path, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	if strings.EqualFold(filepath.Ext(path), ".xml") {
		if fi, err := os.Stat(strings.TrimSuffix(path, filepath.Ext(path)) + ".bin"); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// localCheckpoint is the checkpoint a manifest's experts run from (experts.HostRecord) on this
// machine. The conversion records the absolute path it read the checkpoint from, which is in the
// cache of the machine that converted it: an export shared through the sources (or Hugging Face)
// names another user's cache. A path that is not here is taken to the same place under this
// machine's cache (its original/, derived/ or experts/ and what follows: an export converted
// from the pack names the pack); else it is kept, for the error.
//
// The pack of the checkpoint's experts (experts.WritePack, in the cache's experts/OWNER/NAME:
// what a machine that prepares the model takes from the sources in place of the checkpoint) is
// taken first when it is here: the same tensors, in one file mapped whole.
func localCheckpoint(p string) string {
	slash := filepath.ToSlash(p)
	if at := strings.LastIndex(slash, "/original/"); at >= 0 {
		if parts := strings.SplitN(slash[at+len("/original/"):], "/", 3); len(parts) == 3 {
			pack := filepath.Join(cache.Root(), "experts", parts[0], parts[1], experts.PackFile)
			if _, err := os.Stat(pack); err == nil {
				return pack
			}
		}
	}
	if _, err := os.Stat(p); err == nil {
		return p
	}
	at := -1
	for _, dir := range []string{"/original/", "/derived/", "/experts/"} {
		at = max(at, strings.LastIndex(slash, dir))
	}
	if at < 0 {
		return p
	}
	local := filepath.Join(cache.Root(), filepath.FromSlash(slash[at+1:]))
	if _, err := os.Stat(local); err != nil {
		return p
	}
	return local
}
