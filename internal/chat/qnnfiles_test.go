package chat

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
)

// A role's files are laid out in a package so that it runs alone: a program compiled behind its
// manifest, an export's folder kept as it is with its programs compiled where they sit, a file of
// the model's repository with the small files beside it and none of its weights.
func TestQNNLayout(t *testing.T) {
	defer func(was int64) { qnnFilesLimit = was }(qnnFilesLimit)
	qnnFilesLimit = 1000
	big := int(qnnFilesLimit) + 1
	root := t.TempDir()
	write := func(rel string, size int) string {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, size), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// a model's directory: two programs, an export with a program in a size's folder and its marks
	write("models/M/qnn/enc.mlpackage/Manifest.json", 1)
	write("models/M/qnn/dec.mlpackage/Manifest.json", 1)
	write("models/M/x-v1.qnn/model.json", 2)
	write("models/M/x-v1.qnn/504x504/vit.mlpackage/Manifest.json", 1)
	write("models/M/x-v1.qnn/504x504/model.json", 2)
	write("models/M/x-v1.qnn/504x504.done", 9)
	write("models/M/x-v1.qnn/text/embed.bin", big) // a large file of an export is kept
	write("models/M/x-v1.qnn.done", 9)
	write("models/M/x-v1.qnn/half.part", 3)
	tables := write("models/M/tables.safetensors", 5)
	// its repository: the configuration a role names, small files beside it, and the weights
	config := write("original/o/m/config.json", 3)
	write("original/o/m/generation_config.json", 3)
	write("original/o/m/audio/config.json", 3)
	write("original/o/m/model.safetensors", big)
	write("original/o/m/model.safetensors.part", 3)

	pkg := filepath.Join(root, "pkg")
	var added []string
	l := &qnnLayout{pkg: pkg, original: filepath.Join(root, "original"), placed: map[string]string{}, used: map[string]bool{},
		add: func(program, manifest string) error {
			rel, _ := filepath.Rel(root, program)
			added = append(added, filepath.ToSlash(rel)+" -> "+manifest)
			return nil
		}}
	at := func(rel string) string { return filepath.Join(root, filepath.FromSlash(rel)) }
	for p, want := range map[string]string{
		at("models/M/qnn/enc.mlpackage"): "programs/enc.parts.json",
		at("models/M/qnn/dec.mlpackage"): "programs/dec.parts.json",
		at("models/M/x-v1.qnn"):          "folders/x-v1.qnn",
		tables:                           "files/tables.safetensors",
		config:                           "folders/m/config.json",
		at("original/o/m"):               "folders/m",
	} {
		got, err := l.place(p)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		if got != want {
			t.Errorf("%s is at %s, want %s", p, got, want)
		}
		if again, _ := l.place(p); again != got {
			t.Errorf("%s placed twice: %s, %s", p, got, again)
		}
	}
	slices.Sort(added)
	if want := []string{
		"models/M/qnn/dec.mlpackage -> programs/dec.parts.json",
		"models/M/qnn/enc.mlpackage -> programs/enc.parts.json",
		"models/M/x-v1.qnn/504x504/vit.mlpackage -> folders/x-v1.qnn/504x504/vit.parts.json",
	}; !slices.Equal(added, want) {
		t.Errorf("compiled:\n%s\nwant:\n%s", strings.Join(added, "\n"), strings.Join(want, "\n"))
	}
	for rel, size := range map[string]int64{
		"folders/x-v1.qnn/model.json":         2,
		"folders/x-v1.qnn/504x504/model.json": 2,
		"folders/x-v1.qnn/504x504.done":       0, // a mark names the folder it was written for: kept empty
		"folders/x-v1.qnn.done":               0,
		"folders/x-v1.qnn/text/embed.bin":     int64(big),
		"files/tables.safetensors":            5,
		"folders/m/config.json":               3,
		"folders/m/generation_config.json":    3,
		"folders/m/audio/config.json":         3,
	} {
		fi, err := os.Stat(filepath.Join(pkg, filepath.FromSlash(rel)))
		if err != nil {
			t.Errorf("the package lacks %s: %v", rel, err)
		} else if fi.Size() != size {
			t.Errorf("%s is %d bytes, want %d", rel, fi.Size(), size)
		}
	}
	for _, rel := range []string{
		"folders/m/model.safetensors",             // the repository's weights: only a conversion reads them
		"folders/m/model.safetensors.part",        // what is being downloaded
		"folders/x-v1.qnn/half.part",              // what is being written
		"folders/x-v1.qnn/504x504/vit.mlpackage",  // the program is its context
		"folders/x-v1.qnn/504x504/vit.parts.json", // (written by add, not here)
	} {
		if _, err := os.Stat(filepath.Join(pkg, filepath.FromSlash(rel))); err == nil {
			t.Errorf("the package holds %s", rel)
		}
	}
	// a file of the repository larger than its small files, but named by the role, is kept
	weights := write("original/o/m/big.bin", big)
	if got, err := l.place(weights); err != nil || got != "folders/m/big.bin" {
		t.Fatalf("%s, %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(pkg, "folders", "m", "big.bin")); err != nil {
		t.Error(err)
	}
	// a tokenizer named by the file it was made from, only its binary file here: that one, under
	// the name the role gave
	write("tokenizers/o/m/tokenizer/tokenizer.tok", 4)
	if got, err := l.place(at("tokenizers/o/m/tokenizer/tokenizer.json")); err != nil || got != "files/tokenizer/tokenizer.json" {
		t.Fatalf("%s, %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(pkg, "files", "tokenizer", "tokenizer.tok")); err != nil {
		t.Error(err)
	}
	if _, err := l.place(at("tokenizers/o/m/none.json")); err == nil {
		t.Error("a file that is not here was placed")
	}
	// two files of one name: each a place of its own
	other := write("models/N/tables.safetensors", 7)
	if got, _ := l.place(other); got != "files/2-tables.safetensors" {
		t.Errorf("a second tables.safetensors at %s", got)
	}
}

// What describes a package gives the role its files back, inside the package and nowhere else.
func TestReadQNNFiles(t *testing.T) {
	pkg := t.TempDir()
	if err := os.MkdirAll(filepath.Join(pkg, "folders", "x.qnn"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkg, "tables"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkg, "tokenizer.tok"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	pk := qnnFiles{Role: "label", Paths: map[string][]string{"export": {"folders/x.qnn"}, "weights": {"tables"}, "tokenizer": {"tokenizer.json"}}, Values: map[string]string{"format": "qnn"}}
	if err := WriteQNNPackFile(pkg, qnnFilesFile, pk); err != nil {
		t.Fatal(err)
	}
	f, err := readQNNFiles(pkg, "label")
	if err != nil {
		t.Fatal(err)
	}
	if f.Path("export") != filepath.Join(pkg, "folders", "x.qnn") || f.Path("weights") != filepath.Join(pkg, "tables") || f.Values["format"] != "qnn" {
		t.Errorf("%+v", f)
	}
	// another role of the model, in the same package
	pk.Roles = map[string]qnnRole{"label-embed": {Paths: map[string][]string{"export": {"folders/x.qnn"}}, Values: map[string]string{"k": "v"}}}
	if err := WriteQNNPackFile(pkg, qnnFilesFile, pk); err != nil {
		t.Fatal(err)
	}
	if o, err := readQNNFiles(pkg, "label-embed"); err != nil || o.Path("export") != filepath.Join(pkg, "folders", "x.qnn") || o.Values["k"] != "v" || o.Path("weights") != "" {
		t.Errorf("another role: %+v, %v", o, err)
	}
	if _, err := readQNNFiles(pkg, "depth"); err == nil {
		t.Error("a role the package holds no files of was read")
	}
	pk.Roles = nil
	for name, paths := range map[string]map[string][]string{
		"a path outside":  {"export": {"../x"}},
		"a file not held": {"export": {"folders/y.qnn"}},
		"no files":        {},
	} {
		pk.Paths = paths
		if err := WriteQNNPackFile(pkg, qnnFilesFile, pk); err != nil {
			t.Fatal(err)
		}
		if _, err := readQNNFiles(pkg, "label"); err == nil {
			t.Errorf("%s: read", name)
		}
	}
}

// Only a model whose recipe gives its packages a version is packaged as its role's files, and
// not the kinds with packages of their own; an app's model of other settings has a package of
// its own name.
func TestQNNFilesPack(t *testing.T) {
	versioned := map[string]int{cache.QNNTarget: 1}
	for _, c := range []struct {
		m    Model
		want bool
	}{
		{Model{Name: "D", Kind: KindDepth, Targets: versioned}, true},
		{Model{Name: "D", Kind: KindDepth}, false},
		{Model{Name: "C", Kind: KindChat, Targets: versioned}, false},
		{Model{Name: "M", Kind: KindMusic, Targets: versioned}, false},
	} {
		if got := qnnFilesModel(c.m); got != c.want {
			t.Errorf("%s (%s, %v): %v", c.m.Name, c.m.Kind, c.m.Targets, got)
		}
	}
	base := Model{Name: "D", Kind: KindDepth, Targets: versioned}
	k := qnnFilesPack("depth", base, base)
	if k.Export != "depth" || k.Model.Name != "D" || k.Run["role"] != "depth" {
		t.Errorf("%+v", k)
	}
	app := base
	app.Name, app.Settings = "D+1a2b", map[string]string{"format": "int8"}
	o := qnnFilesPack("depth", app, base)
	if !strings.HasPrefix(o.Export, "depth-") || o.Export == k.Export || o.Model.Name != "D" || o.Run["settings"] == "" {
		t.Errorf("an app's model: %+v", o)
	}
	var f airole.Files
	f.Set("export", "x")
	if len(f.Paths) != 1 {
		t.Fatal("files")
	}
}
