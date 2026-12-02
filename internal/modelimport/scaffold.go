package modelimport

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/goccy/go-yaml"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// ScaffoldOptions name the model an entry defines.
type ScaffoldOptions struct {
	// Name is the model's name, "" for the repository's.
	Name string
	// Tag puts the model in its family as FAMILY:TAG ("": none, so that the family's pick
	// without a tag never becomes it).
	Tag string
	// Today is the day written in the entry's comment (YYYY-MM-DD), "" for today.
	Today string
	// Force writes the entry of a model whose chat template or special tokens differ from the
	// model it extends' (Differs), the differences in a comment: bonsaiai runs it with the chat
	// format of its structure.
	Force bool
}

var nameRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._+-]*$`)

// openLicenses and nonCommercial are the classes of the SPDX ids a card often gives
// (catalog.License.Class); another's class is the user's to write.
var (
	openLicenses  = []string{"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "unlicense"}
	nonCommercial = []string{"cc-by-nc-4.0", "cc-by-nc-sa-4.0", "cc-by-nc-nd-4.0"}
)

// Scaffold is the entry of the model r inspected as models.yaml's models writes it (indented by
// two spaces), its differences over r.Base, and the model's name. r must be of Definition (or
// Differs, with o.Force).
func Scaffold(r *Report, o ScaffoldOptions) (entry, name string, err error) {
	switch {
	case r.Verdict == Differs && !o.Force:
		return "", "", fmt.Errorf("%s: its chat template or special tokens are not %s's (models inspect shows them): --force writes it all the same, run with %s's chat format", r.Ref, r.Base, r.Base)
	case r.Verdict != Definition && r.Verdict != Differs:
		return "", "", fmt.Errorf("%s: %s, not a definition (models inspect says why)", r.Ref, r.Verdict)
	}
	if r.Base == "" {
		return "", "", fmt.Errorf("%s: no model of %s in the definitions to extend: write its entry by hand (docs/model-table.md)", r.Ref, r.Arch)
	}
	name = o.Name
	if name == "" {
		name = r.Ref.Name()
	}
	if !nameRE.MatchString(name) {
		return "", "", fmt.Errorf("%q is not a model's name (letters, digits, . _ + -)", name)
	}
	if _, ok := chat.Lookup(name); ok {
		return "", "", fmt.Errorf("the definitions have a model %s already: --name another", name)
	}
	base, _ := chat.Lookup(r.Base)
	today := o.Today
	if today == "" {
		today = time.Now().Format(time.DateOnly)
	}
	var b strings.Builder
	line := func(indent int, format string, args ...any) {
		b.WriteString(strings.Repeat(" ", indent) + fmt.Sprintf(format, args...) + "\n")
	}
	line(2, "%s:", name)
	line(4, "# bonsaiai-dev models new, %s (%s)", r.Ref.Repo, today)
	for _, c := range r.Checks {
		if !c.OK {
			line(4, "# --force: %s %s (run with the chat format of %s)", c.What, cut(c.Result, 160), r.Base)
		}
	}
	line(4, "extends: %s", r.Base)
	if o.Tag != "" {
		line(4, "tag: %s", quote(o.Tag))
	}
	line(4, "from: hf:%s@%s", r.Ref.Repo, r.Info.Commit)
	var pinned []RepoFile
	for _, f := range r.Files {
		if f.SHA256 != "" {
			pinned = append(pinned, f)
		}
	}
	if len(pinned) > 0 {
		line(4, "sha256:")
		for _, f := range pinned {
			line(6, "%s: %s", quote(f.Name), f.SHA256)
		}
	}
	if l, note := license(r, base.License); l != "" {
		line(4, "license: %s%s", l, note)
	}
	if !r.SimilarSize() {
		est := fmt.Sprintf("  # estimated from %s by the parameters (%.2fB against %.2fB): models try --write measures it", r.Base, float64(r.Params)/1e9, float64(r.BaseParams)/1e9)
		if len(r.Memory) > 0 {
			line(4, "memory: %s%s", flow(r.Memory), est)
		}
		if len(r.Bytes) > 0 {
			line(4, "bytes: %s  # estimated, as memory", flow(r.Bytes))
		}
		if len(r.Disk) > 0 {
			line(4, "disk: %s  # estimated, as memory", flow(r.Disk))
		}
	}
	line(4, "about: %s", quote(fmt.Sprintf("%s (extends %s)", r.Ref.Repo, r.Base)))
	return b.String(), name, nil
}

// license is the license: field when the card's is not base's, with a comment for what to
// check; "" when it is base's (extends takes it).
func license(r *Report, base catalog.License) (string, string) {
	id := strings.ToLower(r.Info.License)
	if id == "other" && r.Info.LicenseName != "" {
		id = r.Info.LicenseName
	}
	if id == "" {
		return "", ""
	}
	if strings.EqualFold(id, base.ID) {
		return "", ""
	}
	u := r.Info.LicenseLink
	if u == "" || !strings.HasPrefix(u, "http") {
		u = "https://huggingface.co/" + r.Ref.Repo
	}
	fields := fmt.Sprintf("id: %s, url: %s", quote(id), quote(u))
	switch {
	case slices.Contains(openLicenses, id):
		return "{" + fields + ", class: open}", ""
	case slices.Contains(nonCommercial, id):
		return "{" + fields + ", class: non-commercial}", ""
	}
	return "{" + fields + "}", "  # write its class (open, conditional, non-commercial) and terms from the license"
}

func flow(p catalog.PerVendor) string {
	if v, ok := p[""]; ok && len(p) == 1 {
		return fmt.Sprintf("%.4g", v)
	}
	var out []string
	for _, k := range slices.Sorted(func(yield func(string) bool) {
		for k := range p {
			if !yield(k) {
				return
			}
		}
	}) {
		out = append(out, fmt.Sprintf("%s: %.4g", k, p[k]))
	}
	return "{" + strings.Join(out, ", ") + "}"
}

// quote is s as a YAML string (JSON's quoting, which YAML reads).
func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

var topKey = regexp.MustCompile(`^[A-Za-z_][^:#]*:`)

// AddEntry puts entry (Scaffold's) at the end of the models of the definition file path, made
// with version 1 when it is not there, keeping what the file has. Then the definitions are read
// with it as the commands read them; when they fail the file is put back as it was.
func AddEntry(path, name, entry string, log io.Writer) error {
	old, err := os.ReadFile(path)
	existed := err == nil
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	var text string
	if !existed || strings.TrimSpace(string(old)) == "" {
		text = fmt.Sprintf("version: %d\nmodels:\n%s", chat.TableVersion, entry)
	} else {
		var f struct {
			Models map[string]any `yaml:"models"`
		}
		if err := yaml.Unmarshal(old, &f); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		if _, ok := f.Models[name]; ok {
			return fmt.Errorf("%s has a model %s already", path, name)
		}
		if text, err = insertModel(string(old), entry); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		return err
	}
	if err := reload(path, log); err != nil {
		if existed {
			os.WriteFile(path, old, 0o644)
			reload(path, nil)
		} else {
			os.Remove(path)
			reload("", nil)
		}
		return fmt.Errorf("the definitions with the new entry: %w (%s is left as it was)", err, path)
	}
	return nil
}

// insertModel is text with entry at the end of its models: block, or a block of it added.
func insertModel(text, entry string) (string, error) {
	lines := strings.SplitAfter(text, "\n")
	start := -1
	for i, l := range lines {
		if strings.HasPrefix(l, "models:") {
			if rest := strings.TrimSpace(strings.TrimPrefix(l, "models:")); rest != "" && !strings.HasPrefix(rest, "#") {
				return "", errors.New("models: is written on one line: write it as a block to add to it")
			}
			start = i
			break
		}
	}
	if !strings.HasSuffix(text, "\n") {
		text += "\n"
		lines = strings.SplitAfter(text, "\n")
	}
	if start < 0 {
		return text + "models:\n" + entry, nil
	}
	end := len(lines)
	for i := start + 1; i < len(lines); i++ {
		if topKey.MatchString(lines[i]) {
			end = i
			break
		}
	}
	// before the blank lines and comments that lead to the next key
	for end > start+1 && end < len(lines) {
		t := strings.TrimSpace(lines[end-1])
		if t != "" && !strings.HasPrefix(lines[end-1], "#") {
			break
		}
		end--
	}
	return strings.Join(lines[:end], "") + entry + strings.Join(lines[end:], ""), nil
}

// reload reads the definitions as the commands do, with path when it is not one of the files
// they read anyway.
func reload(path string, log io.Writer) error {
	var files []string
	if path != "" && !slices.Contains(readAnyway(), path) {
		files = []string{path}
	}
	return chat.LoadModels(files, true, log)
}

func readAnyway() []string {
	out := []string{chat.UserModelsFile(), chat.SystemModelsFile()}
	for _, p := range filepath.SplitList(os.Getenv(chat.ModelsEnv)) {
		out = append(out, strings.TrimSpace(p))
	}
	return out
}
