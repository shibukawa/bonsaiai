package llm

import "fmt"

// RetargetManifest writes the manifest at src (out.parts.json) at dst with each program's path
// the one to gives for it (of its path as src names it, made absolute): a model's programs in
// another form, such as the compiled contexts of a qnn-ARCH package. It returns the programs'
// paths as src names them, once each, in order. A model cut at its experts is refused: their
// programs and weights are not programs to.
func RetargetManifest(src, dst string, to func(string) string) ([]string, error) {
	m, err := readManifest(src)
	if err != nil {
		return nil, err
	}
	if m.Experts != nil {
		return nil, fmt.Errorf("llm: %s: the programs of a model cut at its experts are not retargeted", src)
	}
	var from []string
	seen := map[string]bool{}
	move := func(parts []PartRecord) {
		for i := range parts {
			if !seen[parts[i].Path] {
				seen[parts[i].Path] = true
				from = append(from, parts[i].Path)
			}
			parts[i].Path = to(parts[i].Path)
		}
	}
	move(m.Parts)
	for _, t := range m.Tiers {
		move(t.Parts)
	}
	for _, r := range []*PartRecord{m.Attention, m.Mass} {
		if r != nil {
			a := []PartRecord{*r}
			move(a)
			*r = a[0]
		}
	}
	move(m.Smaller)
	return from, WriteManifest(dst, m)
}
