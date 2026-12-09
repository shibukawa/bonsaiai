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
		// a model cut at its experts (the Hexagon NPU's packages of Qwen4-35B-A3B): its experts
		// are not the package's, the machine that runs it has them (a pack in internal/lowbit's
		// formats, chain.Options.ExpertsPack), so the path of the builder's file goes
		if m.Experts.Host == nil {
			return nil, fmt.Errorf("llm: %s: the experts of a model cut at them are not the host's", src)
		}
		e, h := *m.Experts, *m.Experts.Host
		h.Checkpoint, e.Host = "", &h
		m.Experts = &e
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
