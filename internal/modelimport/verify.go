package modelimport

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// VerifyOptions say how much Verify reads.
type VerifyOptions struct {
	// Weights downloads the checkpoint and checks its tensors (chat.FetchWeights).
	Weights bool
	Log     io.Writer
}

// Verification is what Verify found of a model of the definitions.
type Verification struct {
	Model string `json:"model"`
	// Base is the model it extends, which its tokenizer, chat template and special tokens are
	// compared with ("" for none).
	Base   string  `json:"base,omitempty"`
	Checks []Check `json:"checks"`
}

// OK reports whether every check passed.
func (v *Verification) OK() bool {
	return !slices.ContainsFunc(v.Checks, func(c Check) bool { return !c.OK })
}

func (v *Verification) add(what string, ok bool, format string, args ...any) {
	v.Checks = append(v.Checks, Check{What: what, OK: ok, Result: fmt.Sprintf(format, args...)})
}

// Verify checks model name of the definitions on its files as they are, before any conversion:
// its tokenizer (it reads, decodes back, and tokenizes as the model it extends does), its chat
// template and special tokens (the model it extends'), and with o.Weights its checkpoint's
// tensors.
func Verify(ctx context.Context, h *Hub, name string, o VerifyOptions) (*Verification, error) {
	m, ok := chat.Lookup(name)
	if !ok || m.Name != name {
		return nil, fmt.Errorf("no model %s in the definitions (its name: not a family's or a use's)", name)
	}
	if m.Repo == "" {
		return nil, fmt.Errorf("%s is not from Hugging Face", name)
	}
	x, err := chat.Explain(name)
	if err != nil {
		return nil, err
	}
	v := &Verification{Model: name}
	if len(x.Extends) > 0 {
		v.Base = x.Extends[0]
	}
	me := h.view(m.Repo, m.Revision)
	arch, model, err := me.structure(ctx)
	if err != nil {
		v.add("structure", false, "%v", err)
		return v, nil
	}
	v.add("structure", true, "%s", arch.Name)

	tok, err := me.tokenizer(ctx)
	switch {
	case err != nil:
		v.add("tokenizer", false, "%v", err)
	default:
		if bad := roundTrip(tok); len(bad) > 0 {
			v.add("tokenizer", false, "%d of %d texts do not decode back: %q", len(bad), len(texts), cut(bad[0], 60))
		} else {
			v.add("tokenizer", true, "reads (%s, vocabulary %d); the %d texts decode back", me.tokFile, tok.VocabSize(), len(texts))
		}
	}
	if v.Base != "" {
		b, _ := chat.Lookup(v.Base)
		bv := h.view(b.Repo, b.Revision)
		if tok != nil {
			if bt, err := bv.tokenizer(ctx); err != nil {
				v.add("same ids", false, "%s's tokenizer: %v", v.Base, err)
			} else if text, at, differ := firstDifference(tok, bt); differ {
				v.add("same ids", false, "not %s's: %q differs from its token %d", v.Base, cut(text, 40), at)
			} else {
				v.add("same ids", true, "the %d texts tokenize as with %s", len(texts), v.Base)
			}
		}
		r := &Report{}
		compareWith(ctx, r, me, bv, v.Base)
		v.Checks = append(v.Checks, r.Checks...)
	}

	if !o.Weights {
		v.Checks = append(v.Checks, Check{What: "checkpoint", OK: true, Skip: true, Result: "not downloaded (--no-weights)"})
		return v, nil
	}
	path, err := chat.FetchWeights(ctx, m.Source(), o.Log)
	if err != nil {
		v.add("checkpoint", false, "%v", err)
		return v, nil
	}
	w, err := llm.OpenWeights(path, arch)
	if err != nil {
		v.add("checkpoint", false, "%v", err)
		return v, nil
	}
	defer w.Close()
	missing, unused, mismatched, listed := llm.Inventory(model, w)
	switch {
	case !listed:
		v.add("tensors", true, "the checkpoint does not list its tensors (not checked)")
	case len(missing) > 0 || len(mismatched) > 0:
		v.add("tensors", false, "%d missing, %d mismatched, %d unused: %s", len(missing), len(mismatched), len(unused),
			strings.Join(append(head(missing, 3), head(mismatched, 3)...), "; "))
	default:
		v.add("tensors", true, "the checkpoint here: 0 missing, 0 mismatched, %d unused", len(unused))
	}
	return v, nil
}

// Print writes v as bonsaiai-dev models verify shows it.
func (v *Verification) Print(w io.Writer) {
	fmt.Fprintf(w, "%s", v.Model)
	if v.Base != "" {
		fmt.Fprintf(w, " (extends %s)", v.Base)
	}
	fmt.Fprintln(w)
	printChecks(w, v.Checks)
	fmt.Fprintln(w, "  - answering on the CPU: not yet (bonsaiai-dev check compares with PyTorch layer by layer)")
	if v.OK() {
		fmt.Fprintf(w, "\nnext:  bonsaiai-dev models package %s\n", v.Model)
	}
}
