package ggmldec

import (
	"math"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// rowKL reads, on the device under test (h) and on the CPU device (c), prompts of each text
// (its first o tokens: a prompt's rows, which the HMX path computes), then 8 more tokens in
// one call with every row's logits (a check of drafts): the KL of the device's logits against
// the CPU's and how often the top token agrees, for the prompt's last row and the check's rows.
// GGML_HEXAGON_MM_FWHT and the like change the device's matrix products for a run.
func rowKL(t *testing.T, h, c testLM, tok *tokenizer.Tokenizer) {
	t.Helper()
	texts := []string{"../../../tools/ggml/calib/en.txt", "../../../tools/ggml/calib/ja.txt", "../../../tools/ggml/calib/go.txt"}
	const rows = 8
	var klP, klC, maxC float64
	var nP, nC, agreeP, agreeC int
	for _, path := range texts {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		all := tok.Encode(string(b))
		for _, o := range []int{96, 200, 333, 470} {
			if o+rows > len(all) {
				break
			}
			prompt, check := all[:o], all[o:o+rows]
			var lp [2][]float32
			var lc [2][]float32
			for i, m := range []testLM{h, c} {
				m.Reset()
				p, err := m.Forward(prompt, false)
				if err != nil {
					t.Fatal(err)
				}
				lp[i] = append([]float32(nil), p...)
				r, err := m.Forward(check, true)
				if err != nil {
					t.Fatal(err)
				}
				lc[i] = append([]float32(nil), r...)
			}
			k := klDiv(lp[1], lp[0])
			klP += k
			nP++
			if argmax(lp[0]) == argmax(lp[1]) {
				agreeP++
			}
			v := len(lp[0])
			for r := range rows {
				a, b := lc[0][r*v:(r+1)*v], lc[1][r*v:(r+1)*v]
				k := klDiv(b, a)
				klC += k
				maxC = math.Max(maxC, k)
				nC++
				if argmax(a) == argmax(b) {
					agreeC++
				}
			}
		}
	}
	t.Logf("prompt's last row: KL %.4f, top-1 %d/%d; check rows: KL %.4f (max %.3f), top-1 %d/%d",
		klP/float64(nP), agreeP, nP, klC/float64(nC), maxC, agreeC, nC)
}

func TestLFM3RowKL(t *testing.T) {
	h, tok := openLFM3(t, "HTP0", 1024)
	c, _ := openLFM3(t, "CPU", 1024)
	rowKL(t, h, c, tok)
}

func TestGemma4RowKL(t *testing.T) {
	h, tok := gemma4(t, "HTP0", 1024)
	c, _ := gemma4(t, "CPU", 1024)
	rowKL(t, h, c, tok)
}

func TestGptOssRowCost(t *testing.T) {
	m, tok := gptOss(t, "", 4096)
	rowCost(t, m, tok.Encode(lfm3Text)[:300], 20)
}

func TestGptOssRowKL(t *testing.T) {
	h, tok := gptOss(t, "HTP0", 1024)
	c, _ := gptOss(t, "CPU", 1024)
	rowKL(t, h, c, tok)
}

func TestPLaMo3RowCost(t *testing.T) {
	m, tok := plamo3(t, "", 4096)
	rowCost(t, m, tok.Encode(lfm3Text)[:300], 20)
}

func TestPLaMo3RowKL(t *testing.T) {
	h, tok := plamo3(t, "HTP0", 1024)
	c, _ := plamo3(t, "CPU", 1024)
	rowKL(t, h, c, tok)
}
