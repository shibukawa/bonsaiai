package flmdec

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// TestPrefillGold checks GenDQSeq's words against FastFlowLM's gen_dq_seq for the same jobs
// (testdata/prefill_cases.txt, and prefill_gold.bin.gz that tools/amd/flm/prefill-gold.cpp wrote
// from them with FastFlowLM's own headers).
func TestPrefillGold(t *testing.T) {
	zf, err := os.Open("testdata/prefill_gold.bin.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer zf.Close()
	zr, err := gzip.NewReader(zf)
	if err != nil {
		t.Fatal(err)
	}
	gold, err := io.ReadAll(zr)
	if err != nil {
		t.Fatal(err)
	}
	cases, err := os.ReadFile("testdata/prefill_cases.txt")
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(bytes.NewReader(cases))
	next := func() string {
		for sc.Scan() {
			if l := strings.TrimSpace(sc.Text()); l != "" && l[0] != '#' {
				return l
			}
		}
		return ""
	}
	n := 0
	for head := next(); head != ""; head = next() {
		var name string
		var from, format, act, jobs int
		var din uint32
		if _, err := fmt.Sscan(head, &name, &from, &format, &act, &din, &jobs); err != nil {
			t.Fatalf("%q: %v", head, err)
		}
		js := make([]DQJob, jobs)
		for i := range js {
			j := &js[i]
			j.W.Fmt = format
			if _, err := fmt.Sscan(next(), &j.Row, &j.Rows, &j.Groups, &j.YOff, &j.YPitch, &j.W.Base, &j.W.GUnits,
				&j.W.U, &j.W.S, &j.W.NC, &j.W.NB, &j.W.G, &j.W.WCh, &j.W.Reps); err != nil {
				t.Fatalf("%s job %d: %v", name, i, err)
			}
		}
		var s npuseq.Seq
		if err := GenDQSeq(&s, from != dqOp, js, din, format, act); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		got := s.Words()
		if len(gold) < 4 {
			t.Fatalf("%s: the gold file ends", name)
		}
		nw := int(binary.LittleEndian.Uint32(gold))
		want := make([]uint32, nw)
		for i := range want {
			want[i] = binary.LittleEndian.Uint32(gold[4+4*i:])
		}
		gold = gold[4+4*nw:]
		if len(got) != len(want) {
			t.Errorf("%s: %d words, want %d", name, len(got), len(want))
			continue
		}
		bad := 0
		for i := range want {
			if got[i] != want[i] {
				if bad < 5 {
					t.Errorf("%s: word %d: %08x, want %08x", name, i, got[i], want[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d words differ", name, bad)
		}
		n++
	}
	if n == 0 || len(gold) != 0 {
		t.Fatalf("%d cases, %d bytes of gold left", n, len(gold))
	}
}
