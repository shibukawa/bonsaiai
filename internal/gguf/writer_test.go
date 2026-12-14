package gguf

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"path/filepath"
	"testing"
)

// A file written by Writer reads back: its metadata, shapes, types and values.
func TestWriterRoundTrip(t *testing.T) {
	var w Writer
	w.KV("general.architecture", "whisper")
	w.KV("whisper.block_count", uint32(4))
	f32 := []float32{1, -2, 3.5, 0, 7, 8}
	var raw bytes.Buffer
	binary.Write(&raw, binary.LittleEndian, f32)
	if err := w.Tensor("a.weight", []int{2, 3}, F32, Size(F32, 6), func(o io.Writer) error { _, err := o.Write(raw.Bytes()); return err }); err != nil {
		t.Fatal(err)
	}
	q := make([]byte, 34*2) // two Q8_0 blocks: scale 0.5, values i-16
	for b := range 2 {
		q[b*34], q[b*34+1] = 0x00, 0x38 // fp16 0.5
		for i := range 32 {
			q[b*34+2+i] = byte(int8(i - 16))
		}
	}
	if err := w.Tensor("b.weight", []int{2, 32}, Q8_0, Size(Q8_0, 64), func(o io.Writer) error { _, err := o.Write(q); return err }); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "x.gguf")
	if err := w.Write(path); err != nil {
		t.Fatal(err)
	}
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if g.String("general.architecture") != "whisper" {
		t.Errorf("architecture %q", g.String("general.architecture"))
	}
	if n, _ := g.Number("whisper.block_count"); n != 4 {
		t.Errorf("block_count %v", n)
	}
	a, _ := g.Lookup("a.weight")
	if a.Type != F32 || len(a.Shape) != 2 || a.Shape[0] != 2 || a.Shape[1] != 3 {
		t.Errorf("a: %+v", a)
	}
	if v, err := g.Float32("a.weight"); err != nil || v[2] != 3.5 || v[5] != 8 {
		t.Errorf("a values %v %v", v, err)
	}
	if v, err := g.Float32("b.weight"); err != nil || math.Abs(float64(v[33]-(-7.5))) > 1e-6 {
		t.Errorf("b values %v %v", v, err)
	}
}
