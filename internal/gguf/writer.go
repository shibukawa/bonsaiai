package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// Writer writes a GGUF file (version 3): its metadata and tensors, each tensor's data written
// as it is added after the header (the tensors are listed first, then written in that order).
type Writer struct {
	kv      []kvEntry
	tensors []wTensor
}

type kvEntry struct {
	key string
	val any // string, uint32, float32, bool, []string
}

type wTensor struct {
	name  string
	shape []int // row major, outermost first (Tensor.Shape)
	typ   Type
	data  func(w io.Writer) error
	size  uint64
}

// alignment is the data section's alignment, every tensor's offset a multiple of it.
const alignment = 32

// KV adds a metadata value: a string, a uint32, a float32, a bool or a []string.
func (w *Writer) KV(key string, val any) { w.kv = append(w.kv, kvEntry{key, val}) }

// Tensor adds a tensor of shape (outermost first) and type, its size bytes written by data when
// the file is.
func (w *Writer) Tensor(name string, shape []int, typ Type, size uint64, data func(w io.Writer) error) error {
	n := 1
	for _, d := range shape {
		n *= d
	}
	elems, bytes, ok := blockOf(typ)
	if !ok || n%elems != 0 || uint64(n/elems*bytes) != size {
		return fmt.Errorf("gguf: %s: %d bytes of %s for shape %v", name, size, typ, shape)
	}
	w.tensors = append(w.tensors, wTensor{name: name, shape: shape, typ: typ, data: data, size: size})
	return nil
}

// Write writes the file at path (through path.part, renamed when complete).
func (w *Writer) Write(path string) error {
	tmp := path + ".part"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	err = w.write(bw)
	if err == nil {
		err = bw.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

func (w *Writer) write(out *bufio.Writer) error {
	var n uint64
	put := func(v any) {
		binary.Write(out, binary.LittleEndian, v)
		n += uint64(binary.Size(v))
	}
	str := func(s string) {
		put(uint64(len(s)))
		out.WriteString(s)
		n += uint64(len(s))
	}
	out.WriteString("GGUF")
	n += 4
	put(uint32(3))
	put(uint64(len(w.tensors)))
	put(uint64(len(w.kv)))
	for _, e := range w.kv {
		str(e.key)
		switch v := e.val.(type) {
		case uint32:
			put(uint32(4))
			put(v)
		case float32:
			put(uint32(6))
			put(v)
		case bool:
			put(uint32(7))
			b := uint8(0)
			if v {
				b = 1
			}
			put(b)
		case string:
			put(uint32(8))
			str(v)
		case []string:
			put(uint32(9))
			put(uint32(8))
			put(uint64(len(v)))
			for _, s := range v {
				str(s)
			}
		default:
			return fmt.Errorf("gguf: %s: a value of %T", e.key, e.val)
		}
	}
	var off uint64
	for _, t := range w.tensors {
		str(t.name)
		put(uint32(len(t.shape)))
		for j := len(t.shape) - 1; j >= 0; j-- { // innermost first in the file
			put(uint64(t.shape[j]))
		}
		put(uint32(t.typ))
		put(off)
		off += (t.size + alignment - 1) / alignment * alignment
	}
	pad := func() {
		for n%alignment != 0 {
			out.WriteByte(0)
			n++
		}
	}
	pad()
	for _, t := range w.tensors {
		cw := &countWriter{w: out}
		if err := t.data(cw); err != nil {
			return fmt.Errorf("gguf: %s: %w", t.name, err)
		}
		if cw.n != t.size {
			return fmt.Errorf("gguf: %s: %d bytes written, %d expected", t.name, cw.n, t.size)
		}
		n += cw.n
		pad()
	}
	return nil
}

type countWriter struct {
	w io.Writer
	n uint64
}

func (c *countWriter) Write(p []byte) (int, error) {
	k, err := c.w.Write(p)
	c.n += uint64(k)
	return k, err
}

// Size is the bytes of n values of type t (n a multiple of its block).
func Size(t Type, n int) uint64 {
	elems, bytes, _ := blockOf(t)
	return uint64(n / elems * bytes)
}
