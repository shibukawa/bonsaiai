//go:build unix

package safetensors

import (
	"fmt"
	"syscall"

	"golang.org/x/sys/unix"
)

// MapFile maps the whole file read-only so subsequent Float32Range / int8Range lookups read
// directly from the mapping without ReadAt syscalls or temporary byte allocations.
func (f *File) MapFile() error {
	if f.mapped != nil {
		return nil
	}
	fi, err := f.f.Stat()
	if err != nil {
		return err
	}
	if fi.Size() == 0 {
		return nil
	}
	b, err := syscall.Mmap(int(f.f.Fd()), 0, int(fi.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return fmt.Errorf("safetensors: mapping %s: %w", f.f.Name(), err)
	}
	f.mapped = b
	return nil
}

// PrefetchAsync maps the file read-only and, when its size is at most maxWillNeed bytes, issues
// madvise(MADV_WILLNEED) asynchronously so large embedding / PLE tables warm in the page cache
// while the NPU programs load. Close waits for any in-flight madvise before unmapping.
func (f *File) PrefetchAsync(maxWillNeed int64) error {
	if err := f.MapFile(); err != nil {
		return err
	}
	if maxWillNeed <= 0 || len(f.mapped) == 0 || int64(len(f.mapped)) > maxWillNeed {
		return nil
	}
	b := f.mapped
	f.prefetchWG.Add(1)
	go func() {
		defer f.prefetchWG.Done()
		_ = unix.Madvise(b, unix.MADV_WILLNEED)
	}()
	return nil
}

func (f *File) unmap() {
	f.prefetchWG.Wait()
	if f.mapped != nil {
		syscall.Munmap(f.mapped)
		f.mapped = nil
	}
}
