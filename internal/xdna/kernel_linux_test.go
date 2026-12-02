package xdna

import (
	"syscall"
	"testing"
)

func TestOpenRetrying(t *testing.T) {
	for _, c := range []struct {
		name  string
		errs  []error // what each open returns, nil for a success
		fd    int
		err   error
		calls int
	}{
		{"first", []error{nil}, 3, nil, 1},
		{"interrupted SVA bind", []error{syscall.EINVAL, syscall.EINTR, nil}, 3, nil, 3},
		{"no such node", []error{syscall.ENOENT, nil}, -1, syscall.ENOENT, 1},
		{"busy", []error{syscall.EBUSY}, -1, syscall.EBUSY, 1},
		{"EINVAL that stays", []error{syscall.EINVAL, syscall.EINVAL, syscall.EINVAL, syscall.EINVAL,
			syscall.EINVAL, syscall.EINVAL, syscall.EINVAL, syscall.EINVAL, nil}, -1, syscall.EINVAL, openTries},
	} {
		t.Run(c.name, func(t *testing.T) {
			calls := 0
			fd, err := openRetrying(func() (int, error) {
				e := c.errs[calls]
				calls++
				if e != nil {
					return -1, e
				}
				return 3, nil
			})
			if fd != c.fd || err != c.err || calls != c.calls {
				t.Errorf("got fd %d, err %v after %d calls; want %d, %v after %d", fd, err, calls, c.fd, c.err, c.calls)
			}
		})
	}
}
