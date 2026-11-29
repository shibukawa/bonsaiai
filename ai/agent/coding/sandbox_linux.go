package coding

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Landlock (Linux 5.13 and later) confines the commands of bash: they read and run anything,
// and write, make, delete and rename files only beneath the paths given (the working directory,
// a TMPDIR of their own, the Go caches, Config.Writable). The rules are set on one OS thread,
// locked to its goroutine and never unlocked, so that Go ends the thread with the goroutine;
// the command forked from that thread inherits them, and so does all it starts. The agent's
// own process is not confined.

// landlockABI is the kernel's Landlock version (0 without Landlock).
func landlockABI() int {
	v, _, errno := unix.Syscall(unix.SYS_LANDLOCK_CREATE_RULESET, 0, 0, unix.LANDLOCK_CREATE_RULESET_VERSION)
	if errno != 0 {
		return 0
	}
	return int(v)
}

// Sandboxed reports whether commands are confined on this machine.
func Sandboxed() bool { return landlockABI() >= 1 }

// writes are the accesses Landlock stops outside the paths given, by ABI version: what changes
// files (reading and running are not handled, so they are allowed everywhere).
func writes(abi int) (dirs, files uint64) {
	files = unix.LANDLOCK_ACCESS_FS_WRITE_FILE
	dirs = files | unix.LANDLOCK_ACCESS_FS_REMOVE_DIR | unix.LANDLOCK_ACCESS_FS_REMOVE_FILE |
		unix.LANDLOCK_ACCESS_FS_MAKE_CHAR | unix.LANDLOCK_ACCESS_FS_MAKE_DIR | unix.LANDLOCK_ACCESS_FS_MAKE_REG |
		unix.LANDLOCK_ACCESS_FS_MAKE_SOCK | unix.LANDLOCK_ACCESS_FS_MAKE_FIFO | unix.LANDLOCK_ACCESS_FS_MAKE_BLOCK |
		unix.LANDLOCK_ACCESS_FS_MAKE_SYM
	if abi >= 2 {
		dirs |= unix.LANDLOCK_ACCESS_FS_REFER
	}
	if abi >= 3 {
		dirs |= unix.LANDLOCK_ACCESS_FS_TRUNCATE
		files |= unix.LANDLOCK_ACCESS_FS_TRUNCATE
	}
	return dirs, files
}

// startConfined starts cmd with writes allowed beneath writable alone. confined is false when
// the kernel has no Landlock: then cmd is started as it is.
func startConfined(cmd *exec.Cmd, writable []string) (confined bool, err error) {
	abi := landlockABI()
	if abi < 1 {
		return false, cmd.Start()
	}
	done := make(chan error, 1)
	go func() {
		runtime.LockOSThread() // never unlocked: the thread ends with this goroutine, its rules with it
		if err := restrict(abi, writable); err != nil {
			done <- fmt.Errorf("the sandbox: %w", err)
			return
		}
		done <- cmd.Start()
	}()
	return true, <-done
}

// restrict confines the calling thread.
func restrict(abi int, writable []string) error {
	dirs, files := writes(abi)
	handled := dirs
	fd, _, errno := unix.Syscall(unix.SYS_LANDLOCK_CREATE_RULESET, uintptr(unsafe.Pointer(&handled)), unsafe.Sizeof(handled), 0)
	if errno != 0 {
		return errno
	}
	ruleset := int(fd)
	defer unix.Close(ruleset)
	add := func(path string, access uint64) error {
		f, err := unix.Open(path, unix.O_PATH|unix.O_CLOEXEC, 0)
		if err != nil {
			if errors.Is(err, unix.ENOENT) {
				return nil
			}
			return fmt.Errorf("%s: %w", path, err)
		}
		defer unix.Close(f)
		attr := unix.LandlockPathBeneathAttr{Allowed_access: access, Parent_fd: int32(f)}
		if _, _, errno := unix.Syscall6(unix.SYS_LANDLOCK_ADD_RULE, uintptr(ruleset), unix.LANDLOCK_RULE_PATH_BENEATH,
			uintptr(unsafe.Pointer(&attr)), 0, 0, 0); errno != 0 {
			return fmt.Errorf("%s: %w", path, errno)
		}
		return nil
	}
	for _, p := range writable {
		access := dirs
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			access = files
		}
		if err := add(p, access); err != nil {
			return err
		}
	}
	// /dev/null and the terminal are written by commands that only print
	for _, p := range []string{"/dev/null", "/dev/tty", "/dev/zero", "/dev/full"} {
		if err := add(p, files); err != nil {
			return err
		}
	}
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		return err
	}
	if _, _, errno := unix.Syscall(unix.SYS_LANDLOCK_RESTRICT_SELF, uintptr(ruleset), 0, 0); errno != 0 {
		return errno
	}
	return nil
}
