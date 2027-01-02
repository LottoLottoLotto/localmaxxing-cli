//go:build !windows

package main

import (
	"os"
	"syscall"
)

// lockFile waits for the exclusive lock of a file that several lmx processes write.
func lockFile(f *os.File) { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_EX) }

func unlockFile(f *os.File) { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }

// hostFreeDiskBytes is the free space where docker keeps its data, or 0 when it is not known.
func hostFreeDiskBytes() int64 {
	var st syscall.Statfs_t
	for _, p := range []string{"/var/lib/docker", "/"} {
		if err := syscall.Statfs(p, &st); err == nil && st.Bsize > 0 {
			return int64(st.Bavail) * int64(st.Bsize)
		}
	}
	return 0
}
