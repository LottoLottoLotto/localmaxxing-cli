//go:build windows

package main

import (
	"os"

	"golang.org/x/sys/windows"
)

// lockFile waits for the exclusive lock of a file that several lmx processes write.
func lockFile(f *os.File) {
	_ = windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, new(windows.Overlapped))
}

func unlockFile(f *os.File) {
	_ = windows.UnlockFileEx(windows.Handle(f.Fd()), 0, 1, 0, new(windows.Overlapped))
}

// hostFreeDiskBytes is not known: hosting pods needs Linux.
func hostFreeDiskBytes() int64 { return 0 }
