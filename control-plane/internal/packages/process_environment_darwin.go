//go:build darwin

package packages

import (
	"encoding/binary"
	"math"
	"os"

	"golang.org/x/sys/unix"
)

// processEnvironment returns the environment of the process with the given
// PID, one "KEY=VALUE" string per entry, or nil when it cannot be read.
// Darwin has no procfs, so the environment comes from the kern.procargs2
// sysctl, which the kernel fills with the process's exec path, argv and envp.
// That is a single syscall: no child process, nothing to time out, and
// values keep their spaces and backslashes exactly as the process received
// them. The current process is read from os.Environ() instead, which is
// cheaper and not subject to the sysctl's size limit.
// kern.procargs2 shows the environment the process was started with, not later
// setenv changes (same as Linux /proc/<pid>/environ).
func processEnvironment(pid int) []string {
	if pid <= 0 {
		return nil
	}
	if pid == os.Getpid() {
		return os.Environ()
	}
	buf, err := unix.SysctlRaw("kern.procargs2", pid)
	if err != nil {
		return nil
	}
	return parseProcArgs2(buf)
}

// parseProcArgs2 parses the buffer returned by kern.procargs2 into the
// process's environment entries. The layout is a 4-byte little-endian argc,
// the NUL-terminated exec path, NUL padding, argc NUL-terminated argv
// entries, then the NUL-terminated envp strings until an empty string or the
// end of the buffer. argv and envp are separate here, unlike in ps output, so
// an argument such as AGENTFIELD_SHUTDOWN_TIMEOUT=999 is never mistaken for
// an environment entry. A buffer that is too short or malformed yields nil;
// every index is bounds-checked.
func parseProcArgs2(buf []byte) []string {
	if len(buf) < 4 {
		return nil
	}
	argc := binary.LittleEndian.Uint32(buf[:4])
	if argc > math.MaxInt32 {
		return nil
	}

	// Exec path: a NUL-terminated string starting right after argc.
	rest := buf[4:]
	_, rest, ok := cutNUL(rest)
	if !ok {
		return nil
	}

	// Padding: the kernel zeroes up to the next word boundary before argv.
	for len(rest) > 0 && rest[0] == 0 {
		rest = rest[1:]
	}

	// argv: argc NUL-terminated entries.
	for i := uint32(0); i < argc; i++ {
		if _, rest, ok = cutNUL(rest); !ok {
			return nil
		}
	}

	// envp: NUL-terminated strings until an empty string or the end.
	var entries []string
	for len(rest) > 0 {
		entry, remaining, ok := cutNUL(rest)
		if !ok {
			// The last entry is not NUL-terminated; nothing complete is left.
			break
		}
		if entry == "" {
			break
		}
		entries = append(entries, entry)
		rest = remaining
	}
	return entries
}

// cutNUL splits buf at its first NUL byte, returning the bytes before it, the
// bytes after it, and whether a NUL was found. A NUL at buf[0] yields an
// empty string and true, which is how the empty envp terminator is seen.
func cutNUL(buf []byte) (string, []byte, bool) {
	for i, b := range buf {
		if b == 0 {
			return string(buf[:i]), buf[i+1:], true
		}
	}
	return "", buf, false
}
