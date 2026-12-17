//go:build !linux && !darwin

package packages

import (
	"fmt"
	"os"
	"strings"
)

// processEnvironment returns the environment of the process with the given
// PID, one "KEY=VALUE" string per entry, or nil when it cannot be read.
// It depends on procfs and therefore answers nil where that is absent; the
// shutdown budget then keeps its default.
func processEnvironment(pid int) []string {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/environ", pid))
	if err != nil {
		return nil
	}
	return strings.Split(string(data), "\x00")
}
