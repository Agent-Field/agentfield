//go:build linux

package packages

import (
	"fmt"
	"os"
	"strings"
)

// processEnvironment returns the environment of the process with the given
// PID, one "KEY=VALUE" string per entry, or nil when it cannot be read.
// Linux reads it from procfs; see process_environment_darwin.go and
// process_environment_other.go for the other platforms.
func processEnvironment(pid int) []string {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/environ", pid))
	if err != nil {
		return nil
	}
	return strings.Split(string(data), "\x00")
}
