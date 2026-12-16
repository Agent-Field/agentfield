//go:build darwin

package packages

import (
	"os"
	"os/exec"
	"strconv"
	"strings"
)

// processEnvironment returns the environment of the process with the given
// PID, one "KEY=VALUE" string per entry, or nil when it cannot be read.
// Darwin has no procfs, so the environment comes from `ps -E`, which prints
// the command followed by its environment. The current process is read from
// os.Environ() instead: that is cheaper, needs no child process, and is not
// subject to the ps output limit.
func processEnvironment(pid int) []string {
	if pid <= 0 {
		return nil
	}
	if pid == os.Getpid() {
		return os.Environ()
	}
	output, err := exec.Command("ps", "-E", "-o", "command=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return nil
	}
	return parseDarwinProcessEnvironment(string(output))
}

// parseDarwinProcessEnvironment splits the output of `ps -E -o command=` into
// environment entries. The line holds the command and its arguments followed
// by the "KEY=VALUE" pairs, with no separator between the two. ps prints
// non-printing characters escaped (a space inside a value becomes "\ "), so a
// split on unescaped whitespace keeps each pair together. An entry is a word
// whose key before the first "=" is a plausible variable name; arguments that
// merely contain an "=" (such as --server=http://host) are skipped.
func parseDarwinProcessEnvironment(line string) []string {
	var entries []string
	for _, word := range splitDarwinPSWords(strings.TrimRight(line, "\n")) {
		key, _, found := strings.Cut(word, "=")
		if !found || !isEnvName(key) {
			continue
		}
		entries = append(entries, word)
	}
	if len(entries) == 0 {
		return nil
	}
	return entries
}

// isEnvName reports whether s is a plausible environment variable name:
// letters, digits and underscores, starting with a letter or underscore.
func isEnvName(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		switch {
		case r == '_':
		case r >= 'A' && r <= 'Z', r >= 'a' && r <= 'z':
		case r >= '0' && r <= '9' && i > 0:
		default:
			return false
		}
	}
	return true
}

// splitDarwinPSWords splits on unescaped whitespace, keeping the escapes
// ps applies to non-printing characters so a value may still contain them.
func splitDarwinPSWords(line string) []string {
	var words []string
	var current strings.Builder
	escaped := false
	for _, r := range line {
		switch {
		case escaped:
			current.WriteRune(r)
			escaped = false
		case r == '\\':
			current.WriteRune(r)
			escaped = true
		case r == ' ' || r == '\t':
			if current.Len() > 0 {
				words = append(words, current.String())
				current.Reset()
			}
		default:
			current.WriteRune(r)
		}
	}
	if current.Len() > 0 {
		words = append(words, current.String())
	}
	return words
}
