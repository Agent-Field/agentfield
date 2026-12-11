package harness

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Kept platform independent so fake Linux cgroup layouts are testable anywhere.
func readCgroupProcessBudget(membershipFile, root string) ProcessBudgetStatus {
	data, err := os.ReadFile(membershipFile)
	if err != nil {
		return ProcessBudgetStatus{}
	}
	var v2, v1 string
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.SplitN(line, ":", 3)
		if len(fields) != 3 || !strings.HasPrefix(fields[2], "/") {
			continue
		}
		// Never resolve a membership outside the supplied cgroup mount.
		relative := strings.TrimPrefix(fields[2], "/")
		if strings.Contains("/"+relative+"/", "/../") {
			continue
		}
		if fields[0] == "0" && fields[1] == "" {
			v2 = filepath.Join(root, filepath.FromSlash(relative))
		}
		for _, controller := range strings.Split(fields[1], ",") {
			if controller == "pids" {
				v1 = filepath.Join(root, "pids", filepath.FromSlash(relative))
			}
		}
	}
	for _, dir := range []string{v2, v1} {
		if dir == "" {
			continue
		}
		maximum, maxErr := os.ReadFile(filepath.Join(dir, "pids.max"))
		current, currentErr := os.ReadFile(filepath.Join(dir, "pids.current"))
		if maxErr != nil || currentErr != nil {
			continue
		}
		limit, limitErr := strconv.ParseInt(strings.TrimSpace(string(maximum)), 10, 64)
		used, usedErr := strconv.ParseInt(strings.TrimSpace(string(current)), 10, 64)
		// A limit of 0 is not a budget anything could run under: report it unknown.
		if limitErr == nil && usedErr == nil && limit > 0 && used >= 0 {
			return ProcessBudgetStatus{Known: true, Budget: limit, InUse: used}
		}
	}
	return ProcessBudgetStatus{}
}
