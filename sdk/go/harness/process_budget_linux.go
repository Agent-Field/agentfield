//go:build linux

package harness

func readProcessBudget() ProcessBudgetStatus {
	return readCgroupProcessBudget("/proc/self/cgroup", "/sys/fs/cgroup")
}
