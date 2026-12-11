//go:build !linux

package harness

func readProcessBudget() ProcessBudgetStatus { return ProcessBudgetStatus{} }
