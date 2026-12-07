package ui

import (
	"errors"
	"strconv"
	"strings"
)

// maxPage bounds every page query parameter. Page sizes here are at most 200,
// so (page-1)*size and page*size stay far from int overflow, which would
// otherwise wrap into a negative offset that storage serves as the first page.
const maxPage = 1_000_000

// parsePage reads a 1-based page query parameter. Missing, malformed and
// non-positive values mean the first page. Larger values are clamped to
// maxPage, including those too large for an int.
func parsePage(value string) int {
	value = strings.TrimSpace(value)
	page, err := strconv.Atoi(value)
	if err != nil {
		// On ErrRange, Atoi returns the int limit matching the value's sign, so
		// the clamp below handles it like any other out-of-range page. Atoi
		// reports ErrRange as soon as the digits overflow, without reading what
		// follows, so confirm the whole value is an integer first.
		if !errors.Is(err, strconv.ErrRange) || !isInteger(value) {
			return 1
		}
	}
	return min(max(page, 1), maxPage)
}

// isInteger reports whether value is an optional sign followed by digits only.
func isInteger(value string) bool {
	if value != "" && (value[0] == '+' || value[0] == '-') {
		value = value[1:]
	}
	if value == "" {
		return false
	}
	for i := 0; i < len(value); i++ {
		if value[i] < '0' || value[i] > '9' {
			return false
		}
	}
	return true
}
