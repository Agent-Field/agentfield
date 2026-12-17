//go:build !windows

package harness

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRunCLIReportsSignalNumberAsNegativeReturnCode(t *testing.T) {
	res, err := RunCLI(context.Background(), []string{"sh", "-c", "kill -KILL $$"}, nil, "", 30)

	require.NoError(t, err)
	assert.Equal(t, -9, res.ReturnCode)
}
