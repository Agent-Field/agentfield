package services

import (
	"testing"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/assert"
)

func TestTagRejectionMetadataHelpers(t *testing.T) {
	// nil agents are ignored by every helper.
	RecordTagRejection(nil, "reason", []string{"a"})
	ClearTagRejection(nil)
	TagRejectionFromMetadata(nil)

	// A reason with no tags replaces an older tag list instead of keeping it.
	agent := &types.AgentNode{}
	agent.Metadata.Custom = map[string]interface{}{rejectedTagsKey: []string{"old"}}
	RecordTagRejection(agent, "  no tags this time  ", nil)
	assert.Equal(t, "no tags this time", agent.Metadata.Custom[tagRejectionReasonKey])
	_, hasTags := agent.Metadata.Custom[rejectedTagsKey]
	assert.False(t, hasTags, "a rejection without tags must drop the older tag list")

	// Custom starts nil: it is created.
	fresh := &types.AgentNode{}
	RecordTagRejection(fresh, "r", []string{"root"})
	assert.Equal(t, []string{"root"}, fresh.Metadata.Custom[rejectedTagsKey])

	// Lifted from an in-memory []string.
	TagRejectionFromMetadata(fresh)
	assert.Equal(t, "r", fresh.TagRejectionReason)
	assert.Equal(t, []string{"root"}, fresh.RejectedTags)

	// Lifted from the []interface{} a JSON read produces; non-strings are skipped.
	read := &types.AgentNode{}
	read.Metadata.Custom = map[string]interface{}{
		tagRejectionReasonKey: "from json",
		rejectedTagsKey:       []interface{}{"a", 7, "b"},
	}
	TagRejectionFromMetadata(read)
	assert.Equal(t, "from json", read.TagRejectionReason)
	assert.Equal(t, []string{"a", "b"}, read.RejectedTags)
}
