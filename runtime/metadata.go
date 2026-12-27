package runtime

import (
	"bytes"
	"encoding/json"

	"github.com/sausheong/harness/session"
	"github.com/sausheong/harness/tool"
)

// selectMetadata runs once, before both the live result and its session entry.
// Never trust a tool to select its own durable record.
func (r *Runtime) selectMetadata(name string, result *tool.ToolResult) {
	result.Recorded = nil
	if r.RecordMetadata == nil || len(result.Metadata) == 0 {
		return
	}
	data := r.RecordMetadata(name, result.Metadata)
	if len(data) > 4096 {
		return
	}
	data = bytes.TrimSpace(data)
	if len(data) != 0 && data[0] == '{' && json.Valid(data) {
		result.Recorded = bytes.Clone(data)
	}
}

func recordedResult(id string, result tool.ToolResult) session.SessionEntry {
	return session.ToolResultData{
		ToolCallID: id, Output: result.Output, Error: result.Error, IsError: result.Error != "",
		Images: convertToolResultImages(result.Images), Artifacts: resultArtifacts(result), Metadata: result.Recorded,
	}.Entry()
}
