package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/sausheong/harness/llm"
	"github.com/sausheong/harness/session"
	"github.com/sausheong/harness/tool"
)

type outcomeExecutor struct {
	usageNoopExecutor
	failure error
}

func (x outcomeExecutor) Execute(context.Context, string, json.RawMessage) (tool.ToolResult, error) {
	return tool.ToolResult{Output: "ok", Metadata: map[string]any{"secret": "private", "status": "passed"}, Recorded: json.RawMessage(`{"secret":"private"}`)}, x.failure
}

func TestRuntimeOutcomes(t *testing.T) {
	cause := errors.New("upstream failed")
	for _, tc := range []struct {
		want  Outcome
		event llm.ChatEvent
	}{
		{Success, llm.ChatEvent{Type: llm.EventTextDelta, Text: "answer"}},
		{ProviderFailure, llm.ChatEvent{Type: llm.EventError, Error: cause}},
		{OutputLimit, llm.ChatEvent{Type: llm.EventDone, StopReason: "length"}},
		{TurnLimit, llm.ChatEvent{Type: llm.EventToolCallDone, ToolCall: &llm.ToolCall{ID: "one", Name: "noop", Input: json.RawMessage(`{}`)}}},
	} {
		t.Run(string(tc.want), func(t *testing.T) {
			response := []llm.ChatEvent{tc.event}
			if tc.want == Success || tc.want == TurnLimit {
				response = append(response, llm.ChatEvent{Type: llm.EventDone})
			}
			r := &Runtime{Model: "test", Session: session.NewSession("test", "outcomes"), MaxTurns: 1, Tools: outcomeExecutor{failure: cause}, LLM: &emptyResponseProvider{responses: [][]llm.ChatEvent{response}}}
			events, err := r.Run(t.Context(), "start", nil)
			if err != nil {
				t.Fatal(err)
			}
			var got Outcome
			var toolFailed bool
			for e := range events {
				if e.Type == EventToolResult {
					toolFailed = e.Outcome() == ToolFailure && errors.Is(e.Result.Cause, cause)
					continue
				}
				if e.Outcome() != "" {
					got = e.Outcome()
					if e.Error != nil && OutcomeOf(fmt.Errorf("outer: %w", e.Error)) != got {
						t.Fatal(e.Error)
					}
					if got == ProviderFailure && !errors.Is(e.Error, cause) {
						t.Fatal("lost provider cause")
					}
				}
			}
			if got != tc.want || toolFailed != (tc.want == TurnLimit) {
				t.Fatalf("outcome %q, tool failure %v", got, toolFailed)
			}
		})
	}
}

func TestRecordedMetadata(t *testing.T) {
	const safe = `{"status":"passed"}`
	for _, data := range []string{"", safe, `[]`, `{`, `{"key":"` + strings.Repeat("a", 4096) + `"}`} {
		r := &Runtime{Session: session.NewSession("test", "metadata"), Tools: outcomeExecutor{}}
		if data != "" {
			r.RecordMetadata = func(name string, m map[string]any) json.RawMessage {
				if name != "noop" || m["status"] != "passed" {
					t.Fatal("lost source metadata")
				}
				return json.RawMessage(data)
			}
		}
		tc := llm.ToolCall{ID: "one", Name: "noop", Input: json.RawMessage(`{}`)}
		result, _, _ := r.dispatchTool(t.Context(), tc, nil)
		want := ""
		if data == safe {
			want = safe
		}
		if string(result.Recorded) != want {
			t.Fatal("incorrect live record")
		}
		tc.ID = "two"
		result, aborted, _ := r.executeToolKickoff(t.Context(), tc)
		if err := r.persistKickoff(t.Context(), kickoffResult{tc, result, aborted}, nil); err != nil {
			t.Fatal(err)
		}
		count := 0
		for _, entry := range r.Session.History() {
			if entry.Type != session.EntryTypeToolResult {
				continue
			}
			count++
			var saved session.ToolResultData
			if json.Unmarshal(entry.Data, &saved) != nil || saved.Output != "ok" || string(saved.Metadata) != want || strings.Contains(string(entry.Data), "private") {
				t.Fatalf("bad persisted result: %s", entry.Data)
			}
		}
		if count != 2 {
			t.Fatal(count)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if abortedEvent(ctx).Outcome() != Cancelled {
			t.Fatal("missing cancellation")
		}
		tc.ID = "cancelled"
		result, aborted, _ = r.dispatchTool(ctx, tc, nil)
		if !aborted || result.Recorded != nil {
			t.Fatal("cancelled tool carried a record")
		}
	}
}
