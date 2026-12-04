package runtime

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/sausheong/harness/llm"
	"github.com/sausheong/harness/session"
)

func TestAssistantTurnEventsRun(t *testing.T) {
	call := func(id string) llm.ChatEvent {
		return llm.ChatEvent{Type: llm.EventToolCallDone, ToolCall: &llm.ToolCall{ID: id, Name: "noop", Input: []byte(`{}`)}}
	}
	done := llm.ChatEvent{Type: llm.EventDone}
	answer := llm.ChatEvent{Type: llm.EventTextDelta, Text: "done"}
	for _, tc := range []struct {
		name      string
		responses [][]llm.ChatEvent
		fallback  string
		want      []int
	}{
		{"batched", [][]llm.ChatEvent{{call("a"), call("b"), done}, {answer, done}}, "", []int{2, 0}},
		{"empty retry", [][]llm.ChatEvent{{done}, {call("a"), call("b"), done}, {answer, done}}, "", []int{2, 0}},
		{"refusal retry discards calls", [][]llm.ChatEvent{{call("discard"), {Type: llm.EventDone, StopReason: llm.StopReasonRefusal}}, {call("a"), call("b"), done}, {answer, done}}, "fallback", []int{2, 0}},
		{"failed stream", [][]llm.ChatEvent{{call("a"), {Type: llm.EventError, Error: errors.New("stream failed")}}}, "", nil},
		{"duplicate call id", [][]llm.ChatEvent{{call("a"), call("a"), done}}, "", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HARNESS_STREAMING_TOOLS", "0")
			p := &emptyResponseProvider{responses: tc.responses}
			rt := &Runtime{LLM: p, Tools: usageNoopExecutor{}, Session: session.NewSession("test", tc.name), Model: "fixture", FallbackModel: tc.fallback, MaxTurns: 2}
			stream, err := rt.Run(context.Background(), "go", nil)
			if err != nil {
				t.Fatal(err)
			}
			var got []int
			for event := range stream {
				if event.Type == EventAssistantTurn {
					if event.AssistantTurn == nil {
						t.Fatal("turn event missing payload")
					}
					got = append(got, event.AssistantTurn.ToolCalls)
				}
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("turn calls = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestAssistantTurnEventsRunTurn(t *testing.T) {
	call := func(id string) llm.ChatEvent {
		return llm.ChatEvent{Type: llm.EventToolCallDone, ToolCall: &llm.ToolCall{ID: id, Name: "noop", Input: []byte(`{}`)}}
	}
	p := &emptyResponseProvider{responses: [][]llm.ChatEvent{
		{call("discard"), {Type: llm.EventDone, StopReason: llm.StopReasonRefusal}},
		{call("a"), call("b"), {Type: llm.EventDone}},
	}}
	rt := &Runtime{LLM: p, Tools: usageNoopExecutor{}, Session: session.NewSession("test", "turn"), Model: "fixture", FallbackModel: "fallback"}
	var got []int
	result, err := rt.RunTurn(context.Background(), "go", nil, func(event AgentEvent) {
		if event.Type == EventAssistantTurn {
			if event.AssistantTurn == nil {
				t.Fatal("turn event missing payload")
			}
			got = append(got, event.AssistantTurn.ToolCalls)
		}
	})
	if err != nil || result.Err != nil {
		t.Fatalf("RunTurn: result=%+v err=%v", result, err)
	}
	if !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("turn calls = %v, want [2]", got)
	}
}

func TestAssistantTurnStreamingTools(t *testing.T) {
	t.Setenv("HARNESS_STREAMING_TOOLS", "1")
	call := func(id string) llm.ChatEvent {
		return llm.ChatEvent{Type: llm.EventToolCallDone, ToolCall: &llm.ToolCall{ID: id, Name: "echo", Input: []byte(`{}`)}}
	}
	p := &emptyResponseProvider{responses: [][]llm.ChatEvent{
		{call("a"), call("b"), {Type: llm.EventDone}},
		{{Type: llm.EventTextDelta, Text: "done"}, {Type: llm.EventDone}},
	}}
	rt := &Runtime{LLM: p, Tools: newEchoRegistry(), Session: session.NewSession("test", "streaming"), Model: "fixture", MaxTurns: 2}
	stream, err := rt.Run(context.Background(), "go", nil)
	if err != nil {
		t.Fatal(err)
	}
	var got []int
	for event := range stream {
		if event.Type == EventAssistantTurn {
			if event.AssistantTurn == nil {
				t.Fatal("turn event missing payload")
			}
			got = append(got, event.AssistantTurn.ToolCalls)
		}
	}
	if !reflect.DeepEqual(got, []int{2, 0}) {
		t.Fatalf("turn calls = %v, want [2 0]", got)
	}
}
