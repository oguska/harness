package runtime

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/sausheong/harness/llm"
	"github.com/sausheong/harness/llm/llmtest"
	"github.com/sausheong/harness/session"
	"github.com/sausheong/harness/tool"
	"github.com/stretchr/testify/require"
)

type completionReviewProvider struct {
	llmtest.Base
	responses [][]llm.ChatEvent
	requests  []llm.ChatRequest
}

func (p *completionReviewProvider) ChatStream(_ context.Context, req llm.ChatRequest) (<-chan llm.ChatEvent, error) {
	p.requests = append(p.requests, req)
	ch := make(chan llm.ChatEvent, len(p.responses[len(p.requests)-1]))
	for _, event := range p.responses[len(p.requests)-1] {
		ch <- event
	}
	close(ch)
	return ch, nil
}

func completionAnswer(text string) []llm.ChatEvent {
	return []llm.ChatEvent{{Type: llm.EventTextDelta, Text: text}, {Type: llm.EventDone}}
}

func TestCompletionReviewAcceptsAnswerAndRespectsTurnLimit(t *testing.T) {
	for _, maxTurns := range []int{1, 3} {
		t.Run(string(rune('0'+maxTurns)), func(t *testing.T) {
			provider := &completionReviewProvider{responses: [][]llm.ChatEvent{completionAnswer("answer")}}
			calls := 0
			rt := &Runtime{LLM: provider, Tools: tool.NewRegistry(), Session: session.NewSession("a", "k"), MaxTurns: maxTurns, AgentLoop: LoopConfig{CompletionReview: func(_ context.Context, answer string) string {
				calls++
				require.Equal(t, "answer", answer)
				return ""
			}}}
			_, err := rt.RunSync(context.Background(), "question", nil)
			require.NoError(t, err)
			if maxTurns == 1 {
				require.Zero(t, calls)
			} else {
				require.Equal(t, 1, calls)
			}
			require.Len(t, provider.requests, 1)
		})
	}
}

func TestCompletionReviewContinuesOnceAndExecutesTools(t *testing.T) {
	provider := &completionReviewProvider{responses: [][]llm.ChatEvent{
		completionAnswer("premature"),
		{{Type: llm.EventToolCallDone, ToolCall: &llm.ToolCall{ID: "call", Name: "read_file", Input: json.RawMessage(`{}`)}}, {Type: llm.EventDone}},
		completionAnswer("finished"),
	}}
	store := session.NewStore(t.TempDir())
	require.NoError(t, store.Create("a", "k"))
	sess, err := store.LoadExclusive("a", "k")
	require.NoError(t, err)
	registry := tool.NewRegistry()
	registry.Register(&mockTool{name: "read_file", output: "contents"})
	calls := 0
	rt := &Runtime{LLM: provider, Tools: registry, Session: sess, MaxTurns: 5, AgentLoop: LoopConfig{CompletionReview: func(_ context.Context, answer string) string {
		calls++
		require.Equal(t, "premature", answer)
		return "Continue the remaining work."
	}}}
	_, err = rt.RunSync(context.Background(), "question", nil)
	require.NoError(t, err)
	require.Equal(t, 1, calls)
	require.Len(t, provider.requests, 3)
	msgs := provider.requests[1].Messages
	require.Len(t, msgs, 3)
	require.Equal(t, "premature", msgs[1].Content)
	require.Equal(t, "user", msgs[2].Role)
	require.Equal(t, "[Runtime completion review]\nContinue the remaining work.", msgs[2].Content)
	require.NoError(t, sess.Close())
	sess, err = store.LoadExclusive("a", "k")
	require.NoError(t, err)
	defer sess.Close()
	msgs = assembleMessages(sess.View())
	require.Equal(t, "premature", msgs[1].Content)
	require.Equal(t, "[Runtime completion review]\nContinue the remaining work.", msgs[2].Content)
	require.Len(t, msgs[3].ToolCalls, 1)
	require.Equal(t, "contents", msgs[4].Content)
	require.Equal(t, "finished", msgs[5].Content)
}

func TestCompletionReviewSkipsRefusalAndCancellation(t *testing.T) {
	t.Run("refusal", func(t *testing.T) {
		provider := &completionReviewProvider{responses: [][]llm.ChatEvent{{{Type: llm.EventDone, StopReason: llm.StopReasonRefusal}}}}
		calls := 0
		rt := &Runtime{LLM: provider, Tools: tool.NewRegistry(), Session: session.NewSession("a", "k"), MaxTurns: 3, AgentLoop: LoopConfig{CompletionReview: func(context.Context, string) string { calls++; return "continue" }}}
		_, err := rt.RunSync(context.Background(), "question", nil)
		require.NoError(t, err)
		require.Zero(t, calls)
		require.Len(t, provider.requests, 1)
	})
	t.Run("cancel in callback", func(t *testing.T) {
		provider := &completionReviewProvider{responses: [][]llm.ChatEvent{completionAnswer("answer")}}
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		sess := session.NewSession("a", "k")
		rt := &Runtime{LLM: provider, Tools: tool.NewRegistry(), Session: sess, MaxTurns: 3, AgentLoop: LoopConfig{CompletionReview: func(context.Context, string) string { cancel(); return "continue" }}}
		_, err := rt.RunSync(ctx, "question", nil)
		require.Error(t, err)
		require.Len(t, provider.requests, 1)
		require.Len(t, assembleMessages(sess.View()), 2)
	})
}

func TestCompletionReviewSkipsTruncatedAnswer(t *testing.T) {
	provider := &completionReviewProvider{responses: [][]llm.ChatEvent{{
		{Type: llm.EventTextDelta, Text: "partial"},
		{Type: llm.EventDone, StopReason: "length"},
	}}}
	calls := 0
	rt := &Runtime{LLM: provider, Tools: tool.NewRegistry(), Session: session.NewSession("a", "k"), MaxTurns: 3, AgentLoop: LoopConfig{CompletionReview: func(context.Context, string) string {
		calls++
		return "continue"
	}}}
	_, err := rt.RunSync(context.Background(), "question", nil)
	require.Error(t, err)
	require.Zero(t, calls)
	require.Len(t, provider.requests, 1)
}

func TestCompletionReviewConfigMerge(t *testing.T) {
	base := func(context.Context, string) string { return "base" }
	override := func(context.Context, string) string { return "override" }
	require.Equal(t, "base", mergeLoopConfig(LoopConfig{CompletionReview: base}, LoopConfig{}).CompletionReview(context.Background(), ""))
	require.Equal(t, "override", mergeLoopConfig(LoopConfig{CompletionReview: base}, LoopConfig{CompletionReview: override}).CompletionReview(context.Background(), ""))
}
