package openai

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/sausheong/harness/llm"
)

// streamFixture serves the given SSE lines from an OpenAI-compatible
// endpoint and returns the concatenated text deltas plus whether a
// framing token survived anywhere in the assembled text.
func streamFixtureText(t *testing.T, lines ...string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			fmt.Fprint(w, l)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	p := NewOpenAIProviderWithKind("fixture", srv.URL, "openai-compatible")
	stream, err := p.ChatStream(context.Background(), llm.ChatRequest{Model: "fixture"})
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for e := range stream {
		switch e.Type {
		case llm.EventTextDelta:
			text.WriteString(e.Text)
		case llm.EventError:
			t.Fatal(e.Error)
		}
	}
	return text.String()
}

func contentDelta(c string) string {
	return fmt.Sprintf("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":%q}}]}\n\n", c)
}

func TestHarmonyFramingStrippedFromStream(t *testing.T) {
	const header = "<|eom|><|start|>assistant to=find_files<|message|>"
	got := streamFixtureText(t,
		contentDelta("Looking now."),
		contentDelta("\n<|eom|><|sta"), // split token across deltas
		contentDelta("rt|>assistant to=find_files<|message|>"),
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"find_files\",\"arguments\":\"{}\"}}]}}]}\n\n",
		"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
	)
	if got != "Looking now." {
		t.Fatalf("framing leaked or prose mangled: %q", got)
	}
}

func TestHarmonyFramingNeverStrandsHeldText(t *testing.T) {
	// Stream dies mid-header with no finish reason: the finalized flush
	// drops the strong partial (the tokens) and never strands the prose.
	// The trailing "assis" is an ambiguous (soft) prefix — the protocol
	// keeps it on purpose, since eating real prose is worse than leaking
	// a truncated fragment when the stream dies.
	got := streamFixtureText(t,
		contentDelta("Answer text"),
		contentDelta(" more<|eom|><|start|>assis"),
	)
	if strings.Contains(got, "<|") || !strings.HasPrefix(got, "Answer text more") {
		t.Fatalf("held text stranded or tokens leaked: %q", got)
	}
}

func TestHarmonyFramingQuotedInCodeSurvives(t *testing.T) {
	got := streamFixtureText(t,
		contentDelta("The marker `"),
		contentDelta("<|eom|>` ends headers"),
		"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
	)
	if !strings.Contains(got, "`<|eom|>`") {
		t.Fatalf("quoted framing inside inline code was stripped: %q", got)
	}
}
