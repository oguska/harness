package harmony

import (
	"math/rand"
	"strings"
	"testing"
)

func TestStripToolHeaders(t *testing.T) {
	headers := []string{
		"<|eom|><|start|>assistant to=find_files<|message|>",
		"< |eom|>< |start|>assistant to=bash< |message|>",
		"<|eom|><|start|>assistant to=ha_get_state<|message|>",
		"to=commentary<|message|>",
		"to=commentary< |message|>",
		"to=read_file<|message|>",
		"assistant to=bash<|message|>",
	}
	for _, h := range headers {
		if got := Strip(h, false); got != "" {
			t.Errorf("bare header %q -> %q", h, got)
		}
		if got := Strip("Checking.\n"+h, false); got != "Checking." {
			t.Errorf("trailing header %q -> %q", h, got)
		}
		if got := Strip("Checking.\n"+h+"\nMore prose.", false); got != "Checking.\nMore prose." {
			t.Errorf("mid-text header %q -> %q", h, got)
		}
	}
}

func TestStripRepeatedHeaders(t *testing.T) {
	text := "to=commentary<|message|>to=commentary< |message|>to=bash< |message|>" +
		"< |eom|>< |start|>assistant to=bash< |message|>" +
		"<|eom|><|start|>assistant to=bash<|message|>"
	if got := Strip(text, false); got != "" {
		t.Fatalf("repeated headers leaked: %q", got)
	}
	if got := Strip(text+"Diagnosis: real answer.", false); got != "Diagnosis: real answer." {
		t.Fatalf("prefix header leaked: %q", got)
	}
}

func TestStripPreservesCodeAndProse(t *testing.T) {
	const h = "<|eom|><|start|>assistant to=find_files<|message|>"
	for _, text := range []string{
		"`" + h + "`",
		"```\n" + h + "\n```",
		"Use `" + h + "` when debugging.",
		"~/.reins/worktrees/review-pr180",
		"compare a < b and set to=value without any token",
	} {
		if got := Strip(text, false); got != text {
			t.Errorf("changed %q -> %q", text, got)
		}
	}
}

func TestStripStreamingPrefixes(t *testing.T) {
	const h = "<|eom|><|start|>assistant to=find_files<|message|>"
	for n := 1; n <= len(h); n++ {
		if got := Strip("Checking.\n"+h[:n], true); got != "Checking." {
			t.Fatalf("split %d: %q", n, got)
		}
	}
}

func TestFilterAcrossChunks(t *testing.T) {
	const h = "<|eom|><|start|>assistant to=find_files<|message|>"
	stream := "Checking.\n" + h + "\nDone."
	want := Strip(stream, false)
	for chunk := 1; chunk <= len(stream); chunk++ {
		var f Filter
		var got strings.Builder
		for i := 0; i < len(stream); i += chunk {
			end := min(i+chunk, len(stream))
			got.WriteString(f.Write(stream[i:end]))
		}
		got.WriteString(f.Flush())
		if got.String() != want {
			t.Fatalf("chunk %d: got %q want %q", chunk, got.String(), want)
		}
	}
}

func TestFilterHoldsBareHeader(t *testing.T) {
	var f Filter
	if out := f.Write("to=commentary"); out != "" {
		t.Fatalf("bare header emitted early: %q", out)
	}
	if out := f.Write("<|message|>"); out != "" {
		t.Fatalf("header emitted: %q", out)
	}
	if out := f.Write("Answer."); out != "Answer." {
		t.Fatalf("answer lost: %q", out)
	}
	if out := f.Flush(); out != "" {
		t.Fatalf("flush leaked: %q", out)
	}
}

func TestFilterNormalTextFlows(t *testing.T) {
	var f Filter
	var got strings.Builder
	for _, d := range []string{"Hello", " ", "world", ".\n", "Second"} {
		got.WriteString(f.Write(d))
	}
	got.WriteString(f.Flush())
	if got.String() != "Hello world.\nSecond" {
		t.Fatalf("got %q", got.String())
	}
}

func TestStripHarmonyHeaderForms(t *testing.T) {
	cases := []string{
		"assistant<|channel|>final<|message|>",
		"assistant<|channel|>commentary to=functions.bash<|constrain|>json<|message|>",
		"<|start|>assistant<|channel|>analysis<|message|>",
		"<|channel|>final<|message|>",
		"<|channel|>commentary to=bash<|message|>",
		"<|constrain|>json<|message|>",
		"to=functions.bash<|message|>",
		"assistant to=bash<|message|>",
		"< |channel| >final< |message| >",
		"to=commentary<|message|>to=bash< |message|><|eom|><|start|>assistant to=read_file<|message|>",
	}
	for _, h := range cases {
		if got := Strip(h, false); got != "" {
			t.Errorf("header %q -> %q", h, got)
		}
		if got := Strip("Before.\n"+h+"\nAfter.", false); got != "Before.\nAfter." {
			t.Errorf("embedded header %q -> %q", h, got)
		}
		// Adjacent framing is removed without inventing whitespace.
		if got := Strip("Before."+h+"After", false); got != "Before.After" {
			t.Errorf("adjacent header %q -> %q", h, got)
		}
	}
}

func TestStripKeepsAmbiguousProse(t *testing.T) {
	for _, text := range []string{
		"ask the assistant to=bash",
		"set to=value without any token",
		"an assistant said hi",
		"to=",
		"assistant",
		"TO=value",
		"a < b and c > d",
	} {
		if got := Strip(text, false); got != text {
			t.Errorf("prose %q -> %q", text, got)
		}
	}
}

func TestStripDropsTruncatedStrongFraming(t *testing.T) {
	for _, text := range []string{
		"<|eom",
		"<|",
		"assistant to=bash<|mess",
		"<|start|>assistant<|channel|>final",
	} {
		if got := Strip("Checking.\n"+text, false); got != "Checking." {
			t.Errorf("truncated %q -> %q", text, got)
		}
	}
}

func TestStripCodeSpansAndFences(t *testing.T) {
	const h = "<|eom|><|start|>assistant to=find_files<|message|>"
	preserved := []string{
		"`" + h + "`",
		"``a ` " + h + "``",
		"```\n" + h + "\n```",
		"~~~\n" + h + "\n~~~",
		"Use `" + h + "` when debugging.",
		"Before\n```go\n" + h + "\n```\nAfter",
	}
	for _, text := range preserved {
		if got := Strip(text, false); got != text {
			t.Errorf("code changed %q -> %q", text, got)
		}
	}
	if got := Strip("Use `code` "+h+" done", false); got != "Use `code` done" {
		t.Errorf("header after code span -> %q", got)
	}
	// A single stray backtick does not protect the rest of the line.
	if got := Strip("Use `x "+h, false); got != "Use `x" {
		t.Errorf("unclosed inline backtick -> %q", got)
	}
}

func TestFilterPrefixStabilityAcrossChunkings(t *testing.T) {
	streams := []string{
		"Checking.\n<|eom|><|start|>assistant to=find_files<|message|>\nDone.",
		"<|eom|><|start|>assistant to=bash<|message|>Diagnosis: real answer.",
		"to=commentary<|message|>to=commentary< |message|>to=bash< |message|>",
		"Hello world.\nSecond line with a trailing letter a",
		"Use `" + "<|eom|><|start|>assistant to=bash<|message|>" + "` now.",
		"An assistant to=bash and set to=value, then done.",
		"Hello \n\n  <|channel|>final<|message|>  World.\t\n",
		"a < b and c > d\nto",
		"Before.assistant<|channel|>commentary to=functions.bash<|constrain|>json<|message|>After.",
	}
	for _, stream := range streams {
		want := Strip(stream, false)
		for chunk := 1; chunk <= len(stream); chunk++ {
			var f Filter
			var got strings.Builder
			for i := 0; i < len(stream); i += chunk {
				end := min(i+chunk, len(stream))
				out := f.Write(stream[i:end])
				got.WriteString(out)
				if !strings.HasPrefix(want, got.String()) {
					t.Fatalf("chunk %d after %d bytes: emitted prefix %q is not a prefix of %q",
						chunk, end, got.String(), want)
				}
			}
			got.WriteString(f.Flush())
			if got.String() != want {
				t.Fatalf("chunk %d stream %q:\n got %q\nwant %q", chunk, stream, got.String(), want)
			}
		}
	}
}

func TestFilterHoldsIncompleteCodeSpan(t *testing.T) {
	var f Filter
	if got := f.Write("Use `"); got != "Use" {
		t.Fatalf("opening backtick: %q", got)
	}
	if got := f.Write("<|eom|>"); got != "" {
		t.Fatalf("protocol-looking code emitted before close: %q", got)
	}
	if got := f.Write("` ok"); got != " `<|eom|>` ok" {
		t.Fatalf("closed code span: %q", got)
	}
	if got := f.Flush(); got != "" {
		t.Fatalf("flush: %q", got)
	}
}

func TestFilterFlushTruncatedSoftHeaderIsLiteral(t *testing.T) {
	var f Filter
	var got strings.Builder
	for _, d := range []string{"Ask the ", "assistant to=bash"} {
		got.WriteString(f.Write(d))
	}
	got.WriteString(f.Flush())
	if got.String() != "Ask the assistant to=bash" {
		t.Fatalf("got %q", got.String())
	}
}

// TestFilterTrailingBacktickRunsStreaming pins the inline-code projection:
// a closing backtick run at EOF can grow into a longer run on the next chunk,
// which changes pairing. Streaming must hold it rather than emit the span
// early (a leaking framing token inside the re-paired region).
func TestFilterTrailingBacktickRunsStreaming(t *testing.T) {
	const h = "<|channel|>commentary to=functions.bash<|message|>"
	streams := []string{
		"`<|eom|>`",
		"`<|eom|>``",
		"`<|eom|>```",
		"Use `<|eom|>` ok",
		"Use `<|eom|>`` ok",
		"`<|eom|>`\nnext line",
		"`<|eom|>```\nnext line",
		"before `<|channel|>final` and `" + h + "`",
		"`" + h + "``` after",
	}
	for _, stream := range streams {
		want := Strip(stream, false)
		for chunk := 1; chunk <= len(stream); chunk++ {
			var f Filter
			var got strings.Builder
			for i := 0; i < len(stream); i += chunk {
				out := f.Write(stream[i:min(i+chunk, len(stream))])
				got.WriteString(out)
				if !strings.HasPrefix(want, got.String()) {
					t.Fatalf("stream %q chunk %d after %d: emitted %q is not a prefix of %q",
						stream, chunk, i+chunk, got.String(), want)
				}
			}
			got.WriteString(f.Flush())
			if got.String() != want {
				t.Fatalf("stream %q chunk %d: got %q want %q", stream, chunk, got.String(), want)
			}
		}
	}
}

// TestFilterChunkedProjectionInvariants is a fixed-seed property regression:
// every chunking of a generated stream must emit only prefixes of the full
// projection and converge to the same final text on Flush.
func TestFilterChunkedProjectionInvariants(t *testing.T) {
	pieces := []string{
		"a", "t", "to", "to=", "assistant", "assistant ", " ", "\n", "Checking.", "More",
		"<", "|", ">", "<|", "<|eom|>", "<|start|>", "<|message|>", "<|channel|>",
		"final", "commentary", "json", "<|constrain|>", "to=bash", "to=functions.bash",
		"`", "``", "```", "~~~", "<atem:x>", "=", ".", "(", ")",
		"< |eom| >", "< | channel | >", "to=functions.bash<|message|>",
		"<|eom|><|start|>assistant to=find_files<|message|>",
		"`<|eom|>`", "```\n<|eom|>\n```",
	}
	for seed := int64(1); seed <= 3; seed++ {
		rng := rand.New(rand.NewSource(seed))
		for iter := 0; iter < 300; iter++ {
			var b strings.Builder
			for i, n := 0, 1+rng.Intn(16); i < n; i++ {
				b.WriteString(pieces[rng.Intn(len(pieces))])
			}
			stream := b.String()
			want := Strip(stream, false)
			for _, chunk := range []int{1, 2, 3, 1 + rng.Intn(len(stream))} {
				var f Filter
				var got strings.Builder
				for i := 0; i < len(stream); i += chunk {
					got.WriteString(f.Write(stream[i:min(i+chunk, len(stream))]))
					if !strings.HasPrefix(want, got.String()) {
						t.Fatalf("seed %d iter %d stream %q chunk %d: emitted %q not prefix of %q",
							seed, iter, stream, chunk, got.String(), want)
					}
				}
				got.WriteString(f.Flush())
				if got.String() != want {
					t.Fatalf("seed %d iter %d stream %q chunk %d: got %q want %q",
						seed, iter, stream, chunk, got.String(), want)
				}
			}
		}
	}
}
