// Package harmony strips model protocol framing (Harmony/GPT-OSS tool
// headers and control tokens) from assistant text at the provider boundary,
// before it becomes a conversation turn. Harmony-style models (gpt-oss,
// Muse) emit their tool-call framing — "<|eom|><|start|>assistant
// to=NAME<|message|>" — as ordinary content alongside structured tool
// calls. Left in place it is persisted to transcripts and replayed to the
// model, reinforcing the emission. Stripping here keeps the conversation
// clean; callers may still defensively project at display time.
//
// Strip is also safe as a presentation filter: quoted framing inside
// inline code / fences is preserved verbatim.
package harmony

import "strings"

// Control tokens emitted by Harmony-style models. Some models degenerate and
// insert spaces inside the token ("< |eom|>"), so matching tolerates them.
var tokenNames = map[string]bool{
	"eom": true, "start": true, "message": true, "end": true, "call": true,
	"channel": true, "constrain": true, "return": true, "analysis": true,
	"commentary": true, "final": true,
}

// parseState classifies a protocol construct candidate at an offset.
type parseState int

const (
	parseNone parseState = iota
	parseComplete
	// parsePartialSoft is a prefix that could still grow into framing but is
	// not clear enough to delete from finalized text (e.g. a trailing "a" or
	// "to=" in ordinary prose). Streaming holds it so it never flashes.
	parsePartialSoft
	// parsePartialStrong is unambiguously protocol framing even when cut off
	// mid-token (e.g. "<|eom|" or "assistant to=bash<|mess").
	parsePartialStrong
)

// Strip projects protocol framing out of assistant text. With streaming set,
// trailing partial framing is held back so it never flashes while the model
// is still emitting it; finalized text only drops unambiguous partial framing.
// Backtick and fenced code spans are preserved verbatim.
func Strip(text string, streaming bool) string {
	if text == "" {
		return ""
	}
	out, removed := scan(text, streaming)
	if !removed {
		return text
	}
	return out
}

// segment is either visible text or a marker where protocol framing was
// removed. Markers let cleanup normalize only the whitespace adjacent to a
// removal instead of trimming or collapsing the rest of the message.
type segment struct {
	text    string
	removed bool
}

// scan strips protocol constructs outside code spans. When streaming is set,
// an unresolved inline code span at EOF and ambiguous protocol prefixes are
// held back (excluded from the returned text) until a later chunk resolves
// them.
func scan(s string, streaming bool) (string, bool) {
	var segs []segment
	plain := make([]byte, 0, len(s))
	removed := false
	held := false

	flush := func() {
		if len(plain) > 0 {
			segs = append(segs, segment{text: string(plain)})
			plain = plain[:0]
		}
	}
	markRemoved := func() {
		flush()
		removed = true
		if n := len(segs); n > 0 && segs[n-1].removed {
			return
		}
		segs = append(segs, segment{removed: true})
	}

	for i := 0; i < len(s); {
		// Fenced code blocks are documentation/code, not model framing.
		if strings.HasPrefix(s[i:], "```") || strings.HasPrefix(s[i:], "~~~") {
			delim := s[i : i+3]
			if k := strings.Index(s[i+3:], delim); k >= 0 {
				end := i + 3 + k + 3
				plain = append(plain, s[i:end]...)
				i = end
				continue
			}
			// An unclosed fence runs to the end of the message and is still
			// code (markdown renders it that way), so keep it verbatim and
			// stream it instead of stalling every code block.
			plain = append(plain, s[i:]...)
			i = len(s)
			break
		}
		// Inline code spans never cross a newline. A run of N backticks only
		// closes on a matching run of exactly N backticks.
		if s[i] == '`' {
			n := 1
			for i+n < len(s) && s[i+n] == '`' {
				n++
			}
			j := i + n
			end := -1
			for j < len(s) && s[j] != '\n' {
				if s[j] != '`' {
					j++
					continue
				}
				m := 1
				for j+m < len(s) && s[j+m] == '`' {
					m++
				}
				if m == n {
					end = j + m
					break
				}
				j += m
			}
			if end >= 0 {
				// A closing run at EOF can still grow into a longer run, which
				// changes pairing and therefore what is code. Hold the span
				// until a following byte resolves the run.
				if streaming && end == len(s) {
					held = true
					break
				}
				plain = append(plain, s[i:end]...)
				i = end
				continue
			}
			if streaming && j >= len(s) {
				// Could still close on this line; hold the backtick and
				// everything after it until resolved.
				held = true
				break
			}
			plain = append(plain, s[i:i+n]...)
			i += n
			continue
		}
		if s[i] == '<' {
			end, name, st := parseTokenName(s, i)
			switch st {
			case parseComplete:
				// A channel/constrain token is usually followed by its
				// value and the rest of the Harmony header. Consume the
				// whole sequence when it ends in a message/control token;
				// otherwise fall back to dropping just the token itself.
				if name == "channel" || name == "constrain" {
					if tailEnd, tailSt := parseHeaderRest(s, i, true); tailSt == parseComplete {
						markRemoved()
						i = tailEnd
						continue
					} else if tailSt == parsePartialStrong {
						markRemoved()
						i = len(s)
						continue
					}
				}
				markRemoved()
				i = end
				continue
			case parsePartialStrong:
				markRemoved()
				i = len(s)
				continue
			case parsePartialSoft:
				if streaming {
					markRemoved()
					i = len(s)
					continue
				}
			}
			plain = append(plain, '<')
			i++
			continue
		}
		if isHeaderStart(s, i) {
			end, st := parseHeader(s, i)
			switch st {
			case parseComplete:
				markRemoved()
				i = end
				continue
			case parsePartialStrong:
				markRemoved()
				i = len(s)
				continue
			case parsePartialSoft:
				if streaming {
					markRemoved()
					i = len(s)
					continue
				}
			}
		}
		plain = append(plain, s[i])
		i++
	}
	flush()
	if removed {
		return cleanup(segs), true
	}
	if held {
		return joinPlain(segs), true
	}
	return s, false
}

func joinPlain(segs []segment) string {
	var b strings.Builder
	for _, seg := range segs {
		if !seg.removed {
			b.WriteString(seg.text)
		}
	}
	return b.String()
}

// cleanup removes removal markers and normalizes only whitespace adjacent to
// them: trailing/leading framing disappears with its surrounding whitespace,
// and a header removed between two lines collapses the seam without touching
// the rest of the message.
func cleanup(segs []segment) string {
	out := make([]byte, 0)
	for i := 0; i < len(segs); i++ {
		if !segs[i].removed {
			out = append(out, segs[i].text...)
			continue
		}
		// Trim whitespace immediately before the removed span.
		b := len(out)
		for b > 0 && isSpace(out[b-1]) {
			b--
		}
		before := append([]byte(nil), out[b:]...)
		out = out[:b]
		// Consume whitespace immediately after the removed span, plus any
		// chained removals separated only by whitespace.
		var after []byte
		j := i + 1
		for j < len(segs) {
			if segs[j].removed {
				j++
				continue
			}
			t := segs[j].text
			k := 0
			for k < len(t) && isSpace(t[k]) {
				k++
			}
			after = append(after, t[:k]...)
			segs[j].text = t[k:]
			if segs[j].text != "" {
				break
			}
			j++
		}
		atStart := len(out) == 0
		atEnd := j >= len(segs)
		if !atStart && !atEnd {
			out = append(out, seam(before, after)...)
		}
		i = j - 1
	}
	return string(out)
}

// seam merges the whitespace on both sides of a removed construct.
func seam(before, after []byte) string {
	bn := strings.Count(string(before), "\n")
	an := strings.Count(string(after), "\n")
	if bn > 0 || an > 0 {
		n := max(bn, an)
		var indent string
		switch {
		case an > 0:
			indent = string(after[strings.LastIndex(string(after), "\n")+1:])
		case len(after) > 0:
			indent = string(after)
		case bn > 0:
			indent = string(before[strings.LastIndex(string(before), "\n")+1:])
		}
		return strings.Repeat("\n", n) + indent
	}
	if len(before) > 0 && len(after) > 0 {
		return " "
	}
	if len(before) > 0 {
		return string(before)
	}
	return string(after)
}

func isSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n'
}

func isHSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\r'
}

func isHeaderStart(s string, i int) bool {
	if i > 0 && isWordChar(s[i-1]) {
		return false
	}
	c := s[i]
	return c == 'a' || c == 'A' || c == 't' || c == 'T'
}

// parseTokenName matches <|name|> tolerating horizontal spaces inside:
// "< | name | >". Complete tokens match anywhere; partial tokens only at EOF.
func parseTokenName(s string, i int) (int, string, parseState) {
	if i >= len(s) || s[i] != '<' {
		return 0, "", parseNone
	}
	j := i + 1
	j = skipHSpace(s, j)
	if j >= len(s) {
		return 0, "", parsePartialSoft
	}
	if s[j] != '|' {
		return 0, "", parseNone
	}
	j++
	j = skipHSpace(s, j)
	start := j
	for j < len(s) && isLetter(s[j]) {
		j++
	}
	name := strings.ToLower(s[start:j])
	if j >= len(s) {
		if hasTokenPrefix(name) {
			return 0, name, parsePartialStrong
		}
		return 0, name, parseNone
	}
	if !tokenNames[name] {
		return 0, name, parseNone
	}
	j = skipHSpace(s, j)
	if j >= len(s) {
		return 0, name, parsePartialStrong
	}
	if s[j] != '|' {
		return 0, name, parseNone
	}
	j++
	j = skipHSpace(s, j)
	if j >= len(s) {
		return 0, name, parsePartialStrong
	}
	if s[j] != '>' {
		return 0, name, parseNone
	}
	return j + 1, name, parseComplete
}

func hasTokenPrefix(name string) bool {
	if name == "" {
		return true
	}
	for tok := range tokenNames {
		if strings.HasPrefix(tok, name) {
			return true
		}
	}
	return false
}

// parseHeader matches Harmony header forms outside code spans:
//
//	assistant to=<target><|message|>
//	assistant<|channel|>final<|message|>
//	assistant<|channel|>commentary to=<target><|constrain|>json<|message|>
//	to=<target><|message|>
//
// Partial headers are classified so streaming can hold them and finalized
// text only drops unambiguous framing.
func parseHeader(s string, i int) (int, parseState) {
	rest := s[i:]
	if len(rest) < len("assistant") && strings.EqualFold(rest, "assistant"[:len(rest)]) {
		return 0, parsePartialSoft
	}
	if len(rest) >= len("assistant") && strings.EqualFold(rest[:len("assistant")], "assistant") {
		k := i + len("assistant")
		if k < len(s) && isWordChar(s[k]) {
			return 0, parseNone
		}
		return parseHeaderRest(s, k, false)
	}
	// Bare to=<target><|message|> (models degenerate a header into just the
	// recipient line).
	end, st := parseToTarget(s, i)
	if st != parseComplete {
		return 0, st
	}
	return parseHeaderRest(s, end, false)
}

// parseHeaderRest consumes the remainder of a Harmony header after its role
// and/or initial recipient: optional channel/constrain token+value pairs,
// recipient clauses, and the terminating control token.
func parseHeaderRest(s string, i int, strong bool) (int, parseState) {
	j := i
	for {
		sp := skipHSpace(s, j)
		if sp >= len(s) {
			if strong {
				return 0, parsePartialStrong
			}
			return 0, parsePartialSoft
		}
		if s[sp] == '<' {
			end, name, st := parseTokenName(s, sp)
			switch st {
			case parseComplete:
				if name != "channel" && name != "constrain" {
					return end, parseComplete
				}
				strong = true
				j2 := skipHSpace(s, end)
				if j2 >= len(s) {
					return 0, parsePartialStrong
				}
				if s[j2] != '<' {
					if !isLetter(s[j2]) && s[j2] != '_' {
						return 0, parseNone
					}
					for j2 < len(s) && isHeaderValueChar(s[j2]) {
						j2++
					}
					if j2 >= len(s) {
						return 0, parsePartialStrong
					}
					if s[j2] != '<' && !isHSpace(s[j2]) {
						return 0, parseNone
					}
				}
				j = j2
				continue
			case parsePartialStrong:
				return 0, parsePartialStrong
			case parsePartialSoft:
				if strong {
					return 0, parsePartialStrong
				}
				return 0, parsePartialSoft
			default:
				return 0, parseNone
			}
		}
		if s[sp] == 't' || s[sp] == 'T' {
			end, st := parseToTarget(s, sp)
			switch st {
			case parseComplete:
				j = end
				continue
			case parsePartialStrong:
				return 0, parsePartialStrong
			case parsePartialSoft:
				if strong {
					return 0, parsePartialStrong
				}
				return 0, parsePartialSoft
			default:
				return 0, parseNone
			}
		}
		return 0, parseNone
	}
}

// parseToTarget parses "to=<target>" up to the end of the target name.
func parseToTarget(s string, i int) (int, parseState) {
	j := i
	rest := s[j:]
	if len(rest) < len("to") {
		if len(rest) > 0 && strings.EqualFold(rest, "to"[:len(rest)]) {
			return 0, parsePartialSoft
		}
		return 0, parseNone
	}
	if !strings.EqualFold(rest[:len("to")], "to") {
		return 0, parseNone
	}
	j += len("to")
	if j < len(s) && isWordChar(s[j]) {
		return 0, parseNone
	}
	j = skipHSpace(s, j)
	if j >= len(s) {
		return 0, parsePartialSoft
	}
	if s[j] != '=' {
		return 0, parseNone
	}
	j++
	j = skipHSpace(s, j)
	if j >= len(s) {
		return 0, parsePartialSoft
	}
	if !(isLetter(s[j]) || s[j] == '_') {
		return 0, parseNone
	}
	j++
	for j < len(s) && isTargetChar(s[j]) {
		j++
	}
	if j >= len(s) {
		// Without a following control token this is still ambiguous
		// ordinary prose (e.g. "ask the assistant to=bash"); streaming
		// holds it, finalized text only drops a header once its token
		// has begun.
		return 0, parsePartialSoft
	}
	return j, parseComplete
}

func skipHSpace(s string, i int) int {
	for i < len(s) && isHSpace(s[i]) {
		i++
	}
	return i
}

func isLetter(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isWordChar(c byte) bool {
	return isLetter(c) || (c >= '0' && c <= '9') || c == '_'
}

func isNameChar(c byte) bool {
	return isWordChar(c) || c == '.' || c == '-'
}

// isTargetChar additionally allows namespaced tool names (server/tool,
// functions:name) without letting header detection trigger inside paths.
func isTargetChar(c byte) bool {
	return isNameChar(c) || c == '/' || c == ':'
}

func isHeaderValueChar(c byte) bool {
	return isNameChar(c)
}

// Filter is a streaming projection: Write returns the newly safe suffix of
// the accumulated text, holding back a tail that may still grow into a
// protocol construct or whitespace affected by one. Flush emits whatever
// remains at end of message.
type Filter struct {
	raw     string
	emitted int
}

// Write appends a text delta and returns sanitized text safe to display now.
func (f *Filter) Write(delta string) string {
	if delta == "" {
		return ""
	}
	f.raw += delta
	vis := Strip(f.raw, true)
	// Trailing whitespace is held: a protocol construct arriving next can
	// trim it, so emitting it now would force a retraction. The prefix that
	// was already emitted is stable because Strip is monotonic.
	safe := len(vis)
	for safe > 0 && isSpace(vis[safe-1]) {
		safe--
	}
	if safe <= f.emitted {
		return ""
	}
	out := vis[f.emitted:safe]
	f.emitted = safe
	return out
}

// Flush emits the held tail (dropping a still-incomplete unambiguous
// protocol construct) and resets the filter.
func (f *Filter) Flush() string {
	if f.raw == "" {
		return ""
	}
	vis := Strip(f.raw, false)
	out := ""
	if len(vis) > f.emitted {
		out = vis[f.emitted:]
	}
	f.raw = ""
	f.emitted = 0
	return out
}
