package runtime

import (
	"context"
	"errors"
	"fmt"
)

// Outcome classifies completed operations. A tool failure does not by itself
// terminate the agent: the model may recover on its next turn.
type Outcome string

const (
	Success         Outcome = "success"
	Cancelled       Outcome = "cancelled"
	TurnLimit       Outcome = "turn_limit"
	OutputLimit     Outcome = "output_limit"
	ProviderFailure Outcome = "provider_failure"
	ToolFailure     Outcome = "tool_failure"
	RuntimeFailure  Outcome = "runtime_failure"
)

type outcomeError struct {
	kind Outcome
	err  error
}

func (e *outcomeError) Error() string { return e.err.Error() }
func (e *outcomeError) Unwrap() error { return e.err }

// OutcomeOf preserves classification through errors wrapped with %w.
func OutcomeOf(err error) Outcome {
	if err == nil {
		return Success
	}
	if errors.Is(err, context.Canceled) {
		return Cancelled
	}
	var failure *outcomeError
	if errors.As(err, &failure) {
		return failure.kind
	}
	return RuntimeFailure
}

// Outcome returns the terminal outcome, ToolFailure for a failed tool result,
// or the empty string for other intermediate events.
func (e AgentEvent) Outcome() Outcome {
	switch e.Type {
	case EventDone:
		return Success
	case EventAborted:
		return Cancelled
	case EventError:
		if e.Error == nil {
			return RuntimeFailure
		}
		return OutcomeOf(e.Error)
	case EventToolResult:
		if e.Result != nil && e.Result.Error != "" {
			return ToolFailure
		}
	}
	return ""
}

func providerFailure(err error) error {
	if err == nil {
		err = errors.New("provider emitted an error without details")
	}
	return &outcomeError{ProviderFailure, err}
}

func responseFailure(reason string, empty bool, limit int) error {
	if reason == "length" || reason == "max_tokens" {
		return &outcomeError{OutputLimit, fmt.Errorf("model reached its output limit (%d tokens) before finishing; increase max_output or use a model with a larger output allowance", limit)}
	}
	if empty {
		return providerFailure(errors.New("model returned no answer; try again or choose another model"))
	}
	return nil
}
