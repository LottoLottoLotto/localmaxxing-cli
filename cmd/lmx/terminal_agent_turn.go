package main

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	// How long a run waits for a dead model endpoint before giving up on it.
	terminalEndpointRecoveryWait  = 5 * time.Minute
	terminalEndpointProbeInterval = 10 * time.Second
	// Consecutive replies that end inside reasoning before the task is stopped.
	terminalTruncatedReplyLimit = 4
)

const terminalTruncatedReplyPrompt = "Your previous reply used the whole output allowance on reasoning and never reached an answer. Keep the reasoning short and reply now in the required format."

// callTerminalAgentTurn makes one agent turn's model call. A failed call is
// retried once on a smaller context. If the endpoint itself is down it waits
// for it to come back and tries again; an endpoint that stays down returns
// endpoint_unavailable so the run stops instead of failing every later task.
func callTerminalAgentTurn(ctx context.Context, cfg terminalConfig, taskID string, turn int, deadline time.Time, baseURL, model string, messages *[]map[string]any, temperature float64, maxTokens int) (string, string, terminalTokenUsage, error) {
	usage := terminalTokenUsage{}
	thinking := terminalRequestThinking(cfg, model)
	attempt := func(label string, tokens int, reserveRetry bool) (string, string, error) {
		timeout := terminalModelRequestTimeout(cfg, deadline, reserveRetry)
		content, reasoning, callUsage, err := callTerminalModelWithHeartbeatContext(ctx, cfg, taskID, turn, label, deadline, func() (string, string, terminalTokenUsage, error) {
			return callOpenAIChatMessagesContext(ctx, baseURL, model, *messages, cfg.apiKey, tokens, temperature, cfg.topP, nil, cfg.nativeTools, thinking, timeout)
		})
		usage.add(callUsage)
		return content, reasoning, err
	}
	content, reasoning, err := attempt("initial", maxTokens, true)
	if err == nil {
		return content, reasoning, usage, nil
	}
	firstErr := err
	*messages = trimTerminalMessagesForRetry(*messages)
	content, reasoning, err = attempt("retry", terminalModelMaxTokens(cfg, true), false)
	if err == nil {
		return content, reasoning, usage, nil
	}
	if ctx.Err() == nil && time.Now().Before(deadline) && !terminalEndpointHealthy(ctx, baseURL, cfg.apiKey) {
		if !awaitTerminalEndpoint(ctx, cfg, taskID, baseURL, deadline) {
			return "", "", usage, cliError{"endpoint_unavailable", "The model endpoint stopped answering and did not come back.", []string{"Restart the OpenAI-compatible server, then rerun the same command with --resume auto; --base-url may point at its new address."}, map[string]any{"taskId": taskID, "baseUrl": baseURL, "firstError": firstErr.Error(), "retryError": err.Error()}}
		}
		content, reasoning, err = attempt("recovered", maxTokens, false)
		if err == nil {
			return content, reasoning, usage, nil
		}
	}
	return "", "", usage, terminalModelCallFailure(taskID, deadline, firstErr, err)
}

// terminalEndpointHealthy reports whether the OpenAI-compatible server answers /v1/models.
func terminalEndpointHealthy(ctx context.Context, baseURL, apiKey string) bool {
	probeCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	_, err := fetchEndpointJSONContext(probeCtx, openAIBaseURL(baseURL)+"/v1/models", apiKey)
	return err == nil
}

// awaitTerminalEndpoint polls a dead endpoint until it answers again, the
// recovery wait runs out, or the agent deadline passes.
func awaitTerminalEndpoint(ctx context.Context, cfg terminalConfig, taskID, baseURL string, deadline time.Time) bool {
	wait := cfg.endpointRecoveryWait
	if wait <= 0 {
		wait = terminalEndpointRecoveryWait
	}
	interval := cfg.endpointProbeInterval
	if interval <= 0 {
		interval = terminalEndpointProbeInterval
	}
	limit := time.Now().Add(wait)
	if deadline.Before(limit) {
		limit = deadline
	}
	printStatus(cfg.args, "terminal_endpoint_down", map[string]any{"taskId": taskID, "baseUrl": baseURL, "waitSec": int(time.Until(limit).Seconds())})
	for time.Now().Before(limit) {
		select {
		case <-ctx.Done():
			return false
		case <-time.After(interval):
		}
		if terminalEndpointHealthy(ctx, baseURL, cfg.apiKey) {
			printStatus(cfg.args, "terminal_endpoint_recovered", map[string]any{"taskId": taskID, "baseUrl": baseURL})
			return true
		}
	}
	return false
}

// terminalTurnTemperature raises the sampling temperature while the agent is
// stuck in a loop and restores the configured one once it moves on.
func terminalTurnTemperature(cfg terminalConfig, stagnation *terminalStagnationTracker) float64 {
	if stagnation.stuck() && cfg.temperature < terminalStagnationTemperature {
		return terminalStagnationTemperature
	}
	return cfg.temperature
}

// terminalTurnMaxTokens is the completion cap for the next call: the default,
// doubled after a reply that ran out inside reasoning. An explicit --max-tokens
// is never exceeded.
func terminalTurnMaxTokens(cfg terminalConfig, truncated int) int {
	tokens := terminalModelMaxTokens(cfg, false)
	if truncated > 0 && cfg.maxTokens <= 0 {
		tokens *= 2
	}
	return tokens
}

// terminalReplyTruncated reports a reply that produced reasoning and no answer:
// the model hit the output cap, or stopped, before leaving its thinking block.
// That is a budget problem, not a malformed reply.
func terminalReplyTruncated(content, reasoning string) bool {
	return strings.TrimSpace(content) == "" && strings.TrimSpace(reasoning) != ""
}

// terminalNoteTruncatedReply records a truncated reply and reports whether the
// agent should stop.
func terminalNoteTruncatedReply(cfg terminalConfig, taskID string, turn, consecutive int, transcript *strings.Builder) bool {
	printStatus(cfg.args, "terminal_reply_truncated", map[string]any{"taskId": taskID, "turn": turn, "consecutive": consecutive})
	if consecutive >= terminalTruncatedReplyLimit {
		transcript.WriteString("## Note\nStopping after repeated replies that ended inside reasoning without an answer.\n")
		return true
	}
	transcript.WriteString("## Note\nReply ended inside reasoning without an answer; asked the model to answer with less reasoning.\n")
	return false
}

// terminalTruncatedReplyMessages continues the conversation after a truncated
// reply without feeding the unfinished reasoning back to the model.
func terminalTruncatedReplyMessages() []map[string]any {
	return []map[string]any{
		{"role": "assistant", "content": "[no answer: the reply ended inside reasoning]"},
		{"role": "user", "content": terminalTruncatedReplyPrompt},
	}
}

// terminalEndpointMovedOnly reports whether a checkpoint differs from the
// current run only in where the model is served.
func terminalEndpointMovedOnly(saved, current map[string]string) bool {
	changed := terminalChangedFingerprintFields(saved, current)
	if len(changed) == 0 {
		return false
	}
	for _, field := range changed {
		if field != "baseUrl" && field != "containerBaseUrl" {
			return false
		}
	}
	return true
}

var terminalANSIEscapePattern = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)`)

// sanitizeTerminalOutputForModel drops what a model cannot read from command
// output: ANSI escapes, control characters, and lines that are mostly binary.
func sanitizeTerminalOutputForModel(output string) string {
	output = terminalANSIEscapePattern.ReplaceAllString(strings.ToValidUTF8(output, string(utf8.RuneError)), "")
	unreadable := func(r rune) bool {
		return r == utf8.RuneError || r == 0x7f || (r < 0x20 && r != '\n' && r != '\t' && r != '\r')
	}
	var b strings.Builder
	binaryBytes := 0
	flushBinary := func() {
		if binaryBytes > 0 {
			fmt.Fprintf(&b, "[binary data: %d bytes omitted]\n", binaryBytes)
			binaryBytes = 0
		}
	}
	for _, line := range strings.SplitAfter(output, "\n") {
		bad, total := 0, 0
		for _, r := range line {
			total++
			if unreadable(r) {
				bad++
			}
		}
		if bad >= 4 && bad*5 > total {
			binaryBytes += len(line)
			continue
		}
		flushBinary()
		if bad == 0 {
			b.WriteString(line)
			continue
		}
		for _, r := range line {
			if !unreadable(r) {
				b.WriteRune(r)
			}
		}
	}
	flushBinary()
	return b.String()
}
