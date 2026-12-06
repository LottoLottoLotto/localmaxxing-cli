package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fixtureChatRequest struct {
	MaxTokens          int            `json:"max_tokens"`
	Temperature        float64        `json:"temperature"`
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs"`
}

func fixtureChatReply(w http.ResponseWriter, content, reasoning string) {
	_ = json.NewEncoder(w).Encode(map[string]any{
		"choices": []any{map[string]any{"message": map[string]any{"content": content, "reasoning": reasoning}}},
	})
}

func fixtureTerminalConfig() terminalConfig {
	return terminalConfig{
		args:                  parseArgs([]string{"eval", "terminal", "run", "--quiet"}),
		agentTimeoutSec:       30,
		endpointTimeout:       5 * time.Second,
		endpointRecoveryWait:  300 * time.Millisecond,
		endpointProbeInterval: 10 * time.Millisecond,
	}
}

func TestReasoningOnlyReplyGetsMoreRoomAndIsNotMalformed(t *testing.T) {
	var caps []int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request fixtureChatRequest
		_ = json.NewDecoder(r.Body).Decode(&request)
		caps = append(caps, request.MaxTokens)
		if len(caps) <= 3 {
			fixtureChatReply(w, "", "still thinking about the task")
			return
		}
		fixtureChatReply(w, "TASK_COMPLETE", "")
	}))
	defer server.Close()

	_, transcript, _, err := runTerminalAgentLoop(context.Background(), terminalTask{ID: "truncated", Instruction: "Finish.", Agent: terminalAgentConfig{MaxTurns: 8}}, "unused-container", server.URL, "plain-model", fixtureTerminalConfig())
	if err != nil {
		t.Fatalf("runTerminalAgentLoop: %v", err)
	}
	// Three malformed replies in a row would have ended the task before the fourth call.
	if !strings.Contains(transcript, "Model signaled TASK_COMPLETE") || strings.Contains(transcript, "non-executable") {
		t.Fatalf("three reasoning-only replies must not end the task:\n%s", transcript)
	}
	want := []int{defaultTerminalModelMaxTokens, 2 * defaultTerminalModelMaxTokens, 2 * defaultTerminalModelMaxTokens, 2 * defaultTerminalModelMaxTokens}
	if len(caps) != len(want) {
		t.Fatalf("max_tokens per call = %v, want %v", caps, want)
	}
	for i := range want {
		if caps[i] != want[i] {
			t.Fatalf("max_tokens per call = %v, want %v", caps, want)
		}
	}
}

func TestReasoningOnlyRepliesStopTheTaskAtTheLimit(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		fixtureChatReply(w, "", "thinking forever")
	}))
	defer server.Close()

	cfg := fixtureTerminalConfig()
	cfg.maxTokens = 512
	_, transcript, _, err := runTerminalAgentLoop(context.Background(), terminalTask{ID: "truncated", Instruction: "Finish.", Agent: terminalAgentConfig{MaxTurns: 50}}, "unused-container", server.URL, "plain-model", cfg)
	if err != nil {
		t.Fatalf("runTerminalAgentLoop: %v", err)
	}
	if calls != terminalTruncatedReplyLimit || !strings.Contains(transcript, "Stopping after repeated replies that ended inside reasoning") {
		t.Fatalf("calls = %d, want %d; transcript:\n%s", calls, terminalTruncatedReplyLimit, transcript)
	}
}

func TestExplicitThinkingLevelTurnsQwenThinkingOn(t *testing.T) {
	var got any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request fixtureChatRequest
		_ = json.NewDecoder(r.Body).Decode(&request)
		got = request.ChatTemplateKwargs["enable_thinking"]
		fixtureChatReply(w, "TASK_COMPLETE", "")
	}))
	defer server.Close()

	cfg := fixtureTerminalConfig()
	cfg.thinkingLevel = "high"
	if _, _, _, err := runTerminalAgentLoop(context.Background(), terminalTask{ID: "thinking", Instruction: "Finish.", Agent: terminalAgentConfig{MaxTurns: 1}}, "unused-container", server.URL, "Qwen3.8-27B", cfg); err != nil {
		t.Fatalf("runTerminalAgentLoop: %v", err)
	}
	if got != true {
		t.Fatalf("enable_thinking = %v, want true for --thinking-level high", got)
	}
	if thinking := terminalRequestThinking(cfg, "glm-5.3-flash"); thinking != nil {
		t.Fatalf("non-Qwen template switch = %v, want untouched", *thinking)
	}
}

func TestDeadEndpointEndsTheTurnAsEndpointUnavailable(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	url := server.URL
	server.Close()

	messages := []map[string]any{{"role": "user", "content": "hi"}}
	_, _, _, err := callTerminalAgentTurn(context.Background(), fixtureTerminalConfig(), "task", 1, time.Now().Add(30*time.Second), url, "plain-model", &messages, 0, 64)
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "endpoint_unavailable" {
		t.Fatalf("error = %#v, want endpoint_unavailable", err)
	}
}

func TestEndpointThatComesBackIsRetried(t *testing.T) {
	var probes atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			if probes.Add(1) <= 2 {
				http.Error(w, "loading", http.StatusServiceUnavailable)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{}})
			return
		}
		if probes.Load() <= 2 {
			http.Error(w, "engine dead", http.StatusInternalServerError)
			return
		}
		fixtureChatReply(w, "back", "")
	}))
	defer server.Close()

	messages := []map[string]any{{"role": "user", "content": "hi"}}
	content, _, _, err := callTerminalAgentTurn(context.Background(), fixtureTerminalConfig(), "task", 1, time.Now().Add(30*time.Second), server.URL, "plain-model", &messages, 0, 64)
	if err != nil || content != "back" {
		t.Fatalf("recovered call = (%q, %v), want (back, nil)", content, err)
	}
}

func TestRequestErrorOnHealthyEndpointStaysModelCallFailed(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{}})
			return
		}
		http.Error(w, "context too long", http.StatusBadRequest)
	}))
	defer server.Close()

	messages := []map[string]any{{"role": "user", "content": "hi"}}
	_, _, _, err := callTerminalAgentTurn(context.Background(), fixtureTerminalConfig(), "task", 1, time.Now().Add(30*time.Second), server.URL, "plain-model", &messages, 0, 64)
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "model_call_failed" {
		t.Fatalf("error = %#v, want model_call_failed", err)
	}
}

func TestStagnationIgnoresMemoryAddressesInOutput(t *testing.T) {
	var tracker terminalStagnationTracker
	outputs := []string{
		"RuntimeError: system 'MultibodyPlant@000000000bc111c0' at 0x7f93a4bff1a0\n[exit=1]",
		"RuntimeError: system 'MultibodyPlant@000000002979c1b0' at 0x7f11b2c001f0\n[exit=1]",
		"RuntimeError: system 'MultibodyPlant@00000000aa79c1b0' at 0x7f00b2c001f0\n[exit=1]",
	}
	var warn bool
	for _, output := range outputs {
		warn, _ = tracker.observe("python sim.py", output)
	}
	if !warn || !tracker.stuck() {
		t.Fatalf("three runs differing only in addresses must count as a repeat: exactRepeats=%d", tracker.exactRepeats)
	}
}

func TestStagnationCatchesSameCommandWithChangingOutput(t *testing.T) {
	var tracker terminalStagnationTracker
	for repeat := 1; repeat <= terminalStagnationCommandStopRepeats; repeat++ {
		warn, stop := tracker.observe("tail -1 build.log", "line "+strings.Repeat("x", repeat))
		if warn != (repeat == terminalStagnationCommandWarnRepeats) {
			t.Fatalf("repeat %d warn = %v", repeat, warn)
		}
		if stop != (repeat >= terminalStagnationCommandStopRepeats) {
			t.Fatalf("repeat %d stop = %v", repeat, stop)
		}
	}
	// Wait-only batches carry no command and must never trip the command counter.
	var waiting terminalStagnationTracker
	for repeat := 1; repeat <= 2*terminalStagnationCommandStopRepeats; repeat++ {
		if warn, stop := waiting.observe("", "tick "+strings.Repeat("x", repeat)); warn || stop {
			t.Fatalf("wait-only batch %d tripped stagnation", repeat)
		}
	}
}

func TestStuckAgentIsSampledAtHigherTemperatureUntilItMovesOn(t *testing.T) {
	cfg := terminalConfig{temperature: 0}
	var tracker terminalStagnationTracker
	for range terminalStagnationWarnRepeats {
		tracker.observe("ls", "same")
	}
	if got := terminalTurnTemperature(cfg, &tracker); got != terminalStagnationTemperature {
		t.Fatalf("stuck temperature = %v, want %v", got, terminalStagnationTemperature)
	}
	tracker.observe("cat notes.txt", "different")
	if got := terminalTurnTemperature(cfg, &tracker); got != 0 {
		t.Fatalf("temperature after progress = %v, want the configured 0", got)
	}
	if got := terminalTurnTemperature(terminalConfig{temperature: 1.0}, &terminalStagnationTracker{exactRepeats: 5}); got != 1.0 {
		t.Fatalf("a higher configured temperature must not be lowered, got %v", got)
	}
}

func TestTrimCutsToHalfBudgetAndCarriesADigestAcrossTrims(t *testing.T) {
	turn := func(i int) []map[string]any {
		reply, _ := json.Marshal(map[string]any{"analysis": "step " + string(rune('A'+i)) + " analysis", "plan": "p", "commands": []any{}})
		return []map[string]any{{"role": "assistant", "content": string(reply)}, {"role": "user", "content": strings.Repeat("o", 300)}}
	}
	messages := []map[string]any{{"role": "user", "content": "task"}, {"role": "assistant", "content": "first reply"}}
	for i := range 8 {
		messages = append(messages, turn(i)...)
	}
	budget := 2000
	got := trimTerminalMessagesTo(messages, budget, 24)
	if size := terminalMessagesBytes(got[3:]); size > budget/2 {
		t.Fatalf("kept recent messages = %d bytes, want at most half the %d budget", size, budget)
	}
	note := got[2]["content"].(string)
	if !strings.Contains(note, "step A analysis") || strings.Contains(note, "step H analysis") {
		t.Fatalf("digest must list omitted turns only:\n%s", note)
	}
	// Until the budget is exceeded again the prefix must not change at all.
	grown := append(append([]map[string]any{}, got...), turn(8)...)
	again := trimTerminalMessagesTo(grown, budget, 24)
	if len(again) != len(grown) {
		t.Fatalf("a conversation under budget was trimmed again: %d -> %d messages", len(grown), len(again))
	}
	for i := 9; i < 14; i++ {
		grown = append(grown, turn(i)...)
	}
	second := trimTerminalMessagesTo(grown, budget, 24)
	note = second[2]["content"].(string)
	if !strings.Contains(note, "step A analysis") || !strings.Contains(note, "step G analysis") {
		t.Fatalf("second trim lost the earlier digest:\n%s", note)
	}
	if strings.Count(note, terminalCompactionNotePrefix) != 1 {
		t.Fatalf("compaction notes must merge, not nest:\n%s", note)
	}
}

func TestTrimNeverStartsTheKeptTailWithAToolResult(t *testing.T) {
	messages := []map[string]any{{"role": "system", "content": "s"}, {"role": "user", "content": "task"}}
	for range 6 {
		messages = append(messages,
			map[string]any{"role": "assistant", "content": "", "tool_calls": []any{map[string]any{"id": "c"}}},
			map[string]any{"role": "tool", "tool_call_id": "c", "content": strings.Repeat("r", 200)})
	}
	got := trimTerminalMessagesTo(messages, 900, 3)
	if got[3]["role"] == "tool" {
		t.Fatalf("kept tail starts with an orphaned tool result: %#v", got[3])
	}
}

func TestSanitizeTerminalOutputForModel(t *testing.T) {
	plain := "total 8\n-rw-r--r-- 1 root root 12 café.txt\n\tindented\n"
	if got := sanitizeTerminalOutputForModel(plain); got != plain {
		t.Fatalf("plain text changed: %q", got)
	}
	colored := "\x1b[31mFAILED\x1b[0m tests/test_a.py\x07\n"
	if got := sanitizeTerminalOutputForModel(colored); got != "FAILED tests/test_a.py\n" {
		t.Fatalf("escapes not stripped: %q", got)
	}
	binary := "header\n\x00\x01\x02\xff\xfe\x03\x04abc\n\x05\x06\x07\x08\x0e\x0f\n" + "footer\n"
	got := sanitizeTerminalOutputForModel(binary)
	if !strings.HasPrefix(got, "header\n[binary data: ") || !strings.HasSuffix(got, " bytes omitted]\nfooter\n") || strings.Count(got, "[binary data:") != 1 {
		t.Fatalf("binary lines not collapsed into one marker: %q", got)
	}
}

func TestTokenUsageReadsOpenAICachedTokens(t *testing.T) {
	usage := tokenUsageFromObject(map[string]any{
		"prompt_tokens": float64(12143), "completion_tokens": float64(53), "total_tokens": float64(12196),
		"prompt_tokens_details": map[string]any{"cached_tokens": float64(10816)},
	})
	if usage.cacheReadTokens != 10816 || usage.inputTokens != 12143 || usage.totalTokens != 12196 {
		t.Fatalf("usage = %+v, want 10816 cached of 12143 input", usage)
	}
}

func TestCheckpointAcceptsAMovedEndpointButNothingElse(t *testing.T) {
	identity := func(baseURL, model string) map[string]string {
		_, fields, err := terminalLiveCheckpointFingerprint(terminalLiveCheckpointIdentity(parseArgs(nil), "terminal-bench-4-0", 1, nil, baseURL, model, "org/model", "INT4", "auto_round", nil, terminalConfig{}))
		if err != nil {
			t.Fatal(err)
		}
		return fields
	}
	saved := identity("http://127.0.0.1:39627", "qwen")
	if !terminalEndpointMovedOnly(saved, identity("http://127.0.0.1:39649", "qwen")) {
		t.Fatal("a changed port alone must be resumable")
	}
	if terminalEndpointMovedOnly(saved, identity("http://127.0.0.1:39649", "other-model")) {
		t.Fatal("a changed model must still mismatch")
	}
	if terminalEndpointMovedOnly(saved, saved) {
		t.Fatal("an unchanged checkpoint is not an endpoint move")
	}
}

func TestVerifierThatNeverStartedIsInfrastructureNotAFailedTest(t *testing.T) {
	for _, output := range []string{
		"/tests/test.sh: line 13: pytest: command not found\n",
		"/tests/test.sh: line 15: uv: command not found\n/usr/local/bin/python: No module named pytest\n",
	} {
		if !terminalVerifierInfrastructureFailure(output) {
			t.Fatalf("verifier that never ran its tests must be unscored: %q", output)
		}
	}
	ran := "============================= test session starts ==============================\nE   ModuleNotFoundError: No module named 'pytest_asyncio'\nsubprocess: uv: command not found\n1 failed in 0.3s\n"
	if terminalVerifierInfrastructureFailure(ran) {
		t.Fatal("a test session that ran and failed is a real failure")
	}
}

func TestResumeWithChangedOptionFailsBeforeBundlesAreFetched(t *testing.T) {
	root := t.TempDir()
	base := terminalConfig{maxTurns: 200}
	identity := terminalLiveCheckpointIdentity(parseArgs(nil), "terminal-bench-4-0", 1, []terminalBundle{{Task: terminalTask{ID: "a"}}}, "http://127.0.0.1:39627", "qwen", "org/model", "INT4", "auto_round", nil, base)
	fingerprint, fields, err := terminalLiveCheckpointFingerprint(identity)
	if err != nil {
		t.Fatal(err)
	}
	if err := writeTerminalJSONAtomic(filepath.Join(root, "run.json"), terminalLiveCheckpoint{Version: terminalLiveCheckpointVersion, State: "interrupted", Fingerprint: fingerprint, FingerprintFields: fields, Dataset: "terminal-bench-4-0", ShardIndex: 1, TaskIDs: []string{"a"}}); err != nil {
		t.Fatal(err)
	}
	args := parseArgs([]string{"eval", "terminal", "run", "--run-dir", root})
	if err := precheckTerminalLiveCheckpoint(args, "terminal-bench-4-0", "http://127.0.0.1:39649", "qwen", "org/model", "INT4", "auto_round", nil, base); err != nil {
		t.Fatalf("a moved endpoint must pass the precheck: %v", err)
	}
	err = precheckTerminalLiveCheckpoint(args, "terminal-bench-4-0", "http://127.0.0.1:39649", "qwen", "org/model", "INT4", "auto_round", nil, terminalConfig{maxTurns: 7})
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "checkpoint_mismatch" {
		t.Fatalf("changed --max-turns: error = %#v, want checkpoint_mismatch", err)
	}
	if changed, _ := asObject(cliErr.Details)["changedFields"].([]string); len(changed) != 1 || changed[0] != "maxTurns" {
		t.Fatalf("changedFields = %#v, want only maxTurns", cliErr.Details)
	}
}
