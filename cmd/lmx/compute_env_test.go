package main

import (
	"bytes"
	"compress/gzip"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLaunchEnvVars(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_from-shell")
	file := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(file, []byte("# keys\n\nexport WANDB_API_KEY=\"wb=1 2\"\nMODEL = a/b\nHF_TOKEN='from-file'\nEMPTY=\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := launchEnvVars(parseArgs([]string{"compute", "launch", "m", "--env-file", file, "--env", "HF_TOKEN", "--env", "A=1,2"}))
	want := map[string]string{"WANDB_API_KEY": "wb=1 2", "MODEL": "a/b", "HF_TOKEN": "hf_from-shell", "EMPTY": "", "A": "1,2"}
	if err != nil || !maps.Equal(got, want) {
		t.Errorf("got %q, %v", got, err)
	}
}

func TestLaunchEnvErrorsShowNoValues(t *testing.T) {
	file := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(file, []byte("hf_secret\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, flags := range [][]string{{"--env", "hf_secret"}, {"--env", "=hf_secret"}, {"--env", "bad name=hf_secret"}, {"--env-file", file}} {
		_, err := launchEnvVars(parseArgs(append([]string{"compute", "launch", "m"}, flags...)))
		if err == nil || strings.Contains(err.Error(), "secret") {
			t.Errorf("%v: %v", flags, err)
		}
	}
}

func TestPodThreadVars(t *testing.T) {
	got := podThreadVars(14, 1, map[string]string{"MKL_NUM_THREADS": "2"}, []string{"PATH", "OMP_NUM_THREADS"})
	want := map[string]string{"OPENBLAS_NUM_THREADS": "14", "NUMEXPR_NUM_THREADS": "14", "RAYON_NUM_THREADS": "14"}
	if !maps.Equal(got, want) {
		t.Errorf("one GPU: %v", got)
	}
	for _, c := range []struct {
		cores, gpus int
		threads     string
	}{{64, 8, "8"}, {4, 8, "1"}, {6, 0, "6"}} {
		if got := podThreadVars(c.cores, c.gpus, nil, nil)["OMP_NUM_THREADS"]; got != c.threads {
			t.Errorf("%d cores, %d GPUs: %s threads", c.cores, c.gpus, got)
		}
	}
}

func TestFormatRemoteExecCommand(t *testing.T) {
	// Single-string shell command stays intact for `lmx compute exec <id> -- 'echo a && echo b'`
	if got := formatRemoteExecCommand([]string{"echo a && echo b"}); got != "echo a && echo b" {
		t.Fatalf("single-string snippet changed: %q", got)
	}
	// Multi-token argv with inner spaces/quotes/metachars is POSIX-quoted cleanly like docker exec
	got := formatRemoteExecCommand([]string{"sh", "-c", "echo 'hi there' && ls /workspace"})
	want := `sh -c 'echo '\''hi there'\'' && ls /workspace'`
	if got != want {
		t.Fatalf("multi-arg exec got %q, want %q", got, want)
	}
}

func TestParallelGzipReaderStdlibCompatible(t *testing.T) {
	input := bytes.Repeat([]byte("parallel gzip stream test line 0123456789\n"), 200_000)
	r, done := gzipReader(bytes.NewReader(input))
	compressed, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read compressed: %v", err)
	}
	<-done
	stdGr, err := gzip.NewReader(bytes.NewReader(compressed))
	if err != nil {
		t.Fatalf("stdlib gzip.NewReader: %v", err)
	}
	roundtrip, err := io.ReadAll(stdGr)
	if err != nil || stdGr.Close() != nil {
		t.Fatalf("stdlib gunzip: %v", err)
	}
	if !bytes.Equal(roundtrip, input) {
		t.Fatalf("roundtrip mismatch: got %d bytes, want %d", len(roundtrip), len(input))
	}
}

func TestCompute409NoSuiteSlugHint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusConflict)
		_, _ = w.Write([]byte(`{"error":"Volume is currently empty","code":"volume_empty"}`))
	}))
	defer srv.Close()
	_, err := fetchJSON("GET", srv.URL+"/api/compute/volumes/v1/download", "bhk_test", nil)
	if err == nil {
		t.Fatal("expected error")
	}
	ce, ok := err.(cliError)
	if !ok {
		t.Fatalf("expected cliError, got %T", err)
	}
	for _, h := range ce.Hints {
		if strings.Contains(h, "suite slug") {
			t.Fatalf("unexpected benchmark suite hint on compute endpoint: %q", h)
		}
	}
}

func TestCompute409RaceLostTransparency(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusConflict)
		_, _ = w.Write([]byte(`{
			"error":"Just missed it — another renter claimed the last available GPU 0.4s ago. You were not charged ($0.00).",
			"code":"race_lost_gpu_just_claimed",
			"raceLost":true,
			"lastClaimedAgoMs":380,
			"chargedUsd":0,
			"queuedAheadCount":1,
			"retryHintCli":"lmx compute launch m_123 --queue 60"
		}`))
	}))
	defer srv.Close()
	_, err := fetchJSON("POST", srv.URL+"/api/compute/sessions", "bhk_test", map[string]any{"machineId": "m_123"})
	if err == nil {
		t.Fatal("expected error")
	}
	ce, ok := err.(cliError)
	if !ok {
		t.Fatalf("expected cliError, got %T", err)
	}
	if ce.Code != "race_lost_gpu_just_claimed" {
		t.Fatalf("expected race_lost_gpu_just_claimed code, got %q", ce.Code)
	}
	if !strings.Contains(ce.Message, "0.4s ago") || !strings.Contains(ce.Message, "$0.00") {
		t.Fatalf("expected race-loss timing and $0.00 confirmation in message, got %q", ce.Message)
	}
	joinedHints := strings.Join(ce.Hints, " | ")
	if !strings.Contains(joinedHints, "lmx compute launch m_123 --queue 60") || !strings.Contains(joinedHints, "lmx compute ls --online") {
		t.Fatalf("expected waitlist & online listing hints, got %q", joinedHints)
	}
}
