package computetunnel

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestTunnelControlStreamExec(t *testing.T) {
	srv, err := NewServer(ServerConfig{
		PublicHost:   "127.0.0.1",
		ProxyDomain:  "lmxcompute.test",
		NoRawPorts:   true,
		TunnelSecret: "test-secret-01234567890123456789",
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/compute/tunnel" {
			srv.ServeHTTP(w, r)
			return
		}
		if r.URL.Path == "/internal/compute/exec" {
			srv.ServeInternalExecHTTP(w, r)
			return
		}
		http.NotFound(w, r)
	}))
	defer ts.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	client, err := Dial(ctx, DialOptions{
		RelayURL:     strings.Replace(ts.URL, "http://", "ws://", 1) + "/compute/tunnel",
		BearerToken:  "test-secret-01234567890123456789",
		MachineID:    "cm_1",
		SessionID:    "cs_exec_1",
		ProxyToken:   "abcdef123456",
		LocalTargets: map[int]string{22: "127.0.0.1:22"},
		OnExec: func(_ context.Context, req ExecRequest) ExecResponse {
			return ExecResponse{
				ExitCode: 0,
				Stdout:   "ran:" + strings.Join(req.Command, " "),
			}
		},
	})
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer client.Close()

	body, _ := json.Marshal(map[string]any{
		"sessionId":      "cs_exec_1",
		"command":        []string{"nvidia-smi", "-L"},
		"timeoutSeconds": 5,
	})
	resp, err := http.Post(ts.URL+"/internal/compute/exec", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}
	var got ExecResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatal(err)
	}
	if got.ExitCode != 0 || got.Stdout != "ran:nvidia-smi -L" {
		t.Fatalf("unexpected exec response: %+v", got)
	}

	// Non-existent session returns 404.
	missBody, _ := json.Marshal(map[string]any{"sessionId": "cs_missing", "command": []string{"true"}})
	missResp, err := http.Post(ts.URL+"/internal/compute/exec", "application/json", bytes.NewReader(missBody))
	if err != nil {
		t.Fatal(err)
	}
	_ = missResp.Body.Close()
	if missResp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for offline session, got %d", missResp.StatusCode)
	}
}
