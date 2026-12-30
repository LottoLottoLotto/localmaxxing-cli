package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestComputeListAndLaunch(t *testing.T) {
	var launchedMachine string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/compute/machines":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"machines": []map[string]any{
					{
						"id": "cm_test1", "title": "RTX 3090 Box", "gpuModel": "RTX 3090",
						"gpuCount": 1, "vramGb": 24, "acceleratorType": "cuda",
						"cpuCores": 16, "ramGb": 64, "diskGb": 200, "pricePerHourUsd": 0.25,
						"status": "ONLINE", "live": true,
					},
				},
			})
		case r.Method == "POST" && r.URL.Path == "/api/compute/sessions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			launchedMachine, _ = body["machineId"].(string)
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"session": map[string]any{
					"id": "cs_test1", "status": "PROVISIONING",
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	keyFile := filepath.Join(t.TempDir(), "id_ed25519.pub")
	if err := os.WriteFile(keyFile, []byte("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyMaterialForUnitTest1234567890 test@host\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	listArgs := parseArgs([]string{"compute", "ls", "--api-url", srv.URL, "--online"})
	if err := handleCompute("ls", listArgs); err != nil {
		t.Fatalf("handleCompute ls failed: %v", err)
	}

	launchArgs := parseArgs([]string{"compute", "launch", "cm_test1", "--api-url", srv.URL, "--api-key", "bhk_test123", "--ssh-key", keyFile, "--template", "unsloth"})
	if err := handleCompute("launch", launchArgs); err != nil {
		t.Fatalf("handleCompute launch failed: %v", err)
	}
	if launchedMachine != "cm_test1" {
		t.Fatalf("expected machine cm_test1, got %q", launchedMachine)
	}
}
