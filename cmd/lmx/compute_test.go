package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestComputeListAndLaunch(t *testing.T) {
	var launchedMachine string
	var launchedPorts []any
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
			launchedPorts, _ = body["exposedPorts"].([]any)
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

	launchArgs := parseArgs([]string{"compute", "launch", "cm_test1", "--api-url", srv.URL, "--api-key", "bhk_test123", "--ssh-key", keyFile, "--template", "unsloth", "--ports", "22,8888,8000,8888"})
	if err := handleCompute("launch", launchArgs); err != nil {
		t.Fatalf("handleCompute launch failed: %v", err)
	}
	if launchedMachine != "cm_test1" {
		t.Fatalf("expected machine cm_test1, got %q", launchedMachine)
	}
	if len(launchedPorts) != 3 || launchedPorts[0] != float64(22) || launchedPorts[1] != float64(8888) || launchedPorts[2] != float64(8000) {
		t.Fatalf("expected exposedPorts [22 8888 8000], got %#v", launchedPorts)
	}

	blocks, err := parseComputeHourBlocks("4:0.85, 24:4.00, 4:0.99")
	if err != nil {
		t.Fatalf("parseComputeHourBlocks failed: %v", err)
	}
	if len(blocks) != 2 || blocks[0]["hours"] != 4 || blocks[0]["priceUsd"] != 0.85 || blocks[1]["hours"] != 24 || blocks[1]["priceUsd"] != 4.00 {
		t.Fatalf("unexpected parsed blocks: %#v", blocks)
	}
}

func TestComputeEnvListPortPickerAndLogs(t *testing.T) {
	// 1. Repeatable --env preserves commas inside values; single --env A=1,B=2 still splits cleanly.
	envMulti, err := parseComputeEnvList([]string{"CUDA_VISIBLE_DEVICES=0,1", "HF_TOKEN=hf_abc,def"})
	if err != nil {
		t.Fatalf("parseComputeEnvList multi failed: %v", err)
	}
	if envMulti["CUDA_VISIBLE_DEVICES"] != "0,1" || envMulti["HF_TOKEN"] != "hf_abc,def" {
		t.Fatalf("unexpected envMulti: %#v", envMulti)
	}
	envSingleCommaVal, err := parseComputeEnvList([]string{"LIST_VAL=a,b,c,OTHER_KEY=42"})
	if err != nil {
		t.Fatalf("parseComputeEnvList single failed: %v", err)
	}
	if envSingleCommaVal["LIST_VAL"] != "a,b,c" || envSingleCommaVal["OTHER_KEY"] != "42" {
		t.Fatalf("unexpected envSingleCommaVal: %#v", envSingleCommaVal)
	}

	// 2. pickFreeHostPort avoids already-reserved ports without collisions.
	reserved := map[int]bool{}
	p1, err := pickFreeHostPort(45123, true, reserved)
	if err != nil {
		t.Fatalf("pickFreeHostPort 1: %v", err)
	}
	p2, err := pickFreeHostPort(45123, true, reserved)
	if err != nil {
		t.Fatalf("pickFreeHostPort 2: %v", err)
	}
	if p1 == p2 {
		t.Fatalf("expected distinct ports, both got %d", p1)
	}

	// 3. SCP remote target parser distinguishes Windows/local paths from <sessionId>:/remote/path.
	sid, rpath, remote := parseComputeSCPTarget("cs_abc123:/workspace/model.safetensors")
	if !remote || sid != "cs_abc123" || rpath != "/workspace/model.safetensors" {
		t.Fatalf("unexpected scp remote parse: sid=%q path=%q remote=%v", sid, rpath, remote)
	}
	if _, _, remLocal := parseComputeSCPTarget("./local/dir"); remLocal {
		t.Fatal("expected ./local/dir to be local")
	}

	// 4. `lmx compute logs <sessionId>` fetches /api/compute/sessions/<id>/logs.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/compute/sessions/cs_log1/logs" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"sessionId": "cs_log1",
			"status":    "RUNNING",
			"logs":      "Server listening on 0.0.0.0 port 22.\n",
		})
	}))
	defer srv.Close()

	logArgs := parseArgs([]string{"compute", "logs", "cs_log1", "--api-url", srv.URL, "--api-key", "bhk_test123"})
	if err := handleCompute("logs", logArgs); err != nil {
		t.Fatalf("handleCompute logs failed: %v", err)
	}

	// 5. POSIX `--` end-of-options keeps remote flags (e.g. --query-gpu=name) out of lmx option validation.
	execArgs := parseArgs([]string{"compute", "exec", "cs_log1", "--api-key", "bhk_test123", "--", "nvidia-smi", "--query-gpu=name"})
	if err := validateOptionNames(execArgs); err != nil {
		t.Fatalf("validateOptionNames after -- failed: %v", err)
	}
	if len(execArgs.positional) != 5 || execArgs.positional[3] != "nvidia-smi" || execArgs.positional[4] != "--query-gpu=name" {
		t.Fatalf("unexpected execArgs.positional: %#v", execArgs.positional)
	}
	khOpts := sessionKnownHostsOptions("cs_log1", "127.0.0.1", 30001, "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILM2xExampleAgentPublicKeyMaterialOnly000000")
	if len(khOpts) != 4 || khOpts[3] != "StrictHostKeyChecking=yes" {
		t.Fatalf("expected StrictHostKeyChecking=yes with pinned key, got %#v", khOpts)
	}
	if _, iso, rErr := validateComputeRuntime("sysbox-runc"); rErr != nil || iso != "vm" {
		t.Fatalf("expected sysbox-runc -> vm, got iso=%q err=%v", iso, rErr)
	}
	if _, _, rErr := validateComputeRuntime("evil;rm"); rErr == nil {
		t.Fatal("expected invalid --runtime to be rejected")
	}

	// 6. Auto-generates managed Ed25519 SSH keypair when running in a fresh headless agent environment with no ~/.ssh.
	emptyDir := t.TempDir()
	t.Setenv("HOME", emptyDir)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(emptyDir, "cfg"))
	priv, pub, err := resolveDefaultComputeSSHKeyPair("", true)
	if err != nil {
		t.Fatalf("resolveDefaultComputeSSHKeyPair auto-create failed: %v", err)
	}
	if priv == "" || pub == "" {
		t.Fatalf("expected non-empty auto-generated keypair, got priv=%q pub=%q", priv, pub)
	}
	idFlags := resolveSSHIdentityFlags(parseArgs([]string{"compute", "exec", "cs_log1"}))
	if len(idFlags) != 2 || idFlags[0] != "-i" || idFlags[1] != priv {
		t.Fatalf("expected resolveSSHIdentityFlags to pick %q, got %#v", priv, idFlags)
	}

	// 7. Systemd unit generator pins root boot firewall ExecStartPre=+ and non-root host daemon user.
	unit, envFile := buildComputeSystemdUnit(computeServiceUnitConfig{
		BinaryPath: "/usr/local/bin/lmx",
		HostUser:   "lotto",
		UserHome:   "/home/lotto",
		APIURL:     "https://www.localmaxxing.com",
		APIKey:     "bhk_secret",
		HostFlags:  []string{"--title", "RTX PRO 6000 Box", "--price", "1.35", "--max-temp", "86"},
	})
	if unit == "" || !filepath.IsAbs("/usr/local/bin/lmx") || envFile == "" {
		t.Fatal("empty systemd unit output")
	}
	for _, want := range []string{"User=lotto", "ExecStartPre=+/usr/local/bin/lmx compute setup-firewall", `"RTX PRO 6000 Box"`, "--max-temp 86", "KillSignal=SIGINT"} {
		if !containsStr(unit, want) {
			t.Fatalf("systemd unit missing %q:\n%s", want, unit)
		}
	}

	// 8. Tenstorrent tt-smi -s JSON parser strips UMD banner lines and maps p150a / p300 board types & thermals.
	sampleTTSMI := []byte(`2026-12-31 | info | UMD | Creating TopologyDiscovery
Gathering Information ━━━ 100%
{
  "device_info": [
    {
      "board_info": { "board_type": "p150a", "bus_id": "0000:01:00.0" },
      "telemetry": { "power": " 49.0", "asic_temperature": "63.3", "fan_speed": " 42" }
    }
  ]
}`)
	snap, err := parseTTSMISnapshot(sampleTTSMI)
	if err != nil || len(snap.DeviceInfo) != 1 {
		t.Fatalf("parseTTSMISnapshot failed: %v %+v", err, snap)
	}
	modelName, perGb := tenstorrentBoardModelAndGb(snap.DeviceInfo[0].BoardInfo.BoardType)
	if modelName != "Tenstorrent Blackhole P150" || perGb != 32 {
		t.Fatalf("unexpected board mapping: %q %d", modelName, perGb)
	}

	// 8b. Dual-ASIC P300 cards (QuietBox 2: 4 ASICs across 2 physical PCBs sharing tt_serial)
	// group into 2 physical 64 GB P300 cards (chips [0,1] on Card 0 and chips [2,3] on Card 1).
	p300Cards := groupTenstorrentAsicsIntoCards([]tenstorrentAsicInfo{
		{ChipIndex: 0, DevNode: "/dev/tenstorrent/0", BoardType: "p300c", Serial: "000004613193501B", PCIeGen: 4, PCIeWidth: 4, TempC: 41.4, HasTemp: true, Watts: 26, HasWatts: true},
		{ChipIndex: 1, DevNode: "/dev/tenstorrent/1", BoardType: "p300c", Serial: "000004613193501B", PCIeGen: 4, PCIeWidth: 4, TempC: 45.0, HasTemp: true, Watts: 27, HasWatts: true},
		{ChipIndex: 2, DevNode: "/dev/tenstorrent/2", BoardType: "p300c", Serial: "0000046131935007", PCIeGen: 4, PCIeWidth: 4, TempC: 42.2, HasTemp: true, Watts: 27, HasWatts: true},
		{ChipIndex: 3, DevNode: "/dev/tenstorrent/3", BoardType: "p300c", Serial: "0000046131935007", PCIeGen: 4, PCIeWidth: 4, TempC: 44.6, HasTemp: true, Watts: 28, HasWatts: true},
	})
	if len(p300Cards) != 2 {
		t.Fatalf("expected 2 physical P300 cards, got %d: %+v", len(p300Cards), p300Cards)
	}
	if p300Cards[0].VRAMGb != 64 || p300Cards[0].PCIeGen != 4 || p300Cards[0].PCIeWidth != 8 || len(p300Cards[0].DevNodes) != 2 || p300Cards[0].Watts != 53 || p300Cards[0].TempC != 45.0 {
		t.Fatalf("unexpected P300 Card 0: %+v", p300Cards[0])
	}
	if p300Cards[1].VRAMGb != 64 || p300Cards[1].DevNodes[0] != "/dev/tenstorrent/2" || p300Cards[1].DevNodes[1] != "/dev/tenstorrent/3" {
		t.Fatalf("unexpected P300 Card 1: %+v", p300Cards[1])
	}

	// 9. Hybrid CUDA + Tenstorrent resource partitioning subtracts pinned Hugetlb pages and prevents RAM/CPU/disk overcommit.
	meminfoSample := "MemTotal:       94137920 kB\nMemFree:        15880600 kB\nHugetlb:         4194304 kB\n"
	pageableGb := parsePageableRAMGbFromMeminfo(meminfoSample)
	if pageableGb != 85 {
		t.Fatalf("expected 85 GiB pageable RAM (89 - 4 GiB Hugetlb), got %d", pageableGb)
	}
	hybridSpecs := detectedHostSpecs{
		GPUModel:             "NVIDIA GeForce RTX 3090",
		GPUCount:             1,
		VRAMGb:               24,
		AcceleratorType:      "cuda",
		TotalBoxAccelerators: 2, // 1x RTX 3090 + 1x Blackhole P150
		CPUCores:             32,
		RAMGb:                85,
		DiskGb:               13,
	}
	cCores, cRAM, cShm, cDisk := allocatablePodResources(hybridSpecs, 0, 0, 0)
	if cCores != 14 || cRAM != 37 || cShm != 9 || cDisk != 6 {
		t.Fatalf("unexpected hybrid per-accelerator slice: cores=%d ram=%d shm=%d disk=%d", cCores, cRAM, cShm, cDisk)
	}
	// Sum across both accelerators (2*37 + 4 GiB hugepages = 78 GiB < 89 GiB; 2*6 = 12 GiB < 18 GiB) never overcommits host.
	if 2*cRAM+4 >= 89 || 2*cDisk >= 18 {
		t.Fatalf("hybrid split overcommitted host RAM or disk: ram=%d disk=%d", cRAM, cDisk)
	}

	// 10. Per-accelerator systemd service paths let a hybrid box install both cuda and tenstorrent services side-by-side.
	cudaSvc, cudaPath, cudaEnv := computeSystemdPaths("cuda")
	ttSvc, ttPath, ttEnv := computeSystemdPaths("tenstorrent")
	defSvc, _, _ := computeSystemdPaths("")
	if cudaSvc == ttSvc || cudaPath == ttPath || cudaEnv == ttEnv || defSvc != "lmx-compute-host.service" {
		t.Fatalf("unexpected systemd service paths: cuda=%s tt=%s def=%s", cudaSvc, ttSvc, defSvc)
	}

	// 11. Saving a CUDA machine ID first must never cause a subsequent Tenstorrent daemon on the same box to hijack it.
	saveComputeMachineID("http://127.0.0.1:9999", "cuda", "cm_cuda_1")
	if gotTT := loadSavedComputeMachineID("http://127.0.0.1:9999", "tenstorrent"); gotTT != "" {
		t.Fatalf("expected empty saved ID for first-time tenstorrent host, got %q", gotTT)
	}
	saveComputeMachineID("http://127.0.0.1:9999", "tenstorrent", "cm_tt_1")
	if gotCUDA := loadSavedComputeMachineID("http://127.0.0.1:9999", "cuda"); gotCUDA != "cm_cuda_1" {
		t.Fatalf("expected cm_cuda_1, got %q", gotCUDA)
	}
	if gotTT := loadSavedComputeMachineID("http://127.0.0.1:9999", "tenstorrent"); gotTT != "cm_tt_1" {
		t.Fatalf("expected cm_tt_1, got %q", gotTT)
	}

	// 12. Portable volume CLI (`create`, `push`, `download`, `ls`) transfers .tar.gz directly to presigned S3 URLs.
	var storedArchive []byte
	var confirmedSha string
	parts := map[string][]byte{}
	var partsMu sync.Mutex
	var volSrv *httptest.Server
	volSrv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/api/compute/volumes":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"volume": map[string]any{"id": "cv_1", "name": "tt-work", "provider": "BYO_S3", "quotaGb": 20},
			})
		case r.Method == "POST" && r.URL.Path == "/api/compute/volumes/cv_1/upload":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"volumeId": "cv_1",
				"maxBytes": 100 * 1024 * 1024,
				"partSize": 16,
				"uploadId": "up_1",
			})
		case r.Method == "POST" && r.URL.Path == "/api/compute/volumes/cv_1/upload/part":
			var body struct {
				PartNumber int `json:"partNumber"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			_ = json.NewEncoder(w).Encode(map[string]any{"url": fmt.Sprintf("%s/s3-direct/part?n=%d", volSrv.URL, body.PartNumber)})
		case r.Method == "PUT" && r.URL.Path == "/s3-direct/part":
			part, _ := io.ReadAll(r.Body)
			partsMu.Lock()
			parts[r.URL.Query().Get("n")] = part
			partsMu.Unlock()
			w.Header().Set("ETag", `"`+r.URL.Query().Get("n")+`"`)
		case r.Method == "PATCH" && r.URL.Path == "/api/compute/volumes/cv_1/upload":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			confirmedSha, _ = body["sha256"].(string)
			for _, etag := range body["etags"].([]any) {
				storedArchive = append(storedArchive, parts[strings.Trim(etag.(string), `"`)]...)
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"volume": map[string]any{"id": "cv_1", "sizeBytes": len(storedArchive), "sha256": confirmedSha},
			})
		case r.Method == "GET" && r.URL.Path == "/api/compute/volumes/cv_1/download":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"volumeId":    "cv_1",
				"filename":    "tt-work.tar.gz",
				"sizeBytes":   len(storedArchive),
				"sha256":      confirmedSha,
				"downloadUrl": volSrv.URL + "/s3-direct/cv_1.tar.gz",
			})
		case r.Method == "GET" && r.URL.Path == "/s3-direct/cv_1.tar.gz":
			w.Header().Set("Content-Type", "application/gzip")
			_, _ = w.Write(storedArchive)
		default:
			http.NotFound(w, r)
		}
	}))
	defer volSrv.Close()

	createVolArgs := parseArgs([]string{"compute", "volume", "create", "tt-work", "--api-url", volSrv.URL, "--api-key", "bhk_test", "--s3-endpoint", "https://fsn1.your-objectstorage.com", "--s3-bucket", "mybucket", "--s3-key-id", "AKIA", "--s3-secret", "SECRET"})
	if err := validateOptionNames(createVolArgs); err != nil {
		t.Fatalf("validateOptionNames volume create failed: %v", err)
	}
	if err := handleCompute("volume", createVolArgs); err != nil {
		t.Fatalf("volume create failed: %v", err)
	}

	seedDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(seedDir, "model_notes.txt"), []byte("tenstorrent blackhole p150 checkpoint"), 0o644); err != nil {
		t.Fatal(err)
	}
	pushArgs := parseArgs([]string{"compute", "volume", "push", "cv_1", seedDir, "--api-url", volSrv.URL, "--api-key", "bhk_test"})
	if err := handleCompute("volume", pushArgs); err != nil {
		t.Fatalf("volume push failed: %v", err)
	}
	if len(storedArchive) == 0 || len(confirmedSha) != 64 {
		t.Fatalf("expected non-empty archive & 64-hex sha256, got len=%d sha=%q", len(storedArchive), confirmedSha)
	}

	dlOut := filepath.Join(t.TempDir(), "exported.tar.gz")
	dlArgs := parseArgs([]string{"compute", "volume", "download", "cv_1", dlOut, "--api-url", volSrv.URL, "--api-key", "bhk_test"})
	if err := handleCompute("volume", dlArgs); err != nil {
		t.Fatalf("volume download failed: %v", err)
	}
	dlBytes, err := os.ReadFile(dlOut)
	if err != nil || len(dlBytes) != len(storedArchive) {
		t.Fatalf("downloaded file mismatch: err=%v got=%d want=%d", err, len(dlBytes), len(storedArchive))
	}

	// 13. Pass-through `-h` after `--` (e.g. `lmx compute exec <sid> -- df -h /workspace`) must NOT trigger lmx help.
	if wantsHelp(parseArgs([]string{"compute", "exec", "sid_1", "--", "df", "-h", "/workspace"})) {
		t.Fatal("expected `-h` after `--` not to trigger lmx help")
	}
	if !wantsHelp(parseArgs([]string{"compute", "exec", "-h"})) {
		t.Fatal("expected `-h` before `--` to trigger lmx help")
	}

	// 14. `lmx credits` and `lmx credits from-earnings --amount 1.5` talk to /api/v1/credits and /api/credits/from-earnings.
	var convertedAmount float64
	credSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/v1/credits":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": map[string]any{
					"balance":            0.0,
					"spendable_earnings": 6.58,
					"effective_balance":  6.58,
					"total_credits":      0.0,
					"total_usage":        0.0,
				},
			})
		case r.Method == "POST" && r.URL.Path == "/api/credits/from-earnings":
			var body struct {
				AmountUSD float64 `json:"amountUsd"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			convertedAmount = body.AmountUSD
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":                    true,
				"convertedUsd":          body.AmountUSD,
				"balanceUsd":            body.AmountUSD,
				"remainingSpendableUsd": 6.58 - body.AmountUSD,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer credSrv.Close()
	if err := handleCredits("", parseArgs([]string{"credits", "--api-url", credSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx credits failed: %v", err)
	}
	if err := handleCredits("from-earnings", parseArgs([]string{"credits", "from-earnings", "--amount", "1.5", "--api-url", credSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx credits from-earnings failed: %v", err)
	}
	if convertedAmount != 1.5 {
		t.Fatalf("expected amountUsd=1.5, got %v", convertedAmount)
	}

	// 15. Network speed formatting, MCP setup/test, and `lmx compute ssh-config --install/--remove`.
	d29, u44, d1200 := 29, 44, 1200
	if got := formatNetSpeedShort(&d29, &u44); got != "↓29M/↑44M" {
		t.Fatalf("unexpected formatNetSpeedShort: %q", got)
	}
	if got := formatNetSpeedShort(&d1200, &u44); got != "↓1.2G/↑44M" {
		t.Fatalf("unexpected formatNetSpeedShort Gbps: %q", got)
	}

	mcpSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/mcp" || r.Method != "POST" {
			http.NotFound(w, r)
			return
		}
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "application/json")
		switch req["method"] {
		case "initialize":
			_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req["id"], "result": map[string]any{"protocolVersion": "2025-03-26"}})
		case "tools/list":
			_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req["id"], "result": map[string]any{"tools": []map[string]any{{"name": "exec_compute_pod"}, {"name": "write_pod_file"}}}})
		case "tools/call":
			_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req["id"], "result": map[string]any{"content": []map[string]any{{"type": "text", "text": "{}"}}}})
		default:
			w.WriteHeader(http.StatusAccepted)
		}
	}))
	defer mcpSrv.Close()

	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	if err := handleMCP("setup", parseArgs([]string{"mcp", "setup", "agy", "--api-url", mcpSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx mcp setup failed: %v", err)
	}
	if !hasLocalMaxxingMCPEntry(filepath.Join(tmpHome, ".gemini", "config", "mcp_config.json")) {
		t.Fatal("expected localmaxxing entry in ~/.gemini/config/mcp_config.json")
	}
	if err := handleMCP("test", parseArgs([]string{"mcp", "test", "--api-url", mcpSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx mcp test failed: %v", err)
	}

	batchMCP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var raw json.RawMessage
		_ = json.NewDecoder(r.Body).Decode(&raw)
		trimmed := strings.TrimSpace(string(raw))
		if strings.HasPrefix(trimmed, "[") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"jsonrpc":"2.0","id":10,"result":{"ok":1}},{"jsonrpc":"2.0","id":11,"result":{"ok":2}}]`))
			return
		}
		var obj map[string]any
		_ = json.Unmarshal(raw, &obj)
		if _, hasID := obj["id"]; !hasID {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": obj["id"], "result": map[string]any{}})
	}))
	defer batchMCP.Close()

	stdioIn := strings.Join([]string{
		`not-json`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":1,"method":"ping"}`,
		`[{"jsonrpc":"2.0","id":10,"method":"ping"},{"jsonrpc":"2.0","id":11,"method":"ping"}]`,
	}, "\n") + "\n"
	var stdioOut strings.Builder
	if err := serveMCPStdio(strings.NewReader(stdioIn), &stdioOut, batchMCP.URL, "bhk_test"); err != nil {
		t.Fatalf("serveMCPStdio failed: %v", err)
	}
	outLines := strings.Split(strings.TrimSpace(stdioOut.String()), "\n")
	if len(outLines) != 3 || !containsStr(outLines[0], "-32700") || !containsStr(outLines[1], `"id":1`) || !strings.HasPrefix(outLines[2], "[") {
		t.Fatalf("unexpected serveMCPStdio output lines (%d): %v", len(outLines), outLines)
	}

	sshSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"session": map[string]any{
				"id":               "sid_cfg1",
				"status":           "RUNNING",
				"sshHost":          "sid_cfg1-abcdef123456-22.lmxcompute.com",
				"sshPort":          443,
				"sshHostPublicKey": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOJ/7xp8g9eW1DFB756BL7zV51TqJuXHgrGNJCTkFE/8",
			},
		})
	}))
	defer sshSrv.Close()
	existingSSHCfg := "Host my-other-box\n  HostName 10.0.0.5\n"
	_ = os.MkdirAll(filepath.Join(tmpHome, ".ssh"), 0o700)
	_ = os.WriteFile(filepath.Join(tmpHome, ".ssh", "config"), []byte(existingSSHCfg), 0o600)
	if err := handleCompute("ssh-config", parseArgs([]string{"compute", "ssh-config", "sid_cfg1", "--install", "--api-url", sshSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("ssh-config --install failed: %v", err)
	}
	afterInstall, _ := os.ReadFile(filepath.Join(tmpHome, ".ssh", "config"))
	if !containsStr(string(afterInstall), "Host lmx-sid_cfg1") || !containsStr(string(afterInstall), "Host my-other-box") {
		t.Fatalf("unexpected ~/.ssh/config after --install:\n%s", string(afterInstall))
	}
	if err := handleCompute("ssh-config", parseArgs([]string{"compute", "ssh-config", "sid_cfg1", "--remove"})); err != nil {
		t.Fatalf("ssh-config --remove failed: %v", err)
	}
	afterRemove, _ := os.ReadFile(filepath.Join(tmpHome, ".ssh", "config"))
	if containsStr(string(afterRemove), "Host lmx-sid_cfg1") || !containsStr(string(afterRemove), "Host my-other-box") {
		t.Fatalf("unexpected ~/.ssh/config after --remove:\n%s", string(afterRemove))
	}

	// Verify persisted active pod state round-trip for zero-downtime host daemon re-attachment
	savePersistedActivePods("m_reattach_1", []persistedComputePodState{
		{
			SessionID:      "sid_live_1",
			ContainerID:    "cid_live_123456",
			DockerImage:    "ubuntu:24.04",
			PortSlot:       2,
			HostPorts:      map[int]int{22: 20222, 7681: 27881},
			ProxyToken:     "tok123456789",
			DiskLimitBytes: 20 << 30,
			GPUIndices:     []int{1},
		},
	})
	loadedPods := loadPersistedActivePods("m_reattach_1")
	if got, ok := loadedPods["sid_live_1"]; !ok || got.ProxyToken != "tok123456789" || got.HostPorts[22] != 20222 || len(got.GPUIndices) != 1 || got.GPUIndices[0] != 1 {
		t.Fatalf("unexpected loaded persisted pod state: %+v", loadedPods)
	}
	savePersistedActivePods("m_reattach_1", nil)
	if len(loadPersistedActivePods("m_reattach_1")) != 0 {
		t.Fatal("expected persisted pod state file to be removed when empty")
	}

	// Verify lmx credits limits, lmx credits topup, and lmx auth keys subkey CLI commands
	guardSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/api/credits/settings" && r.Method == http.MethodPatch:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"balanceUsd":           5.0,
				"spendableEarningsUsd": 2.0,
				"effectiveBalanceUsd":  7.0,
				"spendLimits": map[string]any{
					"dailyLimitUsd":   10.0,
					"dailyUsedUsd":    0.5,
					"monthlyLimitUsd": 50.0,
					"monthlyUsedUsd":  3.25,
				},
				"autoReload": map[string]any{"enabled": false, "hasSavedPaymentMethod": false},
			})
		case r.URL.Path == "/api/stripe/checkout" && r.Method == http.MethodPost:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"url":               "https://checkout.stripe.com/c/pay/cs_test_123",
				"valueUsd":          25.0,
				"feeUsd":            1.38,
				"totalUsd":          26.38,
				"savePaymentMethod": true,
			})
		case r.URL.Path == "/api/v1/keys/subkey" && r.Method == http.MethodPost:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"key": "bhk_subkey_secret_once",
				"data": map[string]any{
					"id":         "key_sub_1",
					"name":       "worker-1",
					"scope":      "compute",
					"limit":      0.25,
					"expires_at": "2027-01-02T21:00:00Z",
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer guardSrv.Close()

	if err := handleCredits("limits", parseArgs([]string{"credits", "limits", "--daily", "10", "--monthly", "50", "--api-url", guardSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx credits limits failed: %v", err)
	}
	if err := handleCredits("topup", parseArgs([]string{"credits", "topup", "--amount", "25", "--save-card", "--api-url", guardSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx credits topup failed: %v", err)
	}
	if err := handleAuthKeys("subkey", "worker-1", parseArgs([]string{"auth", "keys", "subkey", "worker-1", "--limit", "0.25", "--ttl", "2", "--api-url", guardSrv.URL, "--api-key", "bhk_test"})); err != nil {
		t.Fatalf("lmx auth keys subkey failed: %v", err)
	}

	// Verify extractTarGzToDir round-trip used by `lmx compute volume migrate`
	srcArchiveDir := t.TempDir()
	_ = os.MkdirAll(filepath.Join(srcArchiveDir, "checkpoints"), 0o755)
	_ = os.WriteFile(filepath.Join(srcArchiveDir, "checkpoints", "weights.bin"), []byte("offsite-weights-data"), 0o644)
	var tarGzBuf bytes.Buffer
	gzw := gzip.NewWriter(&tarGzBuf)
	if err := writeDirArchive(gzw, srcArchiveDir); err != nil {
		t.Fatalf("writeDirArchive: %v", err)
	}
	_ = gzw.Close()
	dstExtractDir := t.TempDir()
	if err := extractTarGzToDir(bytes.NewReader(tarGzBuf.Bytes()), dstExtractDir); err != nil {
		t.Fatalf("extractTarGzToDir: %v", err)
	}
	restoredBytes, rErr := os.ReadFile(filepath.Join(dstExtractDir, "checkpoints", "weights.bin"))
	if rErr != nil || string(restoredBytes) != "offsite-weights-data" {
		t.Fatalf("unexpected restored archive contents: %q (%v)", string(restoredBytes), rErr)
	}
}

func containsStr(haystack, needle string) bool {
	return len(needle) == 0 || (len(haystack) >= len(needle) && (haystack == needle || indexStr(haystack, needle) >= 0))
}

func indexStr(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}
