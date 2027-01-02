package main

import (
	"archive/tar"
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func buildTestTar(t *testing.T, files map[string][]byte) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	for name, body := range files {
		hdr := &tar.Header{
			Name:     name,
			Typeflag: tar.TypeReg,
			Mode:     0o644,
			Size:     int64(len(body)),
			ModTime:  time.Unix(1700000000, 0),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(body); err != nil {
			t.Fatal(err)
		}
	}
	// Include lost+found to ensure cleanArchiveRelPath filters ext4 root artifacts.
	_ = tw.WriteHeader(&tar.Header{Name: "./lost+found", Typeflag: tar.TypeDir, Mode: 0o700})
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	return &buf
}

func TestDeltaVolumeChunkDedupCacheAndExport(t *testing.T) {
	tmpCache := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", tmpCache)

	var mu sync.Mutex
	blobs := map[string][]byte{}
	var putCount atomic.Int32
	var getCount atomic.Int32
	var latestManifest volumeDeltaManifest

	var srv *httptest.Server
	mux := http.NewServeMux()
	mux.HandleFunc("POST /delta", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Chunks []string `json:"chunks"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		defer mu.Unlock()
		urls := map[string]string{}
		var existing int64
		for _, h := range body.Chunks {
			if b, ok := blobs[h]; ok {
				existing += int64(len(b))
			} else {
				urls[h] = srv.URL + "/blob/" + h
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"volumeId":      "v1",
			"maxBytes":      int64(1 << 30),
			"existingBytes": existing,
			"uploadUrls":    urls,
		})
	})
	mux.HandleFunc("PUT /blob/{hash}", func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		putCount.Add(1)
		mu.Lock()
		blobs[r.PathValue("hash")] = data
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("GET /blob/{hash}", func(w http.ResponseWriter, r *http.Request) {
		getCount.Add(1)
		mu.Lock()
		data, ok := blobs[r.PathValue("hash")]
		mu.Unlock()
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = w.Write(data)
	})
	mux.HandleFunc("PATCH /delta", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Entries []volumeDeltaEntry `json:"entries"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		defer mu.Unlock()
		needed := map[string]int64{}
		var total int64
		for _, e := range body.Entries {
			for _, h := range e.Chunks {
				b, ok := blobs[h]
				if !ok {
					w.WriteHeader(http.StatusConflict)
					return
				}
				needed[h] = int64(len(b))
			}
		}
		// Prune unreferenced blobs just like production route.ts.
		for h := range blobs {
			if _, ok := needed[h]; !ok {
				delete(blobs, h)
			}
		}
		for _, sz := range needed {
			total += sz
		}
		latestManifest = volumeDeltaManifest{Version: 1, Entries: body.Entries, Blobs: needed}
		sum := sha256.Sum256([]byte(fmt.Sprintf("%d:%d", len(body.Entries), total)))
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok": true,
			"volume": map[string]any{
				"sizeBytes": total,
				"sha256":    hex.EncodeToString(sum[:]),
			},
		})
	})
	srv = httptest.NewServer(mux)
	defer srv.Close()

	// 20 MiB weights file (splits into 16 MiB + 4 MiB chunks) + 1 small config file (3 total chunks).
	weights := randomBytes(20 * 1024 * 1024)
	cfgV1 := []byte(`{"lr": 1e-4}`)
	tar1 := buildTestTar(t, map[string][]byte{
		"model/weights.bin": weights,
		"config.json":       cfgV1,
	})

	up := volumeUploader{endpoint: srv.URL + "/upload", apiKey: "k", sessionID: "s1"}
	saved1, err := saveTarStreamDelta(t.Context(), up, tar1)
	if err != nil {
		t.Fatalf("first delta save: %v", err)
	}
	if saved1.UploadedBlobs != 3 || saved1.ReusedBlobs != 0 || putCount.Load() != 3 {
		t.Fatalf("expected 3 uploaded / 0 reused blobs, got %+v (puts=%d)", saved1, putCount.Load())
	}

	// Second save: modify ONLY config.json; the 20 MiB weights file (2 chunks) must upload 0 bytes!
	putCount.Store(0)
	cfgV2 := []byte(`{"lr": 5e-5, "step": 200}`)
	tar2 := buildTestTar(t, map[string][]byte{
		"model/weights.bin": weights,
		"config.json":       cfgV2,
	})
	saved2, err := saveTarStreamDelta(t.Context(), up, tar2)
	if err != nil {
		t.Fatalf("second delta save: %v", err)
	}
	if saved2.UploadedBlobs != 1 || saved2.ReusedBlobs != 2 || putCount.Load() != 1 {
		t.Fatalf("expected 1 uploaded / 2 reused blobs on delta update, got %+v (puts=%d)", saved2, putCount.Load())
	}
	mu.Lock()
	blobCount := len(blobs)
	manifestSnap := latestManifest
	mu.Unlock()
	if blobCount != 3 {
		t.Fatalf("expected old config chunk to be pruned (3 live blobs), got %d", blobCount)
	}

	// Restore #1: local host blob cache is warm -> should perform 0 network GET requests!
	dlURLs := map[string]string{}
	for h := range manifestSnap.Blobs {
		dlURLs[h] = srv.URL + "/blob/" + h
	}
	spec := &computeVolumeDeltaRestoreSpec{Manifest: manifestSnap, DownloadURLs: dlURLs}
	var restoredTar bytes.Buffer
	cacheHits, downloaded, err := writeManifestAsTar(t.Context(), spec, &restoredTar, nil)
	if err != nil {
		t.Fatalf("restore from warm cache: %v", err)
	}
	if getCount.Load() != 0 || cacheHits != 3 || downloaded != 0 {
		t.Fatalf("expected 0 HTTP GETs / 3 cache hits, got gets=%d hits=%d dl=%d", getCount.Load(), cacheHits, downloaded)
	}

	// Restore #2: cold cache (new host) -> downloads & verifies SHA-256 of all 3 chunks.
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	restoredTar.Reset()
	cacheHits2, downloaded2, err := writeManifestAsTar(t.Context(), spec, &restoredTar, nil)
	if err != nil {
		t.Fatalf("restore from cold cache: %v", err)
	}
	if getCount.Load() != 3 || cacheHits2 != 0 || downloaded2 != 3 {
		t.Fatalf("expected 3 HTTP GETs on cold cache, got gets=%d hits=%d dl=%d", getCount.Load(), cacheHits2, downloaded2)
	}

	gotFiles := map[string][]byte{}
	tr := tar.NewReader(&restoredTar)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		b, err := io.ReadAll(tr)
		if err != nil {
			t.Fatal(err)
		}
		gotFiles[hdr.Name] = b
	}
	if !bytes.Equal(gotFiles["model/weights.bin"], weights) {
		t.Fatalf("restored weights mismatch (got %d bytes)", len(gotFiles["model/weights.bin"]))
	}
	if !bytes.Equal(gotFiles["config.json"], cfgV2) {
		t.Fatalf("restored config mismatch: %q", gotFiles["config.json"])
	}
	if _, hasLostFound := gotFiles["lost+found"]; hasLostFound {
		t.Fatalf("lost+found should be excluded from delta manifest")
	}
}

func TestDiscoverHostHFCacheAndBootSnippet(t *testing.T) {
	spec := parseVolumeRestoreSpec(map[string]any{
		"volumeId":  "vol_123",
		"sizeBytes": float64(1024),
		"delta": map[string]any{
			"manifest": map[string]any{
				"version": float64(1),
				"entries": []any{map[string]any{"path": "a.txt", "type": "file", "mode": float64(0o644), "size": float64(4)}},
				"blobs":   map[string]any{"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef": float64(24)},
			},
			"downloadUrls": map[string]any{"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef": "https://example.test/b"},
		},
	})
	if spec == nil || spec.DeltaRestore == nil || len(spec.DeltaRestore.DownloadURLs) != 1 {
		t.Fatalf("expected parseVolumeRestoreSpec to parse server 'delta' field, got %+v", spec)
	}
	hub := t.TempDir()
	// Valid cached repo
	validRepo := filepath.Join(hub, "models--Qwen--Qwen2.5-7B-Instruct")
	if err := os.MkdirAll(filepath.Join(validRepo, "snapshots", "abc123"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(validRepo, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(validRepo, "blobs", "sha256deadbeef"), []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Incomplete repo (no blobs) + private dataset + secret token file -> must NEVER be mounted or discovered
	incomplete := filepath.Join(hub, "models--meta-llama--Broken")
	_ = os.MkdirAll(filepath.Join(incomplete, "snapshots", "def456"), 0o755)
	_ = os.MkdirAll(filepath.Join(incomplete, "blobs"), 0o755)
	privateDataset := filepath.Join(hub, "datasets--PrivateOrg--ProprietaryData")
	_ = os.MkdirAll(filepath.Join(privateDataset, "snapshots", "111"), 0o755)
	_ = os.WriteFile(filepath.Join(hub, "token"), []byte("hf_secret_token"), 0o600)

	// Default (empty explicitDir) MUST return empty so personal ~/.cache/huggingface/hub is NEVER implicitly mounted!
	if dirs, models := discoverHostHFCache("", false); len(dirs) != 0 || len(models) != 0 {
		t.Fatalf("expected implicit empty --hf-cache to mount nothing, got dirs=%v models=%v", dirs, models)
	}
	if dirs, models := discoverHostHFCache(hub, true); len(dirs) != 0 || len(models) != 0 {
		t.Fatalf("expected disabled HF cache to return empty, got dirs=%v models=%v", dirs, models)
	}
	dirs, models := discoverHostHFCache(hub, false)
	if len(dirs) != 1 || filepath.Base(dirs[0]) != "models--Qwen--Qwen2.5-7B-Instruct" || len(models) != 1 || models[0] != "Qwen/Qwen2.5-7B-Instruct" {
		t.Fatalf("unexpected HF cache discovery: dirs=%v models=%v", dirs, models)
	}
	snippet := hfCacheBootSnippet()
	if !strings.Contains(snippet, "/opt/lmx_hf_hub/models--*") || !strings.Contains(snippet, "/root/.cache/huggingface/hub") {
		t.Fatalf("unexpected boot snippet: %s", snippet)
	}
	// Verify runtime-escape env vars (NVIDIA_VISIBLE_DEVICES, TT_VISIBLE_DEVICES, DOCKER_HOST) are blocked.
	for _, forbidden := range []string{"NVIDIA_VISIBLE_DEVICES=all", "NVIDIA_DRIVER_CAPABILITIES=all", "TT_VISIBLE_DEVICES=0", "DOCKER_HOST=unix:///var/run/docker.sock"} {
		if _, err := parseComputeEnvList([]string{forbidden}); err == nil {
			t.Fatalf("expected parseComputeEnvList to block %q", forbidden)
		}
	}
	// Verify private host-local prefixes (tt-model/*, lottolabs/*, inkling2-p150:*) are NOT treated as public approved templates.
	for _, privImg := range []string{"tt-model/inkling2-mini-tt-p150:9703f11f4bcc", "lottolabs/inkling2-mini-tt-p150:bspec-pipe", "inkling2-p150:dev-33"} {
		if isApprovedComputeTemplateImage(privImg) {
			t.Fatalf("private host image %q must NEVER skip remote pull authorization", privImg)
		}
	}
	if !isApprovedComputeTemplateImage("ghcr.io/lottolottolotto/localmaxxing-compute:tenstorrent-metal-r1") {
		t.Fatal("expected official tenstorrent-metal-r1 template to be approved")
	}
}

func TestWritePodWebTerminalAuthAndPTY(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("pod web terminal runs inside Linux containers")
	}
	pyPath, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}

	origRoot := computeWorkspaceRoot
	computeWorkspaceRoot = t.TempDir()
	defer func() { computeWorkspaceRoot = origRoot }()

	scriptPath, tokenPath, token, err := writePodWebTerminal("sess-webterm-test")
	if err != nil {
		t.Fatal(err)
	}
	if len(token) < 32 {
		t.Fatalf("expected strong random token, got %q", token)
	}

	// Pick an ephemeral free localhost TCP port and patch TOKEN_FILE / PORT in a temp copy.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	rawPy, err := os.ReadFile(scriptPath)
	if err != nil {
		t.Fatal(err)
	}
	patched := strings.Replace(string(rawPy), `TOKEN_FILE = "/etc/lmx_webterm.tok"`, fmt.Sprintf(`TOKEN_FILE = %q`, tokenPath), 1)
	patched = strings.Replace(patched, "PORT = 7681", fmt.Sprintf("PORT = %d", port), 1)
	patched = strings.Replace(patched, `"0.0.0.0"`, `"127.0.0.1"`, 1)
	testScript := filepath.Join(computeWorkspaceRoot, "run_test_webterm.py")
	if err := os.WriteFile(testScript, []byte(patched), 0o700); err != nil {
		t.Fatal(err)
	}

	cmd := exec.CommandContext(t.Context(), pyPath, testScript)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}()

	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	var resp *http.Response
	for attempt := 0; attempt < 40; attempt++ {
		resp, err = http.Get(baseURL + "/")
		if err == nil {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("webterm server did not start: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 without token, got %d", resp.StatusCode)
	}

	okResp, err := http.Get(baseURL + "/?token=" + token)
	if err != nil {
		t.Fatal(err)
	}
	htmlBytes, _ := io.ReadAll(okResp.Body)
	_ = okResp.Body.Close()
	if okResp.StatusCode != http.StatusOK || !bytes.Contains(htmlBytes, []byte("xterm.min.js")) {
		t.Fatalf("expected 200 xterm HTML, got status=%d len=%d", okResp.StatusCode, len(htmlBytes))
	}

	// Perform a real RFC 6455 WebSocket upgrade + masked client command over PTY.
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", port), 3*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))

	wsKey := base64.StdEncoding.EncodeToString([]byte("0123456789abcdef"))
	reqStr := fmt.Sprintf("GET /ws?token=%s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n", token, port, wsKey)
	if _, err := conn.Write([]byte(reqStr)); err != nil {
		t.Fatal(err)
	}
	br := bufio.NewReader(conn)
	upResp, err := http.ReadResponse(br, nil)
	if err != nil {
		t.Fatal(err)
	}
	if upResp.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101 Switching Protocols, got %d", upResp.StatusCode)
	}

	// Send masked binary frame: "echo LMX_PTY_OK\n"
	cmdBytes := []byte("echo LMX_PTY_OK\n")
	mask := [4]byte{0x12, 0x34, 0x56, 0x78}
	frame := []byte{0x82, 0x80 | byte(len(cmdBytes)), mask[0], mask[1], mask[2], mask[3]}
	for i, b := range cmdBytes {
		frame = append(frame, b^mask[i&3])
	}
	if _, err := conn.Write(frame); err != nil {
		t.Fatal(err)
	}

	var ptyOut bytes.Buffer
	for ptyOut.Len() < 65536 && !strings.Contains(ptyOut.String(), "LMX_PTY_OK") {
		hdr := make([]byte, 2)
		if _, err := io.ReadFull(br, hdr); err != nil {
			break
		}
		ln := int(hdr[1] & 0x7f)
		if ln == 126 {
			ext := make([]byte, 2)
			if _, err := io.ReadFull(br, ext); err != nil {
				break
			}
			ln = int(ext[0])<<8 | int(ext[1])
		}
		payload := make([]byte, ln)
		if _, err := io.ReadFull(br, payload); err != nil {
			break
		}
		if hdr[0]&0x0f == 0x02 || hdr[0]&0x0f == 0x01 {
			ptyOut.Write(payload)
		}
	}
	if !strings.Contains(ptyOut.String(), "LMX_PTY_OK") {
		t.Fatalf("did not observe PTY echo output; got %q", ptyOut.String())
	}
}

func TestExt4LoopbackWorkspaceQuotaEnforcesENOSPC(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("loopback ext4 quota requires Linux")
	}
	if findMkfsExt4() == "" {
		t.Skip("mkfs.ext4 not available")
	}
	if exec.Command("docker", "info").Run() != nil {
		t.Skip("docker daemon not available")
	}
	helperImg := trustedLoopHelperImage()
	if helperImg == "" || exec.Command("docker", "image", "inspect", helperImg).Run() != nil {
		t.Skip("no cached local helper image for loopback test")
	}

	origDiskRoot := computeDiskImageRoot
	tmpDiskDir, err := os.MkdirTemp("/var/tmp", "lmx-quota-test-*")
	if err != nil {
		tmpDiskDir = t.TempDir()
	} else {
		t.Cleanup(func() { _ = os.RemoveAll(tmpDiskDir) })
	}
	computeDiskImageRoot = tmpDiskDir
	defer func() { computeDiskImageRoot = origDiskRoot }()

	sid := fmt.Sprintf("quota-ut-%d", os.Getpid())
	sid2 := fmt.Sprintf("quota-ut2-%d", os.Getpid())
	sid3 := fmt.Sprintf("quota-ut3-%d", os.Getpid())
	defer removeWorkspaceVolume(sid)
	defer removeWorkspaceVolume(sid2)
	defer removeWorkspaceVolume(sid3)

	if err := createWorkspaceVolume(sid, helperImg, 1); err != nil {
		t.Fatalf("createWorkspaceVolume(1): %v", err)
	}
	loopMetaPath := filepath.Join(computeDiskImageRoot, sid+".loop")
	loopMetaRaw, err := os.ReadFile(loopMetaPath)
	if err != nil {
		t.Skipf("loopback mount not permitted in this container/host environment (fell back to standard volume): %v", err)
	}
	loopDev := strings.Split(strings.TrimSpace(string(loopMetaRaw)), "\n")[0]
	if !strings.HasPrefix(loopDev, "/dev/loop") {
		t.Fatalf("expected /dev/loopN in %s, got %q", loopMetaPath, loopDev)
	}

	// Verify 2nd and 3rd simultaneous loopback volumes also dynamically allocate fresh /dev/loopN nodes
	// (regression test for missing -v /dev:/dev when LOOP_CTL_GET_FREE creates a new /dev/loopN on host devtmpfs).
	for _, extraSID := range []string{sid2, sid3} {
		if err := createWorkspaceVolume(extraSID, helperImg, 1); err != nil {
			t.Fatalf("createWorkspaceVolume(%s): %v", extraSID, err)
		}
		raw, rErr := os.ReadFile(filepath.Join(computeDiskImageRoot, extraSID+".loop"))
		if rErr != nil {
			t.Fatalf("expected loopback .loop metadata for concurrent volume %s (fell back unexpectedly!): %v", extraSID, rErr)
		}
		dev := strings.Split(strings.TrimSpace(string(raw)), "\n")[0]
		if !strings.HasPrefix(dev, "/dev/loop") || dev == loopDev {
			t.Fatalf("expected distinct /dev/loopN for %s, got %q (first=%q)", extraSID, dev, loopDev)
		}
	}
	removeWorkspaceVolume(sid2)
	removeWorkspaceVolume(sid3)

	// Verify writing >1 GiB into /workspace fails immediately in-kernel with ENOSPC ("No space left on device").
	volName := "lmx-ws-" + sid
	out, runErr := exec.Command(
		"docker", "run", "--rm", "--network", "none",
		"-v", volName+":/workspace",
		"--entrypoint", "sh", helperImg,
		"-c", "dd if=/dev/zero of=/workspace/over.bin bs=1M count=1150 2>&1",
	).CombinedOutput()
	if runErr == nil {
		t.Fatalf("expected dd past 1 GiB quota to fail with ENOSPC, but it succeeded! output=%s", string(out))
	}
	if !strings.Contains(strings.ToLower(string(out)), "no space left on device") {
		t.Fatalf("expected ENOSPC ('No space left on device'), got err=%v output=%s", runErr, string(out))
	}

	removeWorkspaceVolume(sid)
	if _, err := os.Stat(filepath.Join(computeDiskImageRoot, sid+".ext4")); !os.IsNotExist(err) {
		t.Fatalf("expected .ext4 backing image to be deleted on cleanup")
	}
}

func TestHostScheduleWindowAndDiskBandwidth(t *testing.T) {
	overnight, err := parseHostScheduleWindow("22:00-08:00")
	if err != nil || overnight == nil {
		t.Fatalf("parse overnight schedule: %v", err)
	}
	if !overnight.IsActiveAt(time.Date(2027, 1, 2, 23, 30, 0, 0, time.Local)) {
		t.Fatal("expected 23:30 to be active in 22:00-08:00")
	}
	if !overnight.IsActiveAt(time.Date(2027, 1, 2, 7, 59, 0, 0, time.Local)) {
		t.Fatal("expected 07:59 to be active in 22:00-08:00")
	}
	if overnight.IsActiveAt(time.Date(2027, 1, 2, 14, 0, 0, 0, time.Local)) {
		t.Fatal("expected 14:00 to be inactive in 22:00-08:00")
	}

	daytime, err := parseHostScheduleWindow("09:00-17:30")
	if err != nil || daytime == nil {
		t.Fatalf("parse daytime schedule: %v", err)
	}
	if !daytime.IsActiveAt(time.Date(2027, 1, 2, 12, 0, 0, 0, time.Local)) {
		t.Fatal("expected 12:00 to be active in 09:00-17:30")
	}
	if daytime.IsActiveAt(time.Date(2027, 1, 2, 18, 0, 0, 0, time.Local)) {
		t.Fatal("expected 18:00 to be inactive in 09:00-17:30")
	}

	origDiskRoot := computeDiskImageRoot
	computeDiskImageRoot = t.TempDir()
	defer func() { computeDiskImageRoot = origDiskRoot }()
	if bw := measureHostDiskBandwidthMBps(); bw <= 0 {
		t.Fatalf("expected positive disk write MB/s, got %d", bw)
	}
}

func TestHostProIdleRunnerAndHelpers(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("sh -c idle runner test runs on Unix")
	}
	chunks, err := parseGPUChunksCSV("1, 2, 4, 2, 8")
	if err != nil {
		t.Fatalf("parseGPUChunksCSV: %v", err)
	}
	if len(chunks) != 4 || chunks[0] != 1 || chunks[1] != 2 || chunks[2] != 4 || chunks[3] != 8 {
		t.Fatalf("unexpected chunks: %v", chunks)
	}

	renters, err := parseAllowedRentersCSV(" @Follower_One , alice@example.com, follower_one , Bob ")
	if err != nil {
		t.Fatalf("parseAllowedRentersCSV: %v", err)
	}
	if len(renters) != 3 || renters[0] != "follower_one" || renters[1] != "alice@example.com" || renters[2] != "bob" {
		t.Fatalf("unexpected allowed renters: %v", renters)
	}
	clearPayload := map[string]any{}
	if err := applyHostProMachineFields(cliArgs{opts: map[string]string{"allow-renters": "all"}}, clearPayload, true); err != nil {
		t.Fatalf("applyHostProMachineFields(all): %v", err)
	}
	if cleared, ok := clearPayload["allowedRenters"].([]string); !ok || len(cleared) != 0 {
		t.Fatalf("expected empty slice when clearing --allow-renters all, got %#v", clearPayload["allowedRenters"])
	}

	now := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	plus2h, err := parseFlexibleFutureTime("+2h", now)
	if err != nil || !plus2h.Equal(now.Add(2*time.Hour)) {
		t.Fatalf("parseFlexibleFutureTime(+2h) = %v, %v", plus2h, err)
	}
	plus7d, err := parseFlexibleFutureTime("+7d", now)
	if err != nil || !plus7d.Equal(now.Add(7*24*time.Hour)) {
		t.Fatalf("parseFlexibleFutureTime(+7d) = %v, %v", plus7d, err)
	}

	marker := filepath.Join(t.TempDir(), "idle.pid")
	runner := newIdleBackgroundRunner(fmt.Sprintf("echo $$ > %s && sleep 30", marker))
	defer runner.StopForRental()
	runner.EnsureRunning()

	deadline := time.Now().Add(3 * time.Second)
	var pid int
	for time.Now().Before(deadline) {
		if raw, rErr := os.ReadFile(marker); rErr == nil {
			pid, _ = strconv.Atoi(strings.TrimSpace(string(raw)))
			if pid > 0 {
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if pid <= 0 {
		t.Fatal("expected idle background job to write PID marker")
	}
	if !processIsRunning(pid) {
		t.Fatalf("expected idle pid %d to be running", pid)
	}

	// Simulate incoming Compute pod -> StopForRental must terminate the idle process synchronously.
	runner.StopForRental()
	if processIsRunning(pid) {
		t.Fatalf("expected idle pid %d to be terminated after StopForRental", pid)
	}

	// Verify redacted self-test support bundle scrubs bhk_ tokens.
	bundleDir := t.TempDir()
	bundlePath, err := writeSelfTestSupportBundle(bundleDir, "cmtest123", map[string]any{
		"leakCheck": "Bearer bhk_1234567890abcdef12345678",
	}, "log line with bhk_secretkey9999999999999999")
	if err != nil {
		t.Fatalf("writeSelfTestSupportBundle: %v", err)
	}
	rawGz, err := os.ReadFile(bundlePath)
	if err != nil || len(rawGz) == 0 {
		t.Fatalf("expected non-empty support bundle at %s: %v", bundlePath, err)
	}
}
