package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestTerminalDockerCommandAndRegroupChildArguments(t *testing.T) {
	if !terminalDockerCommand([]string{"eval", "terminal", "run", "terminal-bench-2-1"}) {
		t.Fatal("terminal run should require Docker")
	}
	if !terminalDockerCommand([]string{"--json", "eval", "terminal", "oracle", "--task-dir", "task"}) {
		t.Fatal("terminal oracle should require Docker")
	}
	if terminalDockerCommand([]string{"eval", "terminal", "status", "run-dir"}) {
		t.Fatal("terminal status should not require Docker")
	}

	want := []string{"eval", "terminal", "run", "terminal-bench-2-1", "--model", "name with spaces"}
	data, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(dockerRegroupArgsEnv, base64.RawURLEncoding.EncodeToString(data))
	t.Setenv(dockerRegroupExeEnv, "/tmp/lmx")
	got, err := terminalDockerRegroupChildArgs([]string{dockerRegroupChild})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
		t.Fatalf("restored arguments = %#v, want %#v", got, want)
	}
	if os.Getenv(dockerRegroupArgsEnv) != "" || os.Getenv(dockerRegroupExeEnv) != "" {
		t.Fatal("regroup child environment was not cleared")
	}
}

func TestReleaseAssetName(t *testing.T) {
	tests := []struct {
		goos string
		arch string
		want string
	}{
		{"linux", "amd64", "lmx-linux-amd64.tar.gz"},
		{"linux", "arm64", "lmx-linux-arm64.tar.gz"},
		{"darwin", "arm64", "lmx-darwin-arm64.tar.gz"},
		{"windows", "amd64", "lmx-windows-amd64.zip"},
	}
	for _, tt := range tests {
		got, err := releaseAssetName(tt.goos, tt.arch)
		if err != nil {
			t.Fatalf("releaseAssetName(%q, %q) returned error: %v", tt.goos, tt.arch, err)
		}
		if got != tt.want {
			t.Fatalf("releaseAssetName(%q, %q) = %q, want %q", tt.goos, tt.arch, got, tt.want)
		}
	}
	if _, err := releaseAssetName("darwin", "amd64"); err == nil {
		t.Fatal("releaseAssetName accepted unpublished darwin/amd64 asset")
	}
}

func TestUpdateFromReleaseReplacesBinaryAndScorer(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows cannot replace a running exe")
	}
	archive := testReleaseTarGz(t, map[string]string{
		"lmx":                       "new lmx",
		"lmx-llama-score-hellaswag": "new scorer",
	})
	sum := sha256.Sum256(archive)
	checksums := hex.EncodeToString(sum[:]) + "  lmx-linux-amd64.tar.gz\n"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/lmx-linux-amd64.tar.gz":
			_, _ = w.Write(archive)
		case "/checksums.txt":
			_, _ = io.WriteString(w, checksums)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	dir := t.TempDir()
	exe := filepath.Join(dir, "lmx")
	if err := os.WriteFile(exe, []byte("old lmx"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := updateFromRelease(server.URL+"/lmx-linux-amd64.tar.gz", server.URL+"/checksums.txt", exe); err != nil {
		t.Fatalf("updateFromRelease returned error: %v", err)
	}
	data, err := os.ReadFile(exe)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "new lmx" {
		t.Fatalf("updated lmx = %q", data)
	}
	scorer, err := os.ReadFile(filepath.Join(dir, "lmx-llama-score-hellaswag"))
	if err != nil {
		t.Fatal(err)
	}
	if string(scorer) != "new scorer" {
		t.Fatalf("updated scorer = %q", scorer)
	}
}

func TestUpdateFromReleaseRejectsChecksumMismatch(t *testing.T) {
	archive := testReleaseTarGz(t, map[string]string{"lmx": "new lmx"})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/lmx-linux-amd64.tar.gz":
			_, _ = w.Write(archive)
		case "/checksums.txt":
			_, _ = io.WriteString(w, strings.Repeat("0", 64)+"  lmx-linux-amd64.tar.gz\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	err := updateFromRelease(server.URL+"/lmx-linux-amd64.tar.gz", server.URL+"/checksums.txt", filepath.Join(t.TempDir(), "lmx"))
	if err == nil {
		t.Fatal("updateFromRelease accepted a checksum mismatch")
	}
	var ce cliError
	if !errors.As(err, &ce) || ce.Code != "update_checksum_mismatch" {
		t.Fatalf("error = %#v, want update_checksum_mismatch", err)
	}
}

func testReleaseTarGz(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, body := range files {
		data := []byte(body)
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o755, Size: int64(len(data))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestApplyNvidiaSMIHardwareParsesMultipleGPUs(t *testing.T) {
	hardware := map[string]any{"hwClass": "CPU_ONLY"}
	applyNvidiaSMIHardware(hardware, "NVIDIA GeForce RTX 4090, 24564\nNVIDIA GeForce RTX 3090, 24576\n")

	if hardware["hwClass"] != "DISCRETE_GPU" {
		t.Fatalf("hwClass = %v, want DISCRETE_GPU", hardware["hwClass"])
	}
	if hardware["gpuCount"] != 2 {
		t.Fatalf("gpuCount = %v, want 2", hardware["gpuCount"])
	}
	if hardware["gpuName"] != "NVIDIA GeForce RTX 4090" {
		t.Fatalf("gpuName = %v", hardware["gpuName"])
	}
	if hardware["vramGb"] != 24.0 {
		t.Fatalf("vramGb = %v, want 24.0", hardware["vramGb"])
	}
	if hardware["totalVramGb"] != 48.0 {
		t.Fatalf("totalVramGb = %v, want 48.0", hardware["totalVramGb"])
	}
	gpus, ok := hardware["gpus"].([]map[string]any)
	if !ok || len(gpus) != 2 {
		t.Fatalf("gpus = %#v, want two parsed GPUs", hardware["gpus"])
	}
}

func TestApplyRocmSMIHardwareParsesCSVByHeader(t *testing.T) {
	// rocm-smi --showproductname --showmeminfo vram --csv on ROCm 7.2 (issue #28):
	// the product name is not the last column and VRAM is in bytes.
	output := "device,VRAM Total Memory (B),VRAM Total Used Memory (B),Card Series,Card Model,Card Vendor,Card SKU,Subsystem ID,Device Rev,Node ID,GUID,GFX Version\n" +
		"card0,17095983104,1997418496,AMD Radeon RX 9070 XT,0x7550,Advanced Micro Devices Inc. [AMD/ATI],APM7199,0x2410,0xc0,1,1234,gfx1201\n" +
		"card1,17095983104,0,AMD Radeon RX 9070 XT,0x7550,Advanced Micro Devices Inc. [AMD/ATI],APM7199,0x2410,0xc0,2,5678,gfx1201\n"
	hardware := map[string]any{"hwClass": "CPU_ONLY"}
	applyRocmSMIHardware(hardware, output)

	if hardware["hwClass"] != "DISCRETE_GPU" || hardware["gpuName"] != "AMD Radeon RX 9070 XT" {
		t.Fatalf("hardware = %#v", hardware)
	}
	if hardware["gpuCount"] != 2 || hardware["vramGb"] != 15.9 || hardware["totalVramGb"] != 31.8 {
		t.Fatalf("gpuCount/vramGb/totalVramGb = %v/%v/%v", hardware["gpuCount"], hardware["vramGb"], hardware["totalVramGb"])
	}
}

func TestApplyTenstorrentSMIHardwareParsesP150(t *testing.T) {
	hardware := map[string]any{"hwClass": "CPU_ONLY"}
	output := `{"device_info":[{"board_info":{"board_type":"p150a"}},{"board_info":{"board_type":"p150"}}]}`

	if !applyTenstorrentSMIHardware(hardware, output) {
		t.Fatal("applyTenstorrentSMIHardware did not detect P150 devices")
	}
	if hardware["hwClass"] != "DISCRETE_GPU" {
		t.Fatalf("hwClass = %v, want DISCRETE_GPU", hardware["hwClass"])
	}
	if hardware["gpuName"] != "Tenstorrent P150" {
		t.Fatalf("gpuName = %v, want Tenstorrent P150", hardware["gpuName"])
	}
	if hardware["gpuCount"] != 2 {
		t.Fatalf("gpuCount = %v, want 2", hardware["gpuCount"])
	}
	if hardware["vramGb"] != 32.0 || hardware["totalVramGb"] != 64.0 {
		t.Fatalf("memory fields = per-device %#v total %#v", hardware["vramGb"], hardware["totalVramGb"])
	}
}

func TestBackendFromTenstorrentHardware(t *testing.T) {
	hardware := map[string]any{
		"hwClass":  "DISCRETE_GPU",
		"gpuName":  "Tenstorrent P150",
		"gpuCount": 1,
		"vramGb":   32.0,
	}
	if got := backendFromHardware(hardware); got != "tt-metal" {
		t.Fatalf("backendFromHardware = %q, want tt-metal", got)
	}
}

func TestBenchmarkSubmitNormalizesGeneratedHardware(t *testing.T) {
	payload := map[string]any{
		"hfId":         "nvidia/Gemma-4-31B-IT-NVFP4",
		"engineName":   "vllm",
		"quantization": "NVFP4",
		"tokSOut":      31.7,
		"hardware": map[string]any{
			"cpu":         "Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz",
			"cpuThreads":  12,
			"gpuCount":    1,
			"gpuName":     "NVIDIA RTX PRO 5000 72GB Blackwell",
			"gpus":        []any{map[string]any{"name": "NVIDIA RTX PRO 5000 72GB Blackwell", "vramGb": 71.7}},
			"hwClass":     "DISCRETE_GPU",
			"os":          "linux",
			"totalVramGb": 71.7,
			"vramGb":      71.7,
		},
	}

	submit := toBenchmarkSubmit(payload)
	hardware := asObject(submit["hardware"])
	if hardware == nil {
		t.Fatalf("submit hardware = %#v", submit["hardware"])
	}
	if hardware["gpuName"] != "NVIDIA RTX PRO 5000 72GB Blackwell" {
		t.Fatalf("gpuName = %v", hardware["gpuName"])
	}
	if hardware["vramGb"] != 71.7 {
		t.Fatalf("vramGb = %v, want 71.7", hardware["vramGb"])
	}
	if _, ok := hardware["gpus"]; ok {
		t.Fatalf("single generated GPU should submit flat hardware, got gpus = %#v", hardware["gpus"])
	}
	if _, ok := hardware["cpuThreads"]; ok {
		t.Fatalf("cpuThreads leaked into submit hardware: %#v", hardware)
	}
}

func TestBenchmarkSubmitPreservesVerificationEvidence(t *testing.T) {
	payload := map[string]any{
		"hfId":             "org/model",
		"engineName":       "vllm",
		"quantization":     "fp16",
		"tokSOut":          100.0,
		"engineVersion":    "0.10.0",
		"engineRepository": "https://github.com/vllm-project/vllm",
		"engineBuild":      "synthetic-validation-build",
		"engineCommit":     "abcdef1234567890",
		"backend":          "cuda",
		"peakVramGb":       12.0,
		"promptSha256":     strings.Repeat("a", 64),
		"promptSample":     "prompt",
		"outputSha256":     strings.Repeat("b", 64),
		"outputSample":     "output",
		"engineTimingsRaw": map[string]any{"usage": map[string]any{"completion_tokens": 32.0}},
		"internalOnly":     "must not leak",
		"engineFlags": map[string]any{
			"commandSnippet":         "vllm serve org/model",
			"specDraftTokens":        64.0,
			"specAcceptedTokens":     0.0,
			"specAcceptanceRate":     0.0,
			"specMeanAcceptedLength": 1.0,
			"temperature":            0.0,
		},
	}

	submit := toBenchmarkSubmit(payload)
	for _, field := range []string{
		"promptSha256", "promptSample", "outputSha256", "outputSample", "engineTimingsRaw",
		"engineVersion", "engineRepository", "engineBuild", "engineCommit", "backend", "peakVramGb",
	} {
		if !reflect.DeepEqual(submit[field], payload[field]) {
			t.Fatalf("submitted %s = %#v, want %#v", field, submit[field], payload[field])
		}
	}
	if _, ok := submit["internalOnly"]; ok {
		t.Fatalf("internal field leaked into submission: %#v", submit)
	}
	flags := asObject(submit["engineFlags"])
	if !reflect.DeepEqual(flags, payload["engineFlags"]) {
		t.Fatalf("submitted verification flags = %#v, want %#v", flags, payload["engineFlags"])
	}
}

func TestBenchmarkSubmitPreservesExplicitFlagBoundaries(t *testing.T) {
	var payload map[string]any
	if err := json.Unmarshal([]byte(`{
		"promptTokens": 0, "outputTokens": 0, "prefillTokens": 0,
		"engineFlags": {
			"commandSnippet": "vllm serve org/model --enable-prefix-caching",
			"prefixCaching": false, "flashAttn": false, "chunkedPrefill": false,
			"contBatching": false, "specDecoding": false, "mtpEnabled": false,
			"gpuLayers": 0, "cpuLayers": 0, "gpuMemUtil": 0, "cpuOffloadGb": 0,
			"yarnExtFactor": 0, "schedulerDelayFactor": 0,
			"specDraftTokens": 0, "specAcceptedTokens": 0, "specAcceptanceRate": 0,
			"temperature": 0, "topP": 0, "topK": 0, "minP": 0,
			"repeatPenalty": 0, "mirostat": 0
		}
	}`), &payload); err != nil {
		t.Fatal(err)
	}
	submit := toBenchmarkSubmit(payload)
	if !reflect.DeepEqual(submit, payload) {
		t.Fatalf("explicit zero/false settings changed: got %#v, want %#v", submit, payload)
	}
}

func TestBenchmarkSubmitSamplingPrecedenceAndOmissions(t *testing.T) {
	tests := []struct {
		name    string
		payload map[string]any
		want    map[string]any
	}{
		{
			name:    "flat sampling without flags",
			payload: map[string]any{"temperature": 0.0, "topP": 0.0},
			want:    map[string]any{"temperature": 0.0, "topP": 0.0},
		},
		{
			name: "nested zero wins with flat fallback",
			payload: map[string]any{
				"temperature": 0.9, "topP": 0.5,
				"engineFlags": map[string]any{"temperature": 0.0},
			},
			want: map[string]any{"temperature": 0.0, "topP": 0.5},
		},
		{
			name: "explicit nested omissions do not fall back",
			payload: map[string]any{
				"temperature": 0.9, "topP": 0.5,
				"engineFlags": map[string]any{
					"temperature": nil, "topP": "", "extraFlags": "",
					"gpuLayers": nil, "internalOnly": true,
					"canonicalPromptId": "internal-id", "warmup": 1,
				},
			},
			want: map[string]any{},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			submit := toBenchmarkSubmit(test.payload)
			if _, ok := submit["temperature"]; ok {
				t.Fatal("temperature must be submitted inside engineFlags")
			}
			if _, ok := submit["topP"]; ok {
				t.Fatal("topP must be submitted inside engineFlags")
			}
			flags := asObject(submit["engineFlags"])
			delete(flags, "commandSnippet")
			if !reflect.DeepEqual(flags, test.want) {
				t.Fatalf("submitted engineFlags = %#v, want %#v", flags, test.want)
			}
		})
	}
	submit := toBenchmarkSubmit(map[string]any{"outputSample": nil, "internalOnly": true})
	if len(submit) != 0 {
		t.Fatalf("omitted evidence/settings must not be invented: %#v", submit)
	}
}

func TestNormalizeHardwareForSubmitMapsGpuSlotName(t *testing.T) {
	normalized := normalizeHardwareForSubmit(map[string]any{
		"hwClass": "DISCRETE_GPU",
		"gpus": []any{
			map[string]any{"name": "NVIDIA GeForce RTX 4090", "vramGb": 24.0},
			map[string]any{"gpuName": "NVIDIA GeForce RTX 3090", "count": 2.0, "vramGb": 24.0},
		},
	})

	gpus := normalizedGpuSlotSlice(normalized["gpus"])
	if len(gpus) != 2 {
		t.Fatalf("gpus = %#v, want two slots", normalized["gpus"])
	}
	if gpus[0]["gpuName"] != "NVIDIA GeForce RTX 4090" {
		t.Fatalf("slot gpuName = %v", gpus[0]["gpuName"])
	}
	if _, ok := normalized["gpuName"]; ok {
		t.Fatalf("heterogeneous hardware should not include flat gpuName: %#v", normalized)
	}
}

func TestValidateHardwareAgainstContextRejectsUnsupportedGpu(t *testing.T) {
	hardware := normalizeHardwareForSubmit(map[string]any{
		"hwClass": "DISCRETE_GPU",
		"gpuName": "NVIDIA RTX PRO 5000 72GB Blackwell",
		"vramGb":  71.7,
	})
	context := map[string]any{"hardwareOptions": map[string]any{"discreteGpuNames": []any{"NVIDIA RTX PRO 6000 Blackwell"}}}

	err := validateHardwareAgainstContext(hardware, context)
	if err == nil {
		t.Fatal("validateHardwareAgainstContext accepted unsupported GPU")
	}
	if cliErr, ok := err.(cliError); !ok || cliErr.Code != "unsupported_hardware" {
		t.Fatalf("error = %#v, want unsupported_hardware", err)
	}
}

func TestValidateHardwareAgainstContextAcceptsUnlockedCMP170HX(t *testing.T) {
	hardware := normalizeHardwareForSubmit(map[string]any{
		"hwClass": "DISCRETE_GPU",
		"gpuName": "NVIDIA CMP 170HX",
		"vramGb":  64.0,
	})
	context := map[string]any{
		"hardwareOptions": map[string]any{
			"discreteGpuNames": []any{"NVIDIA CMP 170HX"},
		},
	}

	if err := validateHardwareAgainstContext(hardware, context); err != nil {
		t.Fatalf("validateHardwareAgainstContext rejected unlocked CMP 170HX: %v", err)
	}
	if got := numberField(hardware, "vramGb"); got != 64 {
		t.Fatalf("vramGb = %v, want detected unlocked capacity 64", got)
	}
}

func TestEndpointTimeout(t *testing.T) {
	defaultTimeout, err := endpointTimeout(cliArgs{opts: map[string]string{}, flags: map[string]bool{}})
	if err != nil {
		t.Fatalf("default endpointTimeout returned error: %v", err)
	}
	if defaultTimeout != defaultEndpointTimeout {
		t.Fatalf("default timeout = %v, want %v", defaultTimeout, defaultEndpointTimeout)
	}

	customTimeout, err := endpointTimeout(cliArgs{opts: map[string]string{"endpoint-timeout-seconds": "42"}, flags: map[string]bool{}})
	if err != nil {
		t.Fatalf("custom endpointTimeout returned error: %v", err)
	}
	if customTimeout != 42*time.Second {
		t.Fatalf("custom timeout = %v, want 42s", customTimeout)
	}

	if _, err := endpointTimeout(cliArgs{opts: map[string]string{"endpoint-timeout-seconds": "0"}, flags: map[string]bool{}}); err == nil {
		t.Fatal("endpointTimeout accepted zero seconds")
	}
}

func TestReadJSONAcceptsWindowsUTF16LE(t *testing.T) {
	path := filepath.Join(t.TempDir(), "hardware.json")
	raw := []byte(`{"cpu":"Ryzen 7 5800X3D","gpuCount":1}`)
	data := []byte{0xFF, 0xFE}
	for _, b := range raw {
		data = append(data, b, 0)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write utf16 hardware: %v", err)
	}

	value, err := readJSON(path)
	if err != nil {
		t.Fatalf("readJSON returned error: %v", err)
	}
	hardware := asObject(value)
	if hardware == nil || hardware["cpu"] != "Ryzen 7 5800X3D" || hardware["gpuCount"] != 1.0 {
		t.Fatalf("hardware = %#v", value)
	}
}

func TestReadJSONAcceptsUTF8BOM(t *testing.T) {
	path := filepath.Join(t.TempDir(), "hardware.json")
	data := append([]byte{0xEF, 0xBB, 0xBF}, []byte(`{"os":"Windows"}`)...)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write bom hardware: %v", err)
	}

	value, err := readJSON(path)
	if err != nil {
		t.Fatalf("readJSON returned error: %v", err)
	}
	hardware := asObject(value)
	if hardware == nil || hardware["os"] != "Windows" {
		t.Fatalf("hardware = %#v", value)
	}
}

func TestReadOpenAIStreamParsesGeneratedContentAndUsage(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning":"think"}}]}`,
		`data: {"choices":[{"delta":{"reasoning_content":" deeper"}}]}`,
		`data: {"choices":[{"delta":{"content":" answer"}}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":3}}`,
		`data: [DONE]`,
		``,
	}, "\n")
	result, err := readOpenAIStream(cliArgs{opts: map[string]string{}, flags: map[string]bool{"quiet": true}}, strings.NewReader(stream), time.Now())
	if err != nil {
		t.Fatalf("readOpenAIStream returned error: %v", err)
	}
	if result.outputText != "think deeper answer" {
		t.Fatalf("outputText = %q, want think deeper answer", result.outputText)
	}
	if result.firstTokenAt.IsZero() {
		t.Fatal("firstTokenAt was not set by reasoning content")
	}
	if usageToken(result.usage, "prompt_tokens") != 3 || usageToken(result.usage, "completion_tokens") != 3 {
		t.Fatalf("usage = %#v", result.usage)
	}
}

func TestGeneratedContentIncludesReasoningAndAnswerWithoutDuplicateAliases(t *testing.T) {
	got := generatedContent("think ", "think ", "answer")
	if got != "think answer" {
		t.Fatalf("generatedContent() = %q, want think answer", got)
	}
}

func TestMeasureOpenAIEndpointMarksEstimatedPrefillAndStringEngineFlags(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16"}]}`)
		case "/props":
			fmt.Fprint(w, `{"model_path":"served-model.fp16.gguf"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			time.Sleep(2 * time.Millisecond)
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{opts: map[string]string{"base-url": server.URL, "served-model": "served-model", "max-tokens": "16"}, flags: map[string]bool{"quiet": true}}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint returned error: %v", err)
	}
	if metrics["tokSPrefillSource"] != "estimated_from_ttft" {
		t.Fatalf("tokSPrefillSource = %v, want estimated_from_ttft", metrics["tokSPrefillSource"])
	}
	engineFlags, ok := metrics["engineFlags"].(map[string]any)
	if !ok {
		t.Fatalf("engineFlags type = %T, want map[string]any", metrics["engineFlags"])
	}
	if engineFlags["stream"] != true || engineFlags["maxTokens"] != 16 || engineFlags["servedModel"] != "served-model" || engineFlags["concurrency"] != 1 || engineFlags["prefixCacheBust"] != "leading_nonce_per_request" {
		t.Fatalf("engineFlags = %#v, want single-stream remote metadata with per-request prefix cache busting", engineFlags)
	}
	if metrics["tokSPrefill"] == nil || metrics["ttftMs"] == nil {
		t.Fatalf("expected tokSPrefill and ttftMs, got %#v", metrics)
	}
}

func TestMeasureOpenAIEndpointReadsPromptFileAndTrustsUsage(t *testing.T) {
	prompt := strings.Repeat("context window ", 4096)
	promptPath := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(promptPath, []byte(prompt), 0o644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}
	receivedPrompt := ""
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16"}]}`)
		case "/v1/chat/completions":
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode request body: %v", err)
			}
			messages := anySlice(body["messages"])
			receivedPrompt = stringValue(asObject(messages[0])["content"])
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":8201,"completion_tokens":2}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{
		opts: map[string]string{
			"base-url":      server.URL,
			"served-model":  "served-model",
			"prompt-file":   promptPath,
			"prompt-tokens": "8192",
			"max-tokens":    "16",
			"warmup":        "0",
			"iterations":    "1",
		},
		flags: map[string]bool{"quiet": true},
	}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint returned error: %v", err)
	}
	if !strings.HasSuffix(receivedPrompt, prompt) || !strings.HasPrefix(receivedPrompt, "[LocalMaxxing cache-bust nonce: ") {
		t.Fatalf("received prompt does not contain a leading cache-bust nonce followed by the prompt")
	}
	if metrics["promptTokens"] != 8201.0 || asObject(metrics["tokenSources"])["prompt"] != "endpoint_usage" {
		t.Fatalf("prompt accounting = %#v / %#v, want endpoint usage 8201", metrics["promptTokens"], metrics["tokenSources"])
	}
	warnings, ok := metrics["warnings"].([]string)
	if !ok || len(warnings) != 1 {
		t.Fatalf("warnings = %#v, want declared/observed mismatch warning", metrics["warnings"])
	}
	engineFlags := asObject(metrics["engineFlags"])
	if engineFlags["promptSource"] != "file" || engineFlags["promptFile"] != promptPath {
		t.Fatalf("prompt engine flags = %#v", engineFlags)
	}
}

func TestMeasureOpenAIEndpointCanonicalPromptEvidenceAndPerRequestDraftCounters(t *testing.T) {
	canonical, ok := embeddedCanonicalPrompt("reasoning-v1")
	if !ok {
		t.Fatal("reasoning-v1 is not embedded")
	}
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model"}]}`)
		case "/v1/chat/completions":
			requests++
			// every request: 300 output tokens from 100 verify windows of 3 drafts, 200 accepted
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"Part 1: batteries"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":348,"completion_tokens":300},"timings":{"draft_n":300,"draft_n_accepted":200,"predicted_n":300}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{
		opts: map[string]string{
			"api-url":          server.URL, // no canonical prompts there: the embedded copy is used
			"base-url":         server.URL,
			"served-model":     "served-model",
			"canonical-prompt": "reasoning-v1",
			"max-tokens":       "300",
			"warmup":           "1",
			"iterations":       "3",
		},
		flags: map[string]bool{"quiet": true},
	}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint returned error: %v", err)
	}
	if requests != 4 {
		t.Fatalf("requests = %d, want 1 warmup + 3 timed", requests)
	}
	if metrics["promptSha256"] != sha256Hex(canonical.Text) || !strings.Contains(stringValue(metrics["promptSample"]), "robotics club") {
		t.Fatalf("prompt evidence = %v / %q, want the canonical prompt's hash and text", metrics["promptSha256"], metrics["promptSample"])
	}
	if stringValue(metrics["outputSample"]) == "" || metrics["engineTimingsRaw"] == nil {
		t.Fatalf("output sample %q / engine timings %v, want both captured", metrics["outputSample"], metrics["engineTimingsRaw"])
	}
	flags := asObject(metrics["engineFlags"])
	if flags["promptSource"] != "canonical:reasoning-v1" || flags["canonicalPromptId"] != "reasoning-v1" {
		t.Fatalf("prompt flags = %v / %v", flags["promptSource"], flags["canonicalPromptId"])
	}
	// one request's counters, like outputTokens: summing the 3 timed requests (900 / 600) fails the server's
	// accepted + drafted / specNumTokens ~ outputTokens check
	if flags["specDraftTokens"] != 300 || flags["specAcceptedTokens"] != 200 {
		t.Fatalf("draft counters = %v drafted / %v accepted, want 300 / 200 per request", flags["specDraftTokens"], flags["specAcceptedTokens"])
	}
}

func TestCanonicalPromptRejectsOtherPromptOptions(t *testing.T) {
	_, _, err := remoteSpeedTestPrompt(cliArgs{opts: map[string]string{"canonical-prompt": "reasoning-v1", "prompt": "x"}, flags: map[string]bool{}})
	if err == nil || !strings.Contains(err.Error(), "cannot be combined") {
		t.Fatalf("err = %v, want the canonical prompt to refuse --prompt", err)
	}
	if err := validateOptionNames(cliArgs{provided: map[string]bool{"canonical-prompt": true}}); err != nil {
		t.Fatalf("--canonical-prompt rejected as an unknown option: %v", err)
	}
}

func TestRemoteSpeedTestCanonicalSpectrum(t *testing.T) {
	// The last reply, to the 4k prefill prompt, is slow enough to shift the average if it were counted.
	delays := []time.Duration{5 * time.Millisecond, 10 * time.Millisecond, 15 * time.Millisecond, 20 * time.Millisecond, 25 * time.Millisecond, 200 * time.Millisecond}
	var callIdx int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16","max_model_len":32768}]}`)
		case "/v1/chat/completions":
			idx := callIdx
			if idx >= len(delays) {
				idx = len(delays) - 1
			}
			callIdx++
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"generated text "}}]}`)
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			time.Sleep(delays[idx])
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"for category"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":300}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	args := cliArgs{
		opts: map[string]string{
			"base-url":         server.URL,
			"api-url":          "http://127.0.0.1:1", // offline fallback to the 6 embedded prompts
			"canonical-prompt": "all",
			"warmup":           "0",
			"iterations":       "1",
			"max-tokens":       "300",
		},
		flags: map[string]bool{"quiet": true},
	}
	metrics, err := measureOpenAIEndpoint(args, "Qwen/Qwen3-8B")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint spectrum: %v", err)
	}
	spectrum := anySlice(metrics["promptSpectrum"])
	if len(spectrum) != 6 {
		t.Fatalf("promptSpectrum length = %d, want 6 (5 decode + 4k prefill)", len(spectrum))
	}
	seen := map[string]bool{}
	var catSpeeds []float64
	for _, raw := range spectrum {
		entry := asObject(raw)
		cat := stringValue(entry["category"])
		seen[cat] = true
		if s := numberField(entry, "tokSOut"); s <= 0 {
			t.Fatalf("category %q tokSOut = %v, want > 0", cat, s)
		} else if cat != "prefill" { // measures prompt processing: not part of the decode average
			catSpeeds = append(catSpeeds, s)
		}
		if len(stringValue(entry["promptSha256"])) != 64 {
			t.Fatalf("category %q missing 64-char promptSha256", cat)
		}
		if stringValue(entry["outputSample"]) == "" {
			t.Fatalf("category %q missing outputSample", cat)
		}
	}
	for _, wantCat := range []string{"prose", "code", "reasoning", "json", "summarize", "prefill"} {
		if !seen[wantCat] {
			t.Fatalf("missing category %q in promptSpectrum", wantCat)
		}
	}
	wantMean := roundMetric(meanOf(catSpeeds))
	wantMedian := roundMetric(medianOf(catSpeeds))
	if got := numberField(metrics, "tokSOutMean"); math.Abs(got-wantMean) > 0.2 {
		t.Fatalf("tokSOutMean = %v, want ~%v", got, wantMean)
	}
	if got := numberField(metrics, "tokSOutMedian"); math.Abs(got-wantMedian) > 0.2 {
		t.Fatalf("tokSOutMedian = %v, want ~%v", got, wantMedian)
	}
	if got := numberField(metrics, "tokSOut"); got != numberField(metrics, "tokSOutMean") {
		t.Fatalf("tokSOut = %v, want tokSOutMean %v", got, numberField(metrics, "tokSOutMean"))
	}
}

func TestRemoteBenchmarkPayloadSubmitsObservedRunShape(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16","max_model_len":32768}]}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
			time.Sleep(time.Millisecond)
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":" world"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":8201,"completion_tokens":2}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":          "remote",
			"base-url":      server.URL,
			"served-model":  "served-model",
			"hf-id":         "org/model",
			"quantization":  "fp16",
			"hardware":      writeBenchmarkHardwareForTest(t),
			"prompt":        "context",
			"prompt-tokens": "8192",
			"max-tokens":    "16",
			"warmup":        "0",
			"iterations":    "1",
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	submit := toBenchmarkSubmit(payload)
	for field, want := range map[string]float64{
		"promptTokens":  8201,
		"outputTokens":  2,
		"contextLength": 32768,
		"batchSize":     1,
	} {
		if submit[field] != want {
			t.Fatalf("%s = %v, want %v in API submission", field, submit[field], want)
		}
	}
}

// A remote Strata or Tundra run records the canonical repository and the version the
// server reports in /props; an explicit --engine-version still wins.
func TestRemoteStrataRunRecordsServerVersion(t *testing.T) {
	testRemoteRunRecordsServerVersion(t, "Strata", "strata", "https://github.com/Niko1221/Strata")
}

func TestRemoteTundraRunRecordsServerVersion(t *testing.T) {
	testRemoteRunRecordsServerVersion(t, "Tundra", "tundra", "https://github.com/alesha-pro/Tundra")
}

func testRemoteRunRecordsServerVersion(t *testing.T, product, engine, repository string) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"Qwen3.8-Flash-Next-IQ2_XS"}]}`)
		case "/props":
			fmt.Fprint(w, `{"model_alias":"Qwen3.8-Flash-Next-IQ2_XS","build_info":"`+product+` 0.1.44"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hi"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	run := func(extra map[string]string) map[string]any {
		opts := map[string]string{"mode": "remote", "base-url": server.URL + "/v1", "served-model": "Qwen3.8-Flash-Next-IQ2_XS", "hf-id": "Qwen/Qwen3.8-Flash-Next", "quantization": "IQ2_XS", "hardware": writeBenchmarkHardwareForTest(t), "max-tokens": "4", "warmup": "0", "iterations": "1"}
		for key, value := range extra {
			opts[key] = value
		}
		payload, err := benchmarkPayloadFromFlags(product, cliArgs{opts: opts, flags: map[string]bool{"quiet": true}})
		if err != nil {
			t.Fatal(err)
		}
		return toBenchmarkSubmit(payload)
	}
	submit := run(nil)
	if submit["engineName"] != engine || submit["engineRepository"] != repository || submit["engineVersion"] != "0.1.44" {
		t.Fatalf("%s provenance = %v / %v / %v", product, submit["engineName"], submit["engineRepository"], submit["engineVersion"])
	}
	if submit := run(map[string]string{"engine-version": "0.1.43-local"}); submit["engineVersion"] != "0.1.43-local" {
		t.Fatalf("explicit --engine-version overridden: %v", submit["engineVersion"])
	}
}

// Actual Computer's engine "e" serves an OpenAI-compatible API whose model ids
// are display names; a remote run against it is submitted as engine "e".
func TestRemoteActualERunSubmitsEngineE(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"object":"list","data":[{"id":"Gemma 4 12B IT","selector":"mdl_a81e2d366803a648","owned_by":"actual","loaded":true}]}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hi"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	for _, engine := range []string{"e", "actual", "Actual Computer"} {
		opts := map[string]string{"mode": "remote", "base-url": server.URL, "served-model": "mdl_a81e2d366803a648", "hf-id": "google/gemma-4-12b-it", "quantization": "Q4_K_M", "hardware": writeBenchmarkHardwareForTest(t), "max-tokens": "4", "warmup": "0", "iterations": "1", "engine-version": "1.2.3"}
		payload, err := benchmarkPayloadFromFlags(engine, cliArgs{opts: opts, flags: map[string]bool{"quiet": true}})
		if err != nil {
			t.Fatalf("%s: %v", engine, err)
		}
		if submit := toBenchmarkSubmit(payload); submit["engineName"] != "e" || submit["engineVersion"] != "1.2.3" {
			t.Fatalf("%s: engine = %v %v", engine, submit["engineName"], submit["engineVersion"])
		}
	}
}

// LocalAI (localai.io) is a listed engine: a remote run against its OpenAI-compatible API
// is submitted as "localai" with LocalAI's repository, whatever spelling the user gives.
func TestRemoteLocalAIRunSubmitsEngineLocalAI(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"object":"list","data":[{"id":"qwen3-8b","object":"model"}]}`)
		case "/version":
			fmt.Fprint(w, `{"version":"v5.0.1"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hi"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	for _, engine := range []string{"localai", "LocalAI", "local-ai", "Local AI"} {
		opts := map[string]string{"mode": "remote", "base-url": server.URL, "served-model": "qwen3-8b", "hf-id": "Qwen/Qwen3-8B", "quantization": "Q4_K_M", "hardware": writeBenchmarkHardwareForTest(t), "max-tokens": "4", "warmup": "0", "iterations": "1"}
		payload, err := benchmarkPayloadFromFlags(engine, cliArgs{opts: opts, flags: map[string]bool{"quiet": true}})
		if err != nil {
			t.Fatalf("%s: %v", engine, err)
		}
		submit := toBenchmarkSubmit(payload)
		if submit["engineName"] != "localai" || submit["engineRepository"] != "https://github.com/mudler/LocalAI" || submit["engineVersion"] != "v5.0.1" {
			t.Fatalf("%s: engine = %v, repository = %v, version = %v", engine, submit["engineName"], submit["engineRepository"], submit["engineVersion"])
		}
		if _, unlisted := listedEngine(engine); unlisted {
			t.Fatalf("%s: treated as an unlisted engine", engine)
		}
	}
	if cmd := localServerCommand("localai", cliArgs{opts: map[string]string{"port": "9090"}, flags: map[string]bool{}}); cmd != "local-ai run --address 127.0.0.1:9090" {
		t.Fatalf("server command = %q", cmd)
	}
}

func TestNormalizeEngineNameRecognizesZMLLLMDAliases(t *testing.T) {
	for _, alias := range []string{"llmd", "ZML", "zml/llmd", "ZML LLMD"} {
		if got := normalizeEngineName(alias); got != "llmd" {
			t.Fatalf("normalizeEngineName(%q) = %q, want llmd", alias, got)
		}
	}
}

func TestBenchmarkPayloadSupportsFreeTokenAndNInferProvenance(t *testing.T) {
	tests := []struct {
		name       string
		engine     string
		repository string
		opts       map[string]string
	}{
		{
			name:       "FreeToken explicit provenance",
			engine:     "free-token",
			repository: "https://example.com/custom/freetoken",
			opts: map[string]string{
				"engine-version":    "0.3.1",
				"engine-repository": "https://example.com/custom/freetoken/",
				"engine-build":      "cuda-12.8-sm120",
				"engine-commit":     "ABCDEF123456",
			},
		},
		{
			name:       "NInfer canonical repository",
			engine:     "N-Infer",
			repository: "https://github.com/Neroued/ninfer",
			opts:       map[string]string{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			test.opts["mode"] = "local"
			test.opts["hf-id"] = "org/model"
			test.opts["quantization"] = "fp16"
			test.opts["tok-s-out"] = "120"
			test.opts["tok-s-prefill"] = "1800"
			payload, err := benchmarkPayloadFromFlags(test.engine, cliArgs{
				opts:  test.opts,
				flags: map[string]bool{"dry-run": true, "quiet": true},
			})
			if err != nil {
				t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
			}

			submit := toBenchmarkSubmit(payload)
			if got := submit["engineName"]; got != normalizeEngineName(test.engine) {
				t.Fatalf("engineName = %v, want %q", got, normalizeEngineName(test.engine))
			}
			if got := submit["engineRepository"]; got != test.repository {
				t.Fatalf("engineRepository = %v, want %q", got, test.repository)
			}
			if test.engine == "free-token" {
				for field, want := range map[string]any{
					"engineVersion": "0.3.1",
					"engineBuild":   "cuda-12.8-sm120",
					"engineCommit":  "abcdef123456",
				} {
					if got := submit[field]; got != want {
						t.Fatalf("%s = %v, want %v", field, got, want)
					}
				}
			}
		})
	}
}

func TestEngineProvenanceRejectsInvalidRepositoryAndCommit(t *testing.T) {
	for name, opts := range map[string]map[string]string{
		"repository": {"engine-repository": "github.com/org/repo"},
		"commit":     {"engine-commit": "not-a-commit"},
	} {
		t.Run(name, func(t *testing.T) {
			_, _, _, _, err := engineProvenance("freetoken", cliArgs{opts: opts, flags: map[string]bool{}})
			var cliErr cliError
			if !errors.As(err, &cliErr) || cliErr.Code != "invalid_option" {
				t.Fatalf("engineProvenance error = %#v, want invalid_option", err)
			}
		})
	}
}

func TestRemoteSpeedTestPromptSynthesizesTargetAndRejectsConflicts(t *testing.T) {
	prompt, source, err := remoteSpeedTestPrompt(cliArgs{opts: map[string]string{"prompt-tokens": "128"}, flags: map[string]bool{}})
	if err != nil {
		t.Fatalf("remoteSpeedTestPrompt returned error: %v", err)
	}
	if source != "synthesized_prompt_tokens" || len(strings.Fields(prompt)) < 100 || !strings.Contains(prompt, defaultRemoteSpeedTestPrompt) {
		t.Fatalf("synthesized prompt source/content = %q/%q", source, prompt)
	}
	_, _, err = remoteSpeedTestPrompt(cliArgs{opts: map[string]string{"prompt": "inline", "prompt-file": "prompt.txt"}, flags: map[string]bool{}})
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "invalid_option" {
		t.Fatalf("prompt conflict error = %#v, want invalid_option", err)
	}
}

func TestMeasureOpenAIEndpointHonorsConcurrency(t *testing.T) {
	var active atomic.Int32
	var maxActive atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16"}]}`)
		case "/v1/chat/completions":
			current := active.Add(1)
			defer active.Add(-1)
			for {
				observed := maxActive.Load()
				if current <= observed || maxActive.CompareAndSwap(observed, current) {
					break
				}
			}
			time.Sleep(20 * time.Millisecond)
			fmt.Fprint(w, `{"choices":[{"message":{"content":"hello world"}}],"usage":{"prompt_tokens":8,"completion_tokens":2}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{
		opts: map[string]string{
			"base-url":     server.URL,
			"served-model": "served-model",
			"warmup":       "0",
			"iterations":   "1",
			"concurrency":  "3",
		},
		flags: map[string]bool{"quiet": true, "no-stream": true},
	}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint returned error: %v", err)
	}
	if maxActive.Load() < 3 {
		t.Fatalf("maximum active requests = %d, want 3", maxActive.Load())
	}
	engineFlags := asObject(metrics["engineFlags"])
	if engineFlags["concurrency"] != 3 {
		t.Fatalf("engineFlags.concurrency = %v, want 3", engineFlags["concurrency"])
	}
	if metrics["tokSOutSource"] != "concurrent_request_window" {
		t.Fatalf("tokSOutSource = %v, want concurrent_request_window", metrics["tokSOutSource"])
	}
	if len(anySlice(metrics["samples"])) != 3 {
		t.Fatalf("samples = %#v, want one per concurrent request", metrics["samples"])
	}
}

func TestOpenAIBaseURLAcceptsV1Suffix(t *testing.T) {
	if got := openAIBaseURL("http://localhost:8080/v1/"); got != "http://localhost:8080" {
		t.Fatalf("openAIBaseURL = %q, want http://localhost:8080", got)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"served-model"}]}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{opts: map[string]string{"base-url": server.URL + "/v1", "served-model": "served-model", "max-tokens": "16"}, flags: map[string]bool{"quiet": true}}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint with /v1 base-url returned error: %v", err)
	}
	engineFlags := metrics["engineFlags"].(map[string]any)
	if engineFlags["baseUrl"] != server.URL {
		t.Fatalf("baseUrl = %v, want %v", engineFlags["baseUrl"], server.URL)
	}
}

func TestEndpointDiscoveryUsesProvidedBaseURL(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		fmt.Fprint(w, `{"data":[{"id":"served-model","quantization":"fp16"}]}`)
	}))
	defer server.Close()

	result := endpointDiscoveryCandidates(cliArgs{opts: map[string]string{"base-url": server.URL + "/v1"}, flags: map[string]bool{}})
	if len(result) != 1 || result[0] != server.URL {
		t.Fatalf("endpointDiscoveryCandidates = %#v, want normalized server URL", result)
	}
	args := cliArgs{opts: map[string]string{"base-url": server.URL + "/v1", "hf-id": "org/model", "quantization": "fp16"}, flags: map[string]bool{"quiet": true}}
	normalizeEndpointArgs(&args)
	if err := handleEndpoint("discover", args); err != nil {
		t.Fatalf("handleEndpoint returned error: %v", err)
	}
}

func TestRemoteModelResolutionTreatsServedModelAsAlias(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/search":
			fmt.Fprint(w, `{"models":[{"hfId":"unsloth/gemma-4-31B-it-GGUF"},{"hfId":"google/gemma-4-31B-it"}]}`)
		case "/api/models/unsloth/gemma-4-31B-it-qat-GGUF":
			fmt.Fprint(w, `{"siblings":[{"rfilename":"gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"}]}`)
		case "/api/models/unsloth/gemma-4-31B-it-GGUF":
			fmt.Fprint(w, `{"siblings":[{"rfilename":"gemma-4-31B-it-UD-Q4_K_XL.gguf"}]}`)
		case "/api/models/google/gemma-4-31B-it":
			fmt.Fprint(w, `{"siblings":[{"rfilename":"README.md"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	resolution := remoteModelResolution(
		cliArgs{opts: map[string]string{"api-url": server.URL, "hf-api-url": server.URL}, flags: map[string]bool{"quiet": true}},
		"gemma-4-31b-it",
		"explicit",
		"google/gemma-4-31B-it",
		"/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
	)

	if resolution["status"] != "source_repo_detected" {
		t.Fatalf("status = %v, want source_repo_detected", resolution["status"])
	}
	if len(resolution["candidates"].([]any)) != 2 {
		t.Fatalf("candidates = %#v, want two model candidates", resolution["candidates"])
	}
	if resolution["sourceRepo"] != "unsloth/gemma-4-31B-it-qat-GGUF" || resolution["sourceRepoMatch"] != "exact_filename" {
		t.Fatalf("source repo resolution = %#v", resolution)
	}
	if resolution["declaredBaseModel"] != "google/gemma-4-31B-it" || resolution["loadedFilename"] != "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf" {
		t.Fatalf("model metadata = %#v", resolution)
	}
}

func TestRemoteModelResolutionSuppressesEmptySearchNoiseForDeclaredGGUF(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/models/search" {
			fmt.Fprint(w, `{"models":[]}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer server.Close()

	statusFile, err := os.Create(filepath.Join(t.TempDir(), "status.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	stderr := os.Stderr
	os.Stderr = statusFile
	t.Cleanup(func() {
		os.Stderr = stderr
		_ = statusFile.Close()
	})
	resolution := remoteModelResolution(
		cliArgs{opts: map[string]string{"api-url": server.URL}, flags: map[string]bool{"json-status": true}},
		"qwopus-27b",
		"v1_models",
		"Jackrong/Qwopus3.6-27B-Coder-MTP-GGUF",
		"/models/Qwopus3.6-27B-Coder-MTP-Q5_K_M.gguf",
	)
	os.Stderr = stderr
	if err := statusFile.Close(); err != nil {
		t.Fatal(err)
	}
	statusData, err := os.ReadFile(statusFile.Name())
	if err != nil {
		t.Fatal(err)
	}
	if candidates := anySlice(resolution["candidates"]); len(candidates) != 0 {
		t.Fatalf("candidates = %#v, want none", candidates)
	}
	if strings.Contains(string(statusData), `"event":"hf_id_candidates_empty"`) {
		t.Fatalf("declared GGUF emitted empty candidate warning:\n%s", statusData)
	}
}

func TestResolveEvalModelIDSuppressesCandidateNoiseForExactExplicitSourceRepo(t *testing.T) {
	const (
		hfID     = "unsloth/gemma-4-31B-it-GGUF"
		filename = "gemma-4-31B-it-UD-Q4_K_XL.gguf"
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"gemma-4-31b-it"}]}`)
		case "/props":
			fmt.Fprint(w, `{"model_path":"/models/`+filename+`"}`)
		case "/api/models/search":
			fmt.Fprint(w, `{"models":[{"hfId":"`+hfID+`"}]}`)
		case "/api/models/" + hfID:
			fmt.Fprint(w, `{"siblings":[{"rfilename":"`+filename+`"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	statusFile, err := os.Create(filepath.Join(t.TempDir(), "status.jsonl"))
	if err != nil {
		t.Fatalf("create status capture: %v", err)
	}
	stderr := os.Stderr
	os.Stderr = statusFile
	t.Cleanup(func() {
		os.Stderr = stderr
		_ = statusFile.Close()
	})
	resolved, resolution, resolveErr := resolveEvalModelID(cliArgs{
		opts:  map[string]string{"base-url": server.URL, "api-url": server.URL, "hf-api-url": server.URL},
		flags: map[string]bool{"json-status": true},
	}, hfID)
	if resolveErr != nil {
		t.Fatalf("resolveEvalModelID returned error: %v", resolveErr)
	}
	os.Stderr = stderr
	if err := statusFile.Close(); err != nil {
		t.Fatalf("close status capture: %v", err)
	}
	statusData, err := os.ReadFile(statusFile.Name())
	if err != nil {
		t.Fatalf("read status capture: %v", err)
	}

	if resolved != hfID {
		t.Fatalf("resolved hfId = %q, want explicit exact repository %q", resolved, hfID)
	}
	if resolution["sourceRepo"] != hfID || resolution["sourceRepoMatch"] != "exact_filename" || resolution["status"] != "source_repo_detected" || resolution["loadedFilename"] != filename {
		t.Fatalf("exact repository resolution metadata = %#v", resolution)
	}
	statusOutput := string(statusData)
	if strings.Contains(statusOutput, `"event":"remote_model_alias"`) || strings.Contains(statusOutput, `"event":"hf_id_candidates_found"`) {
		t.Fatalf("exact explicit repository emitted candidate noise:\n%s", statusOutput)
	}
}

func TestResolveEvalModelIDPreservesMatchingEndpointWithoutFileMetadata(t *testing.T) {
	const declared = "Qwen/Qwen3.5-9B"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			fmt.Fprint(w, `{"data":[{"id":"`+declared+`"}]}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer server.Close()

	resolved, _, err := resolveEvalModelID(cliArgs{
		opts:  map[string]string{"base-url": server.URL, "api-url": server.URL},
		flags: map[string]bool{"quiet": true},
	}, declared)
	if err != nil {
		t.Fatalf("resolveEvalModelID returned error: %v", err)
	}
	if resolved != declared {
		t.Fatalf("resolved hfId = %q, want explicit repository %q", resolved, declared)
	}
}

func TestResolveEvalModelIDPreservesExplicitRepoAgainstFuzzyCandidate(t *testing.T) {
	const declared = "google/gemma-4-26B-A4B-it"
	const candidate = "Jiunsong/supergemma4-26b-uncensored-gguf-v2"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"gemma4-26b"}]}`)
		case "/api/models/search":
			fmt.Fprint(w, `{"models":[{"hfId":"`+candidate+`"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	resolved, resolution, err := resolveEvalModelID(cliArgs{
		opts:  map[string]string{"base-url": server.URL, "api-url": server.URL},
		flags: map[string]bool{"quiet": true},
	}, declared)
	if err != nil {
		t.Fatalf("resolveEvalModelID returned error: %v", err)
	}
	if resolved != declared {
		t.Fatalf("resolved hfId = %q, want explicit repository %q", resolved, declared)
	}
	if resolution["identityPolicy"] != "explicit_repository_preserved" || resolution["suggestedHfId"] != candidate || resolution["effectiveHfId"] != declared {
		t.Fatalf("explicit repository resolution metadata = %#v", resolution)
	}
}

func TestResolveEvalModelIDRejectsExactFilenameConflict(t *testing.T) {
	const declared = "google/gemma-4-26B-A4B-it"
	const detected = "Jiunsong/supergemma4-26b-uncensored-gguf-v2"
	const filename = "supergemma4-26b-uncensored-Q4_K_M.gguf"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"gemma4-26b"}]}`)
		case "/props":
			fmt.Fprint(w, `{"model_path":"/models/`+filename+`"}`)
		case "/api/models/search":
			fmt.Fprint(w, `{"models":[{"hfId":"`+detected+`"}]}`)
		case "/api/models/" + detected:
			fmt.Fprint(w, `{"siblings":[{"rfilename":"`+filename+`"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	resolved, resolution, err := resolveEvalModelID(cliArgs{
		opts:  map[string]string{"base-url": server.URL, "api-url": server.URL, "hf-api-url": server.URL},
		flags: map[string]bool{"quiet": true},
	}, declared)
	if err == nil {
		t.Fatalf("resolveEvalModelID resolved %q with metadata %#v, want identity conflict", resolved, resolution)
	}
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "model_identity_conflict" {
		t.Fatalf("resolveEvalModelID error = %#v, want model_identity_conflict", err)
	}
}

func TestRemoteModelResolutionSearchesByLoadedFilenameWhenAliasNonCanonical(t *testing.T) {
	var searchQuery string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/search":
			searchQuery = r.URL.Query().Get("q")
			fmt.Fprint(w, `{"models":[{"hfId":"unsloth/gemma-4-31B-it-GGUF"}]}`)
		case "/api/models/unsloth/gemma-4-31B-it-GGUF":
			fmt.Fprint(w, `{"siblings":[{"rfilename":"gemma-4-31B-it-UD-Q4_K_XL.gguf"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	resolution := remoteModelResolution(
		cliArgs{opts: map[string]string{"api-url": server.URL, "hf-api-url": server.URL}, flags: map[string]bool{"quiet": true}},
		"/models/gemma-4-31B-it-UD-Q4_K_XL.gguf",
		"v1_models",
		"google/gemma-4-31B-it",
		"/models/gemma-4-31B-it-UD-Q4_K_XL.gguf",
	)

	if searchQuery != "gemma-4-31B-it" {
		t.Fatalf("search query = %q, want gemma-4-31B-it", searchQuery)
	}
	if resolution["searchQuery"] != "gemma-4-31B-it" || resolution["searchQuerySource"] != "loaded_filename" {
		t.Fatalf("query metadata = %#v", resolution)
	}
	if resolution["sourceRepo"] != "unsloth/gemma-4-31B-it-GGUF" || resolution["status"] != "source_repo_detected" {
		t.Fatalf("source repo resolution = %#v", resolution)
	}
}

func TestRemoteModelResolutionFallsBackToLoadedFilenameWhenAliasSearchIsEmpty(t *testing.T) {
	const (
		filename = "Qwopus3.6-27B-Coder-MTP-Q5_K_M.gguf"
		hfID     = "Jackrong/Qwopus3.6-27B-Coder-MTP-GGUF"
	)
	var searchQueries []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/search":
			query := r.URL.Query().Get("q")
			searchQueries = append(searchQueries, query)
			if query == "Qwopus3.6-27B-Coder-MTP" {
				fmt.Fprint(w, `{"models":[{"hfId":"`+hfID+`"}]}`)
				return
			}
			fmt.Fprint(w, `{"models":[]}`)
		case "/api/models/" + hfID:
			fmt.Fprint(w, `{"siblings":[{"rfilename":"`+filename+`"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	resolution := remoteModelResolution(
		cliArgs{opts: map[string]string{"api-url": server.URL, "hf-api-url": server.URL}, flags: map[string]bool{"quiet": true}},
		"qwopus-27b",
		"v1_models",
		"Jackrong/Qwopus3.6-27B-Coder-MTP-GGUF",
		"/models/"+filename,
	)

	if !reflect.DeepEqual(searchQueries, []string{"qwopus-27b", "Qwopus3.6-27B-Coder-MTP"}) {
		t.Fatalf("search queries = %#v, want alias then filename-derived fallback", searchQueries)
	}
	if resolution["searchQuery"] != "Qwopus3.6-27B-Coder-MTP" || resolution["searchQuerySource"] != "loaded_filename" {
		t.Fatalf("fallback query metadata = %#v", resolution)
	}
	if resolution["sourceRepo"] != hfID || resolution["sourceRepoMatch"] != "exact_filename" || resolution["status"] != "source_repo_detected" {
		t.Fatalf("source repository resolution = %#v", resolution)
	}
}

func TestRemoteModelSearchQuery(t *testing.T) {
	cases := []struct {
		servedModel, loadedFilename, query, source string
	}{
		{"gemma-4-31b-it", "/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-31b-it", "served_model"},
		{"org/model-name", "", "org/model-name", "served_model"},
		{"default", "/models/Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B", "loaded_filename"},
		{"local-model", "llama-3.1-8b-instruct-imat-IQ4_XS-00001-of-00002.gguf", "llama-3.1-8b-instruct", "loaded_filename"},
		{"/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-31B-it-qat", "loaded_filename"},
		{`C:\models\model.gguf`, `C:\models\Qwen3-8B-Q4_K_M.gguf`, "Qwen3-8B", "loaded_filename"},
		{"default", "", "default", "served_model"},
	}
	for _, tc := range cases {
		query, source := remoteModelSearchQuery(tc.servedModel, tc.loadedFilename)
		if query != tc.query || source != tc.source {
			t.Fatalf("remoteModelSearchQuery(%q, %q) = (%q, %q), want (%q, %q)", tc.servedModel, tc.loadedFilename, query, source, tc.query, tc.source)
		}
	}
}

func TestNormalizedModelSearchQuery(t *testing.T) {
	cases := []struct {
		query, want string
		changed     bool
	}{
		{"qwen3-8b", "qwen3-8b", false},
		{"unsloth/gemma-4-31B-it-GGUF", "unsloth/gemma-4-31B-it-GGUF", false},
		{"Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B", true},
		{"/models/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-31B-it-qat", true},
		{`C:\models\Qwen3-8B-Q4_K_M.gguf`, "Qwen3-8B", true},
		{"llama-3.1-8b-instruct-IQ4_XS-00001-of-00002.gguf", "llama-3.1-8b-instruct", true},
		{"model.gguf", "model", true},
	}
	for _, tc := range cases {
		got, changed := normalizedModelSearchQuery(tc.query)
		if got != tc.want || changed != tc.changed {
			t.Fatalf("normalizedModelSearchQuery(%q) = (%q, %v), want (%q, %v)", tc.query, got, changed, tc.want, tc.changed)
		}
	}
}

func TestModelSearchNormalizesGGUFFilenameQuery(t *testing.T) {
	var searchQuery string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/models/search" {
			http.NotFound(w, r)
			return
		}
		searchQuery = r.URL.Query().Get("q")
		fmt.Fprint(w, `{"models":[{"hfId":"unsloth/gemma-4-31B-it-GGUF"}]}`)
	}))
	defer server.Close()

	out := filepath.Join(t.TempDir(), "models.json")
	err := handleModel("search", "/models/gemma-4-31B-it-UD-Q4_K_XL.gguf", cliArgs{
		opts:  map[string]string{"api-url": server.URL, "out": out},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("handleModel returned error: %v", err)
	}
	if searchQuery != "gemma-4-31B-it" {
		t.Fatalf("search query = %q, want gemma-4-31B-it", searchQuery)
	}
	data, err := os.ReadFile(out)
	if err != nil || !strings.Contains(string(data), "unsloth/gemma-4-31B-it-GGUF") {
		t.Fatalf("output file = %q, err = %v", data, err)
	}
}

func TestBenchmarkDryRunDoesNotExecuteGeneratedLocalCommand(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "Q4_K_M",
			"model-path":   "/definitely/missing/model.gguf",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["dryRun"] != true {
		t.Fatalf("dryRun = %v, want true", payload["dryRun"])
	}
	if payload["tokSOut"] != nil {
		t.Fatalf("tokSOut = %v, want nil for dry-run plan without metrics", payload["tokSOut"])
	}
	engineFlags, ok := payload["engineFlags"].(map[string]any)
	if !ok {
		t.Fatalf("engineFlags type = %T, want map[string]any", payload["engineFlags"])
	}
	if !strings.Contains(stringValue(engineFlags["commandSnippet"]), "/definitely/missing/model.gguf") {
		t.Fatalf("commandSnippet = %q, want generated command", engineFlags["commandSnippet"])
	}
	if payload["promptTokens"] != 512.0 || payload["outputTokens"] != 128.0 {
		t.Fatalf("token fields = prompt %v output %v, want generated defaults", payload["promptTokens"], payload["outputTokens"])
	}
}

func TestBenchmarkDryRunInfersTokensFromExplicitCommand(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "Q4_K_M",
			"command":      "llama-bench -m qwen.gguf -p 64 -n 16",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["promptTokens"] != 64.0 || payload["outputTokens"] != 16.0 {
		t.Fatalf("token fields = prompt %v output %v", payload["promptTokens"], payload["outputTokens"])
	}
	detected := payload["detectedEngines"].([]detectedEngine)
	for _, engine := range detected {
		if engine.Name == "llama.cpp" && engine.ServerCommand == "llama-bench -m qwen.gguf -p 64 -n 16" {
			t.Fatalf("serverCommand reused benchmark command: %#v", engine)
		}
	}
}

func TestBenchmarkRemoteDryRunDoesNotUseClientHardware(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":         "remote",
			"base-url":     "http://127.0.0.1:8080",
			"hf-id":        "Qwen/Qwen3-8B",
			"served-model": "Qwen/Qwen3-8B",
			"quantization": "Q4_K_M",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["hardware"] != nil {
		t.Fatalf("remote payload hardware = %#v, want no implicit client hardware", payload["hardware"])
	}
	if payload["hardwareSource"] != "missing_remote" {
		t.Fatalf("hardwareSource = %v, want missing_remote", payload["hardwareSource"])
	}
}

func TestBenchmarkRemoteDryRunAcceptsExplicitTenstorrentBackend(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":         "remote",
			"base-url":     "http://127.0.0.1:8000",
			"hf-id":        "tiiuae/Falcon3-7B-Instruct",
			"served-model": "tiiuae/Falcon3-7B-Instruct",
			"quantization": "bfp_bf8",
			"backend":      "tt-metal",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["backend"] != "tt-metal" {
		t.Fatalf("backend = %#v, want tt-metal", payload["backend"])
	}
}

func TestBenchmarkRemoteSubmitRequiresHardware(t *testing.T) {
	payload := map[string]any{
		"benchmarkMode": "remote",
		"hfId":          "org/model",
		"engineName":    "freetoken",
		"quantization":  "BF16",
		"tokSOut":       120.0,
	}
	err := validateBenchmarkSubmitPayload(payload)
	if err == nil {
		t.Fatal("validateBenchmarkSubmitPayload accepted remote payload without hardware")
	}
	if cliErr, ok := err.(cliError); !ok || cliErr.Code != "missing_remote_hardware" {
		t.Fatalf("error = %#v, want missing_remote_hardware", err)
	}

	payload["hardware"] = map[string]any{"gpuName": "RTX 4090"}
	if err := validateBenchmarkSubmitPayload(payload); err != nil {
		t.Fatalf("validateBenchmarkSubmitPayload rejected hardware: %v", err)
	}
}

func TestBenchmarkLocalValidationRejectsPayloadWithoutMetrics(t *testing.T) {
	path := filepath.Join(t.TempDir(), "plan.json")
	if err := writeJSON(path, map[string]any{
		"benchmarkMode": "remote",
		"hfId":          "org/model",
		"engineName":    "freetoken",
		"quantization":  "BF16",
		"hardware":      map[string]any{"gpuName": "RTX 4090"},
	}); err != nil {
		t.Fatal(err)
	}

	err := validateBenchmarkFileLocally(path, cliArgs{flags: map[string]bool{"quiet": true}})
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "invalid_benchmark_payload" {
		t.Fatalf("validateBenchmarkFileLocally error = %#v, want invalid_benchmark_payload", err)
	}
	details := asObject(cliErr.Details)
	formErrors, ok := details["formErrors"].([]string)
	if !ok || len(formErrors) != 1 || !strings.Contains(formErrors[0], "At least one performance metric") {
		t.Fatalf("formErrors = %#v, want missing performance metric", details["formErrors"])
	}
}

func TestBenchmarkLocalValidationAcceptsDryRunContract(t *testing.T) {
	for _, metric := range []string{"ttftMs", "tokSOut", "tokSTotal"} {
		payload := map[string]any{
			"hfId":         "org/model",
			"engineName":   "freetoken",
			"quantization": "BF16",
			"hardware":     map[string]any{"gpuName": "RTX 4090"},
			metric:         1.0,
		}
		if err := validateBenchmarkSubmitPayload(payload); err != nil {
			t.Fatalf("validateBenchmarkSubmitPayload rejected %s: %v", metric, err)
		}
	}
}

func TestBenchmarkManualMetricsDeriveTotalsFromCommandTokens(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":          "local",
			"hf-id":         "Qwen/Qwen3-8B",
			"quantization":  "Q4_K_M",
			"command":       "llama-bench -m qwen.gguf -p 64 -n 16",
			"tok-s-out":     "120",
			"tok-s-prefill": "1800",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["promptTokens"] != 64.0 || payload["outputTokens"] != 16.0 {
		t.Fatalf("token fields = prompt %v output %v", payload["promptTokens"], payload["outputTokens"])
	}
	if payload["ttftMs"] == nil || payload["tokSTotal"] == nil {
		t.Fatalf("expected derived comparable metrics, got %#v", payload)
	}
}

func TestBenchmarkDryRunAutoDetectsVLLMEngine(t *testing.T) {
	binDir := t.TempDir()
	writeExecutable(t, filepath.Join(binDir, "vllm"))
	t.Setenv("PATH", binDir)

	payload, err := benchmarkPayloadFromFlags("", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "fp16",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["engineName"] != "vllm" {
		t.Fatalf("engineName = %v, want vllm", payload["engineName"])
	}
	engineFlags, ok := payload["engineFlags"].(map[string]any)
	if !ok || !strings.Contains(stringValue(engineFlags["commandSnippet"]), "vllm bench throughput") {
		t.Fatalf("engineFlags = %#v, want generated vLLM command", payload["engineFlags"])
	}
}

func TestLocalServerCommandBuildsLlamaServerCommand(t *testing.T) {
	command := localServerCommand("llama.cpp", cliArgs{
		opts: map[string]string{
			"model-path":     "/models/qwen.gguf",
			"host":           "127.0.0.1",
			"port":           "8080",
			"context-length": "8192",
			"gpu-layers":     "99",
		},
		flags: map[string]bool{},
	})
	for _, want := range []string{"llama-server", "-m /models/qwen.gguf", "--host 127.0.0.1", "--port 8080", "-c 8192", "-ngl 99"} {
		if !strings.Contains(command, want) {
			t.Fatalf("server command = %q, missing %q", command, want)
		}
	}
}

func TestLlamaBenchmarkCommandSupportsCommonBenchFlags(t *testing.T) {
	command := localBenchmarkCommand("llama.cpp", cliArgs{
		opts: map[string]string{
			"model-path":       "/models/qwen.gguf",
			"prompt-tokens":    "256",
			"output-tokens":    "64",
			"threads":          "8",
			"gpu-layers":       "99",
			"depth":            "1024",
			"batch-size":       "512",
			"micro-batch-size": "128",
			"repetitions":      "5",
			"benchmark-format": "json",
			"cache-type-k":     "q8_0",
			"cache-type-v":     "f16",
		},
		flags: map[string]bool{"flash-attn": true},
	})
	for _, want := range []string{"llama-bench", "-m /models/qwen.gguf", "-p 256", "-n 64", "-t 8", "-ngl 99", "-d 1024", "-b 512", "-ub 128", "-r 5", "-o json", "-fa 1", "-ctk q8_0", "-ctv f16"} {
		if !strings.Contains(command, want) {
			t.Fatalf("benchmark command = %q, missing %q", command, want)
		}
	}
}

func TestLlamaBenchmarkCommandOutputLenAliasesOutputTokens(t *testing.T) {
	command := localBenchmarkCommand("llama.cpp", cliArgs{
		opts: map[string]string{"model-path": "/models/qwen.gguf", "output-len": "512"},
	})
	if !strings.Contains(command, "-n 512") {
		t.Fatalf("benchmark command = %q, expected --output-len to drive -n", command)
	}
	command = localBenchmarkCommand("llama.cpp", cliArgs{
		opts: map[string]string{"model-path": "/models/qwen.gguf", "output-tokens": "64", "output-len": "512"},
	})
	if !strings.Contains(command, "-n 64") {
		t.Fatalf("benchmark command = %q, expected --output-tokens to win over --output-len", command)
	}
}

func TestLlamaBenchmarkCommandSupportsNoFlashAttention(t *testing.T) {
	command := localBenchmarkCommand("llama.cpp", cliArgs{
		opts:  map[string]string{"model-path": "/models/qwen.gguf"},
		flags: map[string]bool{"no-flash-attn": true},
	})
	if !strings.Contains(command, "-fa 0") {
		t.Fatalf("benchmark command = %q, want -fa 0", command)
	}
}

func TestLlamaBenchmarkCommandUsesResolvedBinaryAndReportsWarmup(t *testing.T) {
	binDir := t.TempDir()
	benchPath := filepath.Join(binDir, "llama-bench")
	writeExecutable(t, benchPath)
	t.Setenv("PATH", binDir)

	command := localBenchmarkCommand("llama.cpp", cliArgs{
		opts:  map[string]string{"model-path": "/models/qwen.gguf"},
		flags: map[string]bool{},
	})
	if !strings.HasPrefix(command, benchPath+" ") {
		t.Fatalf("benchmark command = %q, want resolved executable %q", command, benchPath)
	}
	flags := localBenchmarkEngineFlags("llama.cpp", command)
	if flags["warmup"] != "llama-bench-default" {
		t.Fatalf("warmup = %v, want llama-bench-default", flags["warmup"])
	}
	flags = localBenchmarkEngineFlags("llama.cpp", command+" --no-warmup")
	if flags["warmup"] != "disabled" {
		t.Fatalf("warmup = %v, want disabled", flags["warmup"])
	}
}

func TestBenchmarkDryRunSubmitsBackendConcurrencyFields(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":             "local",
			"hf-id":            "Qwen/Qwen3-8B",
			"quantization":     "fp16",
			"base-url":         "http://localhost:8000",
			"max-concurrency":  "8",
			"max-running-seqs": "256",
			"tok-s-out":        "400",
			"prompt-tokens":    "512",
			"output-tokens":    "128",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	flags := asObject(payload["engineFlags"])
	if flags["concurrency"] != 8 || flags["maxRunningSeqs"] != 256 {
		t.Fatalf("local engine flags = %#v", flags)
	}
	submitFlags := asObject(toBenchmarkSubmit(payload)["engineFlags"])
	if submitFlags["concurrency"] != 8 || submitFlags["maxRunningSeqs"] != 256 {
		t.Fatalf("submitted engine flags = %#v", submitFlags)
	}
	if !strings.Contains(stringValue(submitFlags["commandSnippet"]), "--max-concurrency 8") {
		t.Fatalf("submitted command = %q, want max concurrency", submitFlags["commandSnippet"])
	}
}

func TestPersistBenchmarkSubmissionStoresServerReceipt(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "run.json")
	linkedPath := filepath.Join(dir, "managed-run.json")
	payload := map[string]any{
		"hfId":          "org/model",
		"agentFeedback": map[string]any{"submissionStatus": "submitting", "savedRunPath": linkedPath},
	}
	if err := writeJSON(path, payload); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(linkedPath, payload); err != nil {
		t.Fatal(err)
	}
	if err := persistBenchmarkSubmission(path, map[string]any{
		"id":        "run_123",
		"status":    "PENDING",
		"createdAt": "2026-08-07T12:00:00Z",
	}); err != nil {
		t.Fatalf("persistBenchmarkSubmission returned error: %v", err)
	}
	value, err := readJSON(path)
	if err != nil {
		t.Fatal(err)
	}
	run := asObject(value)
	if run["id"] != "run_123" || run["submissionId"] != "run_123" || run["submissionStatus"] != "pending" {
		t.Fatalf("persisted receipt = %#v", run)
	}
	feedback := asObject(run["agentFeedback"])
	if feedback["submissionId"] != "run_123" || feedback["submissionStatus"] != "pending" {
		t.Fatalf("agent feedback = %#v", feedback)
	}
	linkedValue, err := readJSON(linkedPath)
	if err != nil {
		t.Fatal(err)
	}
	linked := asObject(linkedValue)
	if linked["submissionId"] != "run_123" || linked["submissionStatus"] != "pending" {
		t.Fatalf("linked managed run receipt = %#v", linked)
	}
}

func TestSpeedTestDryRunUsesSpeedTestsEndpoint(t *testing.T) {
	requestPath := ""
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"valid":true,"parsed":{}}`)
	}))
	defer server.Close()

	path := filepath.Join(t.TempDir(), "speed-test.json")
	if err := writeJSON(path, map[string]any{
		"hfId": "org/model", "engineName": "vllm", "quantization": "fp16", "tokSOut": 100.0,
		"hardware": map[string]any{"gpuName": "RTX 4090"},
	}); err != nil {
		t.Fatal(err)
	}
	err := handleBenchmark("dry-run", path, cliArgs{
		opts:  map[string]string{"api-url": server.URL, "api-key": "bhk_test"},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("speed-test dry-run returned error: %v", err)
	}
	if requestPath != "/api/speed-tests/dry-run" {
		t.Fatalf("request path = %q, want /api/speed-tests/dry-run", requestPath)
	}
}

func TestSpeedTestSubmissionsListRequestsAuthenticatedOwnedRuns(t *testing.T) {
	var request *http.Request
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		request = r.Clone(r.Context())
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"runs":[{"id":"run_123","status":"PENDING"}],"total":1}`)
	}))
	defer server.Close()

	err := handleBenchmark("submissions", "list", cliArgs{
		opts: map[string]string{
			"api-url": server.URL,
			"api-key": "bhk_test",
			"limit":   "25",
			"offset":  "5",
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("speed-test submissions list returned error: %v", err)
	}
	if request == nil || request.Method != http.MethodGet || request.URL.Path != "/api/runs" {
		t.Fatalf("request = %#v, want GET /api/runs", request)
	}
	if request.URL.Query().Get("mine") != "true" || request.URL.Query().Get("limit") != "25" || request.URL.Query().Get("offset") != "5" {
		t.Fatalf("request query = %q, want mine=true, limit=25, offset=5", request.URL.RawQuery)
	}
	if request.Header.Get("Authorization") != "Bearer bhk_test" {
		t.Fatalf("Authorization = %q, want bearer API key", request.Header.Get("Authorization"))
	}
}

func TestSpeedTestSubmissionsEditPatchesRun(t *testing.T) {
	var requestPath, authorization string
	var posted map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPatch {
			t.Errorf("method = %q, want PATCH", r.Method)
		}
		requestPath = r.URL.Path
		authorization = r.Header.Get("Authorization")
		if err := json.NewDecoder(r.Body).Decode(&posted); err != nil {
			t.Errorf("decode patch: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"run_123","status":"PENDING","prefillTokens":4096}`)
	}))
	defer server.Close()

	err := handleBenchmark("submissions", "edit", cliArgs{
		positional: []string{"speed-test", "submissions", "edit", "run_123"},
		opts: map[string]string{
			"api-url":  server.URL,
			"api-key":  "bhk_test",
			"set-json": `{"prefillTokens":4096,"notes":"corrected"}`,
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("speed-test submissions edit returned error: %v", err)
	}
	if requestPath != "/api/runs/run_123" {
		t.Fatalf("request path = %q, want /api/runs/run_123", requestPath)
	}
	if authorization != "Bearer bhk_test" {
		t.Fatalf("Authorization = %q, want bearer API key", authorization)
	}
	if posted["prefillTokens"] != float64(4096) || posted["notes"] != "corrected" || len(posted) != 2 {
		t.Fatalf("patch = %#v, want only requested fields", posted)
	}
}

func TestBenchmarkConcurrencyMetadataParsesEngineAliases(t *testing.T) {
	metrics := map[string]any{"engineFlags": localBenchmarkEngineFlags("llama.cpp", "llama-server -m model.gguf -np 4 --max-num-seqs 32")}
	if err := applyBenchmarkConcurrencyMetadata(metrics, cliArgs{}, "local"); err != nil {
		t.Fatalf("applyBenchmarkConcurrencyMetadata returned error: %v", err)
	}
	flags := asObject(metrics["engineFlags"])
	if flags["concurrency"] != 4 || flags["numParallel"] != 4 || flags["maxRunningSeqs"] != 32 {
		t.Fatalf("parsed engine flags = %#v", flags)
	}
}

func TestBenchmarkConcurrencyMetadataRejectsInvalidValue(t *testing.T) {
	metrics := map[string]any{"engineFlags": localBenchmarkEngineFlags("vllm", "vllm bench serve")}
	err := applyBenchmarkConcurrencyMetadata(metrics, cliArgs{opts: map[string]string{"max-concurrency": "0"}}, "local")
	var cliErr cliError
	if !errors.As(err, &cliErr) || cliErr.Code != "invalid_option" {
		t.Fatalf("applyBenchmarkConcurrencyMetadata error = %#v, want invalid_option", err)
	}
}

func TestBenchmarkFeedbackBlocksSubmitWithoutAuth(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	feedback := benchmarkAgentFeedback(map[string]any{
		"benchmarkMode": "local",
		"engineName":    "llama.cpp",
		"tokSOut":       120.0,
	}, "run.json", cliArgs{opts: map[string]string{}, flags: map[string]bool{}}, false, false)
	if feedback["canSubmit"] != false || feedback["canApiValidate"] != false || feedback["blockedByAuth"] != true {
		t.Fatalf("feedback = %#v, want auth-blocked API actions", feedback)
	}
	if feedback["submitCommand"] != nil {
		t.Fatalf("submitCommand = %v, want omitted while auth is missing", feedback["submitCommand"])
	}
	if feedback["validationCommand"] != "lmx speed-test validate-local run.json" {
		t.Fatalf("validationCommand = %v, want local validation next", feedback["validationCommand"])
	}
}

func TestLocalServerCommandBuildsSGLangCommandWithDefaultPort(t *testing.T) {
	command := localServerCommand("sglang", cliArgs{
		opts: map[string]string{
			"hf-id":           "meta-llama/Llama-3.1-8B-Instruct",
			"host":            "127.0.0.1",
			"tensor-parallel": "2",
		},
		flags: map[string]bool{},
	})
	for _, want := range []string{"python3 -m sglang.launch_server", "--model-path meta-llama/Llama-3.1-8B-Instruct", "--host 127.0.0.1", "--port 30000", "--tp 2"} {
		if !strings.Contains(command, want) {
			t.Fatalf("server command = %q, missing %q", command, want)
		}
	}
}

func TestSGLangBenchmarkCommandUsesBenchServingFlags(t *testing.T) {
	command := sglangBenchmarkCommand(cliArgs{
		opts: map[string]string{
			"hf-id":            "meta-llama/Llama-3.1-8B-Instruct",
			"input-len":        "1024",
			"output-len":       "256",
			"num-prompts":      "2000",
			"request-rate":     "100",
			"max-concurrency":  "512",
			"benchmark-output": "sglang_random.jsonl",
		},
		flags: map[string]bool{},
	})
	for _, want := range []string{"python3 -m sglang.bench_serving", "--backend sglang", "--base-url http://localhost:30000", "--dataset-name random", "--random-input-len 1024", "--random-output-len 256", "--num-prompts 2000", "--request-rate 100", "--max-concurrency 512", "--output-file sglang_random.jsonl"} {
		if !strings.Contains(command, want) {
			t.Fatalf("benchmark command = %q, missing %q", command, want)
		}
	}
}

func TestOllamaDoesNotGenerateLocalBenchmarkCommand(t *testing.T) {
	command := localBenchmarkCommand("ollama", cliArgs{
		opts:  map[string]string{"model": "qwen3:8b"},
		flags: map[string]bool{},
	})
	if command != "" {
		t.Fatalf("benchmark command = %q, want no local Ollama benchmark command", command)
	}
}

func TestOllamaRemoteBenchmarkUsesNativeTimingMetrics(t *testing.T) {
	var request map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/generate" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		fmt.Fprint(w, `{"response":"hello world","done":true,"prompt_eval_count":100,"prompt_eval_duration":2000000000,"eval_count":40,"eval_duration":1000000000,"total_duration":4000000000}`)
	}))
	defer server.Close()

	payload, err := benchmarkPayloadFromFlags("ollama", cliArgs{
		opts: map[string]string{
			"mode":         "remote",
			"base-url":     server.URL + "/v1",
			"hf-id":        "Qwen/Qwen3-8B",
			"served-model": "qwen3:8b",
			"quantization": "Q4_K_M",
			"hardware":     writeBenchmarkHardwareForTest(t),
			"max-tokens":   "40",
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if request["model"] != "qwen3:8b" {
		t.Fatalf("request model = %v, want qwen3:8b", request["model"])
	}
	options := request["options"].(map[string]any)
	if options["num_predict"] != float64(40) {
		t.Fatalf("num_predict = %v, want 40", options["num_predict"])
	}
	if payload["tokSPrefill"] != 50.0 || payload["tokSOut"] != 40.0 || payload["tokSTotal"] != 35.0 || payload["ttftMs"] != 2000.0 {
		t.Fatalf("ollama metrics = %#v", payload)
	}
	if payload["timingSource"] != "ollama_native_api" || payload["ttftSource"] != "ollama_prompt_eval_duration" {
		t.Fatalf("metric provenance = %#v", payload)
	}
	engineFlags := payload["engineFlags"].(map[string]any)
	if engineFlags["baseUrl"] != server.URL || engineFlags["nativeApi"] != "ollama_generate" {
		t.Fatalf("engineFlags = %#v", engineFlags)
	}
}

func writeExecutable(t *testing.T, path string) {
	t.Helper()
	if err := os.WriteFile(path, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write executable: %v", err)
	}
}

func TestBenchmarkExplicitTokenFlagsDeriveComparableMetrics(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":          "local",
			"hf-id":         "Qwen/Qwen3-8B",
			"quantization":  "Q4_K_M",
			"tok-s-out":     "120",
			"tok-s-prefill": "1800",
			"prompt-tokens": "512",
			"output-tokens": "128",
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["promptTokens"] != 512.0 || payload["outputTokens"] != 128.0 {
		t.Fatalf("token fields = prompt %v output %v", payload["promptTokens"], payload["outputTokens"])
	}
	if payload["ttftMs"] != 284.4 {
		t.Fatalf("ttftMs = %v, want 284.4", payload["ttftMs"])
	}
	if payload["tokSTotal"] != 473.7 {
		t.Fatalf("tokSTotal = %v, want 473.7", payload["tokSTotal"])
	}
	provenance, ok := payload["provenance"].(map[string]any)
	if !ok {
		t.Fatalf("provenance type = %T, want map[string]any", payload["provenance"])
	}
	if _, exists := provenance["ttftSource"]; !exists || provenance["ttftSource"] != "estimated_from_prefill" {
		t.Fatalf("provenance ttftSource = %v", provenance["ttftSource"])
	}
}

func TestBenchmarkValidateLocalDoesNotRequireAPIKey(t *testing.T) {
	t.Setenv("LMX_API_KEY", "")
	path := filepath.Join(t.TempDir(), "run.json")
	if err := writeJSON(path, map[string]any{
		"hfId":          "Qwen/Qwen3-8B",
		"engineName":    "llama.cpp",
		"benchmarkMode": "local",
		"quantization":  "Q4_K_M",
		"tokSOut":       120.0,
		"hardware":      map[string]any{"gpuName": "NVIDIA RTX 4090", "vramGb": 24.0},
	}); err != nil {
		t.Fatalf("write run: %v", err)
	}
	if err := handleBenchmark("validate-local", path, cliArgs{opts: map[string]string{}, flags: map[string]bool{"quiet": true}}); err != nil {
		t.Fatalf("validate-local returned error without API key: %v", err)
	}
}

func TestBenchmarkResultsFileAddsEngineFlags(t *testing.T) {
	results := filepath.Join(t.TempDir(), "results.json")
	if err := os.WriteFile(results, []byte(`{"output_token_throughput":222.2,"input_len":256,"output_len":64}`), 0o644); err != nil {
		t.Fatalf("write results: %v", err)
	}
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "fp16",
			"results":      results,
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	engineFlags, ok := payload["engineFlags"].(map[string]any)
	if !ok {
		t.Fatalf("engineFlags type = %T", payload["engineFlags"])
	}
	if engineFlags["resultsPath"] != results || !strings.Contains(stringValue(engineFlags["commandSnippet"]), results) {
		t.Fatalf("engineFlags = %#v", engineFlags)
	}
}

func TestBenchmarkRunPathUsesRunsDirectoryByModelID(t *testing.T) {
	path := benchmarkRunPath(map[string]any{"hfId": "Qwen/Qwen3-8B Instruct"})
	if !strings.HasPrefix(path, filepath.Join("runs", "Qwen-Qwen3-8B-Instruct")+string(os.PathSeparator)) {
		t.Fatalf("path = %q, want runs directory organized by sanitized model id", path)
	}
	if !strings.HasSuffix(path, ".json") {
		t.Fatalf("path = %q, want json file", path)
	}
}

func TestBenchmarkRunWritesDefaultRunFile(t *testing.T) {
	tmp := t.TempDir()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(tmp); err != nil {
		t.Fatalf("chdir temp: %v", err)
	}
	defer func() {
		if err := os.Chdir(wd); err != nil {
			t.Fatalf("restore cwd: %v", err)
		}
	}()

	err = handleBenchmark("run", "llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "Q4_K_M",
			"tok-s-out":    "120",
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("handleBenchmark returned error: %v", err)
	}
	entries, err := os.ReadDir(filepath.Join(tmp, "runs", "Qwen-Qwen3-8B"))
	if err != nil {
		t.Fatalf("read run dir: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("run files = %d, want 1", len(entries))
	}
	value, err := readJSON(filepath.Join(tmp, "runs", "Qwen-Qwen3-8B", entries[0].Name()))
	if err != nil {
		t.Fatalf("read run json: %v", err)
	}
	payload := value.(map[string]any)
	if payload["hfId"] != "Qwen/Qwen3-8B" || payload["tokSOut"] != 120.0 {
		t.Fatalf("payload = %#v", payload)
	}
}

func TestBenchmarkRunWithOutAlsoSavesManagedRun(t *testing.T) {
	tmp := t.TempDir()
	out := filepath.Join(tmp, "payload.json")
	runsDir := filepath.Join(tmp, "managed-runs")

	err := handleBenchmark("run", "llama.cpp", cliArgs{
		opts: map[string]string{
			"mode":         "local",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "Q4_K_M",
			"tok-s-out":    "120",
			"out":          out,
			"runs-dir":     runsDir,
		},
		flags: map[string]bool{"quiet": true},
	})
	if err != nil {
		t.Fatalf("handleBenchmark returned error: %v", err)
	}
	if _, err := os.Stat(out); err != nil {
		t.Fatalf("expected explicit --out payload: %v", err)
	}
	entries, err := os.ReadDir(filepath.Join(runsDir, "Qwen-Qwen3-8B"))
	if err != nil {
		t.Fatalf("read managed run dir: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("managed run files = %d, want 1", len(entries))
	}
	value, err := readJSON(out)
	if err != nil {
		t.Fatalf("read out json: %v", err)
	}
	payload := value.(map[string]any)
	feedback := payload["agentFeedback"].(map[string]any)
	if stringValue(feedback["savedRunPath"]) == "" {
		t.Fatalf("agentFeedback missing savedRunPath: %#v", feedback)
	}

	summaries, err := benchmarkRunSummaries(runsDir)
	if err != nil {
		t.Fatalf("benchmarkRunSummaries returned error: %v", err)
	}
	if len(summaries) != 1 {
		t.Fatalf("managed run summaries = %d, want 1", len(summaries))
	}
	summary := summaries[0].(map[string]any)
	if summary["model"] != "Qwen/Qwen3-8B" {
		t.Fatalf("managed run summary = %#v", summary)
	}
}

func TestBenchmarkRunEditAppliesAgentPatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "run.json")
	value := map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "llama.cpp", "benchmarkMode": "local", "quantization": "Q4_K_M"}
	if err := writeJSON(path, value); err != nil {
		t.Fatalf("write run: %v", err)
	}
	if err := editBenchmarkRun(path, cliArgs{opts: map[string]string{"api-key": "bhk_test", "set-json": `{"tokSOut":120,"notes":"agent fixed metrics"}`}, flags: map[string]bool{}}); err != nil {
		t.Fatalf("editBenchmarkRun returned error: %v", err)
	}
	updated, err := readJSON(path)
	if err != nil {
		t.Fatalf("read run: %v", err)
	}
	payload := updated.(map[string]any)
	if payload["tokSOut"] != 120.0 || payload["notes"] != "agent fixed metrics" {
		t.Fatalf("payload = %#v", payload)
	}
	feedback := payload["agentFeedback"].(map[string]any)
	if feedback["canSubmit"] != true || feedback["submitCommand"] != "lmx speed-test submit "+path {
		t.Fatalf("feedback = %#v", feedback)
	}
}

func TestBenchmarkRunSummariesListsSavedRuns(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "Qwen-Qwen3-8B", "run.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := writeJSON(path, map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "benchmarkMode": "remote", "quantization": "fp16", "tokSOut": 42.0}); err != nil {
		t.Fatalf("write run: %v", err)
	}
	runs, err := benchmarkRunSummaries(root)
	if err != nil {
		t.Fatalf("benchmarkRunSummaries returned error: %v", err)
	}
	if len(runs) != 1 {
		t.Fatalf("runs len = %d, want 1", len(runs))
	}
	summary := runs[0].(map[string]any)
	if summary["path"] != path || summary["canSubmit"] != true || !strings.Contains(summary["rerunCommand"].(string), path) {
		t.Fatalf("summary = %#v", summary)
	}
	if !strings.Contains(summary["showCommand"].(string), path) || !strings.Contains(summary["deleteCommand"].(string), "--yes") {
		t.Fatalf("summary commands = %#v", summary)
	}
}

func TestBenchmarkRunStatsGroupsByQuantization(t *testing.T) {
	root := t.TempDir()
	writeBenchmarkRunForTest(t, filepath.Join(root, "run-fp16.json"), map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "benchmarkMode": "local", "quantization": "fp16", "tokSOut": 100.0})
	writeBenchmarkRunForTest(t, filepath.Join(root, "run-q4-a.json"), map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "llama.cpp", "benchmarkMode": "local", "quantization": "Q4_K_M", "tokSOut": 120.0})
	writeBenchmarkRunForTest(t, filepath.Join(root, "run-q4-b.json"), map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "llama.cpp", "benchmarkMode": "local", "quantization": "Q4_K_M", "tokSOut": 80.0})

	records, err := benchmarkRunRecords(root, cliArgs{opts: map[string]string{}, flags: map[string]bool{}})
	if err != nil {
		t.Fatalf("benchmarkRunRecords returned error: %v", err)
	}
	stats := benchmarkRunStatsResult(records, cliArgs{opts: map[string]string{"group-by": "quantization"}, flags: map[string]bool{}})
	groups := stats["groups"].([]any)
	if len(groups) != 2 {
		t.Fatalf("groups len = %d, want 2", len(groups))
	}
	first := groups[0].(map[string]any)
	if first["key"] != "Q4_K_M" || first["best"] != 120.0 || first["mean"] != 100.0 {
		t.Fatalf("first group = %#v", first)
	}
}

func TestBenchmarkRunExportCSVIncludesHardwareLabel(t *testing.T) {
	record := benchmarkRunRecord{
		Path:      "run.json",
		UpdatedAt: time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		Payload: map[string]any{
			"hfId":         "Qwen/Qwen3-8B",
			"engineName":   "vllm",
			"quantization": "fp16",
			"tokSOut":      42.5,
			"hardware":     map[string]any{"gpuName": "NVIDIA RTX 4090", "vramGb": 24.0},
		},
	}
	fields := []string{"path", "model", "hardware", "tokSOut"}
	rows := benchmarkRunExportRows([]benchmarkRunRecord{record}, fields)
	text, err := benchmarkRunRowsCSV(fields, rows)
	if err != nil {
		t.Fatalf("benchmarkRunRowsCSV returned error: %v", err)
	}
	if !strings.Contains(text, "Qwen/Qwen3-8B") || !strings.Contains(text, "NVIDIA RTX 4090 24GB") || !strings.Contains(text, "42.5") {
		t.Fatalf("csv = %q", text)
	}
}

func TestBenchmarkRunTableIncludesFlattenedFields(t *testing.T) {
	record := benchmarkRunRecord{
		Path:      "run.json",
		UpdatedAt: time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		Payload: map[string]any{
			"hfId":    "Qwen/Qwen3-8B",
			"tokSOut": 42.5,
			"hardware": map[string]any{
				"gpuName": "NVIDIA RTX 4090",
				"gpus": []any{
					map[string]any{"gpuName": "NVIDIA RTX 4090", "vramGb": 24.0},
				},
			},
		},
	}
	table := benchmarkRunTable(record)
	for _, want := range []string{"| Field", "| path", "| updatedAt", "| hfId", "| tokSOut", "| hardware.gpuName", "| hardware.gpus[0].vramGb", "| 42.5", "| 24"} {
		if !strings.Contains(table, want) {
			t.Fatalf("run table missing %q:\n%s", want, table)
		}
	}
}

func TestCompareTwoBenchmarkRunsReportsPercent(t *testing.T) {
	left := benchmarkRunRecord{Path: "base.json", UpdatedAt: time.Now(), Payload: map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "quantization": "fp16", "tokSOut": 100.0, "ttftMs": 50.0}}
	right := benchmarkRunRecord{Path: "candidate.json", UpdatedAt: time.Now(), Payload: map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "quantization": "fp16", "tokSOut": 125.0, "ttftMs": 25.0}}
	result := compareTwoBenchmarkRuns(left, right, cliArgs{opts: map[string]string{"metrics": "tokSOut,ttftMs"}, flags: map[string]bool{}})
	comparisons := result["comparisons"].([]any)
	if len(comparisons) != 2 {
		t.Fatalf("comparisons len = %d, want 2", len(comparisons))
	}
	throughput := comparisons[0].(map[string]any)
	latency := comparisons[1].(map[string]any)
	if throughput["percent"] != 25.0 || throughput["better"] != true {
		t.Fatalf("throughput comparison = %#v", throughput)
	}
	if latency["percent"] != 50.0 || latency["better"] != true {
		t.Fatalf("latency comparison = %#v", latency)
	}
}
func TestBenchmarkRunCompareTableShowsDeltas(t *testing.T) {
	left := benchmarkRunRecord{Path: "base.json", UpdatedAt: time.Now(), Payload: map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "quantization": "fp16", "tokSOut": 100.0, "ttftMs": 50.0}}
	right := benchmarkRunRecord{Path: "candidate.json", UpdatedAt: time.Now(), Payload: map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "quantization": "fp16", "tokSOut": 125.0, "ttftMs": 25.0}}
	result := compareTwoBenchmarkRuns(left, right, cliArgs{opts: map[string]string{"metrics": "tokSOut,ttftMs"}, flags: map[string]bool{}})

	table := benchmarkRunCompareTable(result)
	for _, want := range []string{"| Metric", "| tokSOut", "| ttftMs", "| 100", "| 125", "| +25", "| +50%", "| yes"} {
		if !strings.Contains(table, want) {
			t.Fatalf("compare table missing %q:\n%s", want, table)
		}
	}
}

func writeBenchmarkRunForTest(t *testing.T, path string, payload map[string]any) {
	t.Helper()
	if err := writeJSON(path, payload); err != nil {
		t.Fatalf("write benchmark run: %v", err)
	}
}

func writeBenchmarkHardwareForTest(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "hardware.json")
	if err := writeJSON(path, map[string]any{"gpuName": "NVIDIA RTX 4090", "vramGb": 24.0}); err != nil {
		t.Fatalf("write hardware: %v", err)
	}
	return path
}

func TestBenchmarkRunDeleteRequiresConfirmation(t *testing.T) {
	path := filepath.Join(t.TempDir(), "run.json")
	if err := writeJSON(path, map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "tokSOut": 42.0}); err != nil {
		t.Fatalf("write run: %v", err)
	}
	if err := deleteBenchmarkRun(path, cliArgs{opts: map[string]string{}, flags: map[string]bool{}}); err == nil {
		t.Fatal("deleteBenchmarkRun succeeded without confirmation")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("run file was removed without confirmation: %v", err)
	}
}

func TestBenchmarkRunDeleteRemovesFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "run.json")
	if err := writeJSON(path, map[string]any{"hfId": "Qwen/Qwen3-8B", "engineName": "vllm", "tokSOut": 42.0}); err != nil {
		t.Fatalf("write run: %v", err)
	}
	if err := deleteBenchmarkRun(path, cliArgs{opts: map[string]string{}, flags: map[string]bool{"yes": true}}); err != nil {
		t.Fatalf("deleteBenchmarkRun returned error: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("run file still exists after delete: %v", err)
	}
}

func TestBenchmarkRunRerunUsesSavedCommand(t *testing.T) {
	tmp := t.TempDir()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(tmp); err != nil {
		t.Fatalf("chdir temp: %v", err)
	}
	defer func() {
		if err := os.Chdir(wd); err != nil {
			t.Fatalf("restore cwd: %v", err)
		}
	}()

	saved := filepath.Join(tmp, "saved.json")
	if err := writeJSON(saved, map[string]any{
		"hfId":          "Qwen/Qwen3-8B",
		"engineName":    "llama.cpp",
		"benchmarkMode": "local",
		"quantization":  "Q4_K_M",
		"engineFlags":   map[string]any{"commandSnippet": "llama-bench -m model.gguf"},
	}); err != nil {
		t.Fatalf("write saved run: %v", err)
	}
	if err := rerunBenchmarkRun(saved, cliArgs{opts: map[string]string{}, flags: map[string]bool{"dry-run": true, "save-run": true, "quiet": true}}); err != nil {
		t.Fatalf("rerunBenchmarkRun returned error: %v", err)
	}
	entries, err := os.ReadDir(filepath.Join(tmp, "runs", "Qwen-Qwen3-8B"))
	if err != nil {
		t.Fatalf("read run dir: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("run files = %d, want 1", len(entries))
	}
	value, err := readJSON(filepath.Join(tmp, "runs", "Qwen-Qwen3-8B", entries[0].Name()))
	if err != nil {
		t.Fatalf("read rerun json: %v", err)
	}
	payload := value.(map[string]any)
	engineFlags := payload["engineFlags"].(map[string]any)
	if engineFlags["commandSnippet"] != "llama-bench -m model.gguf" || payload["dryRun"] != true {
		t.Fatalf("payload = %#v", payload)
	}
}

func TestBenchmarkRunRerunHonorsRunsDir(t *testing.T) {
	tmp := t.TempDir()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	if err := os.Chdir(tmp); err != nil {
		t.Fatalf("chdir temp: %v", err)
	}
	defer func() {
		if err := os.Chdir(wd); err != nil {
			t.Fatalf("restore cwd: %v", err)
		}
	}()

	saved := filepath.Join(tmp, "saved.json")
	customRuns := filepath.Join(tmp, "custom-runs")
	if err := writeJSON(saved, map[string]any{
		"hfId":          "Qwen/Qwen3-8B",
		"engineName":    "llama.cpp",
		"benchmarkMode": "local",
		"quantization":  "Q4_K_M",
		"engineFlags":   map[string]any{"commandSnippet": "llama-bench -m model.gguf"},
	}); err != nil {
		t.Fatalf("write saved run: %v", err)
	}
	if err := rerunBenchmarkRun(saved, cliArgs{opts: map[string]string{"runs-dir": customRuns}, flags: map[string]bool{"dry-run": true, "save-run": true, "quiet": true}}); err != nil {
		t.Fatalf("rerunBenchmarkRun returned error: %v", err)
	}
	entries, err := os.ReadDir(filepath.Join(customRuns, "Qwen-Qwen3-8B"))
	if err != nil {
		t.Fatalf("read custom run dir: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("custom run files = %d, want 1", len(entries))
	}
	if _, err := os.Stat(filepath.Join(tmp, "runs")); !os.IsNotExist(err) {
		t.Fatalf("default runs dir exists after --runs-dir rerun: %v", err)
	}
}

func TestKVCacheDryRunBuildsLlamaCommandsPerLevel(t *testing.T) {
	tmp := t.TempDir()
	out := filepath.Join(tmp, "sweep.json")
	args := cliArgs{
		opts: map[string]string{
			"mode":          "local",
			"hf-id":         "Qwen/Qwen3-8B",
			"quantization":  "Q4_K_M",
			"model-path":    "/models/qwen.gguf",
			"levels":        "10000,20000",
			"prompt-tokens": "512",
			"output-tokens": "64",
			"batch-size":    "256",
			"ubatch-size":   "64",
			"repetitions":   "3",
			"cache-type-k":  "q8_0",
			"cache-type-v":  "f16",
			"out":           out,
			"runs-dir":      filepath.Join(tmp, "runs"),
		},
		flags: map[string]bool{"dry-run": true, "quiet": true, "flash-attn": true},
	}
	if err := handleKVCache("run", "llama.cpp", args); err != nil {
		t.Fatalf("handleKVCache returned error: %v", err)
	}
	aggregate, err := readJSON(out)
	if err != nil {
		t.Fatalf("read aggregate: %v", err)
	}
	points := aggregate.(map[string]any)["points"].([]any)
	if len(points) != 2 {
		t.Fatalf("points len = %d, want 2", len(points))
	}
	first := points[0].(map[string]any)
	command := first["commandSnippet"].(string)
	for _, want := range []string{"llama-bench", "-p 512", "-n 64", "-d 10000", "-o json", "-b 256", "-ub 64", "-r 3", "-fa 1", "-ctk q8_0", "-ctv f16"} {
		if !strings.Contains(command, want) {
			t.Fatalf("command = %q, missing %q", command, want)
		}
	}
	second := points[1].(map[string]any)
	if !strings.Contains(second["commandSnippet"].(string), "-d 20000") {
		t.Fatalf("second command = %q, want -d 20000", second["commandSnippet"])
	}
}

func TestHandleKVCacheHonorsOutAndRunsDir(t *testing.T) {
	tmp := t.TempDir()
	out := filepath.Join(tmp, "sweep.json")
	runsDir := filepath.Join(tmp, "runs-out")
	args := cliArgs{
		opts: map[string]string{
			"mode":          "local",
			"hf-id":         "Qwen/Qwen3-8B",
			"quantization":  "Q4_K_M",
			"model-path":    "/models/qwen.gguf",
			"levels":        "512,1024",
			"prompt-tokens": "128",
			"output-tokens": "32",
			"out":           out,
			"runs-dir":      runsDir,
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	}
	if err := handleKVCache("run", "llama.cpp", args); err != nil {
		t.Fatalf("handleKVCache returned error: %v", err)
	}
	aggregate, err := readJSON(out)
	if err != nil {
		t.Fatalf("read aggregate: %v", err)
	}
	obj := aggregate.(map[string]any)
	if len(obj["points"].([]any)) != 2 || len(obj["savedRuns"].([]any)) != 2 {
		t.Fatalf("aggregate = %#v", obj)
	}
	entries, err := os.ReadDir(filepath.Join(runsDir, "Qwen-Qwen3-8B"))
	if err != nil {
		t.Fatalf("read custom kvcache run dir: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("custom kvcache run files = %d, want 2", len(entries))
	}
	value, err := readJSON(filepath.Join(runsDir, "Qwen-Qwen3-8B", entries[0].Name()))
	if err != nil {
		t.Fatalf("read saved kvcache run: %v", err)
	}
	payload := value.(map[string]any)["payload"].(map[string]any)
	engineFlags := payload["engineFlags"].(map[string]any)
	if !strings.Contains(stringValue(engineFlags["commandSnippet"]), "llama-bench") {
		t.Fatalf("engineFlags = %#v", engineFlags)
	}
}

func TestParseLlamaBenchJSONDepthMetrics(t *testing.T) {
	metrics := parseBenchmarkOutput(`[
  {"n_prompt":512,"n_gen":0,"n_depth":10000,"avg_ts":6425.91},
  {"n_prompt":0,"n_gen":128,"n_depth":10000,"avg_ts":116.71}
]`)
	if metrics["prefillTokens"] != 10000 || metrics["promptTokens"] != 512 || metrics["outputTokens"] != 128 {
		t.Fatalf("token metrics = %#v", metrics)
	}
	if metrics["tokSPrefill"] != 6425.91 || metrics["tokSOut"] != 116.71 {
		t.Fatalf("throughput metrics = %#v", metrics)
	}
}

func TestBenchmarkPrefillTokensReachSubmitPayload(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":           "remote",
			"hf-id":          "Qwen/Qwen3-8B",
			"quantization":   "fp16",
			"hardware":       writeBenchmarkHardwareForTest(t),
			"tok-s-out":      "42",
			"prompt-tokens":  "512",
			"prefill-tokens": "10000",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	submit := toBenchmarkSubmit(payload)
	if submit["promptTokens"] != float64(512) || submit["prefillTokens"] != float64(10000) {
		t.Fatalf("submit token fields = prompt:%#v prefill:%#v", submit["promptTokens"], submit["prefillTokens"])
	}
}

func TestBenchmarkKVCacheTokensOptionReachesSubmitPayload(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":            "remote",
			"hf-id":           "Qwen/Qwen3-8B",
			"quantization":    "fp16",
			"hardware":        writeBenchmarkHardwareForTest(t),
			"tok-s-out":       "42",
			"prompt-tokens":   "512",
			"kv-cache-tokens": "4096",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	submit := toBenchmarkSubmit(payload)
	if submit["promptTokens"] != float64(512) || submit["prefillTokens"] != float64(4096) {
		t.Fatalf("submit token fields = prompt:%#v prefill:%#v", submit["promptTokens"], submit["prefillTokens"])
	}
}

func TestBenchmarkFreshRunDefaultsKVCacheTokensToZero(t *testing.T) {
	payload, err := benchmarkPayloadFromFlags("vllm", cliArgs{
		opts: map[string]string{
			"mode":         "remote",
			"hf-id":        "Qwen/Qwen3-8B",
			"quantization": "fp16",
			"hardware":     writeBenchmarkHardwareForTest(t),
			"tok-s-out":    "42",
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("benchmarkPayloadFromFlags returned error: %v", err)
	}
	if payload["prefillTokens"] != float64(0) || toBenchmarkSubmit(payload)["prefillTokens"] != float64(0) {
		t.Fatalf("fresh run prefillTokens = payload:%#v submit:%#v, want 0", payload["prefillTokens"], toBenchmarkSubmit(payload)["prefillTokens"])
	}
}

func TestKVCacheDryRunBuildsVLLMLatencyCommandsPerLevel(t *testing.T) {
	tmp := t.TempDir()
	out := filepath.Join(tmp, "sweep.json")
	args := cliArgs{
		opts: map[string]string{
			"mode":          "local",
			"hf-id":         "Qwen/Qwen3-8B",
			"levels":        "10000",
			"output-tokens": "64",
			"batch-size":    "1",
			"out":           out,
			"runs-dir":      filepath.Join(tmp, "runs"),
		},
		flags: map[string]bool{"dry-run": true, "quiet": true},
	}
	if err := handleKVCache("run", "vllm", args); err != nil {
		t.Fatalf("handleKVCache returned error: %v", err)
	}
	aggregate, err := readJSON(out)
	if err != nil {
		t.Fatalf("read aggregate: %v", err)
	}
	points := aggregate.(map[string]any)["points"].([]any)
	command := points[0].(map[string]any)["commandSnippet"].(string)
	for _, want := range []string{"vllm bench latency", "--input-len 10000", "--output-len 64", "--batch-size 1", "--max-model-len 10064", "--output-json"} {
		if !strings.Contains(command, want) {
			t.Fatalf("command = %q, missing %q", command, want)
		}
	}
}

func TestParseVLLMLatencyJSONMetrics(t *testing.T) {
	metrics := parseBenchmarkOutput(`{"input_len":10000,"output_len":64,"batch_size":1,"avg_latency":2.0}`)
	if metrics["contextTokens"] != 10000 || metrics["promptTokens"] != 10000 || metrics["outputTokens"] != 64 {
		t.Fatalf("token metrics = %#v", metrics)
	}
	if metrics["latencyMs"] != 2000 || metrics["tokSTotal"] != 5032 || metrics["tokSOut"] != 32 {
		t.Fatalf("derived latency metrics = %#v", metrics)
	}
}

func TestRemoteKVCacheTimedRequestEvidence(t *testing.T) {
	for _, tc := range []struct {
		name, usage, timings, status string
		cached, uncached             float64
	}{
		{"missing counters", `{"prompt_tokens":564,"completion_tokens":2}`, `null`, "unknown", 0, 0},
		{"explicit zero", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}`, `null`, "not_retained", 0, 564},
		{"partial reuse", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":32}}`, `null`, "partial", 32, 532},
		{"entire prompt reused", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":564}}`, `null`, "retained", 564, 0},
		{"native cache counter", `{"prompt_tokens":564,"completion_tokens":2}`, `{"cache_n":32}`, "partial", 32, 532},
		{"native processed counter", `{"prompt_tokens":564,"completion_tokens":2}`, `{"prompt_n":532}`, "partial", 32, 532},
		{"consistent counters", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":32}}`, `{"cache_n":32,"prompt_n":532}`, "partial", 32, 532},
		{"conflicting cache counters", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":32}}`, `{"cache_n":0}`, "unknown", 0, 0},
		{"conflicting processed counter", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":32}}`, `{"prompt_n":564}`, "unknown", 0, 0},
		{"missing total", `{"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":32}}`, `null`, "unknown", 0, 0},
		{"negative cache", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":-1}}`, `null`, "unknown", 0, 0},
		{"cache exceeds prompt", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":565}}`, `null`, "unknown", 0, 0},
		{"fractional cache", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0.5}}`, `null`, "unknown", 0, 0},
		{"text cache", `{"prompt_tokens":564,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":"32"}}`, `null`, "unknown", 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chatRequests := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/slots":
					// Unrelated slot state must not establish reuse by the probe.
					fmt.Fprint(w, `[{"id":0,"n_prompt_tokens_cache":10000}]`)
				case "/v1/chat/completions":
					chatRequests++
					if chatRequests == 1 {
						fmt.Fprint(w, `{"choices":[{"message":{"content":"warm"}}],"usage":{"prompt_tokens":548,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":548}}}`)
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					time.Sleep(2 * time.Millisecond)
					fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
					fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":%s,\"timings\":%s}\n", tc.usage, tc.timings)
					fmt.Fprintln(w, `data: [DONE]`)
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			point, err := measureRemoteKVCachePoint(cliArgs{
				opts:  map[string]string{"base-url": server.URL, "served-model": "served-model", "prompt-tokens": "512"},
				flags: map[string]bool{"quiet": true},
			}, "org/model", 512)
			if err != nil {
				t.Fatal(err)
			}
			cache := point["cacheReuse"].(map[string]any)
			if cache["status"] != tc.status {
				t.Fatalf("cache evidence = %#v, want %s", cache, tc.status)
			}
			if tc.status == "unknown" {
				if _, present := cache["cachedTokens"]; present {
					t.Fatalf("unknown reuse must not publish a cached token count: %#v", cache)
				}
				if _, present := point["tokSPrefill"]; present {
					t.Fatalf("unknown reuse must not publish prefill throughput: %#v", point)
				}
				if _, present := point["warnings"]; !present {
					t.Fatal("unknown reuse must carry a warning")
				}
				return
			}
			if cache["cachedTokens"] != tc.cached || cache["uncachedTokens"] != tc.uncached {
				t.Fatalf("cache counts = %#v, want cached=%v uncached=%v", cache, tc.cached, tc.uncached)
			}
			if tc.uncached == 0 {
				if _, present := point["tokSPrefill"]; present {
					t.Fatalf("fully cached prompt has no measured prefill throughput: %#v", point)
				}
			} else {
				// Recover the work estimate from the rounded public metrics.
				work := numberField(point, "tokSPrefill") * numberField(point, "ttftMs") / 1000
				if math.Abs(work-tc.uncached) > math.Max(1, tc.uncached*0.01) {
					t.Fatalf("prefill estimated %v tokens of work, want %v", work, tc.uncached)
				}
			}
		})
	}
}

func TestBenchmarkAgentFeedbackDistinguishesPlanFromReadyPayload(t *testing.T) {
	plan := benchmarkAgentFeedback(map[string]any{"engineName": "llama.cpp", "benchmarkMode": "local", "dryRun": true}, "plan.json", cliArgs{opts: map[string]string{}, flags: map[string]bool{}}, true, false)
	if plan["status"] != "plan_needs_metrics" {
		t.Fatalf("plan status = %v, want plan_needs_metrics", plan["status"])
	}
	if plan["canApiValidate"] != false || plan["requiresMetrics"] != true {
		t.Fatalf("plan feedback = %#v", plan)
	}
	if plan["nextCommand"] == "" {
		t.Fatalf("plan nextCommand is empty")
	}

	ready := benchmarkAgentFeedback(map[string]any{"engineName": "llama.cpp", "benchmarkMode": "local", "tokSOut": 120.0}, "ready.json", cliArgs{opts: map[string]string{"api-key": "bhk_test"}, flags: map[string]bool{}}, false, false)
	if ready["status"] != "ready_for_api_validation" {
		t.Fatalf("ready status = %v, want ready_for_api_validation", ready["status"])
	}
	if ready["canApiValidate"] != true || ready["submitCommand"] != "lmx speed-test submit ready.json" {
		t.Fatalf("ready feedback = %#v", ready)
	}

	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	unauthenticated := benchmarkAgentFeedback(map[string]any{"engineName": "llama.cpp", "benchmarkMode": "local", "tokSOut": 120.0}, "ready.json", cliArgs{opts: map[string]string{}, flags: map[string]bool{}}, false, false)
	if unauthenticated["authRequired"] != true || unauthenticated["blockedByAuth"] != true || unauthenticated["nextCommand"] != "lmx auth --key bhk_..." {
		t.Fatalf("unauthenticated feedback = %#v", unauthenticated)
	}
	if unauthenticated["validationCommand"] != "lmx speed-test validate-local ready.json" {
		t.Fatalf("validationCommand = %v", unauthenticated["validationCommand"])
	}

	remoteNoHardware := benchmarkAgentFeedback(map[string]any{"engineName": "llama.cpp", "benchmarkMode": "remote", "tokSOut": 120.0}, "remote.json", cliArgs{opts: map[string]string{"api-key": "bhk_test"}, flags: map[string]bool{}}, false, false)
	if remoteNoHardware["status"] != "needs_remote_hardware" || remoteNoHardware["canSubmit"] != false || remoteNoHardware["requiresHardware"] != true {
		t.Fatalf("remoteNoHardware feedback = %#v", remoteNoHardware)
	}
	if remoteNoHardware["submitCommand"] != nil {
		t.Fatalf("remoteNoHardware submitCommand = %v, want nil", remoteNoHardware["submitCommand"])
	}
}

func TestRoundingHandlesNegativeValues(t *testing.T) {
	if got := round1(-1.26); got != -1.3 {
		t.Fatalf("round1(-1.26) = %v, want -1.3", got)
	}
	if got := roundMetric(-1.239); got != -1.24 {
		t.Fatalf("roundMetric(-1.239) = %v, want -1.24", got)
	}
}

func TestParseBenchmarkLayersPrefersEarlierLayers(t *testing.T) {
	metrics := parseBenchmarkLayers(`{"output_token_throughput":50}`, "Output token throughput: 999 tok/s")
	if metrics["tokSOut"] != 50 {
		t.Fatalf("tokSOut = %v, want structured layer value 50", metrics["tokSOut"])
	}
	stderrOnly := parseBenchmarkLayers("", "Output token throughput: 75")
	if stderrOnly["tokSOut"] != 75 {
		t.Fatalf("tokSOut = %v, want stderr fallback 75", stderrOnly["tokSOut"])
	}
}

func TestJSONNumberByAliasesPrefersShallowestMatch(t *testing.T) {
	value := map[string]any{
		"aaa":     map[string]any{"ttft_ms": 5.0},
		"ttft_ms": 2.0,
		"zzz":     map[string]any{"deeper": map[string]any{"ttftMs": 9.0}},
	}
	for i := 0; i < 50; i++ {
		number, ok := jsonNumberByAliases(value, []string{"ttftMs"})
		if !ok || number != 2.0 {
			t.Fatalf("jsonNumberByAliases = %v, %v; want 2.0 shallow match", number, ok)
		}
	}
}

func TestDecodeThroughputPrefersInterTokenWindow(t *testing.T) {
	started := time.Now()
	probe := chatProbe{
		started:      started,
		firstTokenAt: started.Add(100 * time.Millisecond),
		lastTokenAt:  started.Add(1100 * time.Millisecond),
		completedAt:  started.Add(1300 * time.Millisecond),
	}
	value, source, ok := decodeThroughput(probe, 11)
	if !ok || source != "inter_token" || value != 10 {
		t.Fatalf("decodeThroughput = %v %q %v, want 10 inter_token true", value, source, ok)
	}
	value, source, ok = decodeThroughput(probe, 1)
	if !ok || source != "request_window" || value != 0.8 {
		t.Fatalf("single-token fallback = %v %q %v, want 0.8 request_window true", value, source, ok)
	}
}

func TestMeasureOpenAIEndpointAggregatesIterations(t *testing.T) {
	chatCalls := 0
	receivedPrompts := map[string]bool{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request body: %v", err)
		}
		messages := anySlice(body["messages"])
		receivedPrompts[stringValue(asObject(messages[0])["content"])] = true
		chatCalls++
		w.Header().Set("Content-Type", "text/event-stream")
		time.Sleep(2 * time.Millisecond)
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}`)
		fmt.Fprintln(w, `data: [DONE]`)
	}))
	defer server.Close()

	metrics, err := measureOpenAIEndpoint(cliArgs{opts: map[string]string{"base-url": server.URL, "served-model": "served-model", "max-tokens": "16", "warmup": "2", "iterations": "3"}, flags: map[string]bool{"quiet": true}}, "org/model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint returned error: %v", err)
	}
	if chatCalls != 5 {
		t.Fatalf("chatCalls = %d, want 2 warmup + 3 timed", chatCalls)
	}
	if len(receivedPrompts) != chatCalls {
		t.Fatalf("unique prompts = %d, want a distinct leading nonce for all %d requests", len(receivedPrompts), chatCalls)
	}
	for prompt := range receivedPrompts {
		if !strings.HasPrefix(prompt, "[LocalMaxxing cache-bust nonce: ") || !strings.HasSuffix(prompt, defaultRemoteSpeedTestPrompt) {
			t.Fatalf("request prompt does not contain a leading cache-bust nonce followed by the benchmark prompt: %q", prompt)
		}
	}
	samples, ok := metrics["samples"].([]map[string]any)
	if !ok || len(samples) != 3 {
		t.Fatalf("samples = %#v, want 3 entries", metrics["samples"])
	}
	engineFlags := metrics["engineFlags"].(map[string]any)
	if engineFlags["warmup"] != 2 || engineFlags["iterations"] != 3 {
		t.Fatalf("engineFlags = %#v", engineFlags)
	}
	stats, ok := metrics["sampleStats"].(map[string]any)
	if !ok {
		t.Fatalf("sampleStats missing: %#v", metrics)
	}
	tokSOutStats := stats["tokSOut"].(map[string]any)
	if tokSOutStats["count"] != 3 || tokSOutStats["p50"] == nil {
		t.Fatalf("tokSOut stats = %#v", tokSOutStats)
	}
	if metrics["tokSOut"] == nil || metrics["ttftMs"] == nil {
		t.Fatalf("expected median headline metrics, got %#v", metrics)
	}
}

func TestKVCachePromptFillerIsDeterministicAndVaried(t *testing.T) {
	args := cliArgs{opts: map[string]string{}, flags: map[string]bool{}}
	first := kvCachePrompt(args, 500)
	second := kvCachePrompt(args, 500)
	if first != second {
		t.Fatal("filler prompt must be deterministic for KV-cache prefix reuse")
	}
	words := strings.Fields(first)
	if len(words) != 500 {
		t.Fatalf("filler words = %d, want 500", len(words))
	}
	distinct := map[string]bool{}
	for _, word := range words {
		distinct[word] = true
	}
	if len(distinct) < 8 {
		t.Fatalf("filler vocabulary too repetitive: %d distinct words", len(distinct))
	}
	legacy := kvCachePrompt(cliArgs{opts: map[string]string{"filler-token": "context"}, flags: map[string]bool{}}, 3)
	if legacy != "context context context" {
		t.Fatalf("explicit filler token = %q", legacy)
	}
}

func TestCompareBenchmarkRunGroupsComparesByMedian(t *testing.T) {
	records := []benchmarkRunRecord{
		{Path: "a.json", Payload: map[string]any{"quantization": "fp16", "tokSOut": 100.0}},
		{Path: "b.json", Payload: map[string]any{"quantization": "Q4_K_M", "tokSOut": 200.0}},
		{Path: "c.json", Payload: map[string]any{"quantization": "Q4_K_M", "tokSOut": 50.0}},
	}
	result := compareBenchmarkRunGroups(records, cliArgs{opts: map[string]string{"by": "quantization", "baseline": "fp16"}, flags: map[string]bool{}})
	if result["comparisonStat"] != "p50" {
		t.Fatalf("comparisonStat = %v, want p50", result["comparisonStat"])
	}
	found := false
	for _, item := range result["comparisons"].([]any) {
		comparison := item.(map[string]any)
		if comparison["name"] == "Q4_K_M" {
			found = true
			if comparison["value"] != 125.0 || comparison["ratio"] != 1.25 {
				t.Fatalf("Q4_K_M comparison = %#v, want median 125 vs baseline 100", comparison)
			}
		}
	}
	if !found {
		t.Fatal("Q4_K_M group missing from comparisons")
	}
}

func TestKVCachePromptForRemoteUsesExplicitTokenCount(t *testing.T) {
	prompt, count, source, err := kvCachePromptForRemote(cliArgs{opts: map[string]string{"prompt-tokens": "123"}, flags: map[string]bool{}}, "org/model", "main", 123)
	if err != nil {
		t.Fatalf("kvCachePromptForRemote returned error: %v", err)
	}
	if count != 123 || source != "explicit_flag" {
		t.Fatalf("count/source = %d/%q, want 123/explicit_flag", count, source)
	}
	if len(strings.Fields(prompt)) != 123 {
		t.Fatalf("prompt word count = %d, want explicit fallback target words", len(strings.Fields(prompt)))
	}
}

func TestBenchmarkPayloadToMapPreservesTypedFields(t *testing.T) {
	payload := benchmarkPayload{
		EngineName:      "llama.cpp",
		HFID:            "org/model",
		ModelRevision:   "main",
		Quantization:    "Q4_K_M",
		Backend:         "gguf",
		BenchmarkMode:   "local",
		DetectedEngines: []detectedEngine{{Name: "llama.cpp", Installed: true}},
		Hardware:        map[string]any{"gpuName": "RTX 3090"},
		HardwareSource:  "file",
		Extra:           map[string]any{"tokSOut": 123.4},
	}.ToMap()
	if payload["engineName"] != "llama.cpp" || payload["hfId"] != "org/model" || payload["tokSOut"] != 123.4 {
		t.Fatalf("payload map missing typed fields: %#v", payload)
	}
	if payload["backend"] != "gguf" || payload["hardwareSource"] != "file" {
		t.Fatalf("payload map missing optional fields: %#v", payload)
	}
}

func TestRunBenchmarkCommandTimeoutKillsChildProcess(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell syntax is Unix-specific")
	}
	marker := filepath.Join(t.TempDir(), "child-survived")
	_, _, err := runBenchmarkCommand(cliArgs{opts: map[string]string{"command-timeout-seconds": "1"}, flags: map[string]bool{}}, fmt.Sprintf("(sleep 2; touch %s) & wait", shellQuote(marker)))
	if err == nil {
		t.Fatal("runBenchmarkCommand succeeded, want timeout")
	}
	if ce, ok := err.(cliError); !ok || ce.Code != "benchmark_command_timeout" {
		t.Fatalf("error = %#v, want benchmark_command_timeout", err)
	}
	time.Sleep(2200 * time.Millisecond)
	if _, statErr := os.Stat(marker); !os.IsNotExist(statErr) {
		t.Fatalf("child process survived timeout and wrote marker: %v", statErr)
	}
}

func TestEmbeddedTokenCountScriptMatchesHelperSource(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "python", "localmaxxing_helpers", "token_count.py"))
	if err != nil {
		t.Skipf("python helper source unavailable: %v", err)
	}
	if string(data) != tokenCountScript {
		t.Fatal("embedded token_count.py is out of sync with python/localmaxxing_helpers/token_count.py")
	}
}

func requireCliErrorCode(t *testing.T, err error, code string) {
	t.Helper()
	var cli cliError
	if !errors.As(err, &cli) {
		t.Fatalf("error = %v, want cliError %s", err, code)
	}
	if cli.Code != code {
		t.Fatalf("cliError code = %s, want %s", cli.Code, code)
	}
}

func TestAuthManualKeyStatusAndLogoutUseConfig(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")

	if err := runWithArgs(parseArgs([]string{"auth", "--key", "bhk_manual_secret"})); err != nil {
		t.Fatalf("auth --key returned error: %v", err)
	}
	cfg := loadConfig()
	if cfg["apiKey"] != "bhk_manual_secret" {
		t.Fatalf("apiKey = %v, want manual key", cfg["apiKey"])
	}
	if cfg["authProvider"] != "manual" {
		t.Fatalf("authProvider = %v, want manual", cfg["authProvider"])
	}
	savedAt, ok := cfg["authSavedAt"].(string)
	if !ok || savedAt == "" {
		t.Fatalf("authSavedAt = %#v, want non-empty string", cfg["authSavedAt"])
	}
	if _, err := time.Parse(time.RFC3339, savedAt); err != nil {
		t.Fatalf("authSavedAt = %q, want RFC3339: %v", savedAt, err)
	}

	if err := runWithArgs(parseArgs([]string{"auth"})); err != nil {
		t.Fatalf("auth status returned error: %v", err)
	}
	if err := runWithArgs(parseArgs([]string{"auth", "--logout"})); err != nil {
		t.Fatalf("auth --logout returned error: %v", err)
	}
	cfg = loadConfig()
	if len(cfg) != 0 {
		t.Fatalf("config after logout = %#v, want empty map", cfg)
	}
}

func TestAuthAPIKeyPrefersFlagThenEnvThenConfig(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	if err := saveConfig(map[string]any{"apiKey": "bhk_saved"}); err != nil {
		t.Fatalf("saveConfig returned error: %v", err)
	}

	if key := apiKey(cliArgs{opts: map[string]string{"api-key": "bhk_flag"}, flags: map[string]bool{}}); key != "bhk_flag" {
		t.Fatalf("apiKey with flag = %q, want bhk_flag", key)
	}
	t.Setenv("LMX_API_KEY", "bhk_env")
	if key := apiKey(cliArgs{opts: map[string]string{}, flags: map[string]bool{}}); key != "bhk_env" {
		t.Fatalf("apiKey with env = %q, want bhk_env", key)
	}
	t.Setenv("LMX_API_KEY", "")
	if key := apiKey(cliArgs{opts: map[string]string{}, flags: map[string]bool{}}); key != "bhk_saved" {
		t.Fatalf("apiKey with config = %q, want bhk_saved", key)
	}
}

func TestSaveConfigRestrictsFilePermissions(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	if err := saveConfig(map[string]any{"apiKey": "bhk_dummy"}); err != nil {
		t.Fatalf("saveConfig returned error: %v", err)
	}
	info, err := os.Stat(configFile())
	if err != nil {
		t.Fatalf("stat config: %v", err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Fatalf("config mode = %o, want 600", got)
	}
}

func TestAuthLoginDeviceFlowSavesIssuedKey(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	tokenCalls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/auth/device/code":
			if r.Method != http.MethodPost {
				t.Fatalf("code method = %s, want POST", r.Method)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deviceCode":      "device-secret",
				"userCode":        "LMXR-7K42",
				"verificationUri": serverURL(r) + "/auth/device",
			})
		case "/api/auth/device/token":
			if r.Method != http.MethodPost {
				t.Fatalf("token method = %s, want POST", r.Method)
			}
			var body map[string]string
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode token request: %v", err)
			}
			if body["deviceCode"] != "device-secret" {
				t.Fatalf("deviceCode = %q, want device-secret", body["deviceCode"])
			}
			tokenCalls++
			if tokenCalls == 1 {
				_ = json.NewEncoder(w).Encode(map[string]any{"error": "authorization_pending"})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"key": "bhk_device_key"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts: map[string]string{
			"api-url":      server.URL,
			"auth-timeout": "2s",
		},
		flags: map[string]bool{"no-browser": true, "quiet": true},
	})
	if err != nil {
		t.Fatalf("auth login returned error: %v", err)
	}
	cfg := loadConfig()
	if cfg["apiKey"] != "bhk_device_key" || cfg["authProvider"] != "device" {
		t.Fatalf("config = %#v, want saved device key", cfg)
	}
	if tokenCalls != 2 {
		t.Fatalf("token calls = %d, want pending then success", tokenCalls)
	}
}

func TestAuthLoginDeviceFlowReportsServerErrors(t *testing.T) {
	validDeviceCode := map[string]any{
		"deviceCode":      "device-secret",
		"userCode":        "LMXR-7K42",
		"verificationUri": "http://example.test/auth/device",
	}
	tests := []struct {
		name       string
		deviceBody map[string]any
		tokenBody  map[string]any
		wantCode   string
	}{
		{
			name:       "missing_device_fields",
			deviceBody: map[string]any{"deviceCode": "device-secret"},
			wantCode:   "auth_device_code_invalid",
		},
		{
			name:       "expired_token",
			deviceBody: validDeviceCode,
			tokenBody:  map[string]any{"error": "expired_token"},
			wantCode:   "auth_device_expired",
		},
		{
			name:       "access_denied",
			deviceBody: validDeviceCode,
			tokenBody:  map[string]any{"error": "access_denied"},
			wantCode:   "auth_device_error",
		},
		{
			name:       "missing_key",
			deviceBody: validDeviceCode,
			tokenBody:  map[string]any{},
			wantCode:   "auth_device_token_invalid",
		},
		{
			name:       "key_limit_exceeded",
			deviceBody: validDeviceCode,
			tokenBody:  map[string]any{"error": "key_limit_exceeded"},
			wantCode:   "auth_key_limit",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("LMX_API_KEY", "")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/auth/device/code":
					if r.Method != http.MethodPost {
						t.Fatalf("code method = %s, want POST", r.Method)
					}
					_ = json.NewEncoder(w).Encode(tt.deviceBody)
				case "/api/auth/device/token":
					if r.Method != http.MethodPost {
						t.Fatalf("token method = %s, want POST", r.Method)
					}
					_ = json.NewEncoder(w).Encode(tt.tokenBody)
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()

			err := runWithArgs(cliArgs{
				positional: []string{"auth", "login"},
				opts: map[string]string{
					"api-url":      server.URL,
					"auth-timeout": "2s",
				},
				flags: map[string]bool{"no-browser": true, "quiet": true},
			})
			requireCliErrorCode(t, err, tt.wantCode)
		})
	}
}

func TestAuthLoginMapsKeyLimitHTTPError(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/auth/device/code":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deviceCode":      "device-secret",
				"userCode":        "LMXR-7K42",
				"verificationUri": "http://example.test/auth/device",
			})
		case "/api/auth/device/token":
			w.WriteHeader(http.StatusUnprocessableEntity)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "key_limit_exceeded"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts:       map[string]string{"api-url": server.URL, "auth-timeout": "2s"},
		flags:      map[string]bool{"no-browser": true, "quiet": true},
	})
	requireCliErrorCode(t, err, "auth_key_limit")
}

func TestAuthLoginHandlesSlowDownAccessDeniedAndMergesConfig(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LMX_API_KEY", "")
	if err := saveConfig(map[string]any{"customSetting": "keep-me"}); err != nil {
		t.Fatalf("seed config: %v", err)
	}

	var calls int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/auth/device/code":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deviceCode":              "device-secret",
				"userCode":                "LMXR-7K42",
				"verificationUri":         "http://example.test/auth/device",
				"verificationUriComplete": "http://example.test/auth/device?code=LMXR-7K42",
			})
		case "/api/auth/device/token":
			calls++
			if calls == 1 {
				w.WriteHeader(http.StatusTooManyRequests)
				_ = json.NewEncoder(w).Encode(map[string]any{"error": "slow_down"})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"key": "bhk_0123456789abcdef0123456789abcdef01234567"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	if err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts:       map[string]string{"api-url": server.URL, "auth-poll-interval": "1s", "auth-timeout": "10s"},
		flags:      map[string]bool{"no-browser": true, "quiet": true},
	}); err != nil {
		t.Fatalf("auth login after slow_down failed: %v", err)
	}
	cfg := loadConfig()
	if cfg["customSetting"] != "keep-me" {
		t.Fatalf("expected existing config key to be preserved, got %#v", cfg)
	}
	if cfg["apiKey"] != "bhk_0123456789abcdef0123456789abcdef01234567" {
		t.Fatalf("unexpected apiKey: %#v", cfg["apiKey"])
	}

	deniedServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/auth/device/code":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deviceCode":      "device-denied",
				"userCode":        "LMXR-9999",
				"verificationUri": "http://example.test/auth/device",
			})
		case "/api/auth/device/token":
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "access_denied"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer deniedServer.Close()

	err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts:       map[string]string{"api-url": deniedServer.URL, "auth-timeout": "2s"},
		flags:      map[string]bool{"no-browser": true, "quiet": true},
	})
	requireCliErrorCode(t, err, "auth_device_error")
}

func TestAuthLoginStartAndPollScopedKey(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LMX_API_KEY", "")

	var gotScope, gotName, gotDeviceCode string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/auth/device/code":
			var body map[string]string
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotScope = body["scope"]
			gotName = body["name"]
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deviceCode":              "dev_two_step",
				"userCode":                "ABCD-2345",
				"scope":                   "RENT_HOST",
				"name":                    "P150 Host",
				"verificationUri":         "http://example.test/auth/device",
				"verificationUriComplete": "http://example.test/auth/device?code=ABCD-2345",
			})
		case "/api/auth/device/token":
			var body map[string]string
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotDeviceCode = body["deviceCode"]
			_ = json.NewEncoder(w).Encode(map[string]any{
				"key":   "bhk_abcdef0123456789abcdef0123456789abcdef01",
				"scope": "RENT_HOST",
				"name":  "P150 Host",
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	// Step 1: --start returns immediately without polling.
	if err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts:       map[string]string{"api-url": server.URL, "scope": "rent_host", "name": "P150 Host"},
		flags:      map[string]bool{"start": true, "json": true},
	}); err != nil {
		t.Fatalf("auth login --start failed: %v", err)
	}
	if gotScope != "rent_host" || gotName != "P150 Host" {
		t.Fatalf("unexpected start payload: scope=%q name=%q", gotScope, gotName)
	}
	if gotDeviceCode != "" {
		t.Fatalf("--start should not poll /token, got deviceCode=%q", gotDeviceCode)
	}

	// Step 2: --poll exchanges the deviceCode and saves the key + scope.
	if err := runWithArgs(cliArgs{
		positional: []string{"auth", "login"},
		opts:       map[string]string{"api-url": server.URL, "poll": "dev_two_step", "auth-timeout": "2s"},
		flags:      map[string]bool{"json": true},
	}); err != nil {
		t.Fatalf("auth login --poll failed: %v", err)
	}
	if gotDeviceCode != "dev_two_step" {
		t.Fatalf("polled deviceCode = %q, want dev_two_step", gotDeviceCode)
	}
	cfg := loadConfig()
	if cfg["apiKey"] != "bhk_abcdef0123456789abcdef0123456789abcdef01" || cfg["apiKeyScope"] != "RENT_HOST" {
		t.Fatalf("unexpected saved config: %#v", cfg)
	}
}

func TestAuthKeyManagementCommandsUseExistingAPIKey(t *testing.T) {
	t.Setenv("LMX_API_KEY", "bhk_test")
	seen := map[string]bool{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer bhk_test" {
			t.Fatalf("Authorization = %q, want bearer key", r.Header.Get("Authorization"))
		}
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/api/keys":
			seen["list"] = true
			_ = json.NewEncoder(w).Encode(map[string]any{"keys": []any{map[string]any{"id": "key_1"}}})
		case r.Method == http.MethodPost && r.URL.Path == "/api/keys":
			seen["create"] = true
			var body map[string]string
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode create request: %v", err)
			}
			if body["name"] != "my key" {
				t.Fatalf("created key name = %q, want my key", body["name"])
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "key_2", "key": "bhk_created"})
		case r.Method == http.MethodDelete && r.URL.Path == "/api/keys/key_2":
			seen["revoke"] = true
			_ = json.NewEncoder(w).Encode(map[string]any{"revoked": true})
		case r.Method == http.MethodGet && r.URL.Path == "/api/user":
			seen["whoami"] = true
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "user_1"})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	for _, argv := range [][]string{
		{"auth", "keys", "list"},
		{"auth", "keys", "create", "--name", "my key"},
		{"auth", "keys", "revoke", "key_2"},
		{"auth", "whoami"},
	} {
		args := parseArgs(argv)
		args.opts["api-url"] = server.URL
		args.flags["quiet"] = true
		if err := runWithArgs(args); err != nil {
			t.Fatalf("run %v returned error: %v", argv, err)
		}
	}
	for _, name := range []string{"list", "create", "revoke", "whoami"} {
		if !seen[name] {
			t.Fatalf("did not observe %s request", name)
		}
	}
}

func TestAuthKeyManagementValidatesInputsAndMissingAuth(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")

	for _, tc := range []struct {
		name string
		args cliArgs
	}{
		{name: "keys_list", args: parseArgs([]string{"auth", "keys", "list"})},
		{name: "whoami", args: parseArgs([]string{"auth", "whoami"})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requireCliErrorCode(t, runWithArgs(tc.args), "missing_api_key")
		})
	}

	t.Setenv("LMX_API_KEY", "bhk_test")
	for _, tc := range []struct {
		name     string
		args     cliArgs
		wantCode string
	}{
		{name: "keys_create_missing_name", args: parseArgs([]string{"auth", "keys", "create"}), wantCode: "missing_name"},
		{name: "keys_revoke_missing_id", args: parseArgs([]string{"auth", "keys", "revoke"}), wantCode: "missing_key_id"},
		{name: "keys_rotate_unknown", args: parseArgs([]string{"auth", "keys", "rotate"}), wantCode: "unknown_auth_keys_command"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requireCliErrorCode(t, runWithArgs(tc.args), tc.wantCode)
		})
	}
}

func serverURL(r *http.Request) string {
	return "http://" + r.Host
}

func TestCommandHelpFocusesSubcommand(t *testing.T) {
	text, ok := commandHelp(parseArgs([]string{"endpoint", "discover", "--help"}))
	if !ok {
		t.Fatal("commandHelp did not find endpoint discover")
	}
	if !strings.Contains(text, "lmx endpoint discover") {
		t.Fatalf("focused help missing endpoint discover: %s", text)
	}
	if strings.Contains(text, "lmx eval suite") {
		t.Fatalf("focused help included eval suite: %s", text)
	}
	if !strings.Contains(text, "Run `lmx help --all`") {
		t.Fatalf("focused help missing see-also: %s", text)
	}
}

func TestBenchmarkAgentFeedbackSplitsStatus(t *testing.T) {
	payload := map[string]any{"benchmarkMode": "remote", "tokSOut": 12.0}
	fb := benchmarkAgentFeedback(payload, "out.json", parseArgs(nil), false, false)
	if fb["benchmarkStatus"] != "completed" {
		t.Fatalf("benchmarkStatus = %v, want completed", fb["benchmarkStatus"])
	}
	if fb["submissionStatus"] != "needs_remote_hardware" {
		t.Fatalf("submissionStatus = %v, want needs_remote_hardware", fb["submissionStatus"])
	}
	if fb["attachHardwareCommand"] != "lmx speed-test add-hardware out.json --hardware hardware.json" {
		t.Fatalf("attachHardwareCommand = %v", fb["attachHardwareCommand"])
	}
	if fb["status"] != "needs_remote_hardware" {
		t.Fatalf("legacy status = %v, want needs_remote_hardware", fb["status"])
	}
}

func TestAddHardwareToRun(t *testing.T) {
	dir := t.TempDir()
	runPath := filepath.Join(dir, "run.json")
	hwPath := filepath.Join(dir, "hardware.json")
	if err := writeJSON(runPath, map[string]any{"benchmarkMode": "remote", "hfId": "x/y", "tokSOut": 12}); err != nil {
		t.Fatalf("write run: %v", err)
	}
	if err := writeJSON(hwPath, map[string]any{"hwClass": "DISCRETE_GPU", "gpuName": "RTX 3090", "vramGb": 24}); err != nil {
		t.Fatalf("write hardware: %v", err)
	}
	if err := addHardwareToRun(runPath, parseArgs([]string{"--hardware", hwPath})); err != nil {
		t.Fatalf("addHardwareToRun returned error: %v", err)
	}
	value, err := readJSON(runPath)
	if err != nil {
		t.Fatalf("read updated run: %v", err)
	}
	payload := asObject(value)
	if payload == nil || asObject(payload["hardware"]) == nil {
		t.Fatalf("updated payload missing hardware: %#v", value)
	}
	feedback := asObject(payload["agentFeedback"])
	if feedback == nil || feedback["benchmarkStatus"] != "completed" {
		t.Fatalf("feedback = %#v, want completed", feedback)
	}
}

func TestBenchmarkFixupReport(t *testing.T) {
	payload := map[string]any{
		"benchmarkMode": "remote",
		"quantization":  "Q8_0",
		"quantizationResolution": map[string]any{
			"status":  "mismatch",
			"trusted": "Q4_K_M",
		},
	}
	report := benchmarkFixupReport(payload, "run.json", parseArgs(nil))
	issues, ok := report["issues"].([]map[string]any)
	if !ok {
		t.Fatalf("issues = %#v", report["issues"])
	}
	codes := map[string]bool{}
	for _, issue := range issues {
		codes[stringValue(issue["code"])] = true
	}
	if !codes["missing_remote_hardware"] || !codes["quantization_mismatch"] {
		t.Fatalf("issue codes = %#v", codes)
	}
}

func TestHardwareTemplateFromArgs(t *testing.T) {
	hw, err := hardwareTemplateFromArgs(parseArgs([]string{"--gpu-name", "RTX 3090", "--gpu-count", "2", "--vram-gb", "24", "--ram-gb", "96", "--os", "Linux"}))
	if err != nil {
		t.Fatalf("hardwareTemplateFromArgs returned error: %v", err)
	}
	if hw["gpuName"] != "RTX 3090" || hw["gpuCount"] != 2 || hw["vramGb"] != 24.0 || hw["ramGb"] != 96.0 || hw["hwClass"] != "DISCRETE_GPU" || hw["os"] != "Linux" {
		t.Fatalf("hardware template = %#v", hw)
	}
}

func TestDiscoverServerMetadata(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/props" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"model_path":"/m/gemma-Q4_K_M.gguf"}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	meta := discoverServerMetadata(srv.URL, "", map[string]any{"quantization": "Q4_K_M"})
	if meta["modelPath"] != "/m/gemma-Q4_K_M.gguf" {
		t.Fatalf("modelPath = %v", meta["modelPath"])
	}
	if meta["quantization"] != "Q4_K_M" {
		t.Fatalf("quantization = %v", meta["quantization"])
	}
}

func TestSetupToHardwareMapsGpuFields(t *testing.T) {
	single := setupToHardware(map[string]any{
		"hwClass":  "DISCRETE_GPU",
		"gpuName":  "RTX 3090",
		"gpuCount": 1.0,
		"vramGb":   24.0,
	})
	if single["hwClass"] != "DISCRETE_GPU" || single["gpuName"] != "RTX 3090" || single["gpuCount"] != 1.0 || single["vramGb"] != 24.0 {
		t.Fatalf("single GPU hardware = %#v", single)
	}
	if _, ok := single["gpus"]; ok {
		t.Fatalf("single GPU hardware should not include gpus array: %#v", single)
	}

	multi := setupToHardware(map[string]any{
		"hwClass": "DISCRETE_GPU",
		"gpus": []any{
			map[string]any{"name": "RTX 3090", "count": 1.0, "vramGb": 24.0},
			map[string]any{"name": "RTX 3080", "count": 2.0, "vramGb": 10.0},
			map[string]any{"name": ""},
		},
	})
	gpus, ok := multi["gpus"].([]any)
	if !ok || len(gpus) != 2 {
		t.Fatalf("expected 2 mapped gpus, got %#v", multi["gpus"])
	}
	first := gpus[0].(map[string]any)
	if first["gpuName"] != "RTX 3090" || first["count"] != 1.0 || first["vramGb"] != 24.0 {
		t.Fatalf("first gpu = %#v", first)
	}
	if _, ok := multi["gpuName"]; ok {
		t.Fatalf("multi GPU hardware should not include gpuName: %#v", multi)
	}
}

func TestSetupToHardwareUnifiedAndCPU(t *testing.T) {
	unified := setupToHardware(map[string]any{
		"hwClass":         "UNIFIED",
		"chipVendor":      "Apple",
		"chipFamily":      "M4",
		"chipVariant":     "M4 Pro",
		"unifiedMemoryGb": 48.0,
		"gpuName":         "ignored",
	})
	if unified["chipVariant"] != "M4 Pro" || unified["unifiedMemoryGb"] != 48.0 {
		t.Fatalf("unified hardware = %#v", unified)
	}
	if _, ok := unified["gpuName"]; ok {
		t.Fatalf("unified hardware should not carry gpuName: %#v", unified)
	}

	cpu := setupToHardware(map[string]any{"hwClass": "CPU_ONLY", "cpu": "Ryzen 9", "ramGb": 128.0})
	if cpu["cpu"] != "Ryzen 9" || cpu["ramGb"] != 128.0 {
		t.Fatalf("cpu hardware = %#v", cpu)
	}
}

func TestSelectSetupResolution(t *testing.T) {
	setups := []map[string]any{
		{"id": "a", "name": "default rig", "isDefault": true},
		{"id": "b", "name": "2x RTX 3090", "isDefault": false},
	}
	if got, err := selectSetup(setups, parseArgs([]string{"--id", "b"})); err != nil || stringValue(got["id"]) != "b" {
		t.Fatalf("by id = %#v, err %v", got, err)
	}
	if got, err := selectSetup(setups, parseArgs([]string{"--name", "2X rtx 3090"})); err != nil || stringValue(got["id"]) != "b" {
		t.Fatalf("by name = %#v, err %v", got, err)
	}
	if got, err := selectSetup(setups, parseArgs(nil)); err != nil || stringValue(got["id"]) != "a" {
		t.Fatalf("default = %#v, err %v", got, err)
	}
	if _, err := selectSetup(setups, parseArgs([]string{"--name", "missing"})); err == nil {
		t.Fatalf("expected error for missing name")
	}
	twoNoDefault := []map[string]any{{"id": "a", "name": "x"}, {"id": "b", "name": "y"}}
	if _, err := selectSetup(twoNoDefault, parseArgs(nil)); err == nil {
		t.Fatalf("expected ambiguous error")
	}
	single := []map[string]any{{"id": "only", "name": "z"}}
	if got, err := selectSetup(single, parseArgs(nil)); err != nil || stringValue(got["id"]) != "only" {
		t.Fatalf("single fallback = %#v, err %v", got, err)
	}
}

func TestHandleSetupsPullWritesHardware(t *testing.T) {
	t.Setenv("LMX_API_KEY", "bhk_test")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer bhk_test" {
			t.Fatalf("Authorization = %q, want bearer key", r.Header.Get("Authorization"))
		}
		if r.Method != http.MethodGet || r.URL.Path != "/api/setups" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]any{
			map[string]any{"id": "a", "name": "test rig", "isDefault": true, "hwClass": "DISCRETE_GPU", "gpuName": "RTX 3090", "gpuCount": 1, "vramGb": 24, "engineName": "llama.cpp", "quantization": "Q4_K_M"},
		})
	}))
	defer server.Close()

	out := filepath.Join(t.TempDir(), "hardware.json")
	args := parseArgs([]string{"setups", "pull", "--name", "test rig", "--out", out})
	args.opts["api-url"] = server.URL
	if err := runWithArgs(args); err != nil {
		t.Fatalf("setups pull returned error: %v", err)
	}
	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatalf("read out: %v", err)
	}
	var hw map[string]any
	if err := json.Unmarshal(data, &hw); err != nil {
		t.Fatalf("unmarshal hardware: %v", err)
	}
	if hw["hwClass"] != "DISCRETE_GPU" || hw["gpuName"] != "RTX 3090" || hw["gpuCount"] != 1.0 || hw["vramGb"] != 24.0 {
		t.Fatalf("written hardware = %#v", hw)
	}
	if _, ok := hw["engineName"]; ok {
		t.Fatalf("hardware.json should not include engine fields: %#v", hw)
	}
}

func TestHandleSetupsRequiresAPIKey(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	requireCliErrorCode(t, runWithArgs(parseArgs([]string{"setups", "list"})), "missing_api_key")
}

func TestQuantizationFromFilenameDetectsVendorFP(t *testing.T) {
	cases := map[string]string{
		"Qwen3-8B-NVFP4":                             "NVFP4",
		"Qwen3-30B-A3B-NVFP4":                        "NVFP4",
		"model-nvfp4.safetensors":                    "NVFP4",
		"gpt-oss-20b-MXFP4.gguf":                     "MXFP4",
		"DeepSeek-R1-MXFP8":                          "MXFP8",
		"Llama-3-70B-FP8":                            "FP8",
		"model-Q4_K_M.gguf":                          "Q4_K_M",
		"Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf": "FROST3.5",
		"Qwen4-35B-A3B-FROST4.gguf":                  "FROST4",
		"plain-model":                                "",
	}
	for in, want := range cases {
		if got := quantizationFromFilename(in); got != want {
			t.Errorf("quantizationFromFilename(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestModelNameFromGGUFFilenameStripsVendorFPQuant(t *testing.T) {
	cases := map[string]string{
		"gpt-oss-20b-MXFP4.gguf":      "gpt-oss-20b",
		"Qwen3-8B-NVFP4.gguf":         "Qwen3-8B",
		"Meta-Llama-3-8B-Q4_K_M.gguf": "Meta-Llama-3-8B",
	}
	for in, want := range cases {
		if got := modelNameFromGGUFFilename(in); got != want {
			t.Errorf("modelNameFromGGUFFilename(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestApplyBenchmarkDFlash2MetadataFromExplicitOptions(t *testing.T) {
	args := parseArgs([]string{
		"speed-test", "run", "sglang",
		"--spec-method", "dflash2",
		"--spec-draft-model", "z-lab/Qwen3.8-27B-DFlash2",
		"--spec-num-tokens", "8",
		"--spec-draft-tp", "2",
		"--spec-draft-window-size", "16",
	})
	metrics := map[string]any{}
	if err := applyBenchmarkSpeculativeMetadata(metrics, args); err != nil {
		t.Fatal(err)
	}
	flags := asObject(metrics["engineFlags"])
	if flags["specDecoding"] != true || flags["specMethod"] != "DFlash2" {
		t.Fatalf("spec metadata = %#v, want enabled DFlash2", flags)
	}
	if flags["specDraftModel"] != "z-lab/Qwen3.8-27B-DFlash2" ||
		flags["specNumTokens"] != 8 || flags["specDraftTp"] != 2 || flags["specDraftWindowSize"] != 16 {
		t.Fatalf("spec metadata = %#v, want explicit DFlash2 fields", flags)
	}
}

func TestApplyBenchmarkSpeculativeMetadataParsesEngineCommands(t *testing.T) {
	tests := []struct {
		name    string
		command string
		model   string
		method  string
		tokens  int
		window  int
	}{
		{
			name:    "llama.cpp",
			command: "llama-server -m target.gguf -md draft.gguf --spec-type draft-dflash --spec-draft-n-max 7",
			model:   "draft.gguf",
			method:  "DFlash",
			tokens:  7,
		},
		{
			name:    "vllm DFlash2 model inference",
			command: `vllm serve target --speculative-config '{"method":"dflash","model":"syvai/Qwen3.8-27B-DFlash2-W4A16","num_speculative_tokens":6}'`,
			model:   "syvai/Qwen3.8-27B-DFlash2-W4A16",
			method:  "DFlash2",
			tokens:  6,
		},
		{
			name:    "sglang",
			command: "python -m sglang.launch_server --speculative-algorithm DFLASH --speculative-draft-model-path z-lab/draft --speculative-dflash-block-size 8 --speculative-dflash-draft-window-size 16",
			model:   "z-lab/draft",
			method:  "DFlash",
			tokens:  8,
			window:  16,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metrics := map[string]any{"engineFlags": map[string]any{"commandSnippet": test.command}}
			if err := applyBenchmarkSpeculativeMetadata(metrics, parseArgs(nil)); err != nil {
				t.Fatal(err)
			}
			flags := asObject(metrics["engineFlags"])
			if flags["specMethod"] != test.method || flags["specDraftModel"] != test.model || flags["specNumTokens"] != test.tokens {
				t.Fatalf("parsed flags = %#v", flags)
			}
			if test.window > 0 && flags["specDraftWindowSize"] != test.window {
				t.Fatalf("parsed window = %v, want %d", flags["specDraftWindowSize"], test.window)
			}
		})
	}
}

func TestDFlash2FieldsSurviveSubmissionRemapAndRerun(t *testing.T) {
	engineFlags := map[string]any{
		"commandSnippet":      "# remote DFlash2 server",
		"specDecoding":        true,
		"specMethod":          "DFlash2",
		"specDraftModel":      "syvai/Qwen3.8-27B-DFlash2-W4A16",
		"specNumTokens":       float64(8),
		"specDraftWindowSize": float64(16),
	}
	remapped := remapEngineFlags(engineFlags, map[string]any{"engineName": "sglang"})
	if remapped["specDraftWindowSize"] != float64(16) {
		t.Fatalf("remapped flags = %#v", remapped)
	}
	args := benchmarkArgsFromPayload(map[string]any{
		"benchmarkMode": "remote",
		"hfId":          "target/model",
		"quantization":  "fp16",
		"engineFlags":   engineFlags,
	}, cliArgs{opts: map[string]string{}, flags: map[string]bool{}})
	if opt(args, "spec-method") != "DFlash2" || opt(args, "spec-draft-model") != "syvai/Qwen3.8-27B-DFlash2-W4A16" ||
		opt(args, "spec-num-tokens") != "8" || opt(args, "spec-draft-window-size") != "16" ||
		!hasFlag(args, "spec-decoding") {
		t.Fatalf("rerun args = %#v", args)
	}
}

func TestTimedChatCompletionBatchCancelsSiblingsOnError(t *testing.T) {
	siblingEntered := make(chan struct{})
	siblingCancelled := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		msgs, _ := body["messages"].([]any)
		msg, _ := msgs[0].(map[string]any)
		if msg["content"] == "fail" {
			<-siblingEntered
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		close(siblingEntered)
		select {
		case <-r.Context().Done():
			siblingCancelled <- struct{}{}
		case <-time.After(5 * time.Second):
		}
	}))
	defer srv.Close()

	bodies := []map[string]any{
		{"model": "m", "messages": []any{map[string]any{"role": "user", "content": "fail"}}, "stream": true},
		{"model": "m", "messages": []any{map[string]any{"role": "user", "content": "slow"}}, "stream": true},
	}
	start := time.Now()
	_, err := timedChatCompletionBatch(cliArgs{opts: map[string]string{}, flags: map[string]bool{}}, srv.URL, bodies, 5*time.Second, "endpoint_benchmark_failed")
	if err == nil {
		t.Fatal("expected error from failing batch request")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("batch took %s after first error, want sibling cancelled promptly", elapsed)
	}
	select {
	case <-siblingCancelled:
	case <-time.After(time.Second):
		t.Fatal("sibling request context was not cancelled")
	}
}

func TestMeasureOpenAIEndpointPrefersEngineTimingsPrefill(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model"}]}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			flusher := w.(http.Flusher)
			time.Sleep(50 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"))
			flusher.Flush()
			time.Sleep(20 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":16},\"timings\":{\"prompt_per_second\":4321.5}}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			flusher.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	args := cliArgs{
		opts:  map[string]string{"base-url": srv.URL, "warmup": "0", "iterations": "1"},
		flags: map[string]bool{},
	}
	metrics, err := measureOpenAIEndpoint(args, "org/test-model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint: %v", err)
	}
	if metrics["tokSPrefillSource"] != "engine_timings" {
		t.Fatalf("tokSPrefillSource = %v, want engine_timings", metrics["tokSPrefillSource"])
	}
	if metrics["tokSPrefill"] != 4321.5 {
		t.Fatalf("tokSPrefill = %v, want 4321.5", metrics["tokSPrefill"])
	}
}

func TestMeasureOllamaEndpointCacheBustsEachRequest(t *testing.T) {
	var mu sync.Mutex
	var prompts []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		prompts = append(prompts, stringValue(body["prompt"]))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"response":"hello","prompt_eval_count":32,"eval_count":16,"prompt_eval_duration":100000000,"eval_duration":200000000,"total_duration":300000000}`))
	}))
	defer srv.Close()

	args := cliArgs{
		opts:  map[string]string{"base-url": srv.URL, "served-model": "llama3", "warmup": "1", "iterations": "2"},
		flags: map[string]bool{},
	}
	metrics, err := measureOllamaEndpoint(args, "org/llama3")
	if err != nil {
		t.Fatalf("measureOllamaEndpoint: %v", err)
	}
	if len(prompts) != 3 {
		t.Fatalf("saw %d prompts, want 3 (1 warmup + 2 iterations)", len(prompts))
	}
	seen := map[string]bool{}
	for _, p := range prompts {
		if !strings.HasPrefix(p, "[LocalMaxxing cache-bust nonce: ") {
			t.Fatalf("prompt missing cache-bust nonce: %q", p)
		}
		if seen[p] {
			t.Fatalf("duplicate prompt across requests: %q", p)
		}
		seen[p] = true
	}
	flags := asObject(metrics["engineFlags"])
	if flags["prefixCacheBust"] != "leading_nonce_per_request" {
		t.Fatalf("prefixCacheBust = %v, want leading_nonce_per_request", flags["prefixCacheBust"])
	}
}

func TestMeasureOpenAIEndpointSpectrumDeduplicatesDiscoveryAndSetsPromptSource(t *testing.T) {
	var mu sync.Mutex
	var modelsHits, propsHits, chatHits int
	var maxTokensSeen []float64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		switch r.URL.Path {
		case "/v1/models":
			modelsHits++
		case "/props":
			propsHits++
		case "/v1/chat/completions":
			chatHits++
		}
		mu.Unlock()
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model","max_model_len":8192}]}`))
		case "/props":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"default_generation_settings":{"n_ctx":8192}}`))
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mt := numberField(body, "max_tokens")
			mu.Lock()
			maxTokensSeen = append(maxTokensSeen, mt)
			isPrefill := mt == 128
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n"))
			if isPrefill {
				_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}],\"usage\":{\"prompt_tokens\":4000,\"completion_tokens\":128},\"timings\":{\"predicted_per_second\":75.0,\"prompt_per_second\":4321.5}}\n\n"))
			} else {
				_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":256},\"timings\":{\"predicted_per_second\":80.0,\"prompt_per_second\":1000.0}}\n\n"))
			}
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	args := cliArgs{
		opts: map[string]string{
			"base-url":         srv.URL,
			"canonical-prompt": "all",
			"warmup":           "0",
			"iterations":       "1",
			"quantization":     "Q4_0",
		},
		flags: map[string]bool{},
	}
	metrics, err := measureOpenAIEndpoint(args, "org/test-model")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint spectrum: %v", err)
	}
	if modelsHits != 1 {
		t.Fatalf("/v1/models hits = %d, want 1 (deduplicated across 6 categories)", modelsHits)
	}
	if propsHits != 1 {
		t.Fatalf("/props hits = %d, want 1 (deduplicated across 6 categories)", propsHits)
	}
	if chatHits != 6 {
		t.Fatalf("/v1/chat/completions hits = %d, want 6 (5 decode + 4k prefill)", chatHits)
	}
	flags := asObject(metrics["engineFlags"])
	if flags["canonicalPromptId"] != "spectrum" {
		t.Fatalf("canonicalPromptId = %v, want spectrum", flags["canonicalPromptId"])
	}
	if flags["promptSource"] != "canonical:spectrum" {
		t.Fatalf("promptSource = %v, want canonical:spectrum", flags["promptSource"])
	}
	spectrum, ok := metrics["promptSpectrum"].([]any)
	if !ok || len(spectrum) != 6 {
		t.Fatalf("promptSpectrum len = %d, want 6", len(spectrum))
	}
	if flags["maxTokens"] != 1024 {
		t.Fatalf("spectrum default maxTokens = %v, want 1024", flags["maxTokens"])
	}
	if len(maxTokensSeen) != 6 || maxTokensSeen[5] != 128 {
		t.Fatalf("prefill-v1 should default to max_tokens=128, saw %v", maxTokensSeen)
	}
	if metrics["tokSPrefill"] != 4321.5 {
		t.Fatalf("headline tokSPrefill = %v, want 4321.5 from 4k prefill-v1 prompt", metrics["tokSPrefill"])
	}
	if metrics["tokSPrefillSource"] != "canonical_prefill_4k" {
		t.Fatalf("tokSPrefillSource = %v, want canonical_prefill_4k", metrics["tokSPrefillSource"])
	}
}

func TestMeasureOpenAIEndpointThinkingModelDefaultsAndToggle(t *testing.T) {
	var mu sync.Mutex
	var lastReq map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen3-think","max_model_len":8192}]}`))
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			lastReq = body
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking step 1... \"}}]}\n\n"))
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"cluster_id\\\":\\\"lab-1\\\"}\"}}],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":420}}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	// 1. Canonical prompt defaults to max_tokens=1024 and captures reasoning_content + content.
	args := cliArgs{
		opts:  map[string]string{"base-url": srv.URL, "canonical-prompt": "json", "warmup": "0", "iterations": "1", "quantization": "Q4_0"},
		flags: map[string]bool{},
	}
	metrics, err := measureOpenAIEndpoint(args, "org/qwen3-think")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint canonical: %v", err)
	}
	if numberField(lastReq, "max_tokens") != 1024 {
		t.Fatalf("request max_tokens = %v, want 1024", lastReq["max_tokens"])
	}
	if _, hasKwargs := lastReq["chat_template_kwargs"]; hasKwargs {
		t.Fatalf("unexpected chat_template_kwargs when --thinking omitted: %v", lastReq["chat_template_kwargs"])
	}
	outText := stringValue(metrics["outputText"])
	if !strings.Contains(outText, "thinking step 1") || !strings.Contains(outText, `"cluster_id":"lab-1"`) {
		t.Fatalf("outputText should capture both reasoning_content and content, got %q", outText)
	}

	// 2. --no-thinking passes chat_template_kwargs.enable_thinking=false without altering canonical prompt.
	argsNoThink := cliArgs{
		opts:  map[string]string{"base-url": srv.URL, "canonical-prompt": "json", "warmup": "0", "iterations": "1", "quantization": "Q4_0"},
		flags: map[string]bool{"no-thinking": true},
	}
	metricsNoThink, err := measureOpenAIEndpoint(argsNoThink, "org/qwen3-think")
	if err != nil {
		t.Fatalf("measureOpenAIEndpoint --no-thinking: %v", err)
	}
	kwargs := asObject(lastReq["chat_template_kwargs"])
	if kwargs == nil || kwargs["enable_thinking"] != false {
		t.Fatalf("chat_template_kwargs = %v, want {enable_thinking: false}", kwargs)
	}
	flagsNoThink := asObject(metricsNoThink["engineFlags"])
	if flagsNoThink["enableThinking"] != false {
		t.Fatalf("engineFlags.enableThinking = %v, want false", flagsNoThink["enableThinking"])
	}
}

func TestMeasureOllamaEndpointThinkingCaptureAndToggle(t *testing.T) {
	var lastReq map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&lastReq)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"thinking":"step by step reasoning ","response":"final answer","prompt_eval_count":300,"eval_count":400,"prompt_eval_duration":100000000,"eval_duration":200000000,"total_duration":300000000}`))
	}))
	defer srv.Close()

	args := cliArgs{
		opts:  map[string]string{"base-url": srv.URL, "served-model": "qwen3", "canonical-prompt": "prose", "warmup": "0", "iterations": "1", "thinking": "off"},
		flags: map[string]bool{},
	}
	metrics, err := measureOllamaEndpoint(args, "org/qwen3")
	if err != nil {
		t.Fatalf("measureOllamaEndpoint: %v", err)
	}
	opts := asObject(lastReq["options"])
	if numberField(opts, "num_predict") != 1024 {
		t.Fatalf("ollama num_predict = %v, want 1024 for canonical prompt", opts["num_predict"])
	}
	if lastReq["think"] != false {
		t.Fatalf("ollama think = %v, want false", lastReq["think"])
	}
	outText := stringValue(metrics["outputText"])
	if !strings.Contains(outText, "step by step reasoning") || !strings.Contains(outText, "final answer") {
		t.Fatalf("ollama outputText = %q, want thinking + response", outText)
	}
}
