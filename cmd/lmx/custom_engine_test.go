package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// customEngineAPI records every request body the fake LocalMaxxing API receives.
type customEngineAPI struct {
	*httptest.Server
	mu     sync.Mutex
	bodies map[string]map[string]any
}

func newCustomEngineAPI(t *testing.T) *customEngineAPI {
	t.Helper()
	api := &customEngineAPI{bodies: map[string]map[string]any{}}
	api.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("%s %s: decode body: %v", r.Method, r.URL.Path, err)
		}
		api.mu.Lock()
		api.bodies[r.Method+" "+r.URL.Path] = body
		api.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/dry-run"):
			fmt.Fprint(w, `{"valid":true,"parsed":{},"run":{"cells":[]}}`)
		default:
			fmt.Fprint(w, `{"id":"run_1","status":"PENDING","createdAt":"2026-12-14T00:00:00Z"}`)
		}
	}))
	t.Cleanup(api.Close)
	return api
}

func (api *customEngineAPI) body(key string) (map[string]any, bool) {
	api.mu.Lock()
	defer api.mu.Unlock()
	body, ok := api.bodies[key]
	return body, ok
}

func (api *customEngineAPI) requests() int {
	api.mu.Lock()
	defer api.mu.Unlock()
	return len(api.bodies)
}

func customEngineArgs(api *customEngineAPI, opts map[string]string) cliArgs {
	all := map[string]string{"api-url": api.URL, "api-key": "bhk_test"}
	for key, value := range opts {
		all[key] = value
	}
	return cliArgs{opts: all, flags: map[string]bool{"quiet": true}}
}

func writeCustomEngineRun(t *testing.T, engine string, extra map[string]any) string {
	t.Helper()
	payload := map[string]any{
		"hfId": "org/model", "engineName": engine, "quantization": "fp16", "tokSOut": 100.0, "ttftMs": 40.0,
		"hardware": map[string]any{"gpuName": "RTX 4090"},
	}
	for key, value := range extra {
		payload[key] = value
	}
	path := filepath.Join(t.TempDir(), "speed-test.json")
	if err := writeJSON(path, payload); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCustomEngineNameSentForCustomSpeedTest(t *testing.T) {
	api := newCustomEngineAPI(t)
	path := writeCustomEngineRun(t, "custom", nil)
	if err := handleBenchmark("submit", path, customEngineArgs(api, map[string]string{"custom-engine-name": "  My   Engine "})); err != nil {
		t.Fatal(err)
	}
	body, ok := api.body("POST /api/speed-tests")
	if !ok || body["engineName"] != "custom" || body["customEngineName"] != "My Engine" {
		t.Fatalf("submitted body = %#v, want engine custom named \"My Engine\"", body)
	}
}

func TestCustomEngineNameSavedInRunIsSent(t *testing.T) {
	api := newCustomEngineAPI(t)
	path := writeCustomEngineRun(t, "custom", map[string]any{"customEngineName": "Saved Engine"})
	if err := handleBenchmark("dry-run", path, customEngineArgs(api, nil)); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("POST /api/speed-tests/dry-run"); body["customEngineName"] != "Saved Engine" {
		t.Fatalf("dry-run body = %#v, want the saved custom engine name", body)
	}
}

func TestCustomEngineNameRefusedForListedEngine(t *testing.T) {
	api := newCustomEngineAPI(t)
	path := writeCustomEngineRun(t, "vllm", nil)
	err := handleBenchmark("submit", path, customEngineArgs(api, map[string]string{"custom-engine-name": "My Engine"}))
	requireCLIErrorCode(t, err, "custom_engine_name_requires_custom")
	if api.requests() != 0 {
		t.Fatal("a refused custom engine name must not reach the API")
	}
	_, err = benchmarkPayloadFromFlags("sglang", cliArgs{opts: map[string]string{"mode": "remote", "hf-id": "org/model", "quantization": "fp16", "custom-engine-name": "My Engine"}, flags: map[string]bool{"quiet": true, "dry-run": true}})
	requireCLIErrorCode(t, err, "custom_engine_name_requires_custom")
}

func TestCustomEngineNameAbsentWhenNotGiven(t *testing.T) {
	api := newCustomEngineAPI(t)
	for _, engine := range []string{"custom", "vllm"} {
		path := writeCustomEngineRun(t, engine, nil)
		if err := handleBenchmark("submit", path, customEngineArgs(api, nil)); err != nil {
			t.Fatal(err)
		}
		body, _ := api.body("POST /api/speed-tests")
		if _, present := body["customEngineName"]; present || body["engineName"] != engine {
			t.Fatalf("%s: body = %#v, want no customEngineName", engine, body)
		}
	}
}

func TestCustomEngineNameInSpeedTestRunDryRunPayload(t *testing.T) {
	api := newCustomEngineAPI(t)
	out := filepath.Join(t.TempDir(), "plan.json")
	args := customEngineArgs(api, map[string]string{
		"mode": "remote", "base-url": "http://127.0.0.1:9", "hf-id": "org/model", "quantization": "fp16",
		"hardware": writeBenchmarkHardwareForTest(t), "tok-s-out": "100", "ttft-ms": "40",
		"out": out, "custom-engine-name": "My Engine",
	})
	args.flags["dry-run"] = true
	args.flags["submit"] = true
	if err := handleBenchmark("run", "custom", args); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("POST /api/speed-tests/dry-run"); body["customEngineName"] != "My Engine" || body["engineName"] != "custom" {
		t.Fatalf("dry-run body = %#v, want customEngineName", body)
	}
	saved, err := readJSON(out)
	if err != nil {
		t.Fatal(err)
	}
	if asObject(saved)["customEngineName"] != "My Engine" {
		t.Fatalf("saved dry-run payload lacks customEngineName: %#v", saved)
	}
	// A rerun keeps the saved name.
	rerun := benchmarkArgsFromPayload(asObject(saved), cliArgs{opts: map[string]string{}, flags: map[string]bool{}})
	if opt(rerun, "custom-engine-name") != "My Engine" {
		t.Fatalf("rerun args = %#v, want the saved custom engine name", rerun.opts)
	}
}

func TestCustomEngineFallbackForUnlistedEngine(t *testing.T) {
	statusLog := filepath.Join(t.TempDir(), "status.jsonl")
	opts := map[string]string{"mode": "remote", "hf-id": "org/model", "quantization": "fp16", "status-log": statusLog}
	payload, err := benchmarkPayloadFromFlags("MyTool", cliArgs{opts: opts, flags: map[string]bool{"quiet": true, "dry-run": true}})
	if err != nil {
		t.Fatal(err)
	}
	if payload["engineName"] != "custom" || payload["customEngineName"] != nil {
		t.Fatalf("unlisted engine payload = %v / %v, want plain custom", payload["engineName"], payload["customEngineName"])
	}
	log, err := os.ReadFile(statusLog)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(log), `"event":"custom_engine_fallback"`) || !strings.Contains(string(log), "--custom-engine-name") || !strings.Contains(string(log), "reviewed before they show on leaderboards") {
		t.Fatalf("status log lacks the fallback hint: %s", log)
	}
	// Listed engines in any case are kept; naming the unlisted engine silences the hint.
	opts["custom-engine-name"] = "MyTool"
	if payload, err = benchmarkPayloadFromFlags("MyTool", cliArgs{opts: opts, flags: map[string]bool{"quiet": true, "dry-run": true}}); err != nil || payload["customEngineName"] != "MyTool" {
		t.Fatalf("named unlisted engine: %v / %v", payload["customEngineName"], err)
	}
	if engine, unlisted := listedEngine("MLX"); engine != "mlx" || unlisted {
		t.Fatalf("listedEngine(MLX) = %q, %v", engine, unlisted)
	}
}

func TestCustomEngineNameValidation(t *testing.T) {
	for _, name := range []string{"My Engine", "foo-infer 2.0", "Q(x)/y_z+1"} {
		if err := validateCustomEngineName(name, customEngineID); err != nil {
			t.Fatalf("%q refused: %v", name, err)
		}
	}
	for _, name := range []string{"x", strings.Repeat("a", 49), "vLLM", "v-llm", "LlamaCPP", "LM Studio", "Custom / other", "other", "N/A", "https://x.io", "www.engine", "-dash", "naïve", "a;b"} {
		requireCLIErrorCode(t, validateCustomEngineName(name, customEngineID), "invalid_custom_engine_name")
	}
}

func TestCustomEngineNameRemoteSpeedTestEdit(t *testing.T) {
	api := newCustomEngineAPI(t)
	args := customEngineArgs(api, map[string]string{"custom-engine-name": "My Engine"})
	args.positional = []string{"speed-test", "submissions", "edit", "run_1"}
	if err := handleBenchmark("submissions", "edit", args); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("PATCH /api/runs/run_1"); body["customEngineName"] != "My Engine" || len(body) != 1 {
		t.Fatalf("patch = %#v, want only customEngineName", body)
	}
	args.setValues = []string{"engineName=vllm"}
	requireCLIErrorCode(t, handleBenchmark("submissions", "edit", args), "custom_engine_name_requires_custom")
}

func TestCustomEngineNameLocalRunEdit(t *testing.T) {
	path := writeCustomEngineRun(t, "custom", nil)
	if err := editBenchmarkRun(path, cliArgs{opts: map[string]string{"custom-engine-name": "My Engine"}, flags: map[string]bool{"quiet": true}}); err != nil {
		t.Fatal(err)
	}
	saved, err := readJSON(path)
	if err != nil {
		t.Fatal(err)
	}
	if asObject(saved)["customEngineName"] != "My Engine" {
		t.Fatalf("edited run = %#v", saved)
	}
	err = editBenchmarkRun(path, cliArgs{opts: map[string]string{}, flags: map[string]bool{"quiet": true}, setValues: []string{"engineName=vllm"}})
	requireCLIErrorCode(t, err, "custom_engine_name_requires_custom")
}

func TestCustomEngineNameInMatrixEnvelope(t *testing.T) {
	input := matrixTestInput("openai_proxy")
	input.EngineName, input.CustomEngineName = "custom", "My  Engine"
	envelope, err := buildInferenceMatrixEnvelope(input)
	if err != nil || envelope["customEngineName"] != "My Engine" || envelope["engineName"] != "custom" {
		t.Fatalf("envelope = %v / %v, err %v", envelope["engineName"], envelope["customEngineName"], err)
	}
	input.CustomEngineName = ""
	if envelope, _ = buildInferenceMatrixEnvelope(input); envelope["customEngineName"] != nil {
		t.Fatalf("customEngineName must be absent when not given: %#v", envelope["customEngineName"])
	}
	input = matrixTestInput("vllm")
	input.CustomEngineName = "My Engine"
	_, err = buildInferenceMatrixEnvelope(input)
	requireCLIErrorCode(t, err, "custom_engine_name_requires_custom")
}

func writeCustomEngineMatrix(t *testing.T, engineName string) string {
	t.Helper()
	input := matrixTestInput("openai_proxy")
	input.EngineName = engineName
	envelope, err := buildInferenceMatrixEnvelope(input)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "matrix.json")
	if err := writeJSON(path, map[string]any{"kind": inferenceMatrixKind, "payload": envelope}); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCustomEngineNameInMatrixDryRunAndSubmit(t *testing.T) {
	api := newCustomEngineAPI(t)
	path := writeCustomEngineMatrix(t, "custom")
	if err := handleBenchmarkMatrix("dry-run", path, customEngineArgs(api, map[string]string{"custom-engine-name": "My Engine"})); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("POST /api/inference-benchmarks/dry-run"); body["customEngineName"] != "My Engine" || body["engineName"] != "custom" {
		t.Fatalf("matrix dry-run body = %v / %v", body["engineName"], body["customEngineName"])
	}
	if err := handleBenchmarkMatrix("submit", path, customEngineArgs(api, nil)); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("POST /api/inference-benchmarks"); body["customEngineName"] != nil {
		t.Fatalf("matrix submit without the flag sent customEngineName %v", body["customEngineName"])
	}
	requireCLIErrorCode(t, handleBenchmarkMatrix("submit", writeCustomEngineMatrix(t, "tgi"), customEngineArgs(api, map[string]string{"custom-engine-name": "My Engine"})), "custom_engine_name_requires_custom")
}

func TestCustomEngineNameMatrixImportUnlistedEngineFallsBack(t *testing.T) {
	report := filepath.Join(t.TempDir(), "report.json")
	if err := writeJSON(report, matrixTestReport("openai_proxy")); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "matrix.json")
	args := cliArgs{opts: map[string]string{"hf-id": "org/model", "quantization": "BF16", "hardware": writeBenchmarkHardwareForTest(t), "engine-name": "MyTool", "custom-engine-name": "MyTool", "out": out}, flags: map[string]bool{"quiet": true}}
	if err := importInferenceMatrix(report, args); err != nil {
		t.Fatal(err)
	}
	saved, err := readJSON(out)
	if err != nil {
		t.Fatal(err)
	}
	payload := asObject(asObject(saved)["payload"])
	if payload["engineName"] != "custom" || payload["customEngineName"] != "MyTool" {
		t.Fatalf("imported matrix engine = %v / %v", payload["engineName"], payload["customEngineName"])
	}
}

func TestCustomEngineNameMatrixEdit(t *testing.T) {
	api := newCustomEngineAPI(t)
	args := customEngineArgs(api, map[string]string{"custom-engine-name": "My Engine"})
	if err := handleInferenceMatrixSubmissions("edit", "ibm_1", args); err != nil {
		t.Fatal(err)
	}
	if body, _ := api.body("PATCH /api/inference-benchmarks/ibm_1"); body["customEngineName"] != "My Engine" || len(body) != 1 {
		t.Fatalf("matrix patch = %#v", body)
	}
	requireCLIErrorCode(t, handleInferenceMatrixSubmissions("edit", "ibm_1", customEngineArgs(api, map[string]string{"custom-engine-name": "vLLM"})), "invalid_custom_engine_name")
}

func TestCustomEngineNameOptionIsDocumented(t *testing.T) {
	if !knownOptionName("custom-engine-name") {
		t.Fatal("--custom-engine-name is not a known option")
	}
	found := false
	for _, option := range commandSchema()["options"].([]optionSchemaEntry) {
		found = found || option.Name == "custom-engine-name"
	}
	if !found {
		t.Fatal("lmx commands does not list --custom-engine-name")
	}
	if text, ok := commandHelp(parseArgs([]string{"speed-test", "matrix", "--help"})); !ok || !strings.Contains(text, "--custom-engine-name") {
		t.Fatalf("matrix help lacks --custom-engine-name: %s", text)
	}
	for _, path := range []string{"skill/SKILL.md", "skill/references/speed-tests.md"} {
		data, err := skillFS.ReadFile(path)
		if err != nil || !strings.Contains(string(data), "--custom-engine-name") {
			t.Fatalf("%s does not document --custom-engine-name (%v)", path, err)
		}
	}
}
