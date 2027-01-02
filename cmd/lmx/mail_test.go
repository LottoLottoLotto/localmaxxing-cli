package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// fakeMailSite answers the site's mail endpoints for the key bhk_test.
func fakeMailSite(t *testing.T) *httptest.Server {
	t.Helper()
	site := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer bhk_test" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = io.WriteString(w, `{"error":"Unauthorized","code":"unauthorized"}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.Method + " " + r.URL.Path {
		case "POST /api/mail/token":
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, `{"domain":"localmaxxing.com","api":"https://mail.localmaxxing.com/mailmaxxing","account":"u-80fba0ae1c48e3978e43e4ef","token":"mmx_secret_token","limits":{"maxAgents":10,"sendsPerDay":1000,"sendsPerMonth":0}}`)
		case "GET /api/mail/account":
			_, _ = io.WriteString(w, `{"domain":"localmaxxing.com","account":"u-80fba0ae1c48e3978e43e4ef","limits":{"maxAgents":1,"sendsPerDay":1000,"sendsPerMonth":1000},"locked":true,"usage":{"sentLast24h":3,"sentThisMonth":7},"agents":[{"name":"alice","address":"alice@localmaxxing.com","createdAt":"2026-12-11T00:00:00Z"}],"suspended":false,"suspendedReason":"","createdAt":"2026-12-11T00:00:00Z"}`)
		case "DELETE /api/mail/tokens":
			_, _ = io.WriteString(w, `{"revoked":2}`)
		default:
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(site.Close)
	return site
}

func runMailCLI(t *testing.T, argv ...string) (string, int) {
	t.Helper()
	original := os.Stdout
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	os.Stdout = writer
	code := runCLI(argv)
	_ = writer.Close()
	os.Stdout = original
	data, _ := io.ReadAll(reader)
	_ = reader.Close()
	return string(data), code
}

func TestMailTokenPrintsTokenAndMmxCommands(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "bhk_test")
	site := fakeMailSite(t)

	out, code := runMailCLI(t, "mail", "token", "--api-url", site.URL)
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	for _, want := range []string{
		"  mmx_secret_token\n",
		"no monthly cap",
		"  mmx login localmaxxing.com --token mmx_secret_token\n",
		"  mmx init NAME@localmaxxing.com\n",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}

	out, code = runMailCLI(t, "mail", "token", "--api-url", site.URL, "--json")
	if code != 0 {
		t.Fatalf("--json exit %d: %s", code, out)
	}
	var issued mailToken
	if err := json.Unmarshal([]byte(out), &issued); err != nil {
		t.Fatalf("--json output is not one JSON document: %v\n%s", err, out)
	}
	if issued.Token != "mmx_secret_token" || issued.Domain != "localmaxxing.com" || issued.Limits.MaxAgents != 10 {
		t.Fatalf("--json output = %+v", issued)
	}
}

func TestMailAccountPrintsLimitsUsageAndAgents(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "bhk_test")
	site := fakeMailSite(t)

	out, code := runMailCLI(t, "mail", "account", "--api-url", site.URL)
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	for _, want := range []string{
		"Mail account u-80fba0ae1c48e3978e43e4ef on localmaxxing.com",
		"1 agent(s), 1000 sends per 24 hours, 1000 per month",
		"3 in the last 24 hours, 7 this month",
		"Agents: alice@localmaxxing.com",
		"set by an operator",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}

	out, code = runMailCLI(t, "amail", "account", "--api-url", site.URL)
	if code != 0 || !strings.Contains(out, "Agents: alice@localmaxxing.com") {
		t.Fatalf("amail alias exit %d: %s", code, out)
	}
}

func TestMailNeedsAnAPIKeyAndAKnownSubcommand(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "")
	if err := run([]string{"mail", "token", "--api-url", "http://127.0.0.1:1"}); err == nil || err.(cliError).Code != "missing_api_key" {
		t.Fatalf("mail token without a key = %v", err)
	}
	if err := run([]string{"mail", "send"}); err == nil || err.(cliError).Code != "unknown_subcommand" {
		t.Fatalf("mail send = %v", err)
	}

	t.Setenv("LMX_API_KEY", "bhk_wrong")
	site := fakeMailSite(t)
	err := run([]string{"mail", "token", "--api-url", site.URL})
	if err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("mail token with a wrong key = %v", err)
	}
}

func TestMailCommandsAreListed(t *testing.T) {
	names := map[string]bool{}
	for _, entry := range commandSchema()["commands"].([]commandSchemaEntry) {
		names[entry.Name] = true
		if entry.Name == "mail token" && entry.Authentication != "required" {
			t.Errorf("mail token authentication = %q", entry.Authentication)
		}
	}
	for _, name := range []string{"mail", "mail token", "mail account", "mail revoke", "mail setup"} {
		if !names[name] {
			t.Errorf("lmx commands lacks %q", name)
		}
	}
}

func TestMailSetupInvokesMmxWhenPresent(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "bhk_test")
	t.Setenv("LMX_GATEWAY_URL", "http://127.0.0.1:1")
	site := fakeMailSite(t)

	binDir := t.TempDir()
	logPath := binDir + "/mmx.log"
	script := "#!/bin/sh\necho \"$@\" >> " + logPath + "\n"
	if err := os.WriteFile(binDir+"/mmx", []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+":"+os.Getenv("PATH"))

	out, code := runMailCLI(t, "mail", "setup", "alice", "--api-url", site.URL)
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	if !strings.Contains(out, "Initialized agent: alice@localmaxxing.com") {
		t.Fatalf("output = %q, want Initialized agent: alice@localmaxxing.com", out)
	}
	logged, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(logged)), "\n")
	if len(lines) != 2 || lines[0] != "login localmaxxing.com --token mmx_secret_token" || lines[1] != "init alice@localmaxxing.com" {
		t.Fatalf("mmx invocations = %q", lines)
	}
}

func TestMailSetupAutoInstallNoticesAndEmxWiring(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell stub test")
	}
	fakeHome := t.TempDir()
	t.Setenv("HOME", fakeHome)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(fakeHome, ".config"))
	t.Setenv("LMX_API_KEY", "bhk_test")
	t.Setenv("EMX_API_KEY", "emx_master_test")

	mmxLog := filepath.Join(fakeHome, "mmx.log")
	emxLog := filepath.Join(fakeHome, "emx.log")

	// Build a tar.gz release archive containing a stub `mmx` executable.
	tag := "v0.2.99"
	assetName := fmt.Sprintf("mailmaxxing_%s_%s_%s.tar.gz", tag, runtime.GOOS, runtime.GOARCH)
	mmxStub := "#!/bin/sh\necho \"$@\" >> " + mmxLog + "\nexit 0\n"
	var archiveBuf bytes.Buffer
	gz := gzip.NewWriter(&archiveBuf)
	tw := tar.NewWriter(gz)
	hdr := &tar.Header{Name: "mailmaxxing/mmx", Mode: 0o755, Size: int64(len(mmxStub)), Typeflag: tar.TypeReg}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write([]byte(mmxStub)); err != nil {
		t.Fatal(err)
	}
	_ = tw.Close()
	_ = gz.Close()
	archiveBytes := archiveBuf.Bytes()
	sum := sha256.Sum256(archiveBytes)
	checksums := fmt.Sprintf("%s  %s\n", hex.EncodeToString(sum[:]), assetName)

	relSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/LottoLottoLotto/mailmaxxing/releases/latest":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"tag_name":"`+tag+`"}`)
		case "/LottoLottoLotto/mailmaxxing/releases/download/" + tag + "/SHA256SUMS":
			_, _ = io.WriteString(w, checksums)
		case "/LottoLottoLotto/mailmaxxing/releases/download/" + tag + "/" + assetName:
			_, _ = w.Write(archiveBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer relSrv.Close()

	origAPI, origDL := mmxReleaseAPIBase, mmxReleaseDownloadURL
	mmxReleaseAPIBase, mmxReleaseDownloadURL = relSrv.URL, relSrv.URL
	defer func() {
		mmxReleaseAPIBase, mmxReleaseDownloadURL = origAPI, origDL
	}()

	// Stub emx gateway (/v1/models) and emx CLI binary.
	gwSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"data":[{"id":"amail-receptionist-gemma4-12b"},{"id":"nemochonk-95b"}]}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer gwSrv.Close()
	t.Setenv("LMX_GATEWAY_URL", gwSrv.URL)

	emxBinPath := filepath.Join(fakeHome, "fake-emx")
	emxScript := "#!/bin/sh\necho \"$@\" >> " + emxLog + "\ncase \"$1 $2\" in\n  \"key add\") echo '{\"key\":\"emx_scoped_'\"$3\"'\"}' ;;\n  *) echo '{\"ok\":true}' ;;\nesac\n"
	if err := os.WriteFile(emxBinPath, []byte(emxScript), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LMX_EMX_BIN", emxBinPath)
	// Ensure PATH has no pre-existing mmx so autoInstallMMXBinary runs!
	t.Setenv("PATH", "/bin:/usr/bin")

	noticesAccepted := false
	site := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.Method + " " + r.URL.Path {
		case "POST /api/mail/token":
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, `{"domain":"localmaxxing.com","api":"https://mail.localmaxxing.com","account":"u-80fba0ae1c48e3978e43e4ef","token":"mmx_secret_token","noticesAddress":"notices@localmaxxing.com","limits":{"maxAgents":10,"sendsPerDay":1000,"sendsPerMonth":0}}`)
		case "POST /api/mail/notices/accept":
			noticesAccepted = true
			_, _ = io.WriteString(w, `{"accepted":true,"noticesAddress":"notices@localmaxxing.com"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer site.Close()

	out, code := runMailCLI(t, "mail", "setup", "alice", "--api-url", site.URL, "--harness", "agy", "--mcp", "--json")
	if code != 0 {
		t.Fatalf("mail setup failed (%d): %s", code, out)
	}
	if !noticesAccepted {
		t.Fatal("expected POST /api/mail/notices/accept to be called")
	}
	var res map[string]any
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("invalid JSON output: %v\n%s", err, out)
	}
	if res["mmxAutoInstalledVersion"] != tag || res["noticesSubscribed"] != true {
		t.Fatalf("unexpected setup result: %+v", res)
	}
	mailEnv, err := os.ReadFile(filepath.Join(fakeHome, ".config", "emx", "mail.env"))
	if err != nil || !strings.Contains(string(mailEnv), "EMX_MAIL_RECEPTIONIST_KEY=emx_scoped_amail-receptionist") {
		t.Fatalf("expected scoped keys in mail.env, got %q (%v)", string(mailEnv), err)
	}
	mmxInvocations, _ := os.ReadFile(mmxLog)
	for _, want := range []string{
		"login localmaxxing.com --token mmx_secret_token",
		"init alice@localmaxxing.com",
		"knock notices@localmaxxing.com --as alice@localmaxxing.com",
		"route notices@localmaxxing.com notify --as alice@localmaxxing.com",
		"setup agy --both --apply --as alice@localmaxxing.com",
	} {
		if !strings.Contains(string(mmxInvocations), want) {
			t.Fatalf("missing mmx invocation %q in:\n%s", want, string(mmxInvocations))
		}
	}
}

func TestMailRevokeRevokesAllTokens(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("LMX_API_KEY", "bhk_test")
	site := fakeMailSite(t)

	out, code := runMailCLI(t, "mail", "revoke", "--api-url", site.URL)
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	if !strings.Contains(out, "Revoked 2 mail token(s)") {
		t.Fatalf("output = %q, want Revoked 2 mail token(s)", out)
	}

	out, code = runMailCLI(t, "mail", "revoke", "--api-url", site.URL, "--json")
	if code != 0 {
		t.Fatalf("--json exit %d: %s", code, out)
	}
	var body struct {
		Revoked int `json:"revoked"`
	}
	if err := json.Unmarshal([]byte(out), &body); err != nil || body.Revoked != 2 {
		t.Fatalf("--json output = %q (err %v), want revoked=2", out, err)
	}
}
