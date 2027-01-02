package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/LottoLottoLotto/localmaxxing-cli/internal/computetunnel"
)

type computeRegistryCreds struct {
	RegistryHost string `json:"registryHost"`
	Username     string `json:"username"`
	Token        string `json:"token"`
}

func parseRegistryCreds(raw any) *computeRegistryCreds {
	obj := asObject(raw)
	if obj == nil {
		return nil
	}
	host := computeStringField(obj, "registryHost")
	user := computeStringField(obj, "username")
	tok := computeStringField(obj, "token")
	if host == "" || user == "" || tok == "" {
		return nil
	}
	return &computeRegistryCreds{RegistryHost: host, Username: user, Token: tok}
}

// withIsolatedDockerRegistryConfig ALWAYS creates a fresh temporary DOCKER_CONFIG directory (even when
// creds == nil!) so renter image pulls and snapshots can NEVER use the host user's personal ~/.docker/config.json
// credentials to access private host repositories.
func withIsolatedDockerRegistryConfig(ctx context.Context, creds *computeRegistryCreds, fn func(env []string) error) error {
	tmpCfg, err := os.MkdirTemp("", "lmx-regcfg-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpCfg)
	if err := os.WriteFile(filepath.Join(tmpCfg, "config.json"), []byte(`{"auths":{}}`), 0o600); err != nil {
		return err
	}

	env := append(os.Environ(), "DOCKER_CONFIG="+tmpCfg)
	if creds == nil {
		return fn(env)
	}
	loginArgs := []string{"login", "--username", creds.Username, "--password-stdin"}
	if creds.RegistryHost != "" && creds.RegistryHost != "docker.io" && creds.RegistryHost != "index.docker.io" {
		loginArgs = append(loginArgs, creds.RegistryHost)
	}
	cmd := exec.CommandContext(ctx, "docker", loginArgs...)
	cmd.Env = env
	cmd.Stdin = strings.NewReader(creds.Token + "\n")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("registry login (%s) failed: %v (%s)", creds.RegistryHost, err, lastBytes(strings.TrimSpace(stderr.String()), 240))
	}
	return fn(env)
}

func pullDockerImageWithRegistryAuth(ctx context.Context, image string, creds *computeRegistryCreds) error {
	return withIsolatedDockerRegistryConfig(ctx, creds, func(env []string) error {
		cmd := exec.CommandContext(ctx, "docker", "pull", image)
		if env != nil {
			cmd.Env = env
		}
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("docker pull failed: %v (%s)", err, lastBytes(strings.TrimSpace(string(out)), 300))
		}
		return nil
	})
}

func commitAndPushContainerSnapshot(ctx context.Context, containerID, repo string, creds *computeRegistryCreds) (string, error) {
	if vmName, ok := isTartContainerID(containerID); ok {
		return commitAndPushTartSnapshot(ctx, vmName, repo, creds)
	}
	if creds == nil {
		return "", fmt.Errorf("snapshot push requires saved renter registry credentials (run `lmx compute registry add` first)")
	}
	// Security ("rental -> host" isolation): never allow a renter snapshot to overwrite or delete an existing
	// image tag cached on the host machine (e.g. `ubuntu:24.04` or `tenstorrent-metal-r1` or private host builds)!
	if exec.Command("docker", "image", "inspect", repo).Run() == nil {
		return "", fmt.Errorf("refusing to overwrite existing image tag %q on host; push to a new unique tag", repo)
	}
	commitOut, err := exec.CommandContext(ctx, "docker", "commit", containerID, repo).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("docker commit failed: %v (%s)", err, lastBytes(strings.TrimSpace(string(commitOut)), 240))
	}
	defer func() {
		_ = exec.Command("docker", "rmi", repo).Run()
	}()

	var digest string
	pushErr := withIsolatedDockerRegistryConfig(ctx, creds, func(env []string) error {
		cmd := exec.CommandContext(ctx, "docker", "push", repo)
		if env != nil {
			cmd.Env = env
		}
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("docker push failed: %v (%s)", err, lastBytes(strings.TrimSpace(string(out)), 300))
		}
		for _, line := range strings.Split(string(out), "\n") {
			if idx := strings.Index(line, "sha256:"); idx >= 0 {
				cand := line[idx:]
				if sp := strings.IndexAny(cand, " \t\r\n"); sp > 0 {
					cand = cand[:sp]
				}
				if len(cand) >= 71 {
					digest = cand[:71]
				}
			}
		}
		return nil
	})
	if pushErr != nil {
		return "", pushErr
	}
	return digest, nil
}

type boundedExecBuffer struct {
	buf       bytes.Buffer
	limit     int
	truncated bool
}

func (b *boundedExecBuffer) Write(p []byte) (int, error) {
	origLen := len(p)
	rem := b.limit - b.buf.Len()
	if rem <= 0 {
		b.truncated = true
		return origLen, nil
	}
	if len(p) > rem {
		p = p[:rem]
		b.truncated = true
	}
	_, _ = b.buf.Write(p)
	return origLen, nil
}

// runContainerControlExec executes a bounded command inside `containerID` (`/workspace`) for HTTPS /exec & MCP.
func runContainerControlExec(ctx context.Context, containerID string, req computetunnel.ExecRequest) computetunnel.ExecResponse {
	if vmName, ok := isTartContainerID(containerID); ok {
		return runTartControlExec(ctx, vmName, req)
	}
	if len(req.Command) == 0 {
		return computetunnel.ExecResponse{ExitCode: 2, Error: "empty command"}
	}
	args := append([]string{"exec", "-w", "/workspace", containerID}, req.Command...)
	cmd := exec.CommandContext(ctx, "docker", args...)
	stdoutBuf := &boundedExecBuffer{limit: 512 * 1024}
	stderrBuf := &boundedExecBuffer{limit: 512 * 1024}
	cmd.Stdout = stdoutBuf
	cmd.Stderr = stderrBuf
	err := cmd.Run()
	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			exitCode = 124
		} else {
			exitCode = 1
		}
	}
	return computetunnel.ExecResponse{
		ExitCode:  exitCode,
		Stdout:    stdoutBuf.buf.String(),
		Stderr:    stderrBuf.buf.String(),
		Truncated: stdoutBuf.truncated || stderrBuf.truncated,
	}
}

// measureHostDiskBandwidthMBps writes and fsyncs a temporary 32 MiB buffer on computeDiskImageRoot
// to report real sequential disk write bandwidth in MB/s on marketplace cards.
func measureHostDiskBandwidthMBps() int {
	_ = os.MkdirAll(computeDiskImageRoot, 0o700)
	f, err := os.CreateTemp(computeDiskImageRoot, "lmx-bw-*.tmp")
	if err != nil {
		return 0
	}
	name := f.Name()
	defer func() {
		_ = f.Close()
		_ = os.Remove(name)
	}()

	const blockSize = 1024 * 1024
	const blocks = 32
	block := make([]byte, blockSize)
	for i := range block {
		block[i] = byte(i)
	}
	start := time.Now()
	for range blocks {
		if _, err := f.Write(block); err != nil {
			return 0
		}
	}
	if err := f.Sync(); err != nil {
		return 0
	}
	elapsed := time.Since(start).Seconds()
	if elapsed <= 0.0005 {
		return 0
	}
	mbps := int(float64(blocks) / elapsed)
	if mbps < 1 || mbps > 100_000 {
		return 0
	}
	return mbps
}

type hostScheduleWindow struct {
	Raw      string
	StartMin int
	EndMin   int
}

// parseHostScheduleWindow parses "HH:MM-HH:MM" (24-hour local clock; supports overnight spans like "22:00-08:00").
func parseHostScheduleWindow(raw string) (*hostScheduleWindow, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, nil
	}
	startStr, endStr, ok := strings.Cut(s, "-")
	if !ok {
		return nil, fmt.Errorf("invalid --schedule %q (expected HH:MM-HH:MM, e.g. 22:00-08:00)", raw)
	}
	parseHM := func(v string) (int, error) {
		hStr, mStr, ok := strings.Cut(strings.TrimSpace(v), ":")
		if !ok {
			return 0, fmt.Errorf("invalid time %q", v)
		}
		h, err1 := strconv.Atoi(hStr)
		m, err2 := strconv.Atoi(mStr)
		if err1 != nil || err2 != nil || h < 0 || h > 23 || m < 0 || m > 59 {
			return 0, fmt.Errorf("invalid 24h time %q", v)
		}
		return h*60 + m, nil
	}
	sm, err := parseHM(startStr)
	if err != nil {
		return nil, fmt.Errorf("invalid --schedule %q: %w", raw, err)
	}
	em, err := parseHM(endStr)
	if err != nil {
		return nil, fmt.Errorf("invalid --schedule %q: %w", raw, err)
	}
	if sm == em {
		return nil, fmt.Errorf("invalid --schedule %q: start and end times cannot be identical", raw)
	}
	_, offsetSec := time.Now().Zone()
	sign := "+"
	if offsetSec < 0 {
		sign = "-"
		offsetSec = -offsetSec
	}
	label := fmt.Sprintf("%s (UTC%s%02d:%02d)", s, sign, offsetSec/3600, (offsetSec%3600)/60)
	return &hostScheduleWindow{Raw: label, StartMin: sm, EndMin: em}, nil
}

func (w *hostScheduleWindow) IsActiveAt(t time.Time) bool {
	if w == nil {
		return true
	}
	cur := t.Hour()*60 + t.Minute()
	if w.StartMin < w.EndMin {
		return cur >= w.StartMin && cur < w.EndMin
	}
	// Overnight window (e.g. 22:00-08:00)
	return cur >= w.StartMin || cur < w.EndMin
}

func maybePrintComputeExplainOrCurl(args cliArgs, method, endpoint string, body any) {
	if hasFlag(args, "explain") {
		fmt.Fprintf(os.Stderr, "[explain] %s %s\n", method, endpoint)
	}
	if hasFlag(args, "curl") {
		var b strings.Builder
		fmt.Fprintf(&b, "curl -fsSL -X %s %q", method, endpoint)
		if apiKey(args) != "" {
			b.WriteString(` -H "Authorization: Bearer $LMX_API_KEY"`)
		}
		if body != nil {
			raw, _ := json.Marshal(body)
			fmt.Fprintf(&b, " -H 'Content-Type: application/json' -d '%s'", strings.ReplaceAll(string(raw), "'", "'\\''"))
		}
		fmt.Fprintln(os.Stderr, b.String())
	}
}

// ─── `lmx compute secret <ls|set|rm>` ───────────────────────────────────────

func handleComputeSecret(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute secret needs your LocalMaxxing API key.")
	}
	sub := positional(args, 2)
	switch sub {
	case "", "ls", "list":
		endpoint := apiURL(args) + "/api/compute/secrets"
		maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
		parsed, err := fetchJSON("GET", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			Secrets []struct {
				ID          string `json:"id"`
				Name        string `json:"name"`
				Description string `json:"description"`
				UpdatedAt   string `json:"updatedAt"`
			} `json:"secrets"`
		}
		_ = json.Unmarshal(raw, &out)
		if len(out.Secrets) == 0 {
			fmt.Println("No saved account secrets. Save one with: lmx compute secret set HF_TOKEN --stdin")
			return nil
		}
		for _, s := range out.Secrets {
			desc := ""
			if s.Description != "" {
				desc = "  (" + s.Description + ")"
			}
			fmt.Printf("%-24s  updated %s%s\n", s.Name, s.UpdatedAt, desc)
		}
		return nil

	case "set", "add", "create":
		name := strings.TrimSpace(positional(args, 3))
		if name == "" {
			return cliError{"missing_argument", "Usage: lmx compute secret set <NAME> [VALUE | --stdin] [--description TEXT]", nil, nil}
		}
		val := positional(args, 4)
		if hasFlag(args, "stdin") || val == "" {
			b, err := io.ReadAll(os.Stdin)
			if err != nil {
				return fmt.Errorf("read secret from stdin: %w", err)
			}
			val = strings.TrimRight(string(b), "\r\n")
		}
		if val == "" {
			return cliError{"missing_argument", "Secret value is empty (pass value argument or pipe via --stdin).", nil, nil}
		}
		payload := map[string]any{"name": name, "value": val}
		if d := firstNonEmpty(opt(args, "description"), opt(args, "summary")); d != "" {
			payload["description"] = d
		}
		endpoint := apiURL(args) + "/api/compute/secrets"
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, map[string]any{"name": name, "value": "***REDACTED***"})
		parsed, err := fetchJSON("POST", endpoint, key, payload)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		fmt.Printf("Saved encrypted account secret %s (attach with: lmx compute launch <machineId> --secret %s)\n", name, name)
		return nil

	case "rm", "delete", "remove":
		name := strings.TrimSpace(positional(args, 3))
		if name == "" {
			return cliError{"missing_argument", "Usage: lmx compute secret rm <NAME>", nil, nil}
		}
		endpoint := apiURL(args) + "/api/compute/secrets/" + url.PathEscape(name)
		maybePrintComputeExplainOrCurl(args, "DELETE", endpoint, nil)
		parsed, err := fetchJSON("DELETE", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		fmt.Printf("Deleted account secret %s.\n", name)
		return nil
	}
	return cliError{"unknown_subcommand", "Unknown compute secret subcommand: " + sub, []string{"Use: lmx compute secret ls | set <NAME> | rm <NAME>"}, nil}
}

// ─── `lmx compute registry <ls|add|rm>` ─────────────────────────────────────

func handleComputeRegistry(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute registry needs your LocalMaxxing API key.")
	}
	sub := positional(args, 2)
	switch sub {
	case "", "ls", "list":
		endpoint := apiURL(args) + "/api/compute/registries"
		maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
		parsed, err := fetchJSON("GET", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			Registries []struct {
				ID           string `json:"id"`
				Name         string `json:"name"`
				RegistryHost string `json:"registryHost"`
				Username     string `json:"username"`
			} `json:"registries"`
		}
		_ = json.Unmarshal(raw, &out)
		if len(out.Registries) == 0 {
			fmt.Println("No saved container registry credentials. Add one with: lmx compute registry add --host ghcr.io --username <user> --stdin")
			return nil
		}
		for _, r := range out.Registries {
			fmt.Printf("%-26s  %-22s  user=%-18s  %s\n", r.ID, r.RegistryHost, r.Username, r.Name)
		}
		return nil

	case "add", "set", "create":
		regHost := strings.ToLower(strings.TrimSpace(firstNonEmpty(opt(args, "host"), opt(args, "registry-host"), positional(args, 3))))
		username := strings.TrimSpace(opt(args, "username"))
		label := firstNonEmpty(opt(args, "name"), regHost)
		if regHost == "" || username == "" {
			return cliError{"missing_argument", "Usage: lmx compute registry add --host ghcr.io --username <USER> [--name LABEL] [--token TOKEN | --stdin]", nil, nil}
		}
		tok := opt(args, "token")
		if hasFlag(args, "stdin") || tok == "" {
			b, err := io.ReadAll(os.Stdin)
			if err != nil {
				return fmt.Errorf("read registry token from stdin: %w", err)
			}
			tok = strings.TrimRight(string(b), "\r\n")
		}
		if tok == "" {
			return cliError{"missing_argument", "Registry token is empty (pass --token or pipe via --stdin).", nil, nil}
		}
		payload := map[string]any{
			"name":         label,
			"registryHost": regHost,
			"username":     username,
			"token":        tok,
		}
		endpoint := apiURL(args) + "/api/compute/registries"
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, map[string]any{"name": label, "registryHost": regHost, "username": username, "token": "***REDACTED***"})
		parsed, err := fetchJSON("POST", endpoint, key, payload)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			Registry struct {
				ID string `json:"id"`
			} `json:"registry"`
		}
		_ = json.Unmarshal(raw, &out)
		fmt.Printf("Saved encrypted registry credentials %s for %s (user=%s)\n", out.Registry.ID, regHost, username)
		return nil

	case "rm", "delete", "remove":
		id := strings.TrimSpace(positional(args, 3))
		if id == "" {
			return cliError{"missing_argument", "Usage: lmx compute registry rm <registryId>", nil, nil}
		}
		endpoint := apiURL(args) + "/api/compute/registries/" + url.PathEscape(id)
		maybePrintComputeExplainOrCurl(args, "DELETE", endpoint, nil)
		parsed, err := fetchJSON("DELETE", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		fmt.Printf("Deleted registry credentials %s.\n", id)
		return nil
	}
	return cliError{"unknown_subcommand", "Unknown compute registry subcommand: " + sub, []string{"Use: lmx compute registry ls | add | rm"}, nil}
}

// ─── `lmx compute snapshot <sessionId> --repo ghcr.io/user/img:tag` ─────────

func handleComputeSnapshot(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute snapshot needs your LocalMaxxing API key.")
	}
	sessionID := strings.TrimSpace(positional(args, 2))
	repo := strings.TrimSpace(firstNonEmpty(opt(args, "repo"), opt(args, "image"), positional(args, 3)))
	if sessionID == "" || repo == "" {
		return cliError{"missing_argument", "Usage: lmx compute snapshot <sessionId> --repo <ghcr.io/user/image:tag> [--registry ID] [--wait]", nil, nil}
	}
	payload := map[string]any{"repo": repo}
	if regID := opt(args, "registry"); regID != "" {
		payload["registryAuthId"] = regID
	}
	endpoint := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID) + "/snapshot"
	maybePrintComputeExplainOrCurl(args, "POST", endpoint, payload)
	parsed, err := fetchJSON("POST", endpoint, key, payload)
	if err != nil {
		return err
	}
	if !hasFlag(args, "wait") {
		if hasFlag(args, "json") {
			printJSON(args, parsed)
			return nil
		}
		fmt.Printf("Queued live container rootfs snapshot of %s -> %s (pass --wait or check `lmx compute status %s`).\n", sessionID, repo, sessionID)
		return nil
	}

	deadline := time.Now().Add(20 * time.Minute)
	statusURL := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID)
	for time.Now().Before(deadline) {
		time.Sleep(2500 * time.Millisecond)
		st, sErr := fetchJSON("GET", statusURL, key, nil)
		if sErr != nil {
			continue
		}
		raw, _ := json.Marshal(st)
		var out struct {
			Session struct {
				LastSnapshot *struct {
					Repo   string `json:"repo"`
					Status string `json:"status"`
					Digest string `json:"digest"`
					Error  string `json:"error"`
				} `json:"lastSnapshot"`
			} `json:"session"`
		}
		_ = json.Unmarshal(raw, &out)
		snap := out.Session.LastSnapshot
		if snap == nil {
			continue
		}
		switch snap.Status {
		case "COMPLETED":
			if hasFlag(args, "json") {
				printJSON(args, snap)
				return nil
			}
			fmt.Printf("Snapshot pushed: %s", snap.Repo)
			if snap.Digest != "" {
				fmt.Printf(" (%s)", snap.Digest)
			}
			fmt.Println()
			return nil
		case "FAILED":
			return cliError{"snapshot_failed", fmt.Sprintf("container snapshot failed: %s", firstNonEmpty(snap.Error, "push error")), nil, nil}
		}
	}
	return cliError{"wait_timeout", "timed out waiting for container snapshot push to complete", nil, nil}
}

// ─── `lmx compute run`: Code-First One-Command Remote Execution ─────────────

func handleComputeRun(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute run needs your LocalMaxxing API key.")
	}
	var cmdTokens []string
	if len(args.positional) > 2 {
		cmdTokens = args.positional[2:]
	}
	if len(cmdTokens) == 0 {
		return cliError{
			"missing_argument",
			"Usage: lmx compute run [--machine ID | --gpu 3090 | --where DSL] [--dir PATH] [--secret NAME] -- <command...>",
			[]string{"Example: lmx compute run --gpu 3090 --dir . -- python3 train.py"},
			nil,
		}
	}

	base := apiURL(args)
	machineID := firstNonEmpty(opt(args, "machine"), opt(args, "machine-id"))
	if machineID == "" {
		qs := url.Values{}
		qs.Set("onlineOnly", "true")
		if g := opt(args, "gpu"); g != "" {
			qs.Set("gpu", g)
		}
		if acc := opt(args, "accelerator"); acc != "" {
			qs.Set("accelerator", acc)
		}
		if w := opt(args, "where"); w != "" {
			qs.Set("where", w)
		}
		if fm := opt(args, "for-model"); fm != "" {
			qs.Set("forModel", fm)
		}
		qs.Set("sort", firstNonEmpty(opt(args, "sort"), "price"))
		listURL := base + "/api/compute/machines?" + qs.Encode()
		maybePrintComputeExplainOrCurl(args, "GET", listURL, nil)
		res, err := fetchJSON("GET", listURL, key, nil)
		if err != nil {
			return err
		}
		raw, _ := json.Marshal(res)
		var list struct {
			Machines []struct {
				ID              string  `json:"id"`
				Title           string  `json:"title"`
				PricePerHourUSD float64 `json:"pricePerHourUsd"`
			} `json:"machines"`
		}
		_ = json.Unmarshal(raw, &list)
		if len(list.Machines) == 0 {
			return cliError{"no_machines_available", "No online Compute machines matched your filters.", []string{"Check live machines with: lmx compute ls --online"}, nil}
		}
		picked := list.Machines[0]
		machineID = picked.ID
		if !hasFlag(args, "json") {
			fmt.Fprintf(os.Stderr, "[run] selected %s (%s · $%.2f/hr)\n", picked.ID, picked.Title, picked.PricePerHourUSD)
		}
	}

	localDir := strings.TrimSpace(opt(args, "dir"))
	volID := strings.TrimSpace(opt(args, "volume"))
	ephemeralVolID := ""
	if localDir != "" && volID == "" {
		st, err := os.Stat(localDir)
		if err != nil || !st.IsDir() {
			return cliError{"invalid_argument", fmt.Sprintf("--dir %q is not a directory", localDir), nil, nil}
		}
		createdVol, vErr := fetchJSON("POST", base+"/api/compute/volumes", key, map[string]any{
			"name":     "lmx-run-" + randomHex16()[:8],
			"provider": "MANAGED",
			"quotaGb":  10,
		})
		if vErr != nil {
			return vErr
		}
		vRaw, _ := json.Marshal(createdVol)
		var vOut struct {
			Volume struct {
				ID string `json:"id"`
			} `json:"volume"`
		}
		_ = json.Unmarshal(vRaw, &vOut)
		volID = vOut.Volume.ID
		ephemeralVolID = volID
		defer func() {
			if ephemeralVolID != "" {
				_, _ = fetchJSON("DELETE", base+"/api/compute/volumes/"+url.PathEscape(ephemeralVolID), key, nil)
			}
		}()
	}
	if localDir != "" && volID != "" {
		absDir, _ := filepath.Abs(localDir)
		if !hasFlag(args, "json") {
			fmt.Fprintf(os.Stderr, "[run] delta-syncing %s -> volume %s...\n", absDir, volID)
		}
		uploader := volumeUploader{
			endpoint: base + "/api/compute/volumes/" + url.PathEscape(volID) + "/upload",
			apiKey:   key,
		}
		if _, pErr := pushLocalDirDelta(context.Background(), uploader, absDir); pErr != nil {
			return pErr
		}
	}

	pubKey, err := readDefaultSSHPubKey(opt(args, "ssh-key"))
	if err != nil {
		return err
	}
	launchBody := map[string]any{
		"machineId":    machineID,
		"sshPublicKey": pubKey,
	}
	if img := opt(args, "image"); img != "" {
		launchBody["dockerImage"] = img
	} else if tpl := opt(args, "template"); tpl != "" {
		launchBody["templateId"] = tpl
	} else {
		launchBody["dockerImage"] = "ghcr.io/lottolottolotto/localmaxxing-compute:@auto"
	}
	if volID != "" {
		launchBody["volumeId"] = volID
	}
	if d := firstNonEmpty(opt(args, "disk"), opt(args, "disk-gb")); d != "" {
		if n, err := strconv.Atoi(d); err == nil && n > 0 {
			launchBody["diskGb"] = n
		}
	}
	if q := opt(args, "queue"); q != "" {
		if n, err := strconv.Atoi(q); err == nil && n > 0 {
			launchBody["queueWaitMinutes"] = n
		}
	}
	if hasFlag(args, "spot") {
		launchBody["spot"] = true
	}
	if secs := parseSecretNamesOpt(args); len(secs) > 0 {
		launchBody["secretNames"] = secs
	}
	if reg := opt(args, "registry"); reg != "" {
		launchBody["registryAuthId"] = reg
	}
	if envVars, eErr := launchEnvVars(args); eErr == nil && len(envVars) > 0 {
		launchBody["envVars"] = envVars
	}
	if hasFlag(args, "accept-export-terms") {
		launchBody["exportControlAttested"] = true
	}

	maybePrintComputeExplainOrCurl(args, "POST", base+"/api/compute/sessions", launchBody)
	launched, err := fetchJSON("POST", base+"/api/compute/sessions", key, launchBody)
	if err != nil {
		return err
	}
	lRaw, _ := json.Marshal(launched)
	var lOut struct {
		Session struct {
			ID string `json:"id"`
		} `json:"session"`
	}
	_ = json.Unmarshal(lRaw, &lOut)
	sid := lOut.Session.ID
	if sid == "" {
		return fmt.Errorf("server did not return a session ID")
	}

	stopped := false
	stopSession := func(discard bool) {
		if stopped {
			return
		}
		stopped = true
		_, _ = fetchJSON("POST", base+"/api/compute/sessions/"+url.PathEscape(sid)+"/stop", key, map[string]any{
			"discardVolumeChanges": discard,
		})
	}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)
	go func() {
		if _, ok := <-sigCh; ok {
			fmt.Fprintf(os.Stderr, "\n[run] interrupted — stopping session %s immediately...\n", sid)
			stopSession(ephemeralVolID != "")
			os.Exit(130)
		}
	}()
	defer stopSession(ephemeralVolID != "")

	waitSec := 300
	if wt := opt(args, "wait-timeout"); wt != "" {
		if n, wErr := strconv.Atoi(wt); wErr == nil && n > 0 {
			waitSec = n
		}
	}
	if !hasFlag(args, "json") {
		fmt.Fprintf(os.Stderr, "[run] waiting for pod %s...\n", sid)
	}
	if _, wErr := waitForComputeSessionReady(args, sid, time.Duration(waitSec)*time.Second); wErr != nil {
		return wErr
	}

	// Execute the command inside /workspace via HTTPS /exec if --via-api or if ssh binary is missing, else over SSH for streaming!
	remoteCmd := "cd /workspace && " + shellJoinCommand(cmdTokens)
	if hasFlag(args, "via-api") || !hasLocalSSHBinary() {
		execRes, exErr := fetchJSON("POST", base+"/api/compute/sessions/"+url.PathEscape(sid)+"/exec", key, map[string]any{
			"command":        []string{"sh", "-c", remoteCmd},
			"timeoutSeconds": 25,
		})
		if exErr != nil {
			return exErr
		}
		if hasFlag(args, "json") {
			stopSession(ephemeralVolID != "")
			printJSON(args, execRes)
			return nil
		}
		eRaw, _ := json.Marshal(execRes)
		var eOut computetunnel.ExecResponse
		_ = json.Unmarshal(eRaw, &eOut)
		if eOut.Stdout != "" {
			fmt.Print(eOut.Stdout)
		}
		if eOut.Stderr != "" {
			fmt.Fprint(os.Stderr, eOut.Stderr)
		}
		stopSession(ephemeralVolID != "")
		if eOut.ExitCode != 0 {
			return cliError{"remote_command_failed", fmt.Sprintf("remote command exited with code %d", eOut.ExitCode), nil, map[string]any{"exitCode": eOut.ExitCode}}
		}
		return nil
	}

	// Stream live over SSH, then stop session cleanly.
	execArgs := args
	execArgs.positional = []string{"compute", "exec", sid, "sh", "-c", remoteCmd}
	runErr := handleComputeExec(execArgs)
	stopSession(ephemeralVolID != "")
	return runErr
}

func hasLocalSSHBinary() bool {
	_, err := exec.LookPath("ssh")
	return err == nil
}

func shellJoinCommand(tokens []string) string {
	if len(tokens) == 1 {
		return tokens[0]
	}
	quoted := make([]string, 0, len(tokens))
	for _, t := range tokens {
		quoted = append(quoted, "'"+strings.ReplaceAll(t, "'", "'\\''")+"'")
	}
	return strings.Join(quoted, " ")
}

func parseSecretNamesOpt(args cliArgs) []string {
	var out []string
	seen := map[string]bool{}
	for _, raw := range append(optValues(args, "secret"), optValues(args, "secrets")...) {
		for part := range strings.SplitSeq(raw, ",") {
			s := strings.TrimSpace(part)
			if s != "" && !seen[s] {
				seen[s] = true
				out = append(out, s)
			}
		}
	}
	return out
}
