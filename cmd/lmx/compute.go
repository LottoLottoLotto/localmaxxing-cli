package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"os/user"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/LottoLottoLotto/localmaxxing-cli/internal/computetunnel"
)

func handleCompute(sub string, args cliArgs) error {
	switch sub {
	case "", "ls", "list":
		return handleComputeList(args)
	case "sessions":
		return handleComputeSessions(args)
	case "status", "get", "inspect":
		return handleComputeStatus(args)
	case "launch":
		return handleComputeLaunch(args)
	case "ssh":
		return handleComputeSSH(args)
	case "ssh-config":
		return handleComputeSSHConfig(args)
	case "exec":
		return handleComputeExec(args)
	case "ssh-proxy":
		return handleComputeSSHProxy(args)
	case "scp":
		return handleComputeSCP(args)
	case "logs":
		return handleComputeLogs(args)
	case "stop":
		return handleComputeStop(args)
	case "host":
		return handleComputeHost(args)
	case "stats":
		return handleComputeHostStats(args)
	case "update", "edit":
		return handleComputeUpdateMachine(args)
	case "drain":
		return handleComputeSetDrain(args, true)
	case "undrain", "resume":
		return handleComputeSetDrain(args, false)
	case "rm", "delete", "remove":
		return handleComputeDeleteMachine(args)
	case "install-service":
		return handleComputeInstallService(args)
	case "uninstall-service":
		return handleComputeUninstallService(args)
	case "service-status":
		return handleComputeServiceStatus(args)
	case "setup-firewall":
		return handleComputeSetupFirewall(args)
	case "verify":
		return handleComputeVerify(args)
	case "volume", "volumes", "vol":
		return handleComputeVolume(args)
	case "secret", "secrets":
		return handleComputeSecret(args)
	case "registry", "registries":
		return handleComputeRegistry(args)
	case "snapshot":
		return handleComputeSnapshot(args)
	case "run":
		return handleComputeRun(args)
	case "market-stats", "market", "gpu-metrics":
		return handleComputeMarketStats(args)
	case "maint", "maintenance":
		return handleComputeMaint(args)
	case "earnings", "revenue":
		return handleComputeEarnings(args)
	case "self-test", "selftest":
		return handleComputeSelfTest(args)
	}
	return cliError{
		"unknown_subcommand",
		"Unknown compute subcommand: " + sub,
		[]string{"Use lmx compute ls, launch, run, status, sessions, ssh, exec, scp, snapshot, logs, stop, volume, secret, registry, host, stats, earnings, market-stats, maint, self-test, update, drain, undrain, rm, install-service, uninstall-service, service-status, verify, or setup-firewall."},
		map[string]any{"subcommand": sub},
	}
}

func handleComputeList(args cliArgs) error {
	qs := url.Values{}
	if gpu := opt(args, "gpu"); gpu != "" {
		qs.Set("gpu", gpu)
	}
	if acc := opt(args, "accelerator"); acc != "" {
		qs.Set("accelerator", acc)
	}
	if mv := opt(args, "min-vram"); mv != "" {
		qs.Set("minVram", mv)
	}
	if mp := opt(args, "max-price"); mp != "" {
		qs.Set("maxPrice", mp)
	}
	if hasFlag(args, "online") {
		qs.Set("onlineOnly", "true")
	}
	if w := firstNonEmpty(opt(args, "where"), positional(args, 2)); w != "" {
		qs.Set("where", w)
	}
	if fm := opt(args, "for-model"); fm != "" {
		qs.Set("forModel", fm)
	}
	if s := opt(args, "sort"); s != "" {
		qs.Set("sort", s)
	}
	endpoint := apiURL(args) + "/api/compute/machines"
	if enc := qs.Encode(); enc != "" {
		endpoint += "?" + enc
	}
	maybePrintComputeExplainOrCurl(args, "GET", endpoint, nil)
	parsed, err := fetchJSON("GET", endpoint, apiKey(args), nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var resp struct {
		Machines []struct {
			ID              string  `json:"id"`
			Title           string  `json:"title"`
			GPUModel        string  `json:"gpuModel"`
			GPUCount        int     `json:"gpuCount"`
			VRAMGb          int     `json:"vramGb"`
			AcceleratorType string  `json:"acceleratorType"`
			CPUCores        int     `json:"cpuCores"`
			RAMGb           int     `json:"ramGb"`
			DiskGb          int     `json:"diskGb"`
			PricePerHourUSD float64 `json:"pricePerHourUsd"`
			Draining        bool    `json:"draining"`
			AvailableGPUs   int      `json:"availableGpus"`
			Status          string   `json:"status"`
			Live            bool     `json:"live"`
			Restricted      bool     `json:"restricted"`
			TokSPerUSD      *float64 `json:"tokSPerUsd"`
			NetDownMbps     *int     `json:"netDownMbps"`
			NetUpMbps       *int     `json:"netUpMbps"`
		} `json:"machines"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return err
	}
	if len(resp.Machines) == 0 {
		fmt.Println("No compute machines listed yet. Run `lmx compute host` to list yours.")
		return nil
	}
	fmt.Printf("%-26s %-10s %-26s %-10s %-14s %-13s %s\n", "ID", "STATUS", "GPU", "VRAM", "SPECS", "NET", "PRICE")
	for _, m := range resp.Machines {
		st := m.Status
		if m.Live && m.Draining {
			st = "DRAINING"
		} else if m.Live && m.Status == "ONLINE" {
			st = "ONLINE"
		}
		price := "Free"
		if m.PricePerHourUSD > 0 {
			price = fmt.Sprintf("$%.2f/hr", m.PricePerHourUSD)
		}
		if m.Restricted {
			price += " [whitelist]"
		}
		if m.TokSPerUSD != nil && *m.TokSPerUSD > 0 {
			price += fmt.Sprintf(" (%.1f tok/s/$)", *m.TokSPerUSD)
		}
		gpu := fmt.Sprintf("%dx %s", m.GPUCount, m.GPUModel)
		if len(gpu) > 25 {
			gpu = gpu[:25]
		}
		netLabel := formatNetSpeedShort(m.NetDownMbps, m.NetUpMbps)
		fmt.Printf("%-26s %-10s %-26s %-10s %-14s %-13s %s\n",
			m.ID, st, gpu, fmt.Sprintf("%d GB", m.VRAMGb),
			fmt.Sprintf("%dc/%dG/%dG", m.CPUCores, m.RAMGb, m.DiskGb), netLabel, price)
	}
	return nil
}

func formatMbpsCompact(mbps int) string {
	if mbps >= 1000 {
		return fmt.Sprintf("%.1fG", float64(mbps)/1000.0)
	}
	return fmt.Sprintf("%dM", mbps)
}

func formatNetSpeedShort(down, up *int) string {
	d := 0
	if down != nil && *down > 0 {
		d = *down
	}
	u := 0
	if up != nil && *up > 0 {
		u = *up
	}
	if d > 0 && u > 0 {
		return fmt.Sprintf("↓%s/↑%s", formatMbpsCompact(d), formatMbpsCompact(u))
	}
	if d > 0 {
		return fmt.Sprintf("↓%s", formatMbpsCompact(d))
	}
	if u > 0 {
		return fmt.Sprintf("↑%s", formatMbpsCompact(u))
	}
	return "—"
}

func handleComputeSessions(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute sessions needs your LocalMaxxing API key.")
	}
	endpoint := apiURL(args) + "/api/compute/sessions"
	if opt(args, "role") == "host" {
		endpoint += "?role=host"
	}
	parsed, err := fetchJSON("GET", endpoint, key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var resp struct {
		Sessions []struct {
			ID            string  `json:"id"`
			Status        string  `json:"status"`
			QueuePosition *int    `json:"queuePosition"`
			QueuedTotal   *int    `json:"queuedTotal"`
			DockerImage   string  `json:"dockerImage"`
			SSHCommand    string  `json:"sshCommand"`
			BilledSeconds int     `json:"billedSeconds"`
			ChargedUSD    float64 `json:"chargedUsd"`
		} `json:"sessions"`
	}
	_ = json.Unmarshal(raw, &resp)
	if len(resp.Sessions) == 0 {
		fmt.Println("No compute sessions.")
		return nil
	}
	for _, s := range resp.Sessions {
		statusCol := s.Status
		if s.Status == "QUEUED" && s.QueuePosition != nil {
			if s.QueuedTotal != nil && *s.QueuedTotal > 1 {
				statusCol = fmt.Sprintf("QUEUED(#%d/%d)", *s.QueuePosition, *s.QueuedTotal)
			} else {
				statusCol = fmt.Sprintf("QUEUED(#%d)", *s.QueuePosition)
			}
		}
		fmt.Printf("%s  %-12s  $%.4f (%ds)  %s\n", s.ID, statusCol, s.ChargedUSD, s.BilledSeconds, s.DockerImage)
		if s.SSHCommand != "" {
			fmt.Printf("  %s\n", s.SSHCommand)
		}
	}
	return nil
}

func managedComputeSSHKeyPath() string {
	if cfgDir, err := os.UserConfigDir(); err == nil && cfgDir != "" {
		return filepath.Join(cfgDir, "localmaxxing", "compute_id_ed25519")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "localmaxxing", "compute_id_ed25519")
}

// resolveDefaultComputeSSHKeyPair locates (or auto-generates when createIfMissing is true) a matching
// (privateKeyPath, publicKeyText) pair so headless AI agents work out of the box with zero ssh-keygen setup.
func resolveDefaultComputeSSHKeyPair(pathFlag string, createIfMissing bool) (privPath string, pubKey string, err error) {
	if p := strings.TrimSpace(pathFlag); p != "" {
		pubCandidate := p
		privCandidate := strings.TrimSuffix(p, ".pub")
		if !strings.HasSuffix(p, ".pub") {
			if _, statErr := os.Stat(p + ".pub"); statErr == nil {
				pubCandidate = p + ".pub"
				privCandidate = p
			}
		}
		b, readErr := os.ReadFile(pubCandidate)
		if readErr != nil {
			return "", "", readErr
		}
		if _, statErr := os.Stat(privCandidate); statErr == nil {
			privPath = privCandidate
		}
		return privPath, strings.TrimSpace(string(b)), nil
	}

	home, _ := os.UserHomeDir()
	candidates := []string{
		filepath.Join(home, ".ssh", "id_ed25519"),
		filepath.Join(home, ".ssh", "id_ecdsa"),
		filepath.Join(home, ".ssh", "id_rsa"),
		managedComputeSSHKeyPath(),
	}
	for _, priv := range candidates {
		pubBytes, readErr := os.ReadFile(priv + ".pub")
		if readErr != nil {
			continue
		}
		s := strings.TrimSpace(string(pubBytes))
		// Skip deprecated P-256 ECDSA keys (Dec 2026 NSA/NIST PQC advisory); allow P-384/P-521.
		if strings.HasPrefix(s, "ecdsa-sha2-nistp256 ") || s == "" {
			continue
		}
		if _, statErr := os.Stat(priv); statErr == nil {
			return priv, s, nil
		}
	}

	if !createIfMissing {
		return "", "", fmt.Errorf("no SSH keypair found in ~/.ssh or %s", managedComputeSSHKeyPath())
	}

	managedPriv := managedComputeSSHKeyPath()
	if mkErr := os.MkdirAll(filepath.Dir(managedPriv), 0o700); mkErr != nil {
		return "", "", fmt.Errorf("create compute ssh key dir: %w", mkErr)
	}
	// Serialize concurrent first-run `lmx compute launch` calls from parallel subagents so the second
	// caller reuses the newly created keypair instead of failing or overwriting it mid-launch.
	if lockF, lErr := os.OpenFile(managedPriv+".lock", os.O_CREATE|os.O_RDWR, 0o600); lErr == nil {
		lockFile(lockF)
		defer func() {
			unlockFile(lockF)
			_ = lockF.Close()
		}()
	}
	if pubBytes, readErr := os.ReadFile(managedPriv + ".pub"); readErr == nil {
		if s := strings.TrimSpace(string(pubBytes)); s != "" {
			if _, statErr := os.Stat(managedPriv); statErr == nil {
				return managedPriv, s, nil
			}
		}
	}
	if out, genErr := exec.Command("ssh-keygen", "-t", "ed25519", "-q", "-N", "", "-C", "lmx-agent", "-f", managedPriv).CombinedOutput(); genErr != nil {
		return "", "", fmt.Errorf("auto-generate compute ed25519 SSH key: %v (%s)", genErr, strings.TrimSpace(string(out)))
	}
	_ = os.Chmod(managedPriv, 0o600)
	pubBytes, readErr := os.ReadFile(managedPriv + ".pub")
	if readErr != nil {
		return "", "", fmt.Errorf("read generated public key: %w", readErr)
	}
	return managedPriv, strings.TrimSpace(string(pubBytes)), nil
}

func readDefaultSSHPubKey(pathFlag string) (string, error) {
	_, pub, err := resolveDefaultComputeSSHKeyPair(pathFlag, true)
	return pub, err
}

func handleComputeStatus(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute status needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute status <sessionId> [--json]", nil, nil}
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID), key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Session struct {
			ID            string            `json:"id"`
			Status        string            `json:"status"`
			DockerImage   string            `json:"dockerImage"`
			SSHCommand    string            `json:"sshCommand"`
			WebURLs       map[string]string `json:"webUrls"`
			FailureReason string            `json:"failureReason"`
			BilledSeconds  int               `json:"billedSeconds"`
			ChargedUSD     float64           `json:"chargedUsd"`
			QueuePosition  *int              `json:"queuePosition"`
			QueuedTotal    *int              `json:"queuedTotal"`
			QueueExpiresAt string            `json:"queueExpiresAt"`

			SavingSince         string          `json:"savingSince"`
			Transfer            *transferReport `json:"transfer"`
			WorkspaceBytes      int64           `json:"workspaceBytes"`
			SaveEstimateSeconds *int64          `json:"saveEstimateSeconds"`
			Volume              *struct {
				LastSyncError string `json:"lastSyncError"`
			} `json:"volume"`
		} `json:"session"`
	}
	_ = json.Unmarshal(raw, &out)
	s := out.Session
	fmt.Printf("Session:  %s\nStatus:   %s\nImage:    %s\nBilled:   $%.4f (%ds)\n", s.ID, s.Status, s.DockerImage, s.ChargedUSD, s.BilledSeconds)
	if s.Status == "QUEUED" {
		posText := "waiting"
		if s.QueuePosition != nil {
			if s.QueuedTotal != nil && *s.QueuedTotal > 1 {
				posText = fmt.Sprintf("#%d of %d in line", *s.QueuePosition, *s.QueuedTotal)
			} else {
				posText = fmt.Sprintf("#%d in line", *s.QueuePosition)
			}
		}
		expText := ""
		if s.QueueExpiresAt != "" {
			expText = ", expires " + s.QueueExpiresAt
		}
		fmt.Printf("Queue:    %s ($0.00/hr while waiting%s)\n", posText, expText)
	}
	if s.Transfer != nil {
		fmt.Printf("Volume:   %s\n", s.Transfer)
	} else if s.SavingSince != "" {
		fmt.Printf("Volume:   not saved yet; its host has said nothing about it lately (waiting since %s)\n", s.SavingSince)
	} else if s.SaveEstimateSeconds != nil {
		fmt.Printf("Volume:   /workspace holds %.2f GB; saving it takes up to %s on this host (not billed)\n", float64(s.WorkspaceBytes)/1e9, roughDuration(*s.SaveEstimateSeconds))
	}
	if s.Volume != nil && s.Volume.LastSyncError != "" {
		fmt.Printf("          last try: %s\n", s.Volume.LastSyncError)
	}
	if s.SSHCommand != "" && s.Status != "STOPPING" {
		fmt.Printf("SSH:      %s\n", s.SSHCommand)
	}
	for port, u := range s.WebURLs {
		fmt.Printf("Port %s: %s\n", port, u)
	}
	if s.FailureReason != "" {
		fmt.Printf("Reason:   %s\n", s.FailureReason)
	}
	return nil
}

func waitForComputeSessionReady(args cliArgs, sessionID string, timeout time.Duration) (any, error) {
	key := apiKey(args)
	endpoint := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID)
	deadline := time.Now().Add(timeout)
	idFlags := resolveSSHIdentityFlags(args)
	printer := transferPrinter{json: hasFlag(args, "json")}
	lastAnnouncedPos := -1

	for time.Now().Before(deadline) {
		parsed, err := fetchJSON("GET", endpoint, key, nil)
		if err == nil {
			raw, _ := json.Marshal(parsed)
			var out struct {
				Session struct {
					Status           string `json:"status"`
					SSHHost          string `json:"sshHost"`
					SSHPort          int    `json:"sshPort"`
					SSHHostPublicKey string `json:"sshHostPublicKey"`
					FailureReason    string `json:"failureReason"`
					QueueExpiresAt   string `json:"queueExpiresAt"`
					QueuePosition    *int   `json:"queuePosition"`
					QueuedTotal      *int   `json:"queuedTotal"`

					Transfer *transferReport `json:"transfer"`
				} `json:"session"`
			}
			_ = json.Unmarshal(raw, &out)
			printer.print(out.Session.Transfer)
			switch out.Session.Status {
			case "QUEUED":
				curPos := 0
				if out.Session.QueuePosition != nil {
					curPos = *out.Session.QueuePosition
				}
				if curPos != lastAnnouncedPos && !hasFlag(args, "json") {
					lastAnnouncedPos = curPos
					if curPos > 0 {
						if out.Session.QueuedTotal != nil && *out.Session.QueuedTotal > 1 {
							fmt.Fprintf(os.Stderr, "Session %s is QUEUED (#%d of %d in line, $0/hr while waiting for free GPU on host)...\n", sessionID, curPos, *out.Session.QueuedTotal)
						} else {
							fmt.Fprintf(os.Stderr, "Session %s is QUEUED (#%d in line, $0/hr while waiting for free GPU on host)...\n", sessionID, curPos)
						}
					} else {
						fmt.Fprintf(os.Stderr, "Session %s is QUEUED ($0/hr while waiting for free GPU on host)...\n", sessionID)
					}
				}
			case "FAILED", "STOPPED":
				reason := firstNonEmpty(out.Session.FailureReason, strings.ToLower(out.Session.Status))
				return nil, cliError{"launch_failed", fmt.Sprintf("compute session %s %s (%s)", sessionID, out.Session.Status, reason), nil, map[string]any{"sessionId": sessionID, "status": out.Session.Status, "reason": reason}}
			case "RUNNING":
				if out.Session.SSHHost != "" && out.Session.SSHPort > 0 {
					khFlags := sshSessionOptions(sessionID, out.Session.SSHHost, out.Session.SSHPort, out.Session.SSHHostPublicKey)
					probeArgs := []string{"-p", strconv.Itoa(out.Session.SSHPort), "-o", "BatchMode=yes", "-o", "ConnectTimeout=3"}
					probeArgs = append(probeArgs, khFlags...)
					probeArgs = append(probeArgs, idFlags...)
					probeArgs = append(probeArgs, "root@"+out.Session.SSHHost, "true")
					if exec.Command("ssh", probeArgs...).Run() == nil {
						if fresh, fErr := fetchJSON("GET", endpoint, key, nil); fErr == nil {
							return fresh, nil
						}
						return parsed, nil
					}
				}
			}
		}
		time.Sleep(1500 * time.Millisecond)
	}
	return nil, cliError{"wait_timeout", fmt.Sprintf("timed out after %s waiting for compute session %s SSH readiness", timeout, sessionID), []string{"Check boot progress with: lmx compute logs " + sessionID}, map[string]any{"sessionId": sessionID}}
}

func handleComputeLaunch(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute launch needs your LocalMaxxing API key.")
	}
	machineID := firstNonEmpty(opt(args, "machine"), opt(args, "machine-id"), positional(args, 2))
	if machineID == "" {
		return cliError{"missing_argument", "Usage: lmx compute launch <machineId> [--template pytorch-cuda | --image IMG] [--block HOURS] [--ports 22,8888] [--ssh-key PATH]", nil, nil}
	}
	pubKey, err := readDefaultSSHPubKey(opt(args, "ssh-key"))
	if err != nil {
		return err
	}
	body := map[string]any{
		"machineId":    machineID,
		"sshPublicKey": pubKey,
	}
	if img := opt(args, "image"); img != "" {
		body["dockerImage"] = img
	} else if tpl := opt(args, "template"); tpl != "" {
		body["templateId"] = tpl
	} else {
		body["dockerImage"] = "ghcr.io/lottolottolotto/localmaxxing-compute:@auto"
	}
	if d := firstNonEmpty(opt(args, "disk"), opt(args, "disk-gb")); d != "" {
		if n, err := strconv.Atoi(d); err == nil && n > 0 {
			body["diskGb"] = n
		}
	}
	if ms := opt(args, "max-spend"); ms != "" {
		if v, err := strconv.ParseFloat(ms, 64); err == nil && v > 0 {
			body["maxSpendUsd"] = v
		}
	}
	if mm := opt(args, "max-minutes"); mm != "" {
		if n, err := strconv.Atoi(mm); err == nil && n > 0 {
			body["maxRuntimeMinutes"] = n
		}
	}
	if blk := opt(args, "block"); blk != "" {
		n, err := strconv.Atoi(blk)
		if err != nil || n < 1 || n > 720 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --block %q (must be integer hours 1-720)", blk), nil, nil}
		}
		body["blockHours"] = n
	}
	if gOpt := opt(args, "gpus"); gOpt != "" {
		n, err := strconv.Atoi(gOpt)
		if err != nil || n < 1 || n > 32 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --gpus %q (must be integer 1-32)", gOpt), nil, nil}
		}
		body["gpuCount"] = n
	}
	if portsOpt := opt(args, "ports"); portsOpt != "" {
		ports, err := parseComputePorts(portsOpt)
		if err != nil {
			return cliError{"invalid_argument", err.Error(), nil, nil}
		}
		if len(ports) > 0 {
			body["exposedPorts"] = ports
		}
	}
	envVars, err := launchEnvVars(args)
	if err != nil {
		return cliError{"invalid_argument", err.Error(), []string{"--env KEY=VALUE, --env KEY (its value in your environment) or --env-file PATH"}, nil}
	}
	if len(envVars) > 0 {
		body["envVars"] = envVars
	}
	if onStart := opt(args, "onstart"); onStart != "" {
		body["onStartScript"] = onStart
	}
	if volID := opt(args, "volume"); volID != "" {
		body["volumeId"] = volID
		if hasFlag(args, "volume-ro") {
			body["volumeReadOnly"] = true
		}
	}
	if idleOpt := opt(args, "idle-timeout"); idleOpt != "" {
		n, err := strconv.Atoi(idleOpt)
		if err != nil || n < 1 || n > 1440 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --idle-timeout %q (must be integer minutes 1-1440)", idleOpt), nil, nil}
		}
		body["idleTimeoutMinutes"] = n
	}
	if qOpt := opt(args, "queue"); qOpt != "" {
		n, err := strconv.Atoi(qOpt)
		if err != nil || n < 1 || n > 1440 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --queue %q (must be integer minutes 1-1440)", qOpt), nil, nil}
		}
		body["queueWaitMinutes"] = n
	}
	if hasFlag(args, "spot") {
		body["spot"] = true
	}
	if secs := parseSecretNamesOpt(args); len(secs) > 0 {
		body["secretNames"] = secs
	}
	if reg := opt(args, "registry"); reg != "" {
		body["registryAuthId"] = reg
	}
	if hasFlag(args, "accept-export-terms") {
		body["exportControlAttested"] = true
	}

	endpoint := apiURL(args) + "/api/compute/sessions"
	maybePrintComputeExplainOrCurl(args, "POST", endpoint, body)
	parsed, err := fetchJSON("POST", endpoint, key, body)
	if err != nil {
		return err
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Session struct {
			ID             string `json:"id"`
			Status         string `json:"status"`
			SSHCommand     string `json:"sshCommand"`
			QueuePosition  *int   `json:"queuePosition"`
			QueuedTotal    *int   `json:"queuedTotal"`
			QueueExpiresAt string `json:"queueExpiresAt"`
		} `json:"session"`
	}
	_ = json.Unmarshal(raw, &out)

	if hasFlag(args, "wait") && out.Session.ID != "" {
		waitSec := 180
		if opt(args, "volume") != "" {
			waitSec = 6 * 3600 // restoring it takes as long as its size
		}
		if wt := opt(args, "wait-timeout"); wt != "" {
			if n, wErr := strconv.Atoi(wt); wErr == nil && n > 0 {
				waitSec = n
			}
		}
		if !hasFlag(args, "json") {
			fmt.Fprintf(os.Stderr, "Waiting for session %s to finish provisioning and accept SSH...\n", out.Session.ID)
		}
		readyPayload, waitErr := waitForComputeSessionReady(args, out.Session.ID, time.Duration(waitSec)*time.Second)
		if waitErr != nil {
			return waitErr
		}
		parsed = readyPayload
		raw, _ = json.Marshal(parsed)
		_ = json.Unmarshal(raw, &out)
	}

	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	if out.Session.Status == "QUEUED" {
		posLabel := ""
		if out.Session.QueuePosition != nil {
			if out.Session.QueuedTotal != nil && *out.Session.QueuedTotal > 1 {
				posLabel = fmt.Sprintf(", #%d of %d in line", *out.Session.QueuePosition, *out.Session.QueuedTotal)
			} else {
				posLabel = fmt.Sprintf(", #%d in line", *out.Session.QueuePosition)
			}
		}
		fmt.Printf("Queued compute session %s (status: QUEUED%s — $0.00/hr while waiting)\n", out.Session.ID, posLabel)
	} else {
		fmt.Printf("Launched compute session %s (status: %s)\n", out.Session.ID, out.Session.Status)
	}
	if volID := opt(args, "volume"); volID != "" && !hasFlag(args, "volume-ro") {
		fmt.Printf("Note: /workspace is backed by portable volume %s and auto-syncs to S3 on stop.\n", volID)
	} else {
		fmt.Println("Note: /workspace is ephemeral and permanently deleted on stop (attach `--volume <id>` or back up via `lmx compute scp`).")
	}
	if out.Session.SSHCommand != "" {
		fmt.Printf("Connect: %s\n", out.Session.SSHCommand)
	} else {
		fmt.Printf("Watch boot logs or connect once RUNNING:\n  lmx compute logs %s --follow\n  lmx compute ssh %s\n", out.Session.ID, out.Session.ID)
	}
	return nil
}

func resolveComputeSSHEndpoint(args cliArgs, sessionID string) (sshHost string, sshPort int, sshHostPubKey string, status string, err error) {
	key := apiKey(args)
	if key == "" {
		return "", 0, "", "", missingAPIKey("This compute command needs your LocalMaxxing API key.")
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID), key, nil)
	if err != nil {
		return "", 0, "", "", err
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Session struct {
			Status           string `json:"status"`
			SSHHost          string `json:"sshHost"`
			SSHPort          int    `json:"sshPort"`
			SSHHostPublicKey string `json:"sshHostPublicKey"`
		} `json:"session"`
	}
	_ = json.Unmarshal(raw, &out)
	if out.Session.SSHHost == "" || out.Session.SSHPort == 0 {
		return "", 0, "", out.Session.Status, fmt.Errorf("session %s is %s and has no SSH endpoint yet", sessionID, out.Session.Status)
	}
	return out.Session.SSHHost, out.Session.SSHPort, strings.TrimSpace(out.Session.SSHHostPublicKey), out.Session.Status, nil
}

var strictHostEd25519Re = regexp.MustCompile(`^ssh-ed25519\s+([A-Za-z0-9+/=]{40,128})(\s+[A-Za-z0-9._@+-]{1,64})?$`)

// sshSessionOptions are the ssh/scp options for a session: how to reach it and which host key to expect.
func sshSessionOptions(sessionID, sshHost string, sshPort int, sshHostPubKey string) []string {
	options := sessionKnownHostsOptions(sessionID, sshHost, sshPort, sshHostPubKey)
	if !computetunnel.IsSSHHost(sessionID, sshHost, sshPort) {
		return options
	}
	self, err := os.Executable()
	if err != nil {
		self = "lmx"
	}
	// ssh expands % in the command, then a shell reads it.
	return append(options, "-o", "ProxyCommand="+strings.ReplaceAll(shellQuote(self), "%", "%%")+" compute ssh-proxy %h")
}

// handleComputeSSHProxy connects stdin and stdout to a session's SSH server through the relay's HTTPS
// address: ssh's ProxyCommand. LMX_COMPUTE_RELAY_URL names a relay that is not reached by that address.
func handleComputeSSHProxy(args cliArgs) error {
	host := positional(args, 2)
	if host == "" {
		return cliError{"missing_argument", `Usage: ssh -o ProxyCommand="lmx compute ssh-proxy %h" root@<sshHost>`, nil, nil}
	}
	relayOverride := os.Getenv("LMX_COMPUTE_RELAY_URL")
	var conn net.Conn
	var firstByte [1]byte
	hasFirstByte := false
	for attempt := 0; attempt < 5; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		c, err := computetunnel.DialSSH(ctx, host, relayOverride)
		cancel()
		if err != nil {
			if attempt < 4 {
				time.Sleep(400 * time.Millisecond)
				continue
			}
			return err
		}
		// Wait briefly for sshd's initial "SSH-2.0-..." banner byte; if the container's sshd was still
		// binding when yamux opened the stream, we get an immediate 0-byte EOF and can safely redial
		// before consuming any bytes from os.Stdin.
		_ = c.SetReadDeadline(time.Now().Add(3 * time.Second))
		n, rErr := c.Read(firstByte[:])
		_ = c.SetReadDeadline(time.Time{})
		if n == 1 {
			conn = c
			hasFirstByte = true
			break
		}
		_ = c.Close()
		if attempt == 4 {
			if rErr != nil && rErr != io.EOF {
				return rErr
			}
			return fmt.Errorf("remote sshd closed connection before banner on %s", host)
		}
		time.Sleep(400 * time.Millisecond)
	}
	defer conn.Close()
	if hasFirstByte {
		if _, err := os.Stdout.Write(firstByte[:]); err != nil {
			return nil
		}
	}
	// Either side ending ends the connection: ssh closes stdin only when it is done.
	done := make(chan error, 2)
	go func() { _, err := io.Copy(conn, os.Stdin); done <- err }()
	go func() { _, err := io.Copy(os.Stdout, conn); done <- err }()
	<-done
	return nil
}

// sessionKnownHostsOptions enforces zero-trust end-to-end SSH host key pinning (`StrictHostKeyChecking=yes`)
// whenever the control plane delivered `sshHostPublicKey` over HTTPS, defeating relay or network MITM even on first connect.
func sessionKnownHostsOptions(sessionID, sshHost string, sshPort int, sshHostPubKey string) []string {
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		base = os.TempDir()
	}
	dir := filepath.Join(base, "localmaxxing", "compute-known-hosts")
	_ = os.MkdirAll(dir, 0o700)
	khFile := filepath.Join(dir, sessionID)

	if m := strictHostEd25519Re.FindStringSubmatch(strings.TrimSpace(sshHostPubKey)); len(m) >= 2 && sshHost != "" && sshPort > 0 {
		keyPart := "ssh-ed25519 " + m[1]
		var lines strings.Builder
		fmt.Fprintf(&lines, "[%s]:%d %s\n", sshHost, sshPort, keyPart)
		if sshPort == 22 {
			fmt.Fprintf(&lines, "%s %s\n", sshHost, keyPart)
		}
		if err := os.WriteFile(khFile, []byte(lines.String()), 0o600); err == nil {
			return []string{"-o", "UserKnownHostsFile=" + khFile, "-o", "StrictHostKeyChecking=yes"}
		}
	}
	return []string{"-o", "UserKnownHostsFile=" + khFile, "-o", "StrictHostKeyChecking=accept-new"}
}

func handleComputeSSH(args cliArgs) error {
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute ssh <sessionId> [--ssh-key PATH]", nil, nil}
	}
	sshHost, sshPort, hostPub, _, err := resolveComputeSSHEndpoint(args, sessionID)
	if err != nil {
		return err
	}
	sshArgs := append([]string{"-p", strconv.Itoa(sshPort)}, sshSessionOptions(sessionID, sshHost, sshPort, hostPub)...)
	sshArgs = append(sshArgs, resolveSSHIdentityFlags(args)...)
	sshArgs = append(sshArgs, "root@"+sshHost)
	cmd := exec.Command("ssh", sshArgs...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func removeInstalledSSHConfigBlock(sessionID string) (bool, error) {
	home, err := os.UserHomeDir()
	if err != nil || home == "" || sessionID == "" {
		return false, nil
	}
	cfgPath := filepath.Join(home, ".ssh", "config")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return false, nil
	}
	beginMarker := "# BEGIN LMX COMPUTE " + sessionID
	endMarker := "# END LMX COMPUTE " + sessionID
	text := string(raw)
	bIdx := strings.Index(text, beginMarker)
	if bIdx < 0 {
		return false, nil
	}
	eIdx := strings.Index(text[bIdx:], endMarker)
	if eIdx < 0 {
		return false, nil
	}
	endPos := bIdx + eIdx + len(endMarker)
	for endPos < len(text) && (text[endPos] == '\r' || text[endPos] == '\n') {
		endPos++
	}
	updated := strings.TrimRight(text[:bIdx], "\n")
	rest := strings.TrimLeft(text[endPos:], "\n")
	if updated != "" && rest != "" {
		updated = updated + "\n\n" + rest
	} else {
		updated = updated + rest
	}
	if updated != "" && !strings.HasSuffix(updated, "\n") {
		updated += "\n"
	}
	if err := os.WriteFile(cfgPath, []byte(updated), 0o600); err != nil {
		return false, err
	}
	return true, nil
}

func handleComputeSSHConfig(args cliArgs) error {
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute ssh-config <sessionId> [--install | --remove]", nil, nil}
	}
	if hasFlag(args, "remove") {
		removed, err := removeInstalledSSHConfigBlock(sessionID)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{"removed": removed, "hostAlias": "lmx-" + sessionID})
			return nil
		}
		if removed {
			fmt.Printf("Removed Host lmx-%s from ~/.ssh/config\n", sessionID)
		} else {
			fmt.Printf("Host lmx-%s was not present in ~/.ssh/config\n", sessionID)
		}
		return nil
	}

	sshHost, sshPort, hostPub, _, err := resolveComputeSSHEndpoint(args, sessionID)
	if err != nil {
		return err
	}
	// Trigger creation of pinned known_hosts file via sessionKnownHostsOptions
	khOpts := sessionKnownHostsOptions(sessionID, sshHost, sshPort, hostPub)
	var khFile string
	strictVal := "accept-new"
	for i := 0; i+1 < len(khOpts); i++ {
		if khOpts[i] == "-o" {
			if after, ok := strings.CutPrefix(khOpts[i+1], "UserKnownHostsFile="); ok {
				khFile = after
			} else if after, ok := strings.CutPrefix(khOpts[i+1], "StrictHostKeyChecking="); ok {
				strictVal = after
			}
		}
	}
	privPath, _, _ := resolveDefaultComputeSSHKeyPair(opt(args, "ssh-key"), true)
	selfExe, err := os.Executable()
	if err != nil || selfExe == "" {
		selfExe = "lmx"
	}
	alias := "lmx-" + sessionID
	var b strings.Builder
	fmt.Fprintf(&b, "# BEGIN LMX COMPUTE %s\n", sessionID)
	fmt.Fprintf(&b, "Host %s\n", alias)
	fmt.Fprintf(&b, "  HostName %s\n", sshHost)
	fmt.Fprintf(&b, "  User root\n")
	fmt.Fprintf(&b, "  Port %d\n", sshPort)
	if computetunnel.IsSSHHost(sessionID, sshHost, sshPort) {
		fmt.Fprintf(&b, "  ProxyCommand %s compute ssh-proxy %%h\n", strings.ReplaceAll(shellQuote(selfExe), "%", "%%"))
	}
	if privPath != "" {
		fmt.Fprintf(&b, "  IdentityFile %s\n", shellQuote(privPath))
		fmt.Fprintf(&b, "  IdentitiesOnly yes\n")
	}
	if khFile != "" {
		fmt.Fprintf(&b, "  UserKnownHostsFile %s\n", shellQuote(khFile))
		fmt.Fprintf(&b, "  StrictHostKeyChecking %s\n", strictVal)
	}
	fmt.Fprintf(&b, "# END LMX COMPUTE %s\n", sessionID)
	block := b.String()

	installedPath := ""
	if hasFlag(args, "install") {
		home, hErr := os.UserHomeDir()
		if hErr != nil || home == "" {
			return fmt.Errorf("resolve home directory: %w", hErr)
		}
		sshDir := filepath.Join(home, ".ssh")
		if mkErr := os.MkdirAll(sshDir, 0o700); mkErr != nil {
			return mkErr
		}
		_, _ = removeInstalledSSHConfigBlock(sessionID)
		cfgPath := filepath.Join(sshDir, "config")
		existing, _ := os.ReadFile(cfgPath)
		prefix := strings.TrimRight(string(existing), "\n")
		var combined string
		if prefix != "" {
			combined = prefix + "\n\n" + block
		} else {
			combined = block
		}
		if wErr := os.WriteFile(cfgPath, []byte(combined), 0o600); wErr != nil {
			return wErr
		}
		installedPath = cfgPath
	}

	vscodeCmd := fmt.Sprintf("code --folder-uri vscode-remote://ssh-remote+%s/workspace", alias)
	cursorCmd := fmt.Sprintf("cursor --folder-uri vscode-remote://ssh-remote+%s/workspace", alias)
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"hostAlias":     alias,
			"configBlock":   block,
			"installedPath": installedPath,
			"vscodeCommand": vscodeCmd,
			"cursorCommand": cursorCmd,
		})
		return nil
	}
	if installedPath != "" {
		fmt.Printf("Installed SSH alias %s into %s\n", alias, installedPath)
		fmt.Printf("  Terminal: ssh %s\n", alias)
		fmt.Printf("  VS Code:  %s\n", vscodeCmd)
		fmt.Printf("  Cursor:   %s\n", cursorCmd)
		return nil
	}
	fmt.Print(block)
	fmt.Printf("\n# Tip: run `lmx compute ssh-config %s --install` to add this alias automatically for VS Code / Cursor Remote-SSH.\n", sessionID)
	return nil
}

func shellQuotePOSIX(arg string) string {
	if arg == "" {
		return "''"
	}
	safe := true
	for i := 0; i < len(arg); i++ {
		c := arg[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
			c == '_' || c == '-' || c == '.' || c == '/' || c == ':' || c == '@' || c == '%' || c == '+' || c == '=' || c == ',') {
			safe = false
			break
		}
	}
	if safe {
		return arg
	}
	return "'" + strings.ReplaceAll(arg, "'", `'\''`) + "'"
}

// formatRemoteExecCommand preserves single-string shell snippets (`lmx compute exec <id> -- 'a && b'`)
// while POSIX-quoting multi-token argv invocations (`lmx compute exec <id> -- sh -c "a && b"`) so
// OpenSSH's remote shell concatenation doesn't split quoted inner arguments.
func formatRemoteExecCommand(cmdArgs []string) string {
	if len(cmdArgs) == 0 {
		return ""
	}
	if len(cmdArgs) == 1 {
		return cmdArgs[0]
	}
	quoted := make([]string, len(cmdArgs))
	for i, a := range cmdArgs {
		quoted[i] = shellQuotePOSIX(a)
	}
	return strings.Join(quoted, " ")
}

func handleComputeExec(args cliArgs) error {
	sessionID := positional(args, 2)
	if sessionID == "" || len(args.positional) < 4 {
		return cliError{"missing_argument", "Usage: lmx compute exec <sessionId> [--via-api] [--ssh-key PATH] -- <command...>", nil, nil}
	}
	if hasFlag(args, "via-api") || !hasLocalSSHBinary() {
		key := apiKey(args)
		if key == "" {
			return missingAPIKey("lmx compute exec --via-api needs your LocalMaxxing API key.")
		}
		endpoint := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID) + "/exec"
		payload := map[string]any{
			"command":        []string{"sh", "-c", formatRemoteExecCommand(args.positional[3:])},
			"timeoutSeconds": 25,
		}
		maybePrintComputeExplainOrCurl(args, "POST", endpoint, payload)
		res, err := fetchJSON("POST", endpoint, key, payload)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") {
			printJSON(args, res)
			return nil
		}
		raw, _ := json.Marshal(res)
		var out computetunnel.ExecResponse
		_ = json.Unmarshal(raw, &out)
		if out.Stdout != "" {
			fmt.Print(out.Stdout)
		}
		if out.Stderr != "" {
			fmt.Fprint(os.Stderr, out.Stderr)
		}
		if out.ExitCode != 0 {
			return cliError{"remote_command_failed", fmt.Sprintf("command exited with status %d", out.ExitCode), nil, map[string]any{"exitCode": out.ExitCode}}
		}
		return nil
	}
	sshHost, sshPort, hostPub, _, err := resolveComputeSSHEndpoint(args, sessionID)
	if err != nil {
		return err
	}
	remoteCmd := "[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh; cd /workspace 2>/dev/null || true; " + formatRemoteExecCommand(args.positional[3:])
	sshArgs := append([]string{"-p", strconv.Itoa(sshPort)}, sshSessionOptions(sessionID, sshHost, sshPort, hostPub)...)
	sshArgs = append(sshArgs, resolveSSHIdentityFlags(args)...)
	sshArgs = append(sshArgs, "root@"+sshHost, remoteCmd)
	cmd := exec.Command("ssh", sshArgs...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func resolveSSHIdentityFlags(args cliArgs) []string {
	priv, _, err := resolveDefaultComputeSSHKeyPair(opt(args, "ssh-key"), false)
	if err == nil && priv != "" {
		return []string{"-i", priv}
	}
	return nil
}

func parseComputeSCPTarget(spec string) (sessionID string, remotePath string, isRemote bool) {
	colon := strings.Index(spec, ":")
	if colon <= 0 {
		return "", spec, false
	}
	prefix := spec[:colon]
	if strings.Contains(prefix, "/") || strings.Contains(prefix, "\\") {
		return "", spec, false
	}
	return prefix, spec[colon+1:], true
}

func handleComputeSCP(args cliArgs) error {
	src := positional(args, 2)
	dst := positional(args, 3)
	if src == "" || dst == "" {
		return cliError{"missing_argument", "Usage: lmx compute scp <localPath> <sessionId>:/workspace/path  OR  lmx compute scp <sessionId>:/workspace/path <localPath>", nil, nil}
	}
	srcSID, srcPath, srcRemote := parseComputeSCPTarget(src)
	dstSID, dstPath, dstRemote := parseComputeSCPTarget(dst)
	if srcRemote == dstRemote {
		return cliError{"invalid_argument", "Exactly one of <src> or <dst> must be a remote <sessionId>:/path target.", nil, nil}
	}
	sid := srcSID
	if dstRemote {
		sid = dstSID
	}
	sshHost, sshPort, hostPub, _, err := resolveComputeSSHEndpoint(args, sid)
	if err != nil {
		return err
	}
	scpSrc := src
	scpDst := dst
	if srcRemote {
		scpSrc = fmt.Sprintf("root@%s:%s", sshHost, srcPath)
	}
	if dstRemote {
		scpDst = fmt.Sprintf("root@%s:%s", sshHost, dstPath)
	}
	scpArgs := append([]string{"-r", "-P", strconv.Itoa(sshPort)}, sshSessionOptions(sid, sshHost, sshPort, hostPub)...)
	scpArgs = append(scpArgs, resolveSSHIdentityFlags(args)...)
	scpArgs = append(scpArgs, scpSrc, scpDst)
	cmd := exec.Command("scp", scpArgs...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func handleComputeLogs(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute logs needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute logs <sessionId> [--follow]", nil, nil}
	}
	follow := hasFlag(args, "follow") || hasFlag(args, "f")
	endpoint := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID) + "/logs"
	var lastPrinted string
	for {
		parsed, err := fetchJSON("GET", endpoint, key, nil)
		if err != nil {
			return err
		}
		if hasFlag(args, "json") && !follow {
			printJSON(args, parsed)
			return nil
		}
		raw, _ := json.Marshal(parsed)
		var out struct {
			Status        string `json:"status"`
			FailureReason string `json:"failureReason"`
			Logs          string `json:"logs"`
		}
		_ = json.Unmarshal(raw, &out)
		if out.Logs != lastPrinted {
			if lastPrinted != "" && strings.HasPrefix(out.Logs, lastPrinted) {
				fmt.Print(out.Logs[len(lastPrinted):])
			} else if out.Logs != "" {
				if lastPrinted != "" {
					fmt.Println("\n--- log refresh ---")
				}
				fmt.Print(out.Logs)
				if !strings.HasSuffix(out.Logs, "\n") {
					fmt.Println()
				}
			}
			lastPrinted = out.Logs
		}
		if !follow || out.Status == "STOPPED" || out.Status == "FAILED" {
			if lastPrinted == "" {
				fmt.Printf("(no container logs reported yet; session status: %s)\n", out.Status)
			}
			return nil
		}
		time.Sleep(3 * time.Second)
	}
}

func handleComputeStop(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute stop needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute stop <sessionId> [--wait] [--discard]", nil, nil}
	}
	discard := hasFlag(args, "discard")
	parsed, err := fetchJSON("POST", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID)+"/stop", key, map[string]any{"discardVolumeChanges": discard})
	if err != nil {
		return err
	}
	_, _ = removeInstalledSSHConfigBlock(sessionID)
	stopped, saved := false, false
	if hasFlag(args, "wait") {
		deadline := time.Now().Add(volumeWaitLimit(args))
		statusURL := apiURL(args) + "/api/compute/sessions/" + url.PathEscape(sessionID)
		lastSaveError := ""
		printer := transferPrinter{json: hasFlag(args, "json")}
		for time.Now().Before(deadline) {
			sParsed, sErr := fetchJSON("GET", statusURL, key, nil)
			if sErr == nil {
				sRaw, _ := json.Marshal(sParsed)
				var sOut struct {
					Session struct {
						Status             string `json:"status"`
						EphemeralWorkspace bool   `json:"ephemeralWorkspace"`

						Transfer *transferReport `json:"transfer"`

						Volume *struct {
							LastSyncError string `json:"lastSyncError"`
						} `json:"volume"`
					} `json:"session"`
				}
				_ = json.Unmarshal(sRaw, &sOut)
				printer.print(sOut.Session.Transfer)
				saveError := ""
				if sOut.Session.Volume != nil {
					saveError = sOut.Session.Volume.LastSyncError
				}
				if sOut.Session.Status == "STOPPED" || sOut.Session.Status == "FAILED" {
					if saveError != "" {
						return cliError{"volume_not_saved", "the session stopped without saving its volume: " + saveError, nil, map[string]any{"sessionId": sessionID}}
					}
					parsed, stopped, saved = sParsed, true, !sOut.Session.EphemeralWorkspace
					break
				}
				if saveError != "" && saveError != lastSaveError {
					fmt.Fprintf(os.Stderr, "Not saved yet, the host keeps trying: %s\n", saveError)
				}
				lastSaveError = saveError
			}
			time.Sleep(1500 * time.Millisecond)
		}
		if !stopped {
			return cliError{"wait_timeout", "the session is still stopping: its volume is being saved", []string{"Its container is no longer billed. See: lmx compute status " + sessionID}, map[string]any{"sessionId": sessionID}}
		}
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	if stopped {
		if saved {
			fmt.Printf("Compute session %s stopped; /workspace is saved to its volume.\n", sessionID)
		} else {
			fmt.Printf("Compute session %s stopped.\n", sessionID)
		}
		return nil
	}
	fmt.Printf("Stop requested for compute session %s (any attached writable volume will sync to S3 before teardown).\n", sessionID)
	return nil
}

type detectedHostSpecs struct {
	GPUModel             string
	GPUCount             int
	VRAMGb               int
	AcceleratorType      string
	DriverVersion        string
	PCIeGen              int
	PCIeWidth            int
	DetectedGPUs         []map[string]any
	TotalBoxAccelerators int
	CPUCores             int
	RAMGb                int
	DiskGb               int
}

type ttSMIDeviceInfo struct {
	BoardInfo struct {
		BoardType string `json:"board_type"`
		BusID     string `json:"bus_id"`
	} `json:"board_info"`
	Telemetry struct {
		Power           string `json:"power"`
		AsicTemperature string `json:"asic_temperature"`
		FanSpeed        string `json:"fan_speed"`
		Aiclk           string `json:"aiclk"`
	} `json:"telemetry"`
}

type ttSMISnapshotData struct {
	DeviceInfo []ttSMIDeviceInfo `json:"device_info"`
}

// listTenstorrentDevNodes returns strictly numeric character device nodes (`/dev/tenstorrent/0`, `/dev/tenstorrent/1`, ...),
// ignoring subdirectories like `/dev/tenstorrent/by-id`.
func listTenstorrentDevNodes() []string {
	entries, err := os.ReadDir("/dev/tenstorrent")
	if err != nil {
		return nil
	}
	var nodes []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if _, err := strconv.Atoi(name); err == nil {
			nodes = append(nodes, filepath.Join("/dev/tenstorrent", name))
		}
	}
	return nodes
}

func findTTSMIBinary() string {
	if p, err := exec.LookPath("tt-smi"); err == nil && p != "" {
		return p
	}
	var homes []string
	if home, _ := os.UserHomeDir(); home != "" {
		homes = append(homes, home)
	}
	if u, err := user.Current(); err == nil && u.HomeDir != "" && (len(homes) == 0 || homes[0] != u.HomeDir) {
		homes = append(homes, u.HomeDir)
	}
	for _, h := range homes {
		for _, sub := range []string{".local/bin/tt-smi", ".tenstorrent-venv/bin/tt-smi"} {
			cand := filepath.Join(h, sub)
			if _, err := os.Stat(cand); err == nil {
				return cand
			}
		}
	}
	if _, err := os.Stat("/usr/local/bin/tt-smi"); err == nil {
		return "/usr/local/bin/tt-smi"
	}
	return ""
}

func parseTTSMISnapshot(raw []byte) (*ttSMISnapshotData, error) {
	s := string(raw)
	start := strings.Index(s, "{")
	end := strings.LastIndex(s, "}")
	if start < 0 || end <= start {
		return nil, fmt.Errorf("no JSON object in tt-smi output")
	}
	var snap ttSMISnapshotData
	if err := json.Unmarshal([]byte(s[start:end+1]), &snap); err != nil {
		return nil, err
	}
	return &snap, nil
}

func runTTSMISnapshot() *ttSMISnapshotData {
	bin := findTTSMIBinary()
	if bin == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "-s").Output()
	if err != nil || len(out) == 0 {
		return nil
	}
	snap, err := parseTTSMISnapshot(out)
	if err != nil {
		return nil
	}
	return snap
}

func tenstorrentBoardModelAndGb(boardType string) (model string, vramGbPerAsic int) {
	bt := strings.ToLower(strings.TrimSpace(boardType))
	switch {
	case strings.HasPrefix(bt, "p150"):
		return "Tenstorrent Blackhole P150", 32
	case strings.HasPrefix(bt, "p100"):
		return "Tenstorrent Blackhole P100", 28
	case strings.HasPrefix(bt, "p300"):
		return "Tenstorrent Blackhole P300", 32
	case strings.HasPrefix(bt, "n300"):
		return "Tenstorrent Wormhole N300", 12
	case strings.HasPrefix(bt, "n150"):
		return "Tenstorrent Wormhole N150", 12
	default:
		return "Tenstorrent Blackhole", 32
	}
}

func tenstorrentChipsPerPhysicalCard(boardType string) int {
	bt := strings.ToLower(strings.TrimSpace(boardType))
	switch {
	case strings.HasPrefix(bt, "p300"), strings.HasPrefix(bt, "n300"):
		return 2
	default:
		return 1
	}
}

type tenstorrentAsicInfo struct {
	ChipIndex int
	DevNode   string
	BoardType string
	Serial    string
	FWVer     string
	PCIeGen   int
	PCIeWidth int
	TempC     float64
	HasTemp   bool
	Watts     float64
	HasWatts  bool
}

type tenstorrentPhysicalCard struct {
	CardIndex int
	Model     string
	VRAMGb    int
	Serial    string
	FWVer     string
	PCIeGen   int
	PCIeWidth int
	DevNodes  []string
	ChipIDs   []int
	TempC     float64
	HasTemp   bool
	Watts     float64
	HasWatts  bool
}

func parseSysfsPCIeSpeedGen(raw string) int {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case strings.HasPrefix(s, "32.0") || strings.HasPrefix(s, "32 "):
		return 5
	case strings.HasPrefix(s, "16.0") || strings.HasPrefix(s, "16 "):
		return 4
	case strings.HasPrefix(s, "8.0") || strings.HasPrefix(s, "8 "):
		return 3
	case strings.HasPrefix(s, "5.0") || strings.HasPrefix(s, "5 "):
		return 2
	case strings.HasPrefix(s, "2.5"):
		return 1
	default:
		return 0
	}
}

func readTenstorrentAsicsSysfs() []tenstorrentAsicInfo {
	ttNodes := listTenstorrentDevNodes()
	if len(ttNodes) == 0 {
		return nil
	}
	readTrim := func(p string) string {
		b, err := os.ReadFile(p)
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(b))
	}
	out := make([]tenstorrentAsicInfo, 0, len(ttNodes))
	for _, dev := range ttNodes {
		idx, err := strconv.Atoi(filepath.Base(dev))
		if err != nil {
			continue
		}
		sysDir := fmt.Sprintf("/sys/class/tenstorrent/tenstorrent!%d", idx)
		info := tenstorrentAsicInfo{
			ChipIndex: idx,
			DevNode:   dev,
			BoardType: readTrim(filepath.Join(sysDir, "tt_card_type")),
			Serial:    readTrim(filepath.Join(sysDir, "tt_serial")),
			FWVer:     readTrim(filepath.Join(sysDir, "tt_fw_bundle_ver")),
		}
		gen := parseSysfsPCIeSpeedGen(readTrim(filepath.Join(sysDir, "device", "max_link_speed")))
		if gen == 0 {
			gen = parseSysfsPCIeSpeedGen(readTrim(filepath.Join(sysDir, "device", "current_link_speed")))
		}
		info.PCIeGen = gen
		if w, wErr := strconv.Atoi(readTrim(filepath.Join(sysDir, "device", "current_link_width"))); wErr == nil && w > 0 {
			info.PCIeWidth = w
		}
		hwmons, _ := filepath.Glob(filepath.Join(sysDir, "device", "hwmon", "hwmon*"))
		for _, hm := range hwmons {
			if tRaw := readTrim(filepath.Join(hm, "temp1_input")); tRaw != "" {
				if milliC, tErr := strconv.ParseFloat(tRaw, 64); tErr == nil && milliC > 0 {
					info.TempC = milliC / 1000.0
					info.HasTemp = true
				}
			}
			if pRaw := readTrim(filepath.Join(hm, "power1_input")); pRaw != "" {
				if microW, pErr := strconv.ParseFloat(pRaw, 64); pErr == nil && microW >= 0 {
					info.Watts = microW / 1_000_000.0
					info.HasWatts = true
				}
			}
		}
		out = append(out, info)
	}
	return out
}

// groupTenstorrentAsicsIntoCards groups individual ASIC character devices (/dev/tenstorrent/<N>)
// into physical PCIe boards (e.g. a QuietBox 2 P300c board carries two 32 GB Blackhole ASICs sharing
// one PCB serial and 64 GB GDDR6 total). Renting 1 P300 card allocates both ASICs of that physical board.
func groupTenstorrentAsicsIntoCards(asics []tenstorrentAsicInfo) []tenstorrentPhysicalCard {
	if len(asics) == 0 {
		return nil
	}
	var cards []tenstorrentPhysicalCard
	serialIdx := map[string]int{}
	for _, a := range asics {
		model, perAsicGb := tenstorrentBoardModelAndGb(a.BoardType)
		chipsPerCard := tenstorrentChipsPerPhysicalCard(a.BoardType)

		merged := false
		if a.Serial != "" {
			if ci, ok := serialIdx[a.Serial]; ok && len(cards[ci].ChipIDs) < max(chipsPerCard, 2) {
				c := &cards[ci]
				c.VRAMGb += perAsicGb
				c.PCIeWidth += a.PCIeWidth
				if a.PCIeGen > 0 && (c.PCIeGen == 0 || a.PCIeGen < c.PCIeGen) {
					c.PCIeGen = a.PCIeGen
				}
				c.DevNodes = append(c.DevNodes, a.DevNode)
				c.ChipIDs = append(c.ChipIDs, a.ChipIndex)
				if a.HasTemp && (!c.HasTemp || a.TempC > c.TempC) {
					c.TempC, c.HasTemp = a.TempC, true
				}
				if a.HasWatts {
					c.Watts += a.Watts
					c.HasWatts = true
				}
				merged = true
			}
		} else if chipsPerCard > 1 && len(cards) > 0 {
			last := &cards[len(cards)-1]
			if last.Serial == "" && last.Model == model && len(last.ChipIDs) < chipsPerCard {
				last.VRAMGb += perAsicGb
				last.PCIeWidth += a.PCIeWidth
				last.DevNodes = append(last.DevNodes, a.DevNode)
				last.ChipIDs = append(last.ChipIDs, a.ChipIndex)
				if a.HasTemp && (!last.HasTemp || a.TempC > last.TempC) {
					last.TempC, last.HasTemp = a.TempC, true
				}
				if a.HasWatts {
					last.Watts += a.Watts
					last.HasWatts = true
				}
				merged = true
			}
		}
		if !merged {
			ci := len(cards)
			cards = append(cards, tenstorrentPhysicalCard{
				CardIndex: ci,
				Model:     model,
				VRAMGb:    perAsicGb,
				Serial:    a.Serial,
				FWVer:     a.FWVer,
				PCIeGen:   a.PCIeGen,
				PCIeWidth: a.PCIeWidth,
				DevNodes:  []string{a.DevNode},
				ChipIDs:   []int{a.ChipIndex},
				TempC:     a.TempC,
				HasTemp:   a.HasTemp,
				Watts:     a.Watts,
				HasWatts:  a.HasWatts,
			})
			if a.Serial != "" {
				serialIdx[a.Serial] = ci
			}
		}
	}
	return cards
}

func listTenstorrentPhysicalCards() []tenstorrentPhysicalCard {
	asics := readTenstorrentAsicsSysfs()
	if len(asics) == 0 {
		return nil
	}
	needFallback := false
	for _, a := range asics {
		if a.BoardType == "" {
			needFallback = true
			break
		}
	}
	if needFallback && !tenstorrentDevicesInUseOnHost() {
		if snap := runTTSMISnapshot(); snap != nil {
			for i := range asics {
				if i < len(snap.DeviceInfo) && asics[i].BoardType == "" {
					asics[i].BoardType = snap.DeviceInfo[i].BoardInfo.BoardType
				}
			}
		}
	}
	return groupTenstorrentAsicsIntoCards(asics)
}

func parsePageableRAMGbFromMeminfo(raw string) int {
	var memTotalKb, hugetlbKb int64
	for _, line := range strings.Split(raw, "\n") {
		switch {
		case strings.HasPrefix(line, "MemTotal:"):
			if fields := strings.Fields(line); len(fields) >= 2 {
				memTotalKb, _ = strconv.ParseInt(fields[1], 10, 64)
			}
		case strings.HasPrefix(line, "Hugetlb:"):
			if fields := strings.Fields(line); len(fields) >= 2 {
				hugetlbKb, _ = strconv.ParseInt(fields[1], 10, 64)
			}
		}
	}
	if memTotalKb <= 0 {
		return 16
	}
	pageableKb := memTotalKb - hugetlbKb
	if pageableKb < 1024*1024 {
		pageableKb = memTotalKb
	}
	return max(1, int(pageableKb/(1024*1024)))
}

func countLocalCUDAGPUs() int {
	out, err := exec.Command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").Output()
	if err != nil || len(out) == 0 {
		return 0
	}
	n := 0
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n
}

func detectLocalComputeSpecs() detectedHostSpecs {
	return detectLocalComputeSpecsFor("")
}

func detectLocalComputeSpecsFor(preferredAccel string) detectedHostSpecs {
	pref := strings.ToLower(strings.TrimSpace(preferredAccel))
	freeDisk := int(hostFreeDiskGb())
	allocDisk := 50
	if freeDisk > 0 {
		allocDisk = max(5, freeDisk-5)
	}
	ttCards := listTenstorrentPhysicalCards()
	cudaCount := countLocalCUDAGPUs()
	specs := detectedHostSpecs{
		GPUModel:             "CPU",
		GPUCount:             1,
		VRAMGb:               8,
		AcceleratorType:      "cpu",
		TotalBoxAccelerators: max(1, cudaCount+len(ttCards)),
		CPUCores:             runtime.NumCPU(),
		RAMGb:                16,
		DiskGb:               allocDisk,
	}

	detectTenstorrent := func() bool {
		if len(ttCards) == 0 {
			return false
		}
		totalGb := 0
		var minGen, minWidth int
		var fwVer string
		cards := make([]map[string]any, 0, len(ttCards))
		for _, c := range ttCards {
			totalGb += c.VRAMGb
			if fwVer == "" && c.FWVer != "" {
				fwVer = c.FWVer
			}
			if c.PCIeGen > 0 && (minGen == 0 || c.PCIeGen < minGen) {
				minGen = c.PCIeGen
			}
			if c.PCIeWidth > 0 && (minWidth == 0 || c.PCIeWidth < minWidth) {
				minWidth = c.PCIeWidth
			}
			cards = append(cards, map[string]any{"name": c.Model, "vramGb": c.VRAMGb})
		}
		specs.GPUModel = ttCards[0].Model
		specs.GPUCount = len(ttCards)
		specs.VRAMGb = max(1, totalGb)
		specs.AcceleratorType = "tenstorrent"
		specs.DriverVersion = fwVer
		specs.PCIeGen = minGen
		specs.PCIeWidth = minWidth
		specs.DetectedGPUs = cards
		return true
	}

	detectCUDA := func() bool {
		out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.current", "--format=csv,noheader,nounits").Output()
		if err != nil {
			out, err = exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").Output()
			if err != nil {
				out, err = exec.Command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").Output()
				if err != nil {
					return false
				}
			}
		}
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		var totalMB int
		var name, driverVer string
		var minGen, minWidth int
		var cards []map[string]any
		count := 0
		for _, line := range lines {
			parts := strings.Split(line, ",")
			if len(parts) < 2 {
				continue
			}
			cardName := strings.TrimSpace(parts[0])
			if name == "" {
				name = cardName
			}
			var cardMB int
			if mb, err := strconv.Atoi(strings.TrimSpace(parts[1])); err == nil {
				cardMB = mb
				totalMB += mb
			}
			if driverVer == "" && len(parts) >= 3 {
				driverVer = strings.TrimSpace(parts[2])
			}
			if len(parts) >= 5 {
				if g, err := strconv.Atoi(strings.TrimSpace(parts[3])); err == nil && g > 0 && (minGen == 0 || g < minGen) {
					minGen = g
				}
				if w, err := strconv.Atoi(strings.TrimSpace(parts[4])); err == nil && w > 0 && (minWidth == 0 || w < minWidth) {
					minWidth = w
				}
			}
			cards = append(cards, map[string]any{
				"name":   cardName,
				"vramGb": max(1, (cardMB+512)/1024),
			})
			count++
		}
		if count > 0 && name != "" {
			specs.GPUModel = name
			specs.GPUCount = count
			specs.VRAMGb = max(1, (totalMB+512)/1024)
			specs.AcceleratorType = "cuda"
			specs.DriverVersion = driverVer
			specs.PCIeGen = minGen
			specs.PCIeWidth = minWidth
			specs.DetectedGPUs = cards
			return true
		}
		return false
	}

	detectAppleMetal := func() bool {
		if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
			return false
		}
		hw := map[string]any{"cpu": detectCPU()}
		applyAppleHardware(hw)
		chipName, _ := hw["cpu"].(string)
		if chipName == "" {
			chipName = "Apple Silicon"
		}
		memGb, _ := hw["unifiedMemoryGb"].(int)
		if memGb <= 0 {
			memGb = max(8, hostRAMGb())
		}
		specs.GPUModel = chipName
		specs.GPUCount = 1
		specs.VRAMGb = memGb
		specs.AcceleratorType = "metal"
		specs.DetectedGPUs = []map[string]any{{"name": chipName, "vramGb": memGb}}
		return true
	}

	switch pref {
	case "tenstorrent", "tt":
		detectTenstorrent()
	case "cuda", "nvidia":
		detectCUDA()
	case "metal", "apple":
		detectAppleMetal()
	case "cpu":
		// Keep CPU defaults.
	default:
		if !detectCUDA() && !detectTenstorrent() {
			detectAppleMetal()
		}
	}
	if specs.TotalBoxAccelerators < specs.GPUCount {
		specs.TotalBoxAccelerators = max(1, specs.GPUCount)
	}

	// Detect pageable system RAM from /proc/meminfo on Linux (excluding pinned Hugetlb pages), or sysctl hw.memsize on macOS.
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		specs.RAMGb = parsePageableRAMGbFromMeminfo(string(b))
	} else if gb := hostRAMGb(); gb > 0 {
		specs.RAMGb = gb
	}
	return specs
}

const (
	computeBridgeName   = "lmx-compute"
	computeBridgeIfName = "lmx-compute0"
)

var (
	computeWorkspaceRoot = "/tmp/lmx-compute-workspaces"
	// Store sparse loopback .ext4 disk images on persistent disk (/var/tmp), never RAM-backed /tmp tmpfs.
	computeDiskImageRoot = "/var/tmp/lmx-compute-disks"
)

// allocatablePodResources reserves host OS headroom and, on hybrid multi-accelerator boxes
// (e.g. RTX 3090 + Blackhole P150 running dual host daemons), proportionally partitions default
// CPU cores, pageable RAM, and scratch disk across all present accelerator cards so concurrent
// rentals never overcommit host RAM or fill the root filesystem.
func allocatablePodResources(specs detectedHostSpecs, overrideCores, overrideRAMGb, overrideDiskGb int) (cores int, ramGb int, shmGb int, diskGb int) {
	totalCards := max(1, max(specs.GPUCount, specs.TotalBoxAccelerators))
	thisCards := max(1, specs.GPUCount)

	reserveCores := max(2, specs.CPUCores/8)
	poolCores := max(1, specs.CPUCores-reserveCores)
	if overrideCores > 0 {
		cores = min(overrideCores, max(1, specs.CPUCores-1))
	} else {
		cores = max(1, (poolCores*thisCards)/totalCards)
	}

	reserveRAM := max(4, specs.RAMGb/8)
	poolRAM := max(2, specs.RAMGb-reserveRAM)
	if overrideRAMGb > 0 {
		ramGb = min(overrideRAMGb, max(1, specs.RAMGb-2))
	} else {
		ramGb = max(2, (poolRAM*thisCards)/totalCards)
	}

	poolDisk := max(5, specs.DiskGb)
	if overrideDiskGb > 0 {
		diskGb = max(5, overrideDiskGb)
	} else {
		diskGb = max(5, (poolDisk*thisCards)/totalCards)
	}

	shmGb = max(1, min(16, ramGb/4))
	return cores, ramGb, shmGb, diskGb
}

func ensureComputeNetwork() error {
	if err := exec.Command("docker", "network", "inspect", computeBridgeName).Run(); err == nil {
		return nil
	}
	out, err := exec.Command(
		"docker", "network", "create",
		"--driver", "bridge",
		"--opt", "com.docker.network.bridge.name="+computeBridgeIfName,
		"--opt", "com.docker.network.bridge.enable_icc=false",
		computeBridgeName,
	).CombinedOutput()
	if err != nil {
		return fmt.Errorf("create docker network %s: %v (%s)", computeBridgeName, err, strings.TrimSpace(string(out)))
	}
	return nil
}

const computeFirewallMarkerVersion = "v3-strict-top-chain"

// handleComputeSetupFirewall installs idempotent top-of-chain IPv4 (iptables) and IPv6 (ip6tables) rules:
// 1. DOCKER-USER position 1 -> LMX-COMPUTE-FWD (strictly ABOVE Docker's default `-j RETURN`):
//    blocks all RFC1918, link-local, Tailscale CGNAT (100.64.0.0/10), loopback, multicast/broadcast, and SMTP/SMB/mDNS abuse ports from lmx-compute0.
// 2. INPUT position 1 -> LMX-COMPUTE-IN (strictly ABOVE any host SSH / UFW ACCEPT rules):
//    blocks 100% of new connections from lmx-compute0 to any host IP (protecting host sshd, vLLM, emx, Tailscale, etc.).
// 3. IPv6 INPUT & FORWARD / DOCKER-USER -> blocks all IPv6 traffic from lmx-compute0.
func handleComputeSetupFirewall(args cliArgs) error {
	if runtime.GOOS == "darwin" {
		return handleComputeSetupFirewallDarwin(args)
	}
	if err := ensureComputeNetwork(); err != nil {
		return err
	}
	if _, err := exec.LookPath("iptables"); err != nil {
		return fmt.Errorf("iptables not found on PATH: %w", err)
	}
	runIpt := func(bin string, args ...string) error {
		if out, err := exec.Command(bin, args...).CombinedOutput(); err != nil {
			return fmt.Errorf("%s %s failed (run with sudo): %v (%s)", bin, strings.Join(args, " "), err, strings.TrimSpace(string(out)))
		}
		return nil
	}

	// Build dedicated IPv4 sub-chains and jump to them at position 1 of DOCKER-USER and INPUT.
	_ = exec.Command("iptables", "-N", "LMX-COMPUTE-FWD").Run()
	if err := runIpt("iptables", "-F", "LMX-COMPUTE-FWD"); err != nil {
		return err
	}
	if err := runIpt("iptables", "-A", "LMX-COMPUTE-FWD", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "RETURN"); err != nil {
		return err
	}
	for _, cidr := range []string{
		"10.0.0.0/8",
		"172.16.0.0/12",
		"192.168.0.0/16",
		"169.254.0.0/16",
		"100.64.0.0/10",
		"127.0.0.0/8",
		"224.0.0.0/4",
		"240.0.0.0/4",
	} {
		if err := runIpt("iptables", "-A", "LMX-COMPUTE-FWD", "-d", cidr, "-j", "DROP"); err != nil {
			return err
		}
	}
	for _, port := range []string{"25", "465", "587", "135", "137:139", "445"} {
		if err := runIpt("iptables", "-A", "LMX-COMPUTE-FWD", "-p", "tcp", "--dport", port, "-j", "DROP"); err != nil {
			return err
		}
	}
	for _, udpPort := range []string{"137:139", "5353"} {
		if err := runIpt("iptables", "-A", "LMX-COMPUTE-FWD", "-p", "udp", "--dport", udpPort, "-j", "DROP"); err != nil {
			return err
		}
	}
	if err := runIpt("iptables", "-A", "LMX-COMPUTE-FWD", "-j", "RETURN"); err != nil {
		return err
	}

	_ = exec.Command("iptables", "-N", "LMX-COMPUTE-IN").Run()
	if err := runIpt("iptables", "-F", "LMX-COMPUTE-IN"); err != nil {
		return err
	}
	if err := runIpt("iptables", "-A", "LMX-COMPUTE-IN", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"); err != nil {
		return err
	}
	if err := runIpt("iptables", "-A", "LMX-COMPUTE-IN", "-j", "DROP"); err != nil {
		return err
	}

	// Ensure jumps sit strictly at position 1 of DOCKER-USER (above Docker's `-j RETURN`) and INPUT (above host SSH/UFW ACCEPTs).
	for exec.Command("iptables", "-D", "DOCKER-USER", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-FWD").Run() == nil {
	}
	if err := runIpt("iptables", "-I", "DOCKER-USER", "1", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-FWD"); err != nil {
		return err
	}
	for exec.Command("iptables", "-D", "INPUT", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-IN").Run() == nil {
	}
	if err := runIpt("iptables", "-I", "INPUT", "1", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-IN"); err != nil {
		return err
	}

	// Also disable IPv6 in-kernel on lmx-compute0 (eliminating link-local fe80:: entirely) and isolate via ip6tables.
	_ = os.WriteFile("/proc/sys/net/ipv6/conf/"+computeBridgeIfName+"/disable_ipv6", []byte("1\n"), 0o644)
	if _, err6 := exec.LookPath("ip6tables"); err6 == nil {
		_ = exec.Command("ip6tables", "-N", "LMX-COMPUTE6-IN").Run()
		_ = exec.Command("ip6tables", "-F", "LMX-COMPUTE6-IN").Run()
		_ = exec.Command("ip6tables", "-A", "LMX-COMPUTE6-IN", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT").Run()
		_ = exec.Command("ip6tables", "-A", "LMX-COMPUTE6-IN", "-j", "DROP").Run()
		for exec.Command("ip6tables", "-D", "INPUT", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE6-IN").Run() == nil {
		}
		_ = exec.Command("ip6tables", "-I", "INPUT", "1", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE6-IN").Run()

		_ = exec.Command("ip6tables", "-N", "LMX-COMPUTE6-FWD").Run()
		_ = exec.Command("ip6tables", "-F", "LMX-COMPUTE6-FWD").Run()
		_ = exec.Command("ip6tables", "-A", "LMX-COMPUTE6-FWD", "-j", "DROP").Run()
		for _, chain6 := range []string{"DOCKER-USER", "FORWARD"} {
			if exec.Command("ip6tables", "-L", chain6, "-n").Run() == nil {
				for exec.Command("ip6tables", "-D", chain6, "-i", computeBridgeIfName, "-j", "LMX-COMPUTE6-FWD").Run() == nil {
				}
				_ = exec.Command("ip6tables", "-I", chain6, "1", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE6-FWD").Run()
			}
		}
	}

	// Ensure hugetlbfs roots allow non-root host daemons to create isolated 0700 per-session subdirectories,
	// and pre-allocate at least 2 GiB of 1G hugepages per Tenstorrent ASIC on >=64 GB RAM hosts so concurrent
	// multi-card Blackhole pods never starve each other of pinned NOC DMA buffers.
	for _, hp := range []string{"/dev/hugepages", "/dev/hugepages-1G"} {
		if st, stErr := os.Stat(hp); stErr == nil && st.IsDir() {
			_ = os.Chmod(hp, os.ModeSticky|0o777)
		}
	}
	if ttNodes := listTenstorrentDevNodes(); len(ttNodes) > 0 {
		if memRaw, mErr := os.ReadFile("/proc/meminfo"); mErr == nil && parsePageableRAMGbFromMeminfo(string(memRaw)) >= 64 {
			nrPath := "/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
			if curRaw, hErr := os.ReadFile(nrPath); hErr == nil {
				cur, _ := strconv.Atoi(strings.TrimSpace(string(curRaw)))
				want := len(ttNodes) * 2
				if cur < want {
					_ = os.WriteFile(nrPath, []byte(strconv.Itoa(want)+"\n"), 0o644)
				}
			}
		}
	}

	// Record versioned boot-scoped marker in /run (tmpfs, auto-cleared on reboot) so non-root `lmx compute host`
	// can verify that the v3 top-of-chain IPv4 + IPv6 firewall rule set is active.
	marker := fmt.Sprintf("%s %s\n", computeFirewallMarkerVersion, time.Now().UTC().Format(time.RFC3339))
	_ = os.WriteFile("/run/lmx-compute-firewall.ok", []byte(marker), 0o644)

	fmt.Printf("Firewall active on %s (v3 top-of-chain IPv4+IPv6): blocked host INPUT, RFC1918/link-local/Tailscale-CGNAT egress, and SMTP/SMB/mDNS abuse ports; public internet allowed.\n", computeBridgeIfName)
	return nil
}

func checkComputeFirewallActive() bool {
	if runtime.GOOS == "darwin" {
		return checkComputeFirewallActiveDarwin()
	}
	// Direct iptables check if running with CAP_NET_ADMIN: verify top-of-chain LMX-COMPUTE-FWD and LMX-COMPUTE-IN jumps exist,
	// and that LMX-COMPUTE-FWD sits ABOVE `-A DOCKER-USER -j RETURN`.
	if exec.Command("iptables", "-C", "DOCKER-USER", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-FWD").Run() == nil &&
		exec.Command("iptables", "-C", "INPUT", "-i", computeBridgeIfName, "-j", "LMX-COMPUTE-IN").Run() == nil {
		if out, err := exec.Command("iptables", "-S", "DOCKER-USER").Output(); err == nil {
			s := string(out)
			fwdIdx := strings.Index(s, "LMX-COMPUTE-FWD")
			retIdx := strings.Index(s, "-A DOCKER-USER -j RETURN")
			if fwdIdx >= 0 && (retIdx < 0 || fwdIdx < retIdx) {
				return true
			}
		}
	}
	// Versioned boot-scoped marker written by `sudo lmx compute setup-firewall` in /run (cleared automatically on reboot).
	if b, err := os.ReadFile("/run/lmx-compute-firewall.ok"); err == nil {
		if strings.HasPrefix(strings.TrimSpace(string(b)), computeFirewallMarkerVersion) {
			return true
		}
	}
	return false
}

func isApprovedComputeTemplateImage(img string) bool {
	low := strings.ToLower(strings.TrimSpace(img))
	switch low {
	case "ubuntu:24.04", "ubuntu:22.04", "debian:bookworm-slim", "alpine:3.20":
		return true
	}
	// Only verified PUBLIC upstream / official template prefixes may use the local Docker cache without
	// re-verifying remote registry pull authorization. Never include host-local private prefixes here!
	approvedPrefixes := []string{
		"pytorch/pytorch:",
		"unsloth/unsloth:",
		"vllm/vllm-openai:",
		"jupyter/scipy-notebook:",
		"ghcr.io/tenstorrent/",
		"ghcr.io/cirruslabs/macos-",
		"ghcr.io/lottolottolotto/localmaxxing-compute:",
		"nvidia/cuda:",
		"rocm/pytorch:",
	}
	for _, p := range approvedPrefixes {
		if strings.HasPrefix(low, p) {
			return true
		}
	}
	return false
}

func hostFreeDiskGb() int64 {
	return hostFreeDiskBytes() / (1024 * 1024 * 1024)
}

func readContainerSSHFingerprintOnce(containerID string) string {
	if containerID == "" {
		return ""
	}
	if vmName, ok := isTartContainerID(containerID); ok {
		return readTartSSHFingerprintOnce(vmName)
	}
	out, err := exec.Command("docker", "exec", containerID, "ssh-keygen", "-lf", "/etc/ssh/ssh_host_ed25519_key.pub").Output()
	if err != nil {
		return ""
	}
	fields := strings.Fields(strings.TrimSpace(string(out)))
	if len(fields) >= 2 && strings.HasPrefix(fields[1], "SHA256:") {
		return fields[1]
	}
	return ""
}

func readContainerSSHFingerprint(containerID string) string {
	for i := 0; i < 6; i++ {
		if fp := readContainerSSHFingerprintOnce(containerID); fp != "" {
			return fp
		}
		time.Sleep(500 * time.Millisecond)
	}
	return ""
}

// speedProbeHTTPClient uses an HTTP/1.1 connection pool so 4 parallel TCP sockets each open independent
// congestion windows (instead of multiplexing over 1 HTTP/2 TCP flow), and reuses warm TLS sessions.
var speedProbeHTTPClient = &http.Client{
	Transport: &http.Transport{
		Proxy:               http.ProxyFromEnvironment,
		MaxIdleConns:        16,
		MaxIdleConnsPerHost: 8,
		IdleConnTimeout:     30 * time.Second,
		ForceAttemptHTTP2:   false,
	},
}

func warmCloudflareSpeedEdge() {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://speed.cloudflare.com/__down?bytes=1024", nil)
	if err != nil {
		return
	}
	resp, err := speedProbeHTTPClient.Do(req)
	if err != nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
}

func measureOutboundMbps() int {
	// Warm DNS + TLS handshake first so cold-start latency (~300-500ms) never caps 1 Gbps fiber probes at ~40 Mbps.
	warmCloudflareSpeedEdge()

	const streams = 4
	const perStreamBytes = 25_000_000 // up to 100 MB total across 4 parallel TCP streams, time-boxed to 2.6s
	ctx, cancel := context.WithTimeout(context.Background(), 2600*time.Millisecond)
	defer cancel()

	var totalBytes atomic.Int64
	var wg sync.WaitGroup
	t0 := time.Now()
	for range streams {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("https://speed.cloudflare.com/__down?bytes=%d", perStreamBytes), nil)
			if err != nil {
				return
			}
			resp, err := speedProbeHTTPClient.Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return
			}
			buf := make([]byte, 64*1024)
			for {
				n, rErr := resp.Body.Read(buf)
				if n > 0 {
					totalBytes.Add(int64(n))
				}
				if rErr != nil {
					return
				}
			}
		}()
	}
	wg.Wait()
	n := totalBytes.Load()
	if n < 100_000 {
		return 0
	}
	sec := time.Since(t0).Seconds()
	if sec <= 0 {
		return 0
	}
	mbps := int((float64(n) * 8.0) / (sec * 1_000_000.0))
	if mbps < 1 {
		return 1
	}
	if mbps > 100000 {
		return 100000
	}
	return mbps
}

func hostHugepagesKb() int64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "Hugetlb:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseInt(fields[1], 10, 64); err == nil {
					return kb
				}
			}
		}
	}
	return 0
}

// tenstorrentDevicesInUseOnHost checks whether another local process visible to this user
// already holds `/dev/tenstorrent/<N>` open (e.g. a running `ttmx` or `vllm` engine), since
// Tenstorrent Tensix devices do not time-slice concurrent TT-Metal firmware contexts.
func tenstorrentDevicesInUseOnHost() bool {
	myPid := strconv.Itoa(os.Getpid())
	procs, err := os.ReadDir("/proc")
	if err != nil {
		return false
	}
	for _, p := range procs {
		if !p.IsDir() || p.Name() == myPid {
			continue
		}
		if _, err := strconv.Atoi(p.Name()); err != nil {
			continue
		}
		fdDir := filepath.Join("/proc", p.Name(), "fd")
		fds, err := os.ReadDir(fdDir)
		if err != nil {
			continue
		}
		for _, fd := range fds {
			if target, lErr := os.Readlink(filepath.Join(fdDir, fd.Name())); lErr == nil {
				if strings.HasPrefix(target, "/dev/tenstorrent/") {
					return true
				}
			}
		}
	}
	return false
}

func runHostVerificationChecks(specs detectedHostSpecs) map[string]any {
	dockerOK := exec.Command("docker", "info").Run() == nil
	tartOK := specs.AcceleratorType == "metal" && exec.Command("tart", "--version").Run() == nil
	runtimeOK := dockerOK || tartOK
	ttHugeOK := specs.AcceleratorType != "tenstorrent" || hostHugepagesKb() >= 1024*1024
	gpuOK := specs.AcceleratorType == "cpu" ||
		(specs.AcceleratorType == "cuda" && exec.Command("nvidia-smi", "-L").Run() == nil) ||
		(specs.AcceleratorType == "tenstorrent" && len(listTenstorrentDevNodes()) > 0 && ttHugeOK) ||
		(specs.AcceleratorType == "metal" && runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" && specs.VRAMGb > 0)
	res := map[string]any{
		"firewallActive": checkComputeFirewallActive(),
		"dockerReady":    runtimeOK,
		"gpuReady":       gpuOK,
		"freeDiskGb":     hostFreeDiskGb(),
	}
	if specs.AcceleratorType == "metal" {
		res["tartReady"] = tartOK
	}
	if bw := measureHostDiskBandwidthMBps(); bw > 0 {
		res["diskBwMbps"] = bw
	}
	if specs.DriverVersion != "" {
		res["driverVersion"] = specs.DriverVersion
	}
	if specs.PCIeGen > 0 {
		res["pcieGen"] = specs.PCIeGen
	}
	if specs.PCIeWidth > 0 {
		res["pcieWidth"] = specs.PCIeWidth
	}
	hwClass := "DISCRETE_GPU"
	if specs.AcceleratorType == "cpu" {
		hwClass = "CPU_ONLY"
	} else if specs.AcceleratorType == "metal" {
		hwClass = "UNIFIED"
	}
	hwReport := map[string]any{
		"hwClass": hwClass,
		"ramGb":   specs.RAMGb,
	}
	if specs.AcceleratorType == "metal" {
		hwReport["chip"] = specs.GPUModel
		hwReport["unifiedMemoryGb"] = specs.VRAMGb
	}
	if len(specs.DetectedGPUs) > 0 && specs.AcceleratorType != "metal" {
		hwReport["gpus"] = specs.DetectedGPUs
	}
	res["hardwareReport"] = hwReport
	if specs.AcceleratorType == "tenstorrent" {
		res["hugepagesGb"] = hostHugepagesKb() / (1024 * 1024)
		res["deviceInUseOnHost"] = tenstorrentDevicesInUseOnHost()
	}
	return res
}

// collectLocalGPUTelemetry queries live per-GPU/ASIC temperature (°C), power (W), utilization (%), and memory (MiB)
// via `nvidia-smi` (CUDA) or `tt-smi -s` (Tenstorrent Blackhole/Wormhole) for the host's private dashboard and `--max-temp` watchdog.
func collectLocalGPUTelemetry(acceleratorType string) (items []map[string]any, maxTempC float64) {
	parseOptFloat := func(s string) (float64, bool) {
		t := strings.TrimSpace(s)
		if t == "" || strings.Contains(strings.ToUpper(t), "N/A") {
			return 0, false
		}
		v, err := strconv.ParseFloat(t, 64)
		return v, err == nil && v >= 0
	}

	if acceleratorType == "metal" {
		return collectAppleMetalTelemetry(), 0
	}

	if acceleratorType == "tenstorrent" {
		// Prefer passive kernel hwmon sysfs aggregated per physical card (zero /dev/tenstorrent fd opens,
		// zero TLB/ARC interference with active bare-metal or TT-Metal renter containers).
		if cards := listTenstorrentPhysicalCards(); len(cards) > 0 {
			anyTelemetry := false
			for _, c := range cards {
				entry := map[string]any{
					"index":      c.CardIndex,
					"memTotalMb": c.VRAMGb * 1024,
				}
				if c.HasTemp {
					entry["tempC"] = math.Round(c.TempC*10) / 10
					if c.TempC > maxTempC {
						maxTempC = c.TempC
					}
					anyTelemetry = true
				}
				if c.HasWatts {
					entry["powerWatts"] = math.Round(c.Watts*10) / 10
					anyTelemetry = true
				}
				items = append(items, entry)
			}
			if anyTelemetry || tenstorrentDevicesInUseOnHost() {
				return items, maxTempC
			}
			items = nil
		}
		snap := runTTSMISnapshot()
		if snap == nil {
			return nil, 0
		}
		for idx, d := range snap.DeviceInfo {
			_, perGb := tenstorrentBoardModelAndGb(d.BoardInfo.BoardType)
			entry := map[string]any{
				"index":      idx,
				"memTotalMb": perGb * 1024,
			}
			if temp, ok := parseOptFloat(d.Telemetry.AsicTemperature); ok {
				entry["tempC"] = temp
				if temp > maxTempC {
					maxTempC = temp
				}
			}
			if watts, ok := parseOptFloat(d.Telemetry.Power); ok {
				entry["powerWatts"] = watts
			}
			if fan, ok := parseOptFloat(d.Telemetry.FanSpeed); ok {
				entry["fanPct"] = fan
			}
			items = append(items, entry)
		}
		return items, maxTempC
	}

	out, err := exec.Command(
		"nvidia-smi",
		"--query-gpu=index,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,fan.speed",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil || len(out) == 0 {
		return nil, 0
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		parts := strings.Split(line, ",")
		if len(parts) < 6 {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil || idx < 0 {
			continue
		}
		entry := map[string]any{"index": idx}
		if temp, ok := parseOptFloat(parts[1]); ok {
			entry["tempC"] = temp
			if temp > maxTempC {
				maxTempC = temp
			}
		}
		if watts, ok := parseOptFloat(parts[2]); ok {
			entry["powerWatts"] = watts
		}
		if util, ok := parseOptFloat(parts[3]); ok {
			entry["utilPct"] = util
		}
		if memUsed, ok := parseOptFloat(parts[4]); ok {
			entry["memUsedMb"] = int(memUsed)
		}
		if memTotal, ok := parseOptFloat(parts[5]); ok {
			entry["memTotalMb"] = int(memTotal)
		}
		if len(parts) >= 7 {
			if fan, ok := parseOptFloat(parts[6]); ok {
				entry["fanPct"] = fan
			}
		}
		items = append(items, entry)
	}
	return items, maxTempC
}

func resolveHostTargetMachineID(args cliArgs, posIdx int) (string, error) {
	mid := firstNonEmpty(opt(args, "machine"), opt(args, "machine-id"), positional(args, posIdx))
	if mid == "" {
		mid = loadSavedComputeMachineID(apiURL(args), opt(args, "accelerator"))
	}
	if mid == "" {
		return "", cliError{"missing_argument", "Specify a <machineId> (or run from a host directory with a saved compute machine).", []string{"Run `lmx compute stats` to list your machine IDs."}, nil}
	}
	return mid, nil
}

func handleComputeHostStats(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute stats needs your LocalMaxxing API key (full or rent_host).")
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/host-stats", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Machines []struct {
			ID              string           `json:"id"`
			Title           string           `json:"title"`
			GPUModel        string           `json:"gpuModel"`
			GPUCount        int              `json:"gpuCount"`
			AllocatedGPUs   int              `json:"allocatedGpus"`
			AvailableGPUs   int              `json:"availableGpus"`
			Draining        bool             `json:"draining"`
			Status          string           `json:"status"`
			Live            bool             `json:"live"`
			Verified        bool             `json:"verified"`
			UptimePct       float64          `json:"uptimePct"`
			PricePerHourUSD float64          `json:"pricePerHourUsd"`
			GPUTelemetry    []map[string]any `json:"gpuTelemetry"`
		} `json:"machines"`
		Periods struct {
			Last24Hours struct {
				SessionsCount int     `json:"sessionsCount"`
				GPUHours      float64 `json:"gpuHours"`
				NetEarnedUSD  float64 `json:"netEarnedUsd"`
			} `json:"last24Hours"`
			Last30Days struct {
				SessionsCount int     `json:"sessionsCount"`
				GPUHours      float64 `json:"gpuHours"`
				NetEarnedUSD  float64 `json:"netEarnedUsd"`
			} `json:"last30Days"`
			AllTime struct {
				SessionsCount int     `json:"sessionsCount"`
				GPUHours      float64 `json:"gpuHours"`
				NetEarnedUSD  float64 `json:"netEarnedUsd"`
			} `json:"allTime"`
		} `json:"periods"`
		FeeTier struct {
			CurrentFeePct       float64 `json:"currentFeePct"`
			HostKeepsPct        float64 `json:"hostKeepsPct"`
			ZeroFeeRemainingUSD float64 `json:"zeroFeeRemainingUsd"`
		} `json:"feeTier"`
		PayoutBalance struct {
			PayableNowUSD        float64 `json:"payableNowUsd"`
			HeldUSD              float64 `json:"heldUsd"`
			PaidOutUSD           float64 `json:"paidOutUsd"`
			CreditedToBalanceUSD float64 `json:"creditedToBalanceUsd"`
			SpendableNowUSD      float64 `json:"spendableNowUsd"`
		} `json:"payoutBalance"`
	}
	_ = json.Unmarshal(raw, &out)

	spendable := out.PayoutBalance.SpendableNowUSD
	if spendable == 0 && (out.PayoutBalance.PayableNowUSD+out.PayoutBalance.HeldUSD) > 0 {
		spendable = out.PayoutBalance.PayableNowUSD + out.PayoutBalance.HeldUSD
	}

	fmt.Printf("LocalMaxxing Compute Host Summary\n")
	fmt.Printf("  Fee Tier:  %.1f%% fee (you keep %.1f%% · $%.2f left in 0%% promo tier)\n",
		out.FeeTier.CurrentFeePct, out.FeeTier.HostKeepsPct, out.FeeTier.ZeroFeeRemainingUSD)
	fmt.Printf("  Revenue:   24h $%.2f (%.2f GPU-hrs) · 30d $%.2f (%.2f GPU-hrs) · All-time $%.2f (%.2f GPU-hrs)\n",
		out.Periods.Last24Hours.NetEarnedUSD, out.Periods.Last24Hours.GPUHours,
		out.Periods.Last30Days.NetEarnedUSD, out.Periods.Last30Days.GPUHours,
		out.Periods.AllTime.NetEarnedUSD, out.Periods.AllTime.GPUHours)
	fmt.Printf("  Earnings:  $%.2f spendable now ($%.2f Stripe-payable · $%.2f held · $%.2f used as credits · $%.2f paid out)\n\n",
		spendable, out.PayoutBalance.PayableNowUSD, out.PayoutBalance.HeldUSD, out.PayoutBalance.CreditedToBalanceUSD, out.PayoutBalance.PaidOutUSD)

	if len(out.Machines) == 0 {
		fmt.Println("No compute machines registered under this account.")
		return nil
	}
	for _, m := range out.Machines {
		st := m.Status
		if m.Live && m.Draining {
			st = "DRAINING"
		} else if !m.Live {
			st = "OFFLINE"
		}
		vBadge := ""
		if m.Verified {
			vBadge = " [Verified]"
		}
		fmt.Printf("%s  %-10s  %s (%dx %s)  %d/%d GPUs busy  $%.2f/hr  %.1f%% uptime%s\n",
			m.ID, st, m.Title, m.GPUCount, m.GPUModel, m.AllocatedGPUs, m.GPUCount, m.PricePerHourUSD, m.UptimePct, vBadge)
		for _, g := range m.GPUTelemetry {
			idx, _ := g["index"].(float64)
			temp, hasT := g["tempC"].(float64)
			watts, hasW := g["powerWatts"].(float64)
			memU, hasMU := g["memUsedMb"].(float64)
			memT, hasMT := g["memTotalMb"].(float64)
			var parts []string
			if hasT {
				parts = append(parts, fmt.Sprintf("%.0f°C", temp))
			}
			if hasW {
				parts = append(parts, fmt.Sprintf("%.0fW", watts))
			}
			if hasMU && hasMT {
				parts = append(parts, fmt.Sprintf("%.1f/%.0f GiB", memU/1024, memT/1024))
			}
			if len(parts) > 0 {
				fmt.Printf("    GPU %.0f: %s\n", idx, strings.Join(parts, " · "))
			}
		}
	}
	return nil
}

func handleComputeSetDrain(args cliArgs, draining bool) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute drain needs your LocalMaxxing API key.")
	}
	mid, err := resolveHostTargetMachineID(args, 2)
	if err != nil {
		return err
	}
	parsed, err := fetchJSON("PATCH", apiURL(args)+"/api/compute/machines/"+url.PathEscape(mid), key, map[string]any{
		"draining": draining,
	})
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	if draining {
		fmt.Printf("Machine %s is now DRAINING (active pods continue undisturbed; new bookings paused).\n", mid)
	} else {
		fmt.Printf("Machine %s resumed accepting new Compute bookings.\n", mid)
	}
	return nil
}

func handleComputeUpdateMachine(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute update needs your LocalMaxxing API key.")
	}
	mid, err := resolveHostTargetMachineID(args, 2)
	if err != nil {
		return err
	}
	patch := map[string]any{}
	if t := opt(args, "title"); t != "" {
		patch["title"] = t
	}
	if d := opt(args, "description"); d != "" {
		patch["description"] = d
	}
	if r := opt(args, "region"); r != "" {
		patch["region"] = r
	}
	if p := firstNonEmpty(opt(args, "price"), opt(args, "price-per-hour")); p != "" {
		v, pErr := strconv.ParseFloat(p, 64)
		if pErr != nil || v < 0 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --price %q", p), nil, nil}
		}
		patch["pricePerHourUsd"] = v
	} else if hasFlag(args, "auto-price") {
		mineRes, mErr := fetchJSON("GET", apiURL(args)+"/api/compute/machines/"+url.PathEscape(mid), key, nil)
		gpuModel, gpuCount := "", 1
		if mErr == nil {
			mRaw, _ := json.Marshal(mineRes)
			var mOut struct {
				Machine struct {
					GPUModel string `json:"gpuModel"`
					GPUCount int    `json:"gpuCount"`
				} `json:"machine"`
			}
			_ = json.Unmarshal(mRaw, &mOut)
			gpuModel = mOut.Machine.GPUModel
			if mOut.Machine.GPUCount > 0 {
				gpuCount = mOut.Machine.GPUCount
			}
		}
		autoP, aErr := resolveAutoMarketHourlyPrice(apiURL(args), gpuModel, gpuCount)
		if aErr != nil {
			return aErr
		}
		patch["pricePerHourUsd"] = autoP
	}
	if err := applyHostProMachineFields(args, patch, true); err != nil {
		return err
	}
	if mh := opt(args, "max-hours"); mh != "" {
		n, mErr := strconv.Atoi(mh)
		if mErr != nil || n < 1 || n > 720 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --max-hours %q (must be 1-720)", mh), nil, nil}
		}
		patch["maxDurationHours"] = n
	}
	if dg := opt(args, "disk-gb"); dg != "" {
		n, dErr := strconv.Atoi(dg)
		if dErr != nil || n < 5 || n > 100000 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --disk-gb %q (must be 5-100000)", dg), nil, nil}
		}
		patch["diskGb"] = n
	}
	if b := opt(args, "blocks"); b != "" {
		if strings.EqualFold(strings.TrimSpace(b), "none") || strings.EqualFold(strings.TrimSpace(b), "clear") {
			patch["hourBlocks"] = []map[string]any{}
		} else {
			blocks, bErr := parseComputeHourBlocks(b)
			if bErr != nil {
				return cliError{"invalid_argument", bErr.Error(), nil, nil}
			}
			patch["hourBlocks"] = blocks
		}
	}
	if hasFlag(args, "whole-machine") {
		patch["allowPartialGpu"] = false
	} else if hasFlag(args, "allow-partial-gpu") {
		patch["allowPartialGpu"] = true
	}
	if hasFlag(args, "drain") {
		patch["draining"] = true
	} else if hasFlag(args, "undrain") {
		patch["draining"] = false
	}
	if len(patch) == 0 {
		return cliError{"missing_argument", "Provide at least one field to update (--price, --auto-price, --spot-price, --allow-renters, --min-gpus, --gpu-chunks, --available-until, --alert-webhook, --blocks, --title, --max-hours, --region, --drain, --undrain, --whole-machine, --allow-partial-gpu).", nil, nil}
	}
	parsed, err := fetchJSON("PATCH", apiURL(args)+"/api/compute/machines/"+url.PathEscape(mid), key, patch)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Updated compute machine %s (active containers unaffected).\n", mid)
	return nil
}

func handleComputeDeleteMachine(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute rm needs your LocalMaxxing API key.")
	}
	mid := firstNonEmpty(opt(args, "machine"), opt(args, "machine-id"), positional(args, 2))
	if mid == "" {
		return cliError{"missing_argument", "Usage: lmx compute rm <machineId>", nil, nil}
	}
	parsed, err := fetchJSON("DELETE", apiURL(args)+"/api/compute/machines/"+url.PathEscape(mid), key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Removed compute machine %s.\n", mid)
	return nil
}

const (
	computeSystemdServicePath = "/etc/systemd/system/lmx-compute-host.service"
	computeSystemdEnvPath     = "/etc/localmaxxing/compute-host.env"
)

func computeSystemdPaths(accel string) (serviceName string, servicePath string, envPath string) {
	a := strings.ToLower(strings.TrimSpace(accel))
	switch a {
	case "cuda", "tenstorrent", "rocm", "cpu":
		serviceName = "lmx-compute-host-" + a + ".service"
		servicePath = "/etc/systemd/system/" + serviceName
		envPath = "/etc/localmaxxing/compute-host-" + a + ".env"
		return serviceName, servicePath, envPath
	default:
		return "lmx-compute-host.service", computeSystemdServicePath, computeSystemdEnvPath
	}
}

type computeServiceUnitConfig struct {
	BinaryPath string
	HostUser   string
	UserHome   string
	APIURL     string
	APIKey     string
	EnvPath    string
	HostFlags  []string
}

func buildComputeSystemdUnit(c computeServiceUnitConfig) (unitContent string, envContent string) {
	envFile := firstNonEmpty(c.EnvPath, computeSystemdEnvPath)
	execCmd := c.BinaryPath + " compute host"
	for _, f := range c.HostFlags {
		if strings.ContainsAny(f, " \t\"'") {
			execCmd += " " + strconv.Quote(f)
		} else {
			execCmd += " " + f
		}
	}
	unit := fmt.Sprintf(`[Unit]
Description=LocalMaxxing Compute Host Daemon
After=network-online.target docker.service
Wants=network-online.target docker.service

[Service]
Type=simple
User=%s
WorkingDirectory=%s
EnvironmentFile=%s
ExecStartPre=+%s compute setup-firewall
ExecStart=%s
Restart=always
RestartSec=5
KillSignal=SIGINT
TimeoutStopSec=45

[Install]
WantedBy=multi-user.target
`, c.HostUser, c.UserHome, envFile, c.BinaryPath, execCmd)

	env := fmt.Sprintf("LMX_API_URL=%s\nLMX_API_KEY=%s\n", c.APIURL, c.APIKey)
	return unit, env
}

func handleComputeInstallService(args cliArgs) error {
	targetUser := firstNonEmpty(opt(args, "service-user"), os.Getenv("SUDO_USER"))
	if targetUser == "" {
		if u, err := user.Current(); err == nil {
			targetUser = u.Username
		} else {
			targetUser = "root"
		}
	}
	uInfo, err := user.Lookup(targetUser)
	if err != nil {
		return fmt.Errorf("lookup user %q: %w", targetUser, err)
	}

	key := apiKey(args)
	if key == "" && uInfo.HomeDir != "" {
		// When invoked via `sudo lmx compute install-service`, load the invoking user's saved `lmx login` config.
		if data, rErr := os.ReadFile(filepath.Join(uInfo.HomeDir, ".config", "localmaxxing", "config.json")); rErr == nil {
			var cfg map[string]any
			if json.Unmarshal(data, &cfg) == nil {
				if k, ok := cfg["apiKey"].(string); ok {
					key = strings.TrimSpace(k)
				}
			}
		}
	}
	if key == "" {
		return missingAPIKey("lmx compute install-service needs an API key (run `lmx auth login --scope rent_host` first or pass --api-key).")
	}

	exePath, err := os.Executable()
	if err != nil {
		return fmt.Errorf("locate lmx executable: %w", err)
	}
	if resolved, rErr := filepath.EvalSymlinks(exePath); rErr == nil {
		exePath = resolved
	}

	var hostFlags []string
	for _, kv := range []string{"machine-id", "accelerator", "title", "price", "price-per-hour", "spot-price", "allow-renters", "min-gpus", "gpu-chunks", "available-until", "alert-webhook", "idle-cmd", "blocks", "relay", "relay-url", "direct-host", "region", "ssh-port", "gpus", "cpu-cores", "ram-gb", "disk-gb", "runtime", "max-temp", "prepull-images", "schedule", "hf-cache"} {
		if v := opt(args, kv); v != "" {
			hostFlags = append(hostFlags, "--"+kv, v)
		}
	}
	for _, fl := range []string{"prepull", "no-prepull", "templates-only", "whole-machine"} {
		if hasFlag(args, fl) {
			hostFlags = append(hostFlags, "--"+fl)
		}
	}

	svcName, svcPath, envPath := computeSystemdPaths(opt(args, "accelerator"))
	svcCfg := computeServiceUnitConfig{
		BinaryPath: exePath,
		HostUser:   targetUser,
		UserHome:   uInfo.HomeDir,
		APIURL:     apiURL(args),
		APIKey:     key,
		EnvPath:    envPath,
		HostFlags:  hostFlags,
	}
	if runtime.GOOS == "darwin" {
		return handleComputeInstallServiceDarwin(args, svcCfg, uInfo)
	}
	unitText, envText := buildComputeSystemdUnit(svcCfg)

	if hasFlag(args, "dry-run") {
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{
				"serviceName": svcName,
				"servicePath": svcPath,
				"envPath":     envPath,
				"user":        targetUser,
				"unit":        unitText,
			})
			return nil
		}
		fmt.Printf("# %s\n%s\n# %s (0600, API key redacted)\nLMX_API_URL=%s\nLMX_API_KEY=%s...\n",
			svcPath, unitText, envPath, apiURL(args), key[:min(12, len(key))])
		return nil
	}

	if os.Geteuid() != 0 {
		return cliError{"root_required", "Installing the systemd service requires root privileges.", []string{"Re-run with: sudo " + exePath + " compute install-service ..."}, nil}
	}
	if err := os.MkdirAll(filepath.Dir(envPath), 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(envPath, []byte(envText), 0o600); err != nil {
		return err
	}
	if err := os.WriteFile(svcPath, []byte(unitText), 0o644); err != nil {
		return err
	}
	if out, err := exec.Command("systemctl", "daemon-reload").CombinedOutput(); err != nil {
		return fmt.Errorf("systemctl daemon-reload: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	enableArgs := []string{"enable", svcName}
	if !hasFlag(args, "no-start") {
		enableArgs = []string{"enable", "--now", svcName}
	}
	if out, err := exec.Command("systemctl", enableArgs...).CombinedOutput(); err != nil {
		return fmt.Errorf("systemctl %s: %v (%s)", strings.Join(enableArgs, " "), err, strings.TrimSpace(string(out)))
	}
	fmt.Printf("Installed %s (user=%s, boot firewall enabled).\n", svcPath, targetUser)
	return nil
}

func handleComputeUninstallService(args cliArgs) error {
	if runtime.GOOS == "darwin" {
		return handleComputeUninstallServiceDarwin(args)
	}
	if os.Geteuid() != 0 {
		return cliError{"root_required", "Uninstalling the systemd service requires root privileges (run with sudo).", nil, nil}
	}
	svcName, svcPath, envPath := computeSystemdPaths(opt(args, "accelerator"))
	_ = exec.Command("systemctl", "disable", "--now", svcName).Run()
	_ = os.Remove(svcPath)
	_ = os.Remove(envPath)
	_ = exec.Command("systemctl", "daemon-reload").Run()
	fmt.Printf("Removed %s and credentials file.\n", svcName)
	return nil
}

func handleComputeServiceStatus(args cliArgs) error {
	if runtime.GOOS == "darwin" {
		return handleComputeServiceStatusDarwin(args)
	}
	svcName, _, _ := computeSystemdPaths(opt(args, "accelerator"))
	cmd := exec.Command("systemctl", "status", "--no-pager", svcName)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func handleComputeVerify(args cliArgs) error {
	specs := detectLocalComputeSpecsFor(opt(args, "accelerator"))
	overrideCores, _ := strconv.Atoi(opt(args, "cpu-cores"))
	overrideRAM, _ := strconv.Atoi(opt(args, "ram-gb"))
	overrideDisk, _ := strconv.Atoi(opt(args, "disk-gb"))
	allocCores, allocRAM, _, allocDisk := allocatablePodResources(specs, overrideCores, overrideRAM, overrideDisk)
	checks := runHostVerificationChecks(specs)
	downMbps := measureOutboundMbps()
	upMbps := measureUploadMbps()
	passed := checks["firewallActive"] == true && checks["dockerReady"] == true && checks["gpuReady"] == true && hostFreeDiskGb() >= 5
	out := map[string]any{
		"passed":      passed,
		"specs":       specs,
		"allocatable": map[string]any{"cpuCores": allocCores, "ramGb": allocRAM, "diskGb": allocDisk},
		"checks":      checks,
		"netDownMbps": downMbps,
		"netUpMbps":   upMbps,
	}
	if hasFlag(args, "json") {
		printJSON(args, out)
		return nil
	}
	fmt.Printf("LocalMaxxing Compute Host Verification\n")
	if specs.DriverVersion != "" {
		fmt.Printf("  GPU/Accelerator: %dx %s (%d GB, %s, driver %s)  [gpuReady=%v]\n", specs.GPUCount, specs.GPUModel, specs.VRAMGb, specs.AcceleratorType, specs.DriverVersion, checks["gpuReady"])
	} else {
		fmt.Printf("  GPU/Accelerator: %dx %s (%d GB, %s)  [gpuReady=%v]\n", specs.GPUCount, specs.GPUModel, specs.VRAMGb, specs.AcceleratorType, checks["gpuReady"])
	}
	fmt.Printf("  Pod Allocation:  %d CPU cores · %d GB RAM · %d GB scratch disk (box accelerators: %d)\n", allocCores, allocRAM, allocDisk, specs.TotalBoxAccelerators)
	fmt.Printf("  Docker Runtime:  dockerReady=%v\n", checks["dockerReady"])
	fmt.Printf("  Host Firewall:   firewallActive=%v\n", checks["firewallActive"])
	fmt.Printf("  Free Disk:       %d GB\n", checks["freeDiskGb"])
	if checks["deviceInUseOnHost"] == true {
		fmt.Printf("  Note:            /dev/tenstorrent/* is currently held open by a local host process (stop ttmx/vLLM before exclusive TT-Metal rentals)\n")
	}
	if downMbps > 0 || upMbps > 0 {
		fmt.Printf("  Network Speed:   ↓ %d Mbps down · ↑ %d Mbps up\n", downMbps, upMbps)
	}
	if passed {
		fmt.Println("  Result:          VERIFIED READY")
		return nil
	}
	fmt.Println("  Result:          NOT VERIFIED (fix failing checks above; run `sudo lmx compute setup-firewall` for firewall)")
	return cliError{"host_verification_failed", "one or more compute host verification checks failed", nil, nil}
}

var envSplitBoundaryRe = regexp.MustCompile(`,\s*([A-Z_][A-Z0-9_]{0,63}=)`)

// launchEnvVars collects --env-file and --env, the latter winning. Errors name no values: they may be tokens.
func launchEnvVars(args cliArgs) (map[string]string, error) {
	vars := map[string]string{}
	for _, path := range args.repeated["env-file"] {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		for number, line := range strings.Split(string(raw), "\n") {
			line = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "export "))
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			key, value, ok := strings.Cut(line, "=")
			key, value = strings.TrimSpace(key), strings.TrimSpace(value)
			if !ok || !envNameRe.MatchString(key) {
				return nil, fmt.Errorf("%s:%d is not KEY=VALUE", path, number+1)
			}
			if n := len(value); n >= 2 && (value[0] == '"' || value[0] == '\'') && value[n-1] == value[0] {
				value = value[1 : n-1]
			}
			vars[key] = value
		}
	}
	fromFlags, err := parseComputeEnvList(args.repeated["env"])
	if err != nil {
		return nil, err
	}
	maps.Copy(vars, fromFlags)
	return vars, nil
}

var envNameRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

var blockedPodEnvVars = map[string]bool{
	"LD_PRELOAD": true, "LD_LIBRARY_PATH": true, "PATH": true,
	"IFS": true, "BASH_ENV": true, "ENV": true, "PROMPT_COMMAND": true,
	"DOCKER_HOST": true,
	// Prevent container runtime hook escapes onto unassigned host GPUs (e.g. host RTX 3090 from a Tenstorrent pod).
	"NVIDIA_VISIBLE_DEVICES": true, "NVIDIA_DRIVER_CAPABILITIES": true,
	"NVIDIA_REQUIRE_CUDA": true, "NVIDIA_MIG_CONFIG_DEVICES": true,
	"TT_VISIBLE_DEVICES": true,
}

// parseComputeEnvList parses repeatable `--env KEY=VALUE` flags while preserving commas inside values
// (and remaining backward-compatible with `--env A=1,B=2` when a comma precedes another UPPER_SNAKE_KEY=).
func parseComputeEnvList(entries []string) (map[string]string, error) {
	var normalized []string
	if len(entries) == 1 {
		// Split on comma ONLY when immediately followed by `UPPER_SNAKE_KEY=` so `--env A=1,2` stays `A="1,2"`.
		replaced := envSplitBoundaryRe.ReplaceAllString(entries[0], "\n$1")
		normalized = strings.Split(replaced, "\n")
	} else {
		normalized = entries
	}
	out := map[string]string{}
	for number, part := range normalized {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		k, v, ok := strings.Cut(s, "=")
		k = strings.TrimSpace(k)
		if !envNameRe.MatchString(k) {
			return nil, fmt.Errorf("--env number %d has no name before its value", number+1)
		}
		if !ok {
			if v, ok = os.LookupEnv(k); !ok {
				return nil, fmt.Errorf("--env number %d names a variable that is not set here", number+1)
			}
		}
		if blockedPodEnvVars[strings.ToUpper(k)] {
			return nil, fmt.Errorf("env var %q cannot be overridden", k)
		}
		out[k] = v
	}
	return out, nil
}

func collectContainerLogsTail(containerID string) string {
	if containerID == "" {
		return ""
	}
	if vmName, ok := isTartContainerID(containerID); ok {
		return collectTartLogsTail(vmName)
	}
	var buf strings.Builder
	if out, err := exec.Command("docker", "logs", "--tail", "60", containerID).CombinedOutput(); err == nil && len(out) > 0 {
		s := strings.TrimSpace(string(out))
		if len(s) > 10000 {
			s = s[len(s)-10000:]
		}
		if s != "" {
			buf.WriteString(s)
		}
	}
	if out, err := exec.Command("docker", "exec", containerID, "sh", "-c", "for f in /var/log/lmx-start.log /var/log/lmx-onstart.log; do [ -s $f ] && tail -n 40 $f; done; true").Output(); err == nil && len(out) > 0 {
		s := strings.TrimSpace(string(out))
		if len(s) > 4000 {
			s = s[len(s)-4000:]
		}
		if s != "" {
			if buf.Len() > 0 {
				buf.WriteString("\n--- start scripts ---\n")
			}
			buf.WriteString(s)
		}
	}
	return buf.String()
}

// pickFreeHostPort probes TCP availability on the host to guarantee zero port collisions across multi-card pods.
func pickFreeHostPort(preferred int, bindLocalOnly bool, reserved map[int]bool) (int, error) {
	bindHost := "0.0.0.0"
	if bindLocalOnly {
		bindHost = "127.0.0.1"
	}
	tryPort := func(p int) bool {
		if p < 1024 || p > 65000 || reserved[p] {
			return false
		}
		ln, err := net.Listen("tcp", net.JoinHostPort(bindHost, strconv.Itoa(p)))
		if err != nil {
			return false
		}
		_ = ln.Close()
		reserved[p] = true
		return true
	}
	if tryPort(preferred) {
		return preferred, nil
	}
	for offset := 1; offset <= 200; offset++ {
		if tryPort(preferred + offset) {
			return preferred + offset, nil
		}
	}
	ln, err := net.Listen("tcp", net.JoinHostPort(bindHost, "0"))
	if err != nil {
		return 0, fmt.Errorf("allocate free host TCP port: %w", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	reserved[port] = true
	return port, nil
}

func containerWorkspaceBytes(containerID string) int64 {
	if vmName, ok := isTartContainerID(containerID); ok {
		return tartWorkspaceBytes(vmName)
	}
	return containerDirBytes(containerID, "/workspace")
}

func containerDirBytes(containerID string, dirs ...string) int64 {
	if containerID == "" || len(dirs) == 0 {
		return 0
	}
	// Files that come and go meanwhile make du fail; what it counted still stands.
	out, _ := exec.Command("docker", append([]string{"exec", containerID, "du", "-sb"}, dirs...)...).Output()
	var total int64
	for line := range strings.Lines(string(out)) {
		size, _, _ := strings.Cut(line, "\t")
		n, _ := strconv.ParseInt(size, 10, 64)
		total += n
	}
	return total
}

// containerTotalWritableBytes sums all a pod can write to: its volumes (/workspace, and those an image declares with
// VOLUME, which docker makes unasked) and the container's own layer (`SizeRw`).
func containerTotalWritableBytes(containerID string) int64 {
	if containerID == "" {
		return 0
	}
	if vmName, ok := isTartContainerID(containerID); ok {
		return tartTotalWritableBytes(vmName)
	}
	out, err := exec.Command("docker", "inspect", "--size", "--format",
		`{{if .SizeRw}}{{.SizeRw}}{{else}}0{{end}}{{range .Mounts}}{{if eq .Type "volume"}}{{"\n"}}{{.Destination}}{{end}}{{end}}`, containerID).Output()
	if err != nil {
		return 0
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	layer, _ := strconv.ParseInt(lines[0], 10, 64)
	return max(layer, 0) + containerDirBytes(containerID, lines[1:]...)
}

// containerExitReason says why a pod's container no longer runs; empty while it does, or while docker cannot tell.
func containerExitReason(containerID string) string {
	if vmName, ok := isTartContainerID(containerID); ok {
		return tartExitReason(vmName)
	}
	out, err := exec.Command("docker", "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}", containerID).CombinedOutput()
	if err != nil {
		if strings.Contains(strings.ToLower(string(out)), "no such object") {
			return "container_removed"
		}
		return ""
	}
	var status string
	var exitCode int
	var oomKilled bool
	if _, err := fmt.Sscan(string(out), &status, &exitCode, &oomKilled); err != nil || (status != "exited" && status != "dead") {
		return ""
	}
	if oomKilled && exitCode != 0 {
		return "container_out_of_memory"
	}
	return fmt.Sprintf("container_exited (code %d)", exitCode)
}

// diskRushBytes is how much the host's free space may fall before the pods' disk limits are checked early.
const diskRushBytes = 1 << 30

// podPidsPerGPU is how many processes and threads a pod may have for each GPU. An inference engine has hundreds and
// training with data loaders more; a fork bomb has to end well before it is felt on the host.
const podPidsPerGPU = 4096

func validateComputeRuntime(rt string) (normalized string, isolationTier string, err error) {
	s := strings.TrimSpace(rt)
	switch s {
	case "", "runc", "nvidia":
		return s, "docker", nil
	case "sysbox-runc", "kata-runtime", "kata", "runsc", "tart":
		return s, "vm", nil
	default:
		return "", "", fmt.Errorf("unsupported --runtime %q (allowed: runc, nvidia, sysbox-runc, kata-runtime, runsc, tart)", rt)
	}
}

type computeStartOpts struct {
	MachineID       string
	SessionID       string
	DockerImage     string
	Runtime         string
	SSHPubKey       string
	GPUs            string
	GPUIndices      []int
	PortSlot        int
	AcceleratorType string
	SSHPort         int
	ExposedPorts    []int
	EnvVars         map[string]string
	OnStartScript   string
	PublicHost      string
	BindLocalOnly   bool
	CPUCores         int
	RAMGb            int
	ShmGb            int
	DiskGb           int
	HFCacheModelDirs []string
	VolumeRestore    *computeVolumeRestoreSpec
	RegistryAuth    *computeRegistryCreds
	// Progress follows the restore.
	Progress *transferProgress
	// SaveVolumeID is the volume /workspace is saved to when the session ends.
	SaveVolumeID string
}

type computeStartedPod struct {
	ContainerID        string
	WebURLs            map[string]string
	WebTerminalToken   string
	WebTerminalURL     string
	HostPorts          map[int]int
	SSHHostFingerprint string
	SSHHostPublicKey   string
}

// podThreadVars tell math libraries how many threads to start. They go by the cores they see, which are all of the
// host's, and more threads than the pod has cores to run slow each other down. With several GPUs a process for each
// is the rule, and the cores are divided among them. What the renter or the image set stays.
func podThreadVars(cores, gpus int, renter map[string]string, image []string) map[string]string {
	threads := strconv.Itoa(max(1, cores/max(1, gpus)))
	vars := map[string]string{}
	for _, name := range []string{"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"} {
		if _, set := renter[name]; !set && !slices.Contains(image, name) {
			vars[name] = threads
		}
	}
	return vars
}

// imageEnvNames are the variables an image sets.
func imageEnvNames(image string) []string {
	out, err := exec.Command("docker", "image", "inspect", "--format", `{{range .Config.Env}}{{println .}}{{end}}`, image).Output()
	if err != nil {
		return nil
	}
	var names []string
	for line := range strings.Lines(string(out)) {
		name, _, _ := strings.Cut(line, "=")
		names = append(names, name)
	}
	return names
}

// writePodEnvFile holds a pod's variables for docker to read. Arguments can be read by every program of the host,
// and docker's own environment must not hold what a renter chose (DOCKER_HOST).
func writePodEnvFile(sessionID string, vars map[string]string) (string, error) {
	var lines strings.Builder
	for key, value := range vars {
		// docker takes one variable a line, and a bare name from its own environment.
		if !envNameRe.MatchString(key) || blockedPodEnvVars[strings.ToUpper(key)] || strings.ContainsAny(value, "\r\n\x00") {
			return "", fmt.Errorf("environment variable %q cannot be passed to the pod", key)
		}
		fmt.Fprintf(&lines, "%s=%s\n", key, value)
	}
	path := filepath.Join(computeWorkspaceRoot, sessionID+".env")
	_ = os.Remove(path)
	if err := os.WriteFile(path, []byte(lines.String()), 0o600); err != nil {
		return "", fmt.Errorf("write pod environment: %w", err)
	}
	return path, nil
}

// scrubTenstorrentDeviceMemory zeroes allocatable on-card GDDR6 DRAM and Tensix L1 SRAM on the target
// Tenstorrent chip(s) inside an isolated `--network none` helper container so zero residual weights,
// prompts, or activations ever leak between the host and a renter or between consecutive renters.
func scrubTenstorrentDeviceMemory(parentCtx context.Context, gpuIndices []int) {
	var scrubImage string
	for _, candidate := range []string{
		"ghcr.io/lottolottolotto/localmaxxing-compute:tenstorrent-metal-r1",
		"ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest",
	} {
		if exec.Command("docker", "image", "inspect", candidate).Run() == nil {
			scrubImage = candidate
			break
		}
	}
	if scrubImage == "" {
		return
	}

	var devs []string
	seen := map[string]bool{}
	ttCards := listTenstorrentPhysicalCards()
	if len(gpuIndices) > 0 {
		for _, cardIdx := range gpuIndices {
			if cardIdx >= 0 && cardIdx < len(ttCards) {
				for _, d := range ttCards[cardIdx].DevNodes {
					if !seen[d] {
						seen[d] = true
						devs = append(devs, d)
					}
				}
			} else {
				d := fmt.Sprintf("/dev/tenstorrent/%d", cardIdx)
				if !seen[d] {
					seen[d] = true
					devs = append(devs, d)
				}
			}
		}
	} else {
		for _, d := range listTenstorrentDevNodes() {
			if !seen[d] {
				seen[d] = true
				devs = append(devs, d)
			}
		}
	}
	if len(devs) == 0 {
		return
	}

	scrubID := "scrub-" + randomHex16()[:10]
	var hugeDirs []string
	args := []string{
		"run", "--rm",
		"--name", "lmx-tt-" + scrubID,
		"--network", "none",
		"--ipc", "private",
		"--cap-drop", "ALL",
		"--cap-add", "DAC_OVERRIDE",
		"--cap-add", "IPC_LOCK",
		"--cap-add", "SYS_NICE",
		"--ulimit", "memlock=-1:-1",
		"-e", "NVIDIA_VISIBLE_DEVICES=none",
	}
	for _, hp := range []string{"/dev/hugepages", "/dev/hugepages-1G"} {
		if st, err := os.Stat(hp); err == nil && st.IsDir() {
			sub := filepath.Join(hp, "lmx-tt-"+scrubID)
			if os.MkdirAll(sub, 0o700) == nil {
				hugeDirs = append(hugeDirs, sub)
				args = append(args, "-v", sub+":"+hp+":rw")
			}
		}
	}
	defer func() {
		for _, hd := range hugeDirs {
			_ = os.RemoveAll(hd)
		}
	}()
	for _, d := range devs {
		if _, err := os.Stat(d); err == nil {
			args = append(args, "--device", d+":"+d)
		}
	}

	pyScrub := "import os, shutil, ttnn\n" +
		"try:\n" +
		"    n = len([x for x in os.listdir('/dev/tenstorrent') if x.isdigit()]) if os.path.isdir('/dev/tenstorrent') else 0\n" +
		"    for idx in range(n):\n" +
		"        dev = ttnn.open_device(device_id=idx)\n" +
		"        chunks = []\n" +
		"        try:\n" +
		"            for _ in range(128):\n" +
		"                chunks.append(ttnn.zeros((16384, 16384), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG))\n" +
		"        except Exception:\n" +
		"            pass\n" +
		"        try:\n" +
		"            l1 = ttnn.zeros((1024, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)\n" +
		"            ttnn.synchronize_device(dev)\n" +
		"            ttnn.deallocate(l1)\n" +
		"        except Exception:\n" +
		"            ttnn.synchronize_device(dev)\n" +
		"        for c in chunks:\n" +
		"            ttnn.deallocate(c)\n" +
		"        ttnn.close_device(dev)\n" +
		"finally:\n" +
		"    for hp in ('/dev/hugepages', '/dev/hugepages-1G'):\n" +
		"        if os.path.isdir(hp):\n" +
		"            for e in os.listdir(hp):\n" +
		"                p = os.path.join(hp, e)\n" +
		"                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.unlink(p)\n"
	args = append(args, "--entrypoint", "/opt/venv/bin/python3", scrubImage, "-c", pyScrub)

	ctx, cancel := context.WithTimeout(parentCtx, 35*time.Second)
	defer cancel()
	t0 := time.Now()
	if out, err := exec.CommandContext(ctx, "docker", args...).CombinedOutput(); err == nil {
		fmt.Printf("[security] scrubbed Tenstorrent DRAM + L1 SRAM on %v in %.2fs\n", devs, time.Since(t0).Seconds())
	} else {
		fmt.Fprintf(os.Stderr, "[security] warning: Tenstorrent DRAM scrub exited with %v (%s)\n", err, lastBytes(strings.TrimSpace(string(out)), 240))
	}
}

func startComputeContainer(ctx context.Context, o computeStartOpts) (*computeStartedPod, error) {
	if o.Runtime == "tart" || (runtime.GOOS == "darwin" && o.AcceleratorType == "metal" && o.Runtime == "") {
		return startTartComputeVM(ctx, o)
	}
	if _, err := exec.LookPath("docker"); err != nil {
		return nil, fmt.Errorf("docker not found on PATH: %w", err)
	}
	if err := ensureComputeNetwork(); err != nil {
		return nil, err
	}
	// Always preserve at least 2 GiB of emergency host disk headroom even when the image is already cached.
	if freeBytes := hostFreeDiskBytes(); freeBytes > 0 && freeBytes < 2*1024*1024*1024 {
		return nil, fmt.Errorf("insufficient host disk space (< 2 GB free on host filesystem)")
	}
	// Security ("host -> rental" isolation): ONLY skip `docker pull` for known-public official template images
	// that are already cached locally. For ANY custom image name, we MUST run `pullDockerImageWithRegistryAuth`
	// using an isolated empty/renter-only DOCKER_CONFIG (never the host's ~/.docker/config.json!) so a renter
	// can NEVER boot a host's private local-only `docker build` image or private registry repo!
	isCached := exec.Command("docker", "image", "inspect", o.DockerImage).Run() == nil
	if !isCached || !isApprovedComputeTemplateImage(o.DockerImage) {
		if !isCached {
			freeGb := hostFreeDiskGb()
			minNeeded := int64(max(5, o.DiskGb))
			if freeGb > 0 && freeGb < minNeeded {
				return nil, fmt.Errorf("insufficient host disk space (%d GB free, need >= %d GB to pull %s)", freeGb, minNeeded, o.DockerImage)
			}
		}
		if err := pullDockerImageWithRegistryAuth(ctx, o.DockerImage, o.RegistryAuth); err != nil {
			return nil, fmt.Errorf("image %s is not publicly pullable and was not authorized by renter registry credentials: %w", o.DockerImage, err)
		}
	}

	if err := os.MkdirAll(computeWorkspaceRoot, 0o700); err != nil {
		return nil, fmt.Errorf("create compute state dir: %w", err)
	}
	// Use a kernel-enforced loopback ext4 volume on Linux (exact ENOSPC disk quota without polling lag),
	// falling back to a standard Docker named volume when loopback mounting is unavailable.
	volName := "lmx-ws-" + o.SessionID
	if err := createWorkspaceVolume(o.SessionID, o.DockerImage, o.DiskGb); err != nil {
		return nil, err
	}
	if o.VolumeRestore != nil {
		if err := restoreWorkspace(ctx, o.DockerImage, o.SessionID, o.VolumeRestore, o.Progress); err != nil {
			removeWorkspaceVolume(o.SessionID)
			return nil, err
		}
	}
	// Write authorized_keys to a host-owned file mounted read-only (ZERO shell interpolation of sshPubKey!).
	authKeyFile := filepath.Join(computeWorkspaceRoot, o.SessionID+".authorized_keys")
	if err := os.WriteFile(authKeyFile, []byte(strings.TrimSpace(o.SSHPubKey)+"\n"), 0o600); err != nil {
		removeWorkspaceVolume(o.SessionID)
		return nil, fmt.Errorf("write authorized_keys: %w", err)
	}

	// Pre-generate dedicated Ed25519 SSH host key on the host BEFORE `docker run` so `sshHostPublicKey`
	// and `sshHostFingerprint` are immediately pinned on the control plane at t=0ms (defeating relay MITM).
	hostKeyFile := filepath.Join(computeWorkspaceRoot, o.SessionID+".host_ed25519")
	_ = os.Remove(hostKeyFile)
	_ = os.Remove(hostKeyFile + ".pub")
	if out, genErr := exec.Command("ssh-keygen", "-t", "ed25519", "-q", "-N", "", "-C", "lmx-pod", "-f", hostKeyFile).CombinedOutput(); genErr != nil {
		removeWorkspaceVolume(o.SessionID)
		_ = os.Remove(authKeyFile)
		return nil, fmt.Errorf("generate pod ssh host key: %v (%s)", genErr, strings.TrimSpace(string(out)))
	}
	var hostPubKey, hostFP string
	if pubBytes, rErr := os.ReadFile(hostKeyFile + ".pub"); rErr == nil {
		fields := strings.Fields(strings.TrimSpace(string(pubBytes)))
		if len(fields) >= 2 && fields[0] == "ssh-ed25519" {
			hostPubKey = fields[0] + " " + fields[1]
		}
	}
	if fpOut, fpErr := exec.Command("ssh-keygen", "-lf", hostKeyFile+".pub").Output(); fpErr == nil {
		fields := strings.Fields(strings.TrimSpace(string(fpOut)))
		if len(fields) >= 2 && strings.HasPrefix(fields[1], "SHA256:") {
			hostFP = fields[1]
		}
	}

	// Auto-generate a per-session Jupyter token when port 8888 is exposed.
	jupyterToken := ""
	has8888 := false
	for _, p := range o.ExposedPorts {
		if p == 8888 {
			has8888 = true
			break
		}
	}
	if has8888 {
		jupyterToken = randomHex16()
	}

	onStartFile := ""
	onStartCmd := ""
	if strings.TrimSpace(o.OnStartScript) != "" {
		onStartFile = filepath.Join(computeWorkspaceRoot, o.SessionID+".onstart.sh")
		if err := os.WriteFile(onStartFile, []byte("#!/bin/sh\n"+o.OnStartScript+"\n"), 0o700); err != nil {
			removeWorkspaceVolume(o.SessionID)
			_ = os.Remove(authKeyFile)
			_ = os.Remove(hostKeyFile)
			_ = os.Remove(hostKeyFile + ".pub")
			return nil, fmt.Errorf("write onstart script: %w", err)
		}
		onStartCmd = "nohup sh /etc/lmx_onstart.sh >/var/log/lmx-onstart.log 2>&1 & "
	}

	webTermScript, webTermTokFile, webTermTok, _ := writePodWebTerminal(o.SessionID)
	webTermCmd := ""
	if webTermScript != "" && webTermTokFile != "" {
		webTermCmd = "if command -v python3 >/dev/null 2>&1; then nohup python3 /etc/lmx_webterm.py >/var/log/lmx-webterm.log 2>&1 & fi ; "
	}

	containerName := "lmx-compute-" + o.SessionID
	// Bootstrap script contains ZERO untrusted inputs:
	// 1. Exports Docker's PID-1 env (CUDA, conda, PATH, etc.) into /etc/profile.d/lmx-env.sh & /etc/environment so sshd doesn't strip them.
	// 2. Sets /workspace as the default directory on interactive SSH login.
	// 3. Installs openssh-server only if missing (pre-baked images skip apt and boot in ~2s).
	// 4. Starts JupyterLab on :8888 in background if installed and port 8888 is exposed.
	// 5. Starts what the image is for, if it is one of ours (images/ in this repository): /opt/lmx/start.sh.
	// 6. Starts pubkey-only sshd reading the read-only mounted authorized_keys file.
	jupyterCmd := ""
	if has8888 && jupyterToken != "" {
		jupyterCmd = fmt.Sprintf(
			"if command -v jupyter >/dev/null 2>&1; then nohup jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=%s --notebook-dir=/workspace >/var/log/jupyter.log 2>&1 & fi && ",
			jupyterToken,
		)
	}
	bootCmd := "echo '[lmx] bootstrapping container...' >&2 && export DEBIAN_FRONTEND=noninteractive && mkdir -p /run/sshd /workspace /etc/profile.d && " +
		"env | grep -vE '^(_|SHLVL|PWD|OLDPWD|HOME|USER|LOGNAME|TERM|DEBIAN_FRONTEND|HOSTNAME)=' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | sed \"s/'/'\\\\''/g; s/=/='/; s/$/'/; s/^/export /\" > /etc/profile.d/lmx-env.sh && " +
		"env | grep -vE '^(_|SHLVL|PWD|OLDPWD|HOME|USER|LOGNAME|TERM|DEBIAN_FRONTEND|HOSTNAME)=' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' > /etc/environment && " +
		"grep -q 'cd /workspace' /root/.bashrc 2>/dev/null || printf '\\n[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh\\ncd /workspace 2>/dev/null || true\\n' >> /root/.bashrc && " +
		"grep -q 'cd /workspace' /root/.profile 2>/dev/null || printf '\\n[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh\\ncd /workspace 2>/dev/null || true\\n' >> /root/.profile && " +
		"(command -v sshd >/dev/null 2>&1 || (echo '[lmx] installing openssh-server...' >&2 && apt-get update -qq && apt-get install -y -qq openssh-server >/dev/null 2>&1)) && " +
		"install -m 600 /etc/ssh/lmx_host_ed25519_key_src /etc/ssh/lmx_host_ed25519_key && " +
		hfCacheBootSnippet() +
		"KEX_LIST=$(/usr/sbin/sshd -Q kex 2>/dev/null | grep -E '^(mlkem768x25519-sha256|sntrup761x25519-sha512(@openssh\\.com)?|curve25519-sha256(@libssh\\.org)?|ecdh-sha2-nistp384|ecdh-sha2-nistp521)$' | paste -sd, -) && " +
		"KEX_OPT=\"\" && [ -n \"$KEX_LIST\" ] && KEX_OPT=\"-o KexAlgorithms=$KEX_LIST\" ; " +
		jupyterCmd +
		webTermCmd +
		"if [ -x /opt/lmx/start.sh ]; then nohup /opt/lmx/start.sh >/var/log/lmx-start.log 2>&1 & fi ; " +
		onStartCmd +
		"exec /usr/sbin/sshd -D -e -h /etc/ssh/lmx_host_ed25519_key $KEX_OPT -o PermitRootLogin=prohibit-password -o PasswordAuthentication=no -o StrictModes=no -o AuthorizedKeysFile=/etc/ssh/lmx_authorized_keys"

	bindPrefix := ""
	if o.BindLocalOnly {
		bindPrefix = "127.0.0.1:"
	}
	reservedPorts := map[int]bool{}
	localSSHPort, err := pickFreeHostPort(o.SSHPort+o.PortSlot, o.BindLocalOnly, reservedPorts)
	if err != nil {
		removeWorkspaceVolume(o.SessionID)
		_ = os.Remove(authKeyFile)
		_ = os.Remove(hostKeyFile)
		_ = os.Remove(hostKeyFile + ".pub")
		return nil, err
	}
	hostPorts := map[int]int{22: localSSHPort}
	podHostname := "pod-" + strings.ToLower(o.SessionID[:min(8, len(o.SessionID))])
	dockerArgs := []string{
		"run", "-d",
		"--name", containerName,
		"--hostname", podHostname,
		"--label", "lmx.compute.managed=1",
		"--label", "lmx.compute.machine=" + o.MachineID,
		"--label", "lmx.compute.session=" + o.SessionID,
		"--label", "lmx.compute.volume=" + o.SaveVolumeID,
		"--restart", "no",
		// Output is not part of the disk limit: without an end to it a pod could fill the host.
		"--log-driver", "json-file", "--log-opt", "max-size=10m", "--log-opt", "max-file=2",
		"--network", computeBridgeName,
		"--ipc", "private",
		"--sysctl", "net.ipv6.conf.all.disable_ipv6=1",
		"--sysctl", "net.ipv6.conf.default.disable_ipv6=1",
		"--dns", "1.1.1.1",
		"--dns", "8.8.8.8",
		"--dns-search", ".",
		"--security-opt", "no-new-privileges",
		"--cap-drop", "ALL",
		"--cap-add", "CHOWN",
		"--cap-add", "DAC_OVERRIDE",
		"--cap-add", "FOWNER",
		"--cap-add", "SETGID",
		"--cap-add", "SETUID",
		"--cap-add", "KILL",
		"--cap-add", "NET_BIND_SERVICE",
		"--cap-add", "SYS_CHROOT",
		"--cap-add", "AUDIT_WRITE",
		"--pids-limit", strconv.Itoa(podPidsPerGPU * max(1, len(o.GPUIndices))),
		"--ulimit", "nofile=65536:65536",
		// No single file above the disk limit: one fast writer could otherwise pass it before it is noticed.
		"--ulimit", fmt.Sprintf("fsize=%d", int64(max(1, o.DiskGb))<<30),
		"--cpus", strconv.Itoa(max(1, o.CPUCores)),
		"--memory", fmt.Sprintf("%dg", max(1, o.RAMGb)),
		"--memory-swap", fmt.Sprintf("%dg", max(1, o.RAMGb)),
		"--shm-size", fmt.Sprintf("%dg", max(1, o.ShmGb)),
		"--tmpfs", "/tmp:rw,nosuid,nodev,size=2g",
		// Mask host motherboard SMBIOS / DMI identifiers (board_name, board_serial, product_uuid) from container root.
		"--tmpfs", "/sys/devices/virtual/dmi:ro,nosuid,nodev,noexec,size=64k",
		"-v", authKeyFile + ":/etc/ssh/lmx_authorized_keys:ro",
		"-v", hostKeyFile + ":/etc/ssh/lmx_host_ed25519_key_src:ro",
		"-v", volName + ":/workspace:rw",
		"-w", "/workspace",
		"-p", fmt.Sprintf("%s%d:22", bindPrefix, localSSHPort),
	}
	if o.Runtime != "" {
		dockerArgs = append(dockerArgs, "--runtime", o.Runtime)
	} else if o.AcceleratorType != "cuda" {
		// Prevent hosts with `"default-runtime": "nvidia"` from exposing host NVIDIA GPUs (e.g. RTX 3090) to non-CUDA pods.
		dockerArgs = append(dockerArgs, "--runtime", "runc")
	}
	if o.AcceleratorType != "cuda" {
		dockerArgs = append(dockerArgs, "-e", "NVIDIA_VISIBLE_DEVICES=none", "-e", "NVIDIA_DRIVER_CAPABILITIES=")
	}
	if onStartFile != "" {
		dockerArgs = append(dockerArgs, "-v", onStartFile+":/etc/lmx_onstart.sh:ro")
	}
	for _, modelDir := range o.HFCacheModelDirs {
		base := filepath.Base(modelDir)
		if strings.HasPrefix(base, "models--") {
			dockerArgs = append(dockerArgs, "-v", modelDir+":/opt/lmx_hf_hub/"+base+":ro")
		}
	}
	if webTermScript != "" && webTermTokFile != "" {
		dockerArgs = append(dockerArgs, "-v", webTermScript+":/etc/lmx_webterm.py:ro", "-v", webTermTokFile+":/etc/lmx_webterm.tok:ro")
	}
	for name, threads := range podThreadVars(o.CPUCores, len(o.GPUIndices), o.EnvVars, imageEnvNames(o.DockerImage)) {
		dockerArgs = append(dockerArgs, "-e", name+"="+threads)
	}
	if len(o.EnvVars) > 0 {
		envFile, err := writePodEnvFile(o.SessionID, o.EnvVars)
		if err != nil {
			removeWorkspaceVolume(o.SessionID)
			return nil, err
		}
		defer os.Remove(envFile)
		dockerArgs = append(dockerArgs, "--env-file", envFile)
	}
	accelPortOffset := 0
	if o.AcceleratorType == "tenstorrent" {
		accelPortOffset = 50
	}
	webURLs := map[string]string{}
	webTerminalURL := ""
	if webTermScript != "" && webTermTok != "" {
		if wtHostPort, wtErr := pickFreeHostPort(27681+accelPortOffset+o.PortSlot*100, o.BindLocalOnly, reservedPorts); wtErr == nil {
			hostPorts[computeWebTermPort] = wtHostPort
			dockerArgs = append(dockerArgs, "-p", fmt.Sprintf("%s%d:%d", bindPrefix, wtHostPort, computeWebTermPort))
			pubHost := firstNonEmpty(o.PublicHost, "127.0.0.1")
			webTerminalURL = fmt.Sprintf("http://%s:%d/?token=%s", pubHost, wtHostPort, webTermTok)
		}
	}
	for _, p := range o.ExposedPorts {
		if p == 22 || p < 1024 || p > 60000 {
			continue
		}
		preferred := 20000 + p + accelPortOffset + o.PortSlot*100
		if preferred > 65000 {
			preferred = 32000 + accelPortOffset + (p % 10000)
		}
		hostPort, allocErr := pickFreeHostPort(preferred, o.BindLocalOnly, reservedPorts)
		if allocErr != nil {
			continue
		}
		hostPorts[p] = hostPort
		dockerArgs = append(dockerArgs, "-p", fmt.Sprintf("%s%d:%d", bindPrefix, hostPort, p))
		pubHost := firstNonEmpty(o.PublicHost, "127.0.0.1")
		urlStr := fmt.Sprintf("http://%s:%d", pubHost, hostPort)
		if p == 8888 && jupyterToken != "" {
			urlStr += "/?token=" + jupyterToken
		}
		webURLs[strconv.Itoa(p)] = urlStr
	}
	var mountedHugeDirs []string
	var mountedHugeVols []string
	if o.AcceleratorType == "cuda" {
		gpuFlag := o.GPUs
		if len(o.GPUIndices) > 0 {
			parts := make([]string, len(o.GPUIndices))
			for i, idx := range o.GPUIndices {
				parts[i] = strconv.Itoa(idx)
			}
			gpuFlag = "device=" + strings.Join(parts, ",")
		}
		// Engines pin the memory they move to the GPU; it stays within the pod's memory limit.
		dockerArgs = append(dockerArgs, "--gpus", gpuFlag, "--ulimit", "memlock=-1:-1")
	} else if o.AcceleratorType == "tenstorrent" {
		// Zero-scrub on-card GDDR6 DRAM + Tensix L1 SRAM before handing the physical ASIC to a new rental container
		// so zero prior host weights/prompts/activations can leak into the rental.
		scrubTenstorrentDeviceMemory(ctx, o.GPUIndices)
		ttCards := listTenstorrentPhysicalCards()
		totalCards := max(1, len(ttCards))
		podCards := totalCards
		if len(o.GPUIndices) > 0 {
			podCards = len(o.GPUIndices)
		}
		// Compute proportional per-pod 1 GiB hugetlbfs superblock cap so a 1-card renter cannot starve sibling cards.
		total1GPages := totalCards * 2
		if rawHP, hpErr := os.ReadFile("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"); hpErr == nil {
			if n, pErr := strconv.Atoi(strings.TrimSpace(string(rawHP))); pErr == nil && n > 0 {
				total1GPages = n
			}
		}
		podHuge1GGb := max(1, (total1GPages*podCards)/totalCards)
		podHuge2MMb := max(256, 512*podCards)

		// Tenstorrent UMD / TT-Metal / bare-metal `-regen` engines require IPC_LOCK, SYS_NICE (for hwloc
		// NUMA hugepage membind), unlimited memlock, and isolated per-session size-capped 1G/2M hugetlbfs superblocks.
		dockerArgs = append(dockerArgs, "--cap-add", "IPC_LOCK", "--cap-add", "SYS_NICE", "--ulimit", "memlock=-1:-1")
		type hugeMountSpec struct {
			containerPath string
			volName       string
			opts          string
		}
		for _, spec := range []hugeMountSpec{
			{"/dev/hugepages-1G", "lmx-huge1g-" + o.SessionID, fmt.Sprintf("pagesize=1G,size=%dG,mode=0700", podHuge1GGb)},
			{"/dev/hugepages", "lmx-huge2m-" + o.SessionID, fmt.Sprintf("pagesize=2M,size=%dM,mode=0700", podHuge2MMb)},
		} {
			_ = exec.Command("docker", "volume", "rm", "-f", spec.volName).Run()
			if exec.Command(
				"docker", "volume", "create",
				"--driver", "local",
				"--opt", "type=hugetlbfs",
				"--opt", "device=hugetlbfs",
				"--opt", "o="+spec.opts,
				spec.volName,
			).Run() == nil {
				mountedHugeVols = append(mountedHugeVols, spec.volName)
				dockerArgs = append(dockerArgs, "-v", spec.volName+":"+spec.containerPath+":rw")
				continue
			}
			// Fallback to isolated 0700 subdirectory if kernel lacks pagesize= hugetlbfs mount option.
			if st, stErr := os.Stat(spec.containerPath); stErr == nil && st.IsDir() {
				subDir := filepath.Join(spec.containerPath, "lmx-ws-"+o.SessionID)
				_ = os.RemoveAll(subDir)
				if mkErr := os.MkdirAll(subDir, 0o700); mkErr == nil {
					mountedHugeDirs = append(mountedHugeDirs, subDir)
					dockerArgs = append(dockerArgs, "-v", subDir+":"+spec.containerPath+":rw")
				}
			}
		}
		if len(o.GPUIndices) > 0 {
			seenDevs := map[string]bool{}
			for _, cardIdx := range o.GPUIndices {
				if cardIdx >= 0 && cardIdx < len(ttCards) {
					for _, dev := range ttCards[cardIdx].DevNodes {
						if !seenDevs[dev] {
							seenDevs[dev] = true
							dockerArgs = append(dockerArgs, "--device", dev+":"+dev)
						}
					}
				} else {
					dev := fmt.Sprintf("/dev/tenstorrent/%d", cardIdx)
					if !seenDevs[dev] {
						seenDevs[dev] = true
						dockerArgs = append(dockerArgs, "--device", dev+":"+dev)
					}
				}
			}
			// Do NOT inject TT_VISIBLE_DEVICES with host chip indices: Docker `--device` cgroup isolation
			// exposes only the assigned card's `/dev/tenstorrent/<N>` character nodes, which `tt-umd`
			// re-indexes locally to `0..K-1` (passing `TT_VISIBLE_DEVICES=2,3` crashes `tt-umd` on Card 1!).
		} else if ttNodes := listTenstorrentDevNodes(); len(ttNodes) > 0 {
			for _, dev := range ttNodes {
				dockerArgs = append(dockerArgs, "--device", dev+":"+dev)
			}
		} else {
			dockerArgs = append(dockerArgs, "--device", "/dev/tenstorrent:/dev/tenstorrent")
		}
	}
	// Instead of what the image would start (vllm serve, a notebook as some user): bootCmd has to run, as root.
	dockerArgs = append(dockerArgs, "--user", "0", "--entrypoint", "sh", o.DockerImage, "-c", bootCmd)

	var stdout, stderr bytes.Buffer
	cmd := exec.Command("docker", dockerArgs...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		removeWorkspaceVolume(o.SessionID)
		_ = os.Remove(authKeyFile)
		_ = os.Remove(hostKeyFile)
		_ = os.Remove(hostKeyFile + ".pub")
		if webTermScript != "" {
			_ = os.Remove(webTermScript)
		}
		if webTermTokFile != "" {
			_ = os.Remove(webTermTokFile)
		}
		for _, hd := range mountedHugeDirs {
			_ = os.RemoveAll(hd)
		}
		for _, hv := range mountedHugeVols {
			_ = exec.Command("docker", "volume", "rm", "-f", hv).Run()
		}
		return nil, fmt.Errorf("docker run failed: %v (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return &computeStartedPod{
		ContainerID:        strings.TrimSpace(stdout.String()),
		WebURLs:            webURLs,
		WebTerminalToken:   webTermTok,
		WebTerminalURL:     webTerminalURL,
		HostPorts:          hostPorts,
		SSHHostFingerprint: hostFP,
		SSHHostPublicKey:   hostPubKey,
	}, nil
}

func computeMachineStatePath() string {
	if cfgDir, err := os.UserConfigDir(); err == nil && cfgDir != "" {
		return filepath.Join(cfgDir, "localmaxxing", "compute-machines.json")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "localmaxxing", "compute-machines.json")
}

func loadSavedComputeMachineID(baseURL, accel string) string {
	b, err := os.ReadFile(computeMachineStatePath())
	if err != nil {
		return ""
	}
	var m map[string]string
	if json.Unmarshal(b, &m) != nil {
		return ""
	}
	host, _ := os.Hostname()
	baseKey := strings.TrimRight(baseURL, "/") + "|" + host
	if a := strings.ToLower(strings.TrimSpace(accel)); a != "" {
		if id := strings.TrimSpace(m[baseKey+"|"+a]); id != "" {
			return id
		}
		// Only fall back to legacy unqualified `baseKey` if NO accelerator-scoped entry exists yet for this host.
		for _, other := range []string{"cuda", "tenstorrent", "rocm", "metal", "cpu"} {
			if strings.TrimSpace(m[baseKey+"|"+other]) != "" {
				return ""
			}
		}
		return strings.TrimSpace(m[baseKey])
	}
	if id := strings.TrimSpace(m[baseKey]); id != "" {
		return id
	}
	for _, a := range []string{"cuda", "tenstorrent", "rocm", "metal", "cpu"} {
		if id := strings.TrimSpace(m[baseKey+"|"+a]); id != "" {
			return id
		}
	}
	return ""
}

func saveComputeMachineID(baseURL, accel, machineID string) {
	if machineID == "" {
		return
	}
	p := computeMachineStatePath()
	_ = os.MkdirAll(filepath.Dir(p), 0o700)
	if lockF, lErr := os.OpenFile(p+".lock", os.O_CREATE|os.O_RDWR, 0o600); lErr == nil {
		lockFile(lockF)
		defer func() {
			unlockFile(lockF)
			_ = lockF.Close()
		}()
	}
	m := map[string]string{}
	if b, err := os.ReadFile(p); err == nil {
		_ = json.Unmarshal(b, &m)
	}
	host, _ := os.Hostname()
	baseKey := strings.TrimRight(baseURL, "/") + "|" + host
	if a := strings.ToLower(strings.TrimSpace(accel)); a != "" {
		m[baseKey+"|"+a] = machineID
	}
	m[baseKey] = machineID
	if b, err := json.MarshalIndent(m, "", "  "); err == nil {
		tmp := fmt.Sprintf("%s.tmp.%d", p, os.Getpid())
		if os.WriteFile(tmp, b, 0o600) == nil {
			_ = os.Rename(tmp, p)
		}
	}
}

// missingAcceleratorError says why this machine has nothing to rent out, or is nil. A GPU that is there but does
// not answer (a driver updated without a reboot) must not turn into a listing for a CPU.
func missingAcceleratorError(preferred string, specs detectedHostSpecs) error {
	preferred = strings.ToLower(strings.TrimSpace(preferred))
	if preferred == "cpu" || specs.AcceleratorType != "cpu" {
		return nil
	}
	hints := []string{"To rent out the CPU only: --accelerator cpu"}
	reason := "no GPU or accelerator was found on this machine"
	if _, err := exec.LookPath("nvidia-smi"); err == nil && preferred != "tenstorrent" && preferred != "tt" {
		if out, err := exec.Command("nvidia-smi").CombinedOutput(); err != nil {
			reason = "the NVIDIA driver does not work: " + lastBytes(strings.SplitN(string(out), "\n", 2)[0], 200)
			if strings.Contains(string(out), "version mismatch") {
				hints = []string{"The driver was updated while it was in use: reboot this machine."}
			}
		}
	}
	return cliError{"accelerator_not_found", reason, hints, nil}
}

// unsavedComputeMachines are the machines whose stopped pods on this computer have files that were not saved.
func unsavedComputeMachines() []string {
	out, err := exec.Command("docker", "ps", "-a", "--filter", "label=lmx.compute.managed=1", "--filter", "status=exited",
		"--format", "{{.Label \"lmx.compute.machine\"}}\t{{.Label \"lmx.compute.volume\"}}").Output()
	if err != nil {
		return nil
	}
	var machines []string
	for line := range strings.Lines(string(out)) {
		machine, volume, _ := strings.Cut(strings.TrimRight(line, "\n"), "\t")
		if machine != "" && volume != "" && !slices.Contains(machines, machine) {
			machines = append(machines, machine)
		}
	}
	return machines
}

// unsavedComputePod is a container an earlier run of the host left behind with a volume still to be saved.
type unsavedComputePod struct {
	containerID, sessionID, volumeID, image string
}

// cleanupOrphanedComputeContainers removes the pods an earlier run left behind, except those whose /workspace
// has yet to be saved: they are stopped and returned.
type persistedComputePodState struct {
	SessionID      string         `json:"sessionId"`
	ContainerID    string         `json:"containerId"`
	DockerImage    string         `json:"dockerImage"`
	SSHFingerprint string         `json:"sshFingerprint,omitempty"`
	PortSlot       int            `json:"portSlot"`
	HostPorts      map[int]int    `json:"hostPorts,omitempty"`
	ProxyToken     string         `json:"proxyToken,omitempty"`
	DiskLimitBytes int64          `json:"diskLimitBytes"`
	VolumeID       string         `json:"volumeId,omitempty"`
	GPUIndices     []int          `json:"gpuIndices,omitempty"`
	RunningUpdate  map[string]any `json:"runningUpdate,omitempty"`
}

func activePodsStatePath(machineID string) string {
	safeID := strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '_'
	}, strings.TrimSpace(machineID))
	if safeID == "" {
		safeID = "default"
	}
	if cfgDir, err := os.UserConfigDir(); err == nil && cfgDir != "" {
		return filepath.Join(cfgDir, "localmaxxing", "active-pods-"+safeID+".json")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "localmaxxing", "active-pods-"+safeID+".json")
}

func loadPersistedActivePods(machineID string) map[string]persistedComputePodState {
	out := map[string]persistedComputePodState{}
	raw, err := os.ReadFile(activePodsStatePath(machineID))
	if err != nil || len(bytes.TrimSpace(raw)) == 0 {
		return out
	}
	var list []persistedComputePodState
	if json.Unmarshal(raw, &list) != nil {
		return out
	}
	for _, item := range list {
		if item.SessionID != "" && item.ContainerID != "" {
			out[item.SessionID] = item
		}
	}
	return out
}

func savePersistedActivePods(machineID string, states []persistedComputePodState) {
	p := activePodsStatePath(machineID)
	if len(states) == 0 {
		_ = os.Remove(p)
		return
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return
	}
	raw, err := json.MarshalIndent(states, "", "  ")
	if err != nil {
		return
	}
	tmp := p + ".tmp"
	if os.WriteFile(tmp, append(raw, '\n'), 0o600) == nil {
		_ = os.Rename(tmp, p)
	}
}

func reattachOrCleanupComputeContainers(machineID, relayURL, bearerKey string) ([]persistedComputePodState, []unsavedComputePod) {
	persisted := loadPersistedActivePods(machineID)
	var reattached []persistedComputePodState
	var unsaved []unsavedComputePod
	if tRe, tUn := reattachOrCleanupTartVMs(machineID, persisted); len(tRe) > 0 || len(tUn) > 0 {
		reattached = append(reattached, tRe...)
		unsaved = append(unsaved, tUn...)
	}
	filterArgs := []string{
		"ps", "-a",
		"--filter", "label=lmx.compute.managed=1",
	}
	if machineID != "" {
		filterArgs = append(filterArgs, "--filter", "label=lmx.compute.machine="+machineID)
	}
	filterArgs = append(filterArgs, "--format", "{{.ID}}\t{{.Label \"lmx.compute.session\"}}\t{{.Label \"lmx.compute.volume\"}}\t{{.Image}}")
	out, err := exec.Command("docker", filterArgs...).Output()
	if err != nil {
		return reattached, unsaved
	}
	for line := range strings.Lines(string(out)) {
		fields := strings.Split(strings.TrimRight(line, "\n"), "\t")
		if len(fields) != 4 || fields[0] == "" {
			continue
		}
		pod := unsavedComputePod{containerID: fields[0], sessionID: fields[1], volumeID: fields[2], image: fields[3]}
		if saved, ok := persisted[pod.sessionID]; ok && pod.sessionID != "" && containerExitReason(pod.containerID) == "" {
			saved.ContainerID = pod.containerID
			if saved.DockerImage == "" {
				saved.DockerImage = pod.image
			}
			if saved.VolumeID == "" {
				saved.VolumeID = pod.volumeID
			}
			reattached = append(reattached, saved)
			continue
		}
		if helpers, err := exec.Command("docker", "ps", "-aq", "--filter", "label=lmx.compute.helper="+pod.sessionID).Output(); err == nil {
			for _, id := range strings.Fields(string(helpers)) {
				_ = exec.Command("docker", "rm", "-f", id).Run()
			}
		}
		if pod.sessionID != "" && pod.volumeID != "" {
			fmt.Printf("[volume] session %s was left with unsaved files by an earlier run; saving them\n", pod.sessionID)
			_ = exec.Command("docker", "stop", "-t", "10", pod.containerID).Run()
			unsaved = append(unsaved, pod)
			continue
		}
		fmt.Printf("[cleanup] removing orphaned compute pod %s (session %s) from prior daemon run\n", pod.containerID, pod.sessionID)
		stopComputeContainer(pod.containerID, pod.sessionID)
	}
	_, _ = relayURL, bearerKey
	return reattached, unsaved
}

func cleanupOrphanedComputeContainers(machineID string) []unsavedComputePod {
	savePersistedActivePods(machineID, nil)
	_, unsaved := reattachOrCleanupComputeContainers(machineID, "", "")
	return unsaved
}

func parseComputeHourBlocks(raw string) ([]map[string]any, error) {
	seen := map[int]bool{}
	var blocks []map[string]any
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		hStr, pStr, ok := strings.Cut(s, ":")
		if !ok {
			return nil, fmt.Errorf("invalid block %q in --blocks (expected HOURS:PRICE, e.g. 4:0.85,24:4.00)", s)
		}
		hrs, err := strconv.Atoi(strings.TrimSpace(hStr))
		if err != nil || hrs < 1 || hrs > 720 {
			return nil, fmt.Errorf("invalid hours %q in --blocks (must be 1-720)", hStr)
		}
		price, err := strconv.ParseFloat(strings.TrimSpace(pStr), 64)
		if err != nil || price < 0 || price > 50000 {
			return nil, fmt.Errorf("invalid price %q in --blocks (must be 0-50000)", pStr)
		}
		if !seen[hrs] {
			seen[hrs] = true
			blocks = append(blocks, map[string]any{"hours": hrs, "priceUsd": price})
		}
	}
	return blocks, nil
}

func parseComputePorts(raw string) ([]int, error) {
	seen := map[int]bool{}
	var ports []int
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		p, err := strconv.Atoi(s)
		if err != nil || p < 1 || p > 65535 {
			return nil, fmt.Errorf("invalid port %q in --ports (must be 1-65535)", s)
		}
		if !seen[p] {
			seen[p] = true
			ports = append(ports, p)
		}
	}
	return ports, nil
}

func randomHex16() string {
	b := make([]byte, 16)
	if f, err := os.Open("/dev/urandom"); err == nil {
		_, _ = f.Read(b)
		_ = f.Close()
	}
	return fmt.Sprintf("%x", b)
}

func computeStringField(m map[string]any, key string) string {
	if m == nil {
		return ""
	}
	s, _ := m[key].(string)
	return s
}

func parseComputeDriverMajor(ver string) int {
	ver = strings.TrimSpace(ver)
	if ver == "" {
		return 0
	}
	majorStr, _, _ := strings.Cut(ver, ".")
	n, _ := strconv.Atoi(majorStr)
	return max(0, n)
}

// computeTemplateImages are the images of the site's templates for an accelerator, the most used first.
func computeTemplateImages(baseURL, accelerator, driverVersion string) []string {
	answer, err := fetchJSON("GET", baseURL+"/api/compute/machines?online=1", "", nil)
	if err != nil {
		return nil
	}
	raw, _ := json.Marshal(answer)
	var listed struct {
		Templates []struct {
			DockerImage      string   `json:"dockerImage"`
			AcceleratorTypes []string `json:"acceleratorTypes"`
			MinDriverMajor   int      `json:"minDriverMajor"`
		} `json:"templates"`
	}
	_ = json.Unmarshal(raw, &listed)
	hostMajor := parseComputeDriverMajor(driverVersion)
	var images []string
	for _, template := range listed.Templates {
		if template.MinDriverMajor > 0 && accelerator == "cuda" && hostMajor > 0 && hostMajor < template.MinDriverMajor {
			continue
		}
		if slices.Contains(template.AcceleratorTypes, accelerator) && !slices.Contains(images, template.DockerImage) {
			images = append(images, template.DockerImage)
		}
	}
	return images
}

// prepullMinFreeBytes is the free disk below which a host fetches nothing ahead of a rental.
const prepullMinFreeBytes = 60 << 30

// prepullComputeImages fetches images before someone rents: a pod whose image is there starts in seconds.
func prepullComputeImages(images []string) {
	for _, img := range images {
		if free := hostFreeDiskBytes(); free > 0 && free < prepullMinFreeBytes {
			fmt.Printf("[prepull] under %d GB of free disk: %s and the rest are fetched when they are rented\n", int64(prepullMinFreeBytes>>30), img)
			return
		}
		if err := exec.Command("docker", "image", "inspect", img).Run(); err == nil {
			fmt.Printf("[prepull] cached: %s\n", img)
			continue
		}
		t0 := time.Now()
		fmt.Printf("[prepull] pulling %s...\n", img)
		out, err := exec.Command("docker", "pull", img).CombinedOutput()
		if err != nil {
			fmt.Fprintf(os.Stderr, "[prepull] failed %s: %v (%s)\n", img, err, strings.TrimSpace(string(out)))
			continue
		}
		fmt.Printf("[prepull] ready: %s (%.1fs)\n", img, time.Since(t0).Seconds())
	}
}

func stopComputeContainer(containerID, sessionID string) {
	if vmName, ok := isTartContainerID(containerID); ok {
		stopTartComputeVM(vmName, sessionID, false)
		return
	}
	if sessionID != "" && tartExistingWorkspaceMountDir(sessionID) != "" {
		stopTartComputeVM("lmx-vm-"+sessionID, sessionID, false)
		return
	}
	if containerID != "" {
		// Unlink any root-owned hugepage files inside the container's isolated hugetlbfs mount before removal.
		cleanCtx, cleanCancel := context.WithTimeout(context.Background(), 3*time.Second)
		_ = exec.CommandContext(cleanCtx, "docker", "exec", containerID, "sh", "-c", "rm -rf /dev/hugepages-1G/* /dev/hugepages/* 2>/dev/null || true").Run()
		cleanCancel()
		// With the volumes its image declares; /workspace has a name and stays.
		_ = exec.Command("docker", "rm", "-f", "-v", containerID).Run()
	}
	if sessionID != "" {
		for _, hv := range []string{"lmx-huge1g-" + sessionID, "lmx-huge2m-" + sessionID} {
			_ = exec.Command("docker", "volume", "rm", "-f", hv).Run()
		}
		for _, hp := range []string{"/dev/hugepages", "/dev/hugepages-1G"} {
			_ = os.RemoveAll(filepath.Join(hp, "lmx-ws-"+sessionID))
		}
		removeWorkspaceVolume(sessionID)
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".authorized_keys"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".onstart.sh"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".env"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".host_ed25519"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".host_ed25519.pub"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".webterm.py"))
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".webterm.tok"))
	}
}

func handleComputeHost(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute host needs your LocalMaxxing API key.")
	}
	firewallOK := checkComputeFirewallActive()
	if !firewallOK && os.Geteuid() == 0 {
		if err := handleComputeSetupFirewall(args); err == nil {
			firewallOK = true
		}
	}
	if !firewallOK && !hasFlag(args, "allow-unhardened-lan") {
		return cliError{
			"firewall_not_configured",
			"Compute container firewall is not active since last boot. Run `sudo lmx compute setup-firewall` first (or pass --allow-unhardened-lan for local dev only).",
			nil,
			nil,
		}
	}
	containerRuntime, isolationTier, rtErr := validateComputeRuntime(opt(args, "runtime"))
	if rtErr != nil {
		return cliError{"invalid_argument", rtErr.Error(), nil, nil}
	}
	templatesOnly := hasFlag(args, "templates-only")
	exitWhenDrained := hasFlag(args, "exit-when-drained")
	allowUncappedLinuxDiskFallback = hasFlag(args, "allow-uncapped-disk")
	maxTempLimit := 0
	if mt := opt(args, "max-temp"); mt != "" {
		n, mtErr := strconv.Atoi(mt)
		if mtErr != nil || n < 30 || n > 120 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --max-temp %q (must be 30-120 °C)", mt), nil, nil}
		}
		maxTempLimit = n
	}
	scheduleWin, schedErr := parseHostScheduleWindow(opt(args, "schedule"))
	if schedErr != nil {
		return cliError{"invalid_argument", schedErr.Error(), nil, nil}
	}
	specs := detectLocalComputeSpecsFor(opt(args, "accelerator"))
	if specs.AcceleratorType == "metal" && containerRuntime == "" {
		containerRuntime = "tart"
		isolationTier = "vm"
	}
	machineID := opt(args, "machine-id")
	// saveOnly: nothing can be rented out, but an earlier run left files to be saved.
	saveOnly := false
	if err := missingAcceleratorError(opt(args, "accelerator"), specs); err != nil {
		if machineID == "" {
			machineID = loadSavedComputeMachineID(apiURL(args), opt(args, "accelerator"))
		}
		if !slices.Contains(unsavedComputeMachines(), machineID) {
			return err
		}
		saveOnly = true
		fmt.Fprintf(os.Stderr, "[volume] %v\nNot taking rentals; saving the files an earlier run left, then stopping.\n", err)
	}
	overrideCores, _ := strconv.Atoi(opt(args, "cpu-cores"))
	overrideRAM, _ := strconv.Atoi(opt(args, "ram-gb"))
	overrideDisk, _ := strconv.Atoi(opt(args, "disk-gb"))
	allocCores, allocRAM, allocShm, allocDisk := allocatablePodResources(specs, overrideCores, overrideRAM, overrideDisk)
	specs.DiskGb = allocDisk
	if specs.TotalBoxAccelerators > specs.GPUCount {
		fmt.Printf("[hybrid-host] partitioning host resources across %d/%d box accelerators: %d CPU cores · %d GB RAM · %d GB scratch disk\n",
			specs.GPUCount, specs.TotalBoxAccelerators, allocCores, allocRAM, allocDisk)
	}
	if specs.AcceleratorType == "tenstorrent" && tenstorrentDevicesInUseOnHost() {
		fmt.Fprintf(os.Stderr, "[tenstorrent] warning: /dev/tenstorrent/* is currently held open by another local host process (e.g. ttmx/vLLM)\n")
	}
	title := firstNonEmpty(opt(args, "title"), fmt.Sprintf("%dx %s (%d GB)", specs.GPUCount, specs.GPUModel, specs.VRAMGb))
	price := 0.25
	explicitPrice := false
	if p := firstNonEmpty(opt(args, "price"), opt(args, "price-per-hour")); p != "" {
		if v, err := strconv.ParseFloat(p, 64); err == nil && v >= 0 {
			price = v
			explicitPrice = true
		}
	} else if hasFlag(args, "auto-price") {
		if autoP, aErr := resolveAutoMarketHourlyPrice(apiURL(args), specs.GPUModel, specs.GPUCount); aErr == nil && autoP > 0 {
			price = autoP
			explicitPrice = true
			fmt.Printf("[auto-price] set hourly rate to live market median: $%.2f/hr (%dx %s)\n", price, specs.GPUCount, specs.GPUModel)
		}
	}
	gpus := firstNonEmpty(opt(args, "gpus"), "all")
	directHost := opt(args, "direct-host")
	relayURL := firstNonEmpty(opt(args, "relay"), opt(args, "relay-url"), os.Getenv("LMX_COMPUTE_RELAY_URL"))
	if relayURL == "" && directHost == "" && strings.Contains(strings.ToLower(apiURL(args)), "localmaxxing.com") {
		relayURL = "https://relay.lmxcompute.com"
	}
	region := opt(args, "region")
	sshPort := 22022
	if specs.AcceleratorType == "tenstorrent" {
		sshPort = 22122
	}
	if sp := opt(args, "ssh-port"); sp != "" {
		if v, err := strconv.Atoi(sp); err == nil && v > 0 {
			sshPort = v
		}
	}

	if machineID == "" && !hasFlag(args, "new") {
		if savedID := loadSavedComputeMachineID(apiURL(args), specs.AcceleratorType); savedID != "" {
			mineRes, err := fetchJSON("GET", apiURL(args)+"/api/compute/machines?mine=true", key, nil)
			if err != nil {
				return err // no reason to list this machine a second time
			}
			raw, _ := json.Marshal(mineRes)
			var mine struct {
				Machines []struct {
					ID string `json:"id"`
				} `json:"machines"`
			}
			_ = json.Unmarshal(raw, &mine)
			for _, m := range mine.Machines {
				if m.ID == savedID {
					machineID = savedID
					break
				}
			}
		}
	}
	if machineID == "" {
		payload := map[string]any{
			"title":           title,
			"gpuModel":        specs.GPUModel,
			"gpuCount":        specs.GPUCount,
			"vramGb":          specs.VRAMGb,
			"acceleratorType": specs.AcceleratorType,
			"cpuCores":        allocCores,
			"ramGb":           allocRAM,
			"diskGb":          specs.DiskGb,
			"pricePerHourUsd": price,
			"isolationTier":   isolationTier,
		}
		if specs.DriverVersion != "" {
			payload["driverVersion"] = specs.DriverVersion
		}
		if region != "" {
			payload["region"] = region
		}
		if blocksOpt := opt(args, "blocks"); blocksOpt != "" {
			blocks, err := parseComputeHourBlocks(blocksOpt)
			if err != nil {
				return cliError{"invalid_argument", err.Error(), nil, nil}
			}
			if len(blocks) > 0 {
				payload["hourBlocks"] = blocks
			}
		}
		if directHost != "" {
			payload["directHost"] = directHost
		}
		if hasFlag(args, "whole-machine") {
			payload["allowPartialGpu"] = false
		}
		if hasFlag(args, "drain") {
			payload["draining"] = true
		}
		if err := applyHostProMachineFields(args, payload, false); err != nil {
			return err
		}
		created, err := fetchJSON("POST", apiURL(args)+"/api/compute/machines", key, payload)
		if err != nil {
			return err
		}
		raw, _ := json.Marshal(created)
		var out struct {
			Machine struct {
				ID string `json:"id"`
			} `json:"machine"`
		}
		_ = json.Unmarshal(raw, &out)
		if out.Machine.ID == "" {
			return fmt.Errorf("server did not return a machine ID")
		}
		machineID = out.Machine.ID
		saveComputeMachineID(apiURL(args), specs.AcceleratorType, machineID)
		if hasFlag(args, "drain") {
			_, _ = fetchJSON("PATCH", apiURL(args)+"/api/compute/machines/"+url.PathEscape(machineID), key, map[string]any{"draining": true})
		}
		fmt.Printf("Registered compute machine %s (%s · $%.2f/hr)\n", machineID, title, price)
	} else {
		saveComputeMachineID(apiURL(args), specs.AcceleratorType, machineID)
		resumePatch := map[string]any{}
		if explicitPrice {
			resumePatch["pricePerHourUsd"] = price
		}
		if hasFlag(args, "drain") {
			resumePatch["draining"] = true
		} else if hasFlag(args, "undrain") {
			resumePatch["draining"] = false
		}
		if err := applyHostProMachineFields(args, resumePatch, true); err != nil {
			return err
		}
		if len(resumePatch) > 0 {
			_, _ = fetchJSON("PATCH", apiURL(args)+"/api/compute/machines/"+url.PathEscape(machineID), key, resumePatch)
		}
		fmt.Printf("Resuming compute machine %s (pass --new to register a separate listing)\n", machineID)
	}

	idleJob := newIdleBackgroundRunner(opt(args, "idle-cmd"))
	defer idleJob.StopForRental()

	// Re-attach still-running compute pods across daemon restarts/crashes (or clean up stopped/orphaned ones).
	reattachCandidates, unsaved := reattachOrCleanupComputeContainers(machineID, relayURL, key)
	for _, other := range unsavedComputeMachines() {
		if other != machineID {
			fmt.Fprintf(os.Stderr, "[volume] machine %s left files here that are not saved, unless its host runs as well. Save them: lmx compute host --machine-id %s\n", other, other)
		}
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)
	reloadCh := make(chan os.Signal, 1)
	signal.Notify(reloadCh, syscall.SIGHUP)
	defer signal.Stop(reloadCh)

	type activeComputePod struct {
		sessionID      string
		containerID    string
		dockerImage    string
		sshFingerprint string
		portSlot       int
		hostPorts      map[int]int
		proxyToken     string
		tunnel         *computetunnel.Client
		diskLimitBytes int64
		leaseExpiresAt time.Time
		startedAt      time.Time
		// running is the report that the pod runs, repeated while the site still asks for its start.
		running map[string]any
		// volumeID is the volume /workspace is saved to; empty when it is not.
		volumeID string
		// ended: the container is stopped and only the save is left. announced: the site knows.
		ended     bool
		announced bool
		endReason string
		// cancelSave ends the save in progress; nil when there is none.
		cancelSave context.CancelFunc
		save       *transferProgress
		// workspaceBytes is what /workspace held when it was last measured.
		workspaceBytes int64
		gpuIndices     []int
		lastActiveAt   time.Time
		lastTunnelUnix int64
		snapshottingID string
	}
	// All of this belongs to this goroutine. Pod starts and volume saves take minutes to hours and run in
	// their own, which hand back what is to be done about the result as an event.
	activePods := map[string]*activeComputePod{}
	persistActivePods := func() {
		var states []persistedComputePodState
		for _, p := range activePods {
			if p.ended || p.containerID == "" {
				continue
			}
			states = append(states, persistedComputePodState{
				SessionID:      p.sessionID,
				ContainerID:    p.containerID,
				DockerImage:    p.dockerImage,
				SSHFingerprint: p.sshFingerprint,
				PortSlot:       p.portSlot,
				HostPorts:      p.hostPorts,
				ProxyToken:     p.proxyToken,
				DiskLimitBytes: p.diskLimitBytes,
				VolumeID:       p.volumeID,
				GPUIndices:     p.gpuIndices,
				RunningUpdate:  p.running,
			})
		}
		savePersistedActivePods(machineID, states)
	}
	type startingPod struct {
		cancel  context.CancelFunc
		restore *transferProgress // nil when there is no volume to restore
	}
	starting := map[string]startingPod{}
	// uploadMbps is the speed of the last save, or before there was one of a probe.
	uploadMbps, uploadMeasured := 0, false
	events := make(chan func(), 64)
	usedSlots := map[int]bool{}
	allocSlot := func() int {
		for i := 0; i < 64; i++ {
			if !usedSlots[i] {
				usedSlots[i] = true
				return i
			}
		}
		return 0
	}

	for _, cand := range reattachCandidates {
		var podTun *computetunnel.Client
		if relayURL != "" && len(cand.HostPorts) > 0 && cand.ProxyToken != "" {
			localTargets := make(map[int]string, len(cand.HostPorts))
			for cPort, hPort := range cand.HostPorts {
				localTargets[cPort] = fmt.Sprintf("127.0.0.1:%d", hPort)
			}
			cid := cand.ContainerID
			dialCtx, dialCancel := context.WithTimeout(context.Background(), 15*time.Second)
			tun, tunErr := computetunnel.Dial(dialCtx, computetunnel.DialOptions{
				RelayURL:     relayURL,
				BearerToken:  key,
				MachineID:    machineID,
				SessionID:    cand.SessionID,
				ProxyToken:   cand.ProxyToken,
				LocalTargets: localTargets,
				OnExec: func(execCtx context.Context, req computetunnel.ExecRequest) computetunnel.ExecResponse {
					return runContainerControlExec(execCtx, cid, req)
				},
			})
			dialCancel()
			if tunErr != nil {
				fmt.Fprintf(os.Stderr, "[reattach] tunnel reconnect failed for session %s (%v); cleaning up container\n", cand.SessionID, tunErr)
				if cand.VolumeID != "" {
					_ = exec.Command("docker", "stop", "-t", "10", cand.ContainerID).Run()
					unsaved = append(unsaved, unsavedComputePod{containerID: cand.ContainerID, sessionID: cand.SessionID, volumeID: cand.VolumeID, image: cand.DockerImage})
				} else {
					stopComputeContainer(cand.ContainerID, cand.SessionID)
				}
				continue
			}
			podTun = tun
		}
		usedSlots[cand.PortSlot] = true
		activePods[cand.SessionID] = &activeComputePod{
			sessionID:      cand.SessionID,
			containerID:    cand.ContainerID,
			dockerImage:    cand.DockerImage,
			sshFingerprint: cand.SSHFingerprint,
			portSlot:       cand.PortSlot,
			hostPorts:      cand.HostPorts,
			proxyToken:     cand.ProxyToken,
			tunnel:         podTun,
			diskLimitBytes: cand.DiskLimitBytes,
			leaseExpiresAt: time.Now().Add(5 * time.Minute),
			startedAt:      time.Now().Add(-5 * time.Second),
			running:        cand.RunningUpdate,
			volumeID:       cand.VolumeID,
			gpuIndices:     cand.GPUIndices,
			lastActiveAt:   time.Now(),
		}
		fmt.Printf("[reattach] seamlessly re-attached running compute pod %s (session %s) with zero container downtime\n",
			cand.ContainerID[:min(12, len(cand.ContainerID))], cand.SessionID)
	}
	persistActivePods()

	teardownPod := func(sid string, fallbackCID string) {
		if pod, ok := activePods[sid]; ok {
			if pod.tunnel != nil {
				_ = pod.tunnel.Close()
			}
			stopComputeContainer(firstNonEmpty(pod.containerID, fallbackCID), sid)
			delete(usedSlots, pod.portSlot)
			delete(activePods, sid)
			persistActivePods()
			if specs.AcceleratorType == "tenstorrent" && len(pod.gpuIndices) > 0 {
				scrubTenstorrentDeviceMemory(context.Background(), pod.gpuIndices)
			} else if specs.AcceleratorType == "tenstorrent" && len(activePods) == 0 {
				scrubTenstorrentDeviceMemory(context.Background(), nil)
			}
			if pod.cancelSave != nil {
				pod.cancelSave()
			}
			return
		}
		if fallbackCID != "" || sid != "" {
			stopComputeContainer(fallbackCID, sid)
			if specs.AcceleratorType == "tenstorrent" {
				// Only scrub physical cards NOT currently held by active sibling pods!
				busyCards := map[int]bool{}
				for _, ap := range activePods {
					for _, idx := range ap.gpuIndices {
						busyCards[idx] = true
					}
				}
				if len(busyCards) == 0 && len(activePods) == 0 {
					scrubTenstorrentDeviceMemory(context.Background(), nil)
				} else if len(activePods) > 0 {
					var freeCards []int
					for idx := 0; idx < max(1, specs.GPUCount); idx++ {
						if !busyCards[idx] {
							freeCards = append(freeCards, idx)
						}
					}
					if len(freeCards) > 0 {
						scrubTenstorrentDeviceMemory(context.Background(), freeCards)
					}
				}
			}
		}
	}

	hbURL := apiURL(args) + "/api/compute/machines/" + url.PathEscape(machineID) + "/heartbeat"
	shuttingDown := saveOnly
	sendHeartbeat := func(body map[string]any) (map[string]any, error) {
		if shuttingDown {
			body["status"] = "OFFLINE"
		}
		res, err := fetchJSON("POST", hbURL, key, body)
		if err != nil {
			return nil, err
		}
		return asObject(res), nil
	}

	reportStopped := func(sid string) {
		_, _ = sendHeartbeat(map[string]any{"sessionUpdate": map[string]any{"sessionId": sid, "status": "STOPPED"}})
	}

	// startSave saves a pod's /workspace to its volume: once while it runs, or after it ended until it is saved
	// or the site no longer takes it.
	startSave := func(pod *activeComputePod) {
		ctx, cancel := context.WithCancel(context.Background())
		pod.cancelSave = cancel
		sid, image, final := pod.sessionID, pod.dockerImage, pod.ended
		kind := "checkpoint"
		if final {
			kind = "save"
		}
		progress := newTransferProgress(kind)
		progress.rawTotal.Store(pod.workspaceBytes)
		pod.save = progress
		started := time.Now()
		reportError := func(err error) {
			fmt.Fprintf(os.Stderr, "[volume] session %s: %v\n", sid, err)
			_, _ = sendHeartbeat(map[string]any{"volumeError": map[string]any{"sessionId": sid, "error": lastBytes(err.Error(), 400)}})
		}
		uploader := volumeUploader{
			endpoint:  apiURL(args) + "/api/compute/volumes/" + url.PathEscape(pod.volumeID) + "/upload",
			apiKey:    key,
			sessionID: sid,
			progress:  progress,
		}
		if !final {
			uploader.stallLimit = volumeStallLimit
		} else {
			uploader.onRetry = func(err error) {
				events <- func() {
					if ctx.Err() == nil {
						reportError(err)
					}
				}
			}
		}
		go func() {
			var stored volumeArchive
			var err error
			if final {
				if bytes := stoppedWorkspaceBytes(image, sid); bytes > 0 {
					progress.rawTotal.Store(bytes)
				}
				stored, err = saveEndedWorkspace(ctx, uploader, image)
			} else {
				stored, err = saveWorkspace(ctx, uploader, image, true, 0)
			}
			events <- func() {
				if ctx.Err() != nil {
					return
				}
				cancel()
				pod.cancelSave, pod.save = nil, nil
				if err == nil {
					// A small one says more about latency than about speed.
					if stored.SizeBytes >= 32_000_000 {
						uploadMbps, uploadMeasured = megabits(stored.SizeBytes, time.Since(started)), true
					}
					fmt.Printf("[volume] saved session %s to %s (%.2f MiB)\n", sid, pod.volumeID, float64(stored.SizeBytes)/(1<<20))
				} else {
					reportError(err)
				}
				if final {
					fmt.Printf("[stop] tearing down session %s (%s)...\n", sid, pod.containerID)
					teardownPod(sid, pod.containerID)
					reportStopped(sid)
				}
			}
		}()
	}

	// endPod stops a pod for good. Its files stay until they are saved.
	endPod := func(pod *activeComputePod, reason string) {
		if pod.ended {
			return
		}
		pod.ended, pod.endReason = true, reason
		if pod.cancelSave != nil {
			pod.cancelSave()
		}
		if pod.tunnel != nil {
			_ = pod.tunnel.Close()
			pod.tunnel = nil
		}
		// Gracefully, so that buffered writes reach /workspace.
		if vmName, ok := isTartContainerID(pod.containerID); ok {
			stopTartComputeVM(vmName, pod.sessionID, true)
		} else {
			_ = exec.Command("docker", "stop", "-t", "10", pod.containerID).Run()
		}
		startSave(pod)
	}

	for _, left := range unsaved {
		pod := &activeComputePod{
			sessionID: left.sessionID, containerID: left.containerID, dockerImage: left.image, volumeID: left.volumeID,
			portSlot: -1, ended: true, endReason: "host_daemon_restarted", startedAt: time.Now(),
		}
		activePods[left.sessionID] = pod
		startSave(pod)
	}

	// Clean up stale renter images older than 7 days on idle startup so host disk stays healthy.
	if containerRuntime != "tart" {
		_ = exec.Command("docker", "image", "prune", "-f", "--filter", "until=168h").Run()
	}
	runPrepull := prepullComputeImages
	if containerRuntime == "tart" {
		runPrepull = prepullTartImages
	}
	if custom := opt(args, "prepull-images"); custom != "" {
		var images []string
		for part := range strings.SplitSeq(custom, ",") {
			if image := strings.TrimSpace(part); image != "" {
				images = append(images, image)
			}
		}
		go runPrepull(images)
	} else if !hasFlag(args, "no-prepull") && !saveOnly {
		images := computeTemplateImages(apiURL(args), specs.AcceleratorType, specs.DriverVersion)
		if !hasFlag(args, "prepull") {
			images = images[:min(1, len(images))]
		}
		go runPrepull(images)
	}

	fmt.Printf("Hosting compute on %s (heartbeat 3s idle / 10s active; 15m re-validation; Ctrl+C to stop)...\n", apiURL(args))
	var lastProbeAt time.Time
	var cachedChecks map[string]any
	var cachedNetDownMbps int
	lastScheduleInWindow := -1 // -1 unknown, 0 outside window (draining), 1 inside window (undrained)

	for {
		if shuttingDown && len(activePods) == 0 && len(starting) == 0 {
			_, _ = sendHeartbeat(map[string]any{"status": "OFFLINE"})
			return nil
		}
		if scheduleWin != nil && !shuttingDown && !saveOnly {
			inWin := 0
			if scheduleWin.IsActiveAt(time.Now()) {
				inWin = 1
			}
			if inWin != lastScheduleInWindow {
				wantDrain := inWin == 0
				if _, dErr := fetchJSON("PATCH", apiURL(args)+"/api/compute/machines/"+url.PathEscape(machineID), key, map[string]any{"draining": wantDrain}); dErr == nil {
					lastScheduleInWindow = inWin
					if wantDrain {
						fmt.Printf("[schedule] outside %s -> machine set to DRAINING (active pods finish normally)\n", scheduleWin.Raw)
					} else {
						fmt.Printf("[schedule] inside %s -> machine UNDRAINED and accepting bookings\n", scheduleWin.Raw)
					}
				}
			}
		}
		// Enforce per-pod lease TTL & workspace disk quota watchdogs.
		for sid, pod := range activePods {
			if pod.ended {
				if !pod.announced {
					update := map[string]any{"sessionId": sid, "status": "SAVING"}
					if pod.endReason != "" {
						update["failureReason"] = pod.endReason
					}
					_, err := sendHeartbeat(map[string]any{"sessionUpdate": update})
					pod.announced = err == nil
				}
				continue
			}
			if !pod.leaseExpiresAt.IsZero() && time.Now().After(pod.leaseExpiresAt) {
				fmt.Printf("[lease expired] stopping session %s (%s)\n", sid, pod.containerID)
				if pod.volumeID != "" {
					endPod(pod, "host_lease_expired")
					continue
				}
				teardownPod(sid, pod.containerID)
				continue
			}
			if reason := containerExitReason(pod.containerID); reason != "" {
				fmt.Printf("[exited] the pod of session %s is gone (%s)\n", sid, reason)
				if pod.volumeID != "" {
					endPod(pod, reason)
					continue
				}
				teardownPod(sid, pod.containerID)
				_, _ = sendHeartbeat(map[string]any{
					"sessionUpdate": map[string]any{"sessionId": sid, "status": "FAILED", "failureReason": reason},
				})
				continue
			}
			if pod.diskLimitBytes > 0 {
				used := containerTotalWritableBytes(pod.containerID)
				pod.workspaceBytes = containerWorkspaceBytes(pod.containerID)
				if used > pod.diskLimitBytes {
					fmt.Printf("[disk quota exceeded] %d > %d bytes (rootfs + /workspace); stopping session %s\n", used, pod.diskLimitBytes, sid)
					if pod.volumeID != "" {
						endPod(pod, "disk_quota_exceeded")
						continue
					}
					teardownPod(sid, pod.containerID)
					_, _ = sendHeartbeat(map[string]any{
						"sessionUpdate": map[string]any{
							"sessionId":     sid,
							"status":        "FAILED",
							"failureReason": "disk_quota_exceeded",
						},
					})
					continue
				}
				if freeBytes := hostFreeDiskBytes(); freeBytes > 0 && freeBytes < 1536*1024*1024 && used > 256*1024*1024 {
					fmt.Printf("[host disk emergency] <1.5 GiB free on host filesystem; stopping session %s (%d bytes written)\n", sid, used)
					if pod.volumeID != "" {
						endPod(pod, "host_disk_exhausted")
						continue
					}
					teardownPod(sid, pod.containerID)
					_, _ = sendHeartbeat(map[string]any{
						"sessionUpdate": map[string]any{
							"sessionId":     sid,
							"status":        "FAILED",
							"failureReason": "host_disk_exhausted",
						},
					})
				}
			}
		}

		hbBody := map[string]any{
			"status": "ONLINE",
		}
		if len(starting) > 0 {
			hbBody["preparing"] = slices.Collect(maps.Keys(starting))
		}
		var gpuTel []map[string]any
		var maxTempC float64
		if gpuTel, maxTempC = collectLocalGPUTelemetry(specs.AcceleratorType); len(gpuTel) > 0 {
			hbBody["gpuTelemetry"] = gpuTel
			if maxTempLimit > 0 && maxTempC >= float64(maxTempLimit) {
				fmt.Fprintf(os.Stderr, "[thermal-guard] GPU temperature %.0f°C >= %d°C threshold; auto-draining new bookings!\n", maxTempC, maxTempLimit)
				hbBody["thermalDrain"] = true
			}
		}
		hfCacheModelDirs, cachedHFModels := discoverHostHFCache(opt(args, "hf-cache"), hasFlag(args, "no-hf-cache"))
		// Run periodic re-validation probe (firewall, Docker, GPU, disk, download Mbps) on startup and every 15 minutes.
		if lastProbeAt.IsZero() || time.Since(lastProbeAt) >= 15*time.Minute {
			cachedChecks = runHostVerificationChecks(specs)
			if len(cachedHFModels) > 0 {
				cachedChecks["cachedModels"] = cachedHFModels
			}
			if scheduleWin != nil {
				cachedChecks["scheduleWindow"] = scheduleWin.Raw
			}
			if mbps := measureOutboundMbps(); mbps > 0 {
				cachedNetDownMbps = mbps
			}
			if !uploadMeasured {
				uploadMbps = measureUploadMbps()
			}
			lastProbeAt = time.Now()
			hbBody["hostChecks"] = cachedChecks
			if cachedNetDownMbps > 0 {
				hbBody["netDownMbps"] = cachedNetDownMbps
			}
		}
		if len(activePods) > 0 {
			logsMap := make(map[string]string, len(activePods))
			for sid, pod := range activePods {
				if pod.ended {
					continue
				}
				if tail := collectContainerLogsTail(pod.containerID); tail != "" {
					logsMap[sid] = tail
				}
			}
			if len(logsMap) > 0 {
				hbBody["sessionLogs"] = logsMap
			}
		}
		for sid, pod := range activePods {
			if pod.sshFingerprint == "" && !pod.ended {
				if fp := readContainerSSHFingerprintOnce(pod.containerID); fp != "" {
					pod.sshFingerprint = fp
					hbBody["sessionUpdate"] = map[string]any{
						"sessionId":          sid,
						"status":             "RUNNING",
						"sshHostFingerprint": fp,
					}
					break
				}
			}
		}
		if uploadMbps > 0 {
			hbBody["netUpMbps"] = uploadMbps
		}
		transfers := []map[string]any{}
		report := func(sid string, progress *transferProgress) {
			if progress == nil {
				return
			}
			now := progress.report(time.Now())
			transfers = append(transfers, map[string]any{
				"sessionId": sid, "kind": now.Kind, "doneBytes": now.DoneBytes, "totalBytes": now.TotalBytes,
				"bytesPerSecond": now.BytesPerSecond, "etaSeconds": now.EtaSeconds,
			})
			if time.Since(progress.printed) >= time.Minute {
				progress.printed = time.Now()
				fmt.Printf("[volume] session %s: %s\n", sid, now)
			}
		}
		workspaces := map[string]int64{}
		idleSeconds := map[string]int64{}
		nowTick := time.Now()
		for sid, pod := range activePods {
			report(sid, pod.save)
			if pod.volumeID != "" && pod.workspaceBytes > 0 {
				workspaces[sid] = pod.workspaceBytes
			}
			if !pod.ended {
				if pod.lastActiveAt.IsZero() {
					pod.lastActiveAt = nowTick
				}
				activeNow := false
				if pod.tunnel != nil {
					tUnix := pod.tunnel.LastActivityUnix()
					if pod.tunnel.ActiveStreams() > 0 || (tUnix > 0 && tUnix != pod.lastTunnelUnix) {
						activeNow = true
						pod.lastTunnelUnix = tUnix
					}
				}
				if !activeNow && len(gpuTel) > 0 {
					for _, item := range gpuTel {
						idxF, _ := item["index"].(int)
						if len(pod.gpuIndices) > 0 && !slices.Contains(pod.gpuIndices, idxF) {
							continue
						}
						if util, ok := item["utilPct"].(float64); ok && util >= 3.0 {
							activeNow = true
							break
						}
					}
				}
				if activeNow {
					pod.lastActiveAt = nowTick
				}
				idleSeconds[sid] = max(0, int64(nowTick.Sub(pod.lastActiveAt).Seconds()))
			}
		}
		for sid, pod := range starting {
			report(sid, pod.restore)
		}
		hbBody["transfers"] = transfers
		if len(workspaces) > 0 {
			hbBody["workspaceBytes"] = workspaces
		}
		if len(idleSeconds) > 0 {
			hbBody["idleSeconds"] = idleSeconds
		}
		asked := time.Now()
		res, err := sendHeartbeat(hbBody)
		var serverDraining bool
		var serverActiveCount int
		if err != nil {
			fmt.Fprintf(os.Stderr, "heartbeat error: %v\n", err)
		} else {
			serverDraining, _ = res["draining"].(bool)
			if ac, ok := res["activeSessionCount"].(float64); ok {
				serverActiveCount = int(ac)
			}
			rawList, listed := res["actions"].([]any)
			mentioned := map[string]bool{}
			var actionList []map[string]any
			for _, item := range rawList {
				if obj := asObject(item); obj != nil {
					actionList = append(actionList, obj)
					mentioned[computeStringField(obj, "sessionId")] = true
				}
			}
			if listed {
				// The site lists every session that is not over. One it dropped was cancelled, or its volume is no
				// longer waited for.
				for sid, pod := range activePods {
					if !mentioned[sid] && pod.startedAt.Before(asked) {
						fmt.Printf("[stop] session %s is over; removing it\n", sid)
						teardownPod(sid, pod.containerID)
					}
				}
				for sid, pod := range starting {
					if !mentioned[sid] {
						pod.cancel()
					}
				}
			}

			for _, action := range actionList {
				switch computeStringField(action, "type") {
				case "start":
					sid := computeStringField(action, "sessionId")
					if sid == "" {
						continue
					}
					if pod, already := activePods[sid]; already {
						if pod.running != nil && pod.startedAt.Before(asked) {
							_, _ = sendHeartbeat(map[string]any{"sessionUpdate": pod.running})
						}
						continue
					}
					if _, already := starting[sid]; already || shuttingDown {
						continue
					}
					img := computeStringField(action, "dockerImage")
					pub := computeStringField(action, "sshPublicKey")
					if templatesOnly && !isApprovedComputeTemplateImage(img) {
						fmt.Fprintf(os.Stderr, "[start] rejected unapproved custom image %q (--templates-only enabled)\n", img)
						_, _ = sendHeartbeat(map[string]any{
							"sessionUpdate": map[string]any{
								"sessionId":     sid,
								"status":        "FAILED",
								"failureReason": "custom_images_disabled_on_host",
							},
						})
						continue
					}
					var exposed []int
					if rawPorts, ok := action["exposedPorts"].([]any); ok {
						for _, rp := range rawPorts {
							if n, ok := rp.(float64); ok && n > 0 {
								exposed = append(exposed, int(n))
							}
						}
					}
					var gpuIndices []int
					if rawIdx, ok := action["gpuIndices"].([]any); ok {
						for _, ri := range rawIdx {
							if n, ok := ri.(float64); ok && n >= 0 {
								gpuIndices = append(gpuIndices, int(n))
							}
						}
					}
					reqGpus := len(gpuIndices)
					if gc, ok := action["gpuCount"].(float64); ok && int(gc) > 0 {
						reqGpus = int(gc)
					}
					if reqGpus <= 0 {
						reqGpus = max(1, specs.GPUCount)
					}
					totalGpus := max(1, specs.GPUCount)
					podCores := max(1, (allocCores*reqGpus)/totalGpus)
					podRAM := max(2, (allocRAM*reqGpus)/totalGpus)
					podShm := max(1, (allocShm*reqGpus)/totalGpus)

					var envVars map[string]string
					if rawEnv, ok := action["envVars"].(map[string]any); ok {
						envVars = make(map[string]string, len(rawEnv))
						for ek, ev := range rawEnv {
							if vs, ok := ev.(string); ok {
								envVars[ek] = vs
							}
						}
					}
					onStartScript := computeStringField(action, "onStartScript")
					diskReq := specs.DiskGb
					if d, ok := action["diskGb"].(float64); ok && d > 0 {
						diskReq = int(d)
					}
					volRestore := parseVolumeRestoreSpec(action["volumeRestore"])
					regCreds := parseRegistryCreds(action["registryAuth"])
					saveVolumeID := computeStringField(asObject(action["saveVolume"]), "volumeId")
					slot := allocSlot()
					idleJob.StopForRental()
					fmt.Printf("[start] provisioning session %s (%s · %d/%d GPUs %v · %dc/%dG RAM/%dG shm)...\n", sid, img, reqGpus, totalGpus, gpuIndices, podCores, podRAM, podShm)
					startCtx, cancelStart := context.WithCancel(context.Background())
					var restoring *transferProgress
					if volRestore != nil {
						restoring = newTransferProgress("restore")
					}
					starting[sid] = startingPod{cancelStart, restoring}
					go func() {
						fail := func(reason string) {
							events <- func() {
								defer cancelStart()
								delete(starting, sid)
								delete(usedSlots, slot)
								fmt.Fprintf(os.Stderr, "[start] session %s failed: %s\n", sid, reason)
								_, _ = sendHeartbeat(map[string]any{
									"sessionUpdate": map[string]any{"sessionId": sid, "status": "FAILED", "failureReason": lastBytes(reason, 400)},
								})
							}
						}
						started, startErr := startComputeContainer(startCtx, computeStartOpts{
							MachineID:       machineID,
							SessionID:       sid,
							DockerImage:     img,
							Runtime:         containerRuntime,
							SSHPubKey:       pub,
							GPUs:            gpus,
							GPUIndices:      gpuIndices,
							PortSlot:        slot,
							AcceleratorType: specs.AcceleratorType,
							SSHPort:         sshPort,
							ExposedPorts:    exposed,
							EnvVars:         envVars,
							OnStartScript:   onStartScript,
							PublicHost:      directHost,
							BindLocalOnly:   relayURL != "",
							CPUCores:         podCores,
							RAMGb:            podRAM,
							ShmGb:            podShm,
							DiskGb:           diskReq,
							HFCacheModelDirs: hfCacheModelDirs,
							VolumeRestore:    volRestore,
							RegistryAuth:    regCreds,
							SaveVolumeID:    saveVolumeID,
							Progress:        restoring,
						})
						if startErr != nil {
							fail(startErr.Error())
							return
						}
						cid := started.ContainerID
						webURLs := started.WebURLs
						webTerminalURL := started.WebTerminalURL
						hostPorts := started.HostPorts
						localSSHPort := hostPorts[22]
						hostAddr := firstNonEmpty(directHost, "127.0.0.1")
						pubSSHPort := localSSHPort
						var podTunnel *computetunnel.Client
						var savedProxyToken string
						if relayURL != "" {
							proxyToken := randomHex16()[:12]
							savedProxyToken = proxyToken
							localTargets := make(map[int]string, len(hostPorts))
							for cPort, hPort := range hostPorts {
								localTargets[cPort] = fmt.Sprintf("127.0.0.1:%d", hPort)
							}
							dialCtx, dialCancel := context.WithTimeout(startCtx, 15*time.Second)
							tun, tunErr := computetunnel.Dial(dialCtx, computetunnel.DialOptions{
								RelayURL:     relayURL,
								BearerToken:  key,
								MachineID:    machineID,
								SessionID:    sid,
								ProxyToken:   proxyToken,
								LocalTargets: localTargets,
								OnExec: func(execCtx context.Context, req computetunnel.ExecRequest) computetunnel.ExecResponse {
									return runContainerControlExec(execCtx, cid, req)
								},
							})
							dialCancel()
							if tunErr != nil {
								stopComputeContainer(cid, sid)
								fail("relay_tunnel_failed: " + tunErr.Error())
								return
							}
							podTunnel = tun
							hostAddr = tun.PublicHost
							if p22, ok := tun.Ports[22]; ok {
								pubSSHPort = p22
							} else if tun.ProxyDomain != "" {
								hostAddr, pubSSHPort = computetunnel.SSHHost(sid, proxyToken, tun.ProxyDomain), 443
							}
							for k, origURL := range webURLs {
								if cp, err := strconv.Atoi(k); err == nil {
									if u, uErr := url.Parse(origURL); uErr == nil {
										if tun.ProxyDomain != "" {
											u.Scheme = "https"
											u.Host = fmt.Sprintf("%s-%s-%d.%s", strings.ToLower(sid), proxyToken, cp, tun.ProxyDomain)
											webURLs[k] = u.String()
										} else if pubP, ok := tun.Ports[cp]; ok {
											u.Host = fmt.Sprintf("%s:%d", tun.PublicHost, pubP)
											webURLs[k] = u.String()
										}
									}
								}
							}
							if started.WebTerminalToken != "" && hostPorts[computeWebTermPort] > 0 {
								if tun.ProxyDomain != "" {
									webTerminalURL = fmt.Sprintf("https://%s-%s-%d.%s/?token=%s", strings.ToLower(sid), proxyToken, computeWebTermPort, tun.ProxyDomain, started.WebTerminalToken)
								} else if pubWT, ok := tun.Ports[computeWebTermPort]; ok {
									webTerminalURL = fmt.Sprintf("http://%s:%d/?token=%s", tun.PublicHost, pubWT, started.WebTerminalToken)
								}
							}
							fmt.Printf("[tunnel] NAT reverse tunnel active via %s (ports: %v)\n", tun.PublicHost, tun.Ports)
						}
						hostFP := firstNonEmpty(started.SSHHostFingerprint, readContainerSSHFingerprint(cid))
						hostPub := started.SSHHostPublicKey
						if hostFP != "" {
							fmt.Printf("[ssh] pinned host key fingerprint: %s\n", hostFP)
						}
						pod := &activeComputePod{
							sessionID:      sid,
							containerID:    cid,
							dockerImage:    img,
							sshFingerprint: hostFP,
							portSlot:       slot,
							hostPorts:      hostPorts,
							proxyToken:     savedProxyToken,
							tunnel:         podTunnel,
							diskLimitBytes: int64(diskReq) * 1024 * 1024 * 1024,
							leaseExpiresAt: time.Now().Add(5 * time.Minute),
							volumeID:       saveVolumeID,
							gpuIndices:     gpuIndices,
							lastActiveAt:   time.Now(),
						}
						fmt.Printf("[running] session %s -> container %s (ssh -p %d root@%s)\n", sid, cid[:min(12, len(cid))], pubSSHPort, hostAddr)
						update := map[string]any{
							"sessionId":   sid,
							"status":      "RUNNING",
							"containerId": cid,
							"sshHost":     hostAddr,
							"sshPort":     pubSSHPort,
						}
						if hostFP != "" {
							update["sshHostFingerprint"] = hostFP
						}
						if hostPub != "" {
							update["sshHostPublicKey"] = hostPub
						}
						if len(webURLs) > 0 {
							update["webUrls"] = webURLs
						}
						if webTerminalURL != "" {
							update["webTerminalUrl"] = webTerminalURL
						}
						if tail := collectContainerLogsTail(cid); tail != "" {
							update["logsTail"] = tail
						}
						events <- func() {
							defer cancelStart()
							delete(starting, sid)
							pod.startedAt, pod.running = time.Now(), update
							activePods[sid] = pod
							persistActivePods()
							if startCtx.Err() != nil {
								fmt.Printf("[stop] session %s was cancelled while it started\n", sid)
								teardownPod(sid, cid)
								return
							}
							_, _ = sendHeartbeat(map[string]any{"sessionUpdate": update})
						}
					}()

				case "stop":
					sid := computeStringField(action, "sessionId")
					cid := computeStringField(action, "containerId")
					saves := computeStringField(asObject(action["saveVolume"]), "volumeId") != ""
					pod, active := activePods[sid]
					switch {
					case active && saves && pod.volumeID != "":
						// Listed again with every heartbeat until the save is done.
						endPod(pod, "")
					case starting[sid].cancel != nil:
						starting[sid].cancel()
					default:
						if saves {
							_, _ = sendHeartbeat(map[string]any{"volumeError": map[string]any{
								"sessionId": sid, "error": "The host no longer has this session's files; what was saved last is kept.",
							}})
						}
						fmt.Printf("[stop] tearing down session %s (%s)...\n", sid, cid)
						teardownPod(sid, cid)
						reportStopped(sid)
					}

				case "keepalive":
					sid := computeStringField(action, "sessionId")
					if pod, ok := activePods[sid]; ok {
						if exp := computeStringField(action, "leaseExpiresAt"); exp != "" {
							if t, err := time.Parse(time.RFC3339, exp); err == nil {
								pod.leaseExpiresAt = t
							}
						}
						if asObject(action["saveVolume"]) != nil && pod.volumeID != "" && pod.cancelSave == nil && !pod.ended {
							startSave(pod)
						}
						if snapObj := asObject(action["snapshot"]); snapObj != nil && !pod.ended {
							reqID := computeStringField(snapObj, "requestId")
							repo := computeStringField(snapObj, "repo")
							snapCreds := parseRegistryCreds(snapObj["registryAuth"])
							if reqID != "" && repo != "" && pod.snapshottingID != reqID {
								pod.snapshottingID = reqID
								cid := pod.containerID
								fmt.Printf("[snapshot] committing & pushing session %s -> %s...\n", sid, repo)
								_, _ = sendHeartbeat(map[string]any{
									"snapshotUpdate": map[string]any{
										"sessionId": sid, "requestId": reqID, "repo": repo, "status": "PUSHING",
									},
								})
								go func() {
									snapCtx, snapCancel := context.WithTimeout(context.Background(), 20*time.Minute)
									defer snapCancel()
									digest, sErr := commitAndPushContainerSnapshot(snapCtx, cid, repo, snapCreds)
									events <- func() {
										if sErr != nil {
											fmt.Fprintf(os.Stderr, "[snapshot] session %s failed: %v\n", sid, sErr)
											_, _ = sendHeartbeat(map[string]any{
												"snapshotUpdate": map[string]any{
													"sessionId": sid, "requestId": reqID, "repo": repo, "status": "FAILED", "error": lastBytes(sErr.Error(), 400),
												},
											})
											return
										}
										fmt.Printf("[snapshot] pushed session %s -> %s (%s)\n", sid, repo, digest)
										_, _ = sendHeartbeat(map[string]any{
											"snapshotUpdate": map[string]any{
												"sessionId": sid, "requestId": reqID, "repo": repo, "status": "COMPLETED", "digest": digest,
											},
										})
									}
								}()
							}
						}
					} else if sid != "" && starting[sid].cancel == nil {
						// Server believes session is RUNNING, but container is gone (e.g. host rebooted/restarted).
						fmt.Printf("[reconcile] reporting orphaned server session %s as FAILED (container missing after restart)\n", sid)
						_, _ = sendHeartbeat(map[string]any{
							"sessionUpdate": map[string]any{
								"sessionId":     sid,
								"status":        "FAILED",
								"failureReason": "host_daemon_restarted",
							},
						})
					}
				}
			}
		}

		if exitWhenDrained && serverDraining && len(activePods) == 0 && len(starting) == 0 && serverActiveCount == 0 {
			fmt.Println("[drain] machine is drained with 0 active sessions; shutting down host cleanly.")
			_, _ = sendHeartbeat(map[string]any{"status": "OFFLINE"})
			return nil
		}

		if !shuttingDown && !saveOnly && len(activePods) == 0 && len(starting) == 0 {
			idleJob.EnsureRunning()
		}

		pollInterval := 3 * time.Second
		if len(activePods) >= max(1, specs.GPUCount) {
			pollInterval = 10 * time.Second
		}
		// A fast disk takes many GB between two checks of the pods' limits; free space tells at once.
		free := hostFreeDiskBytes()
		next := time.After(pollInterval)
	wait:
		select {
		case <-time.After(time.Second):
			if len(activePods) == 0 || free-hostFreeDiskBytes() < diskRushBytes {
				goto wait
			}
		case event := <-events:
			event()
		case <-reloadCh:
			fmt.Printf("\n[reload] SIGHUP received: preserving %d running pod container(s) on disk for zero-downtime re-attach...\n", len(activePods))
			persistActivePods()
			for _, pod := range activePods {
				if pod.tunnel != nil {
					_ = pod.tunnel.Close()
				}
			}
			return nil
		case <-sigCh:
			if shuttingDown {
				fmt.Println("\nStopped. Files that are not saved stay on this machine: run `lmx compute host` again to save them.")
				_, _ = sendHeartbeat(map[string]any{"status": "OFFLINE"})
				return nil
			}
			fmt.Println("\nShutting down compute host...")
			shuttingDown = true
			for _, pod := range starting {
				pod.cancel()
			}
			for sid, pod := range activePods {
				if pod.volumeID != "" {
					endPod(pod, "host_shut_down")
					continue
				}
				teardownPod(sid, pod.containerID)
				_, _ = sendHeartbeat(map[string]any{
					"status": "OFFLINE",
					"sessionUpdate": map[string]any{
						"sessionId": sid,
						"status":    "STOPPED",
					},
				})
			}
			if len(activePods) > 0 {
				fmt.Printf("Saving the files of %d session(s) first. Ctrl+C again to leave that for the next start.\n", len(activePods))
			}
		case <-next:
		}
	}
}
