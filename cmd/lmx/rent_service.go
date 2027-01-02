package main

import (
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

var rentServiceNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)

func rentLaunchdPaths(rawName string) (label, plistPath, envPath, runnerPath string, err error) {
	base := strings.TrimSuffix(strings.TrimSuffix(strings.TrimSpace(rawName), ".service"), ".plist")
	if base == "" {
		base = "lmx-rent-host"
	}
	if !rentServiceNameRe.MatchString(base) {
		return "", "", "", "", cliError{"invalid_option", fmt.Sprintf("Invalid --name %q (use letters, digits, ., _, -).", rawName), nil, nil}
	}
	home, hErr := os.UserHomeDir()
	if hErr != nil {
		return "", "", "", "", hErr
	}
	cfgBase := os.Getenv("XDG_CONFIG_HOME")
	if cfgBase == "" {
		cfgBase = filepath.Join(home, ".config")
	}
	label = "com.localmaxxing." + base
	plistPath = filepath.Join(home, "Library", "LaunchAgents", label+".plist")
	envPath = filepath.Join(cfgBase, "localmaxxing", base+".env")
	runnerPath = filepath.Join(cfgBase, "localmaxxing", base+"-run.sh")
	return label, plistPath, envPath, runnerPath, nil
}

func xmlEscapePlist(s string) string {
	r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&apos;")
	return r.Replace(s)
}

func buildRentLaunchdPlist(c rentServiceUnitConfig, label, runnerPath, logPath string) (plistContent, runnerScript, envContent string) {
	_, envContent = buildRentSystemdUnit(c)
	var shArgs []string
	shArgs = append(shArgs, strconv.Quote(c.BinaryPath), "rent", "host")
	for _, id := range c.Listings {
		shArgs = append(shArgs, strconv.Quote(id))
	}
	for _, f := range c.HostFlags {
		shArgs = append(shArgs, strconv.Quote(f))
	}
	cmdStr := strings.Join(shArgs, " ")
	runnerScript = fmt.Sprintf("#!/bin/sh\nset -eu\nif [ -f %s ]; then\n  set -a\n  . %s\n  set +a\nfi\nif [ -x /usr/bin/caffeinate ]; then\n  exec /usr/bin/caffeinate -ism %s\nfi\nexec %s\n",
		strconv.Quote(c.EnvPath), strconv.Quote(c.EnvPath), cmdStr, cmdStr)

	workDir := firstNonEmpty(c.UserHome, "/tmp")
	pathVal := firstNonEmpty(c.PathEnv, "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")
	plistContent = fmt.Sprintf(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>%s</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string>
    <string>%s</string>
  </array>
  <key>ProcessType</key>
  <string>Interactive</string>
  <key>WorkingDirectory</key>
  <string>%s</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>%s</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>5</integer>
  <key>StandardOutPath</key>
  <string>%s</string>
  <key>StandardErrorPath</key>
  <string>%s</string>
</dict>
</plist>
`, xmlEscapePlist(label), xmlEscapePlist(runnerPath), xmlEscapePlist(workDir), xmlEscapePlist(pathVal), xmlEscapePlist(logPath), xmlEscapePlist(logPath))
	return plistContent, runnerScript, envContent
}

func rentSystemdPaths(rawName string) (serviceName, unitPath, envPath string, err error) {
	base := strings.TrimSuffix(strings.TrimSpace(rawName), ".service")
	if base == "" {
		base = "lmx-rent-host"
	}
	if !rentServiceNameRe.MatchString(base) {
		return "", "", "", cliError{"invalid_option", fmt.Sprintf("Invalid --name %q (use letters, digits, ., _, -).", rawName), nil, nil}
	}
	cfgBase := os.Getenv("XDG_CONFIG_HOME")
	if cfgBase == "" {
		home, hErr := os.UserHomeDir()
		if hErr != nil {
			return "", "", "", hErr
		}
		cfgBase = filepath.Join(home, ".config")
	}
	serviceName = base + ".service"
	unitPath = filepath.Join(cfgBase, "systemd", "user", serviceName)
	envPath = filepath.Join(cfgBase, "localmaxxing", base+".env")
	return serviceName, unitPath, envPath, nil
}

type rentServiceUnitConfig struct {
	ServiceName  string
	BinaryPath   string
	UserHome     string
	PathEnv      string
	EnvPath      string
	APIURL       string
	APIKey       string
	TargetKey    string
	DiscoveryKey string
	Listings     []string
	HostFlags    []string
}

func quoteSystemdArg(s string) string {
	if s != "" && !strings.ContainsAny(s, " \t\n\"'\\") {
		return s
	}
	return strconv.Quote(s)
}

func quoteSystemdEnvValue(s string) string {
	if !strings.ContainsAny(s, " \t\n\"'\\#") {
		return s
	}
	return strconv.Quote(s)
}

func buildRentSystemdUnit(c rentServiceUnitConfig) (unitContent, envContent string) {
	execParts := []string{quoteSystemdArg(c.BinaryPath), "rent", "host"}
	for _, id := range c.Listings {
		execParts = append(execParts, quoteSystemdArg(id))
	}
	for _, f := range c.HostFlags {
		execParts = append(execParts, quoteSystemdArg(f))
	}

	pathLine := ""
	if c.PathEnv != "" {
		pathLine = fmt.Sprintf("Environment=%s\n", strconv.Quote("PATH="+c.PathEnv))
	}
	workDirLine := ""
	if c.UserHome != "" {
		workDirLine = fmt.Sprintf("WorkingDirectory=%s\n", quoteSystemdArg(c.UserHome))
	}

	unit := fmt.Sprintf(`[Unit]
Description=LocalMaxxing Endpoint Host (%s)
After=network-online.target emx.service emx-rentals.service
Wants=network-online.target

[Service]
Type=simple
%s%sEnvironmentFile=%s
ExecStart=%s
Restart=always
RestartSec=5
TimeoutStopSec=30

[Install]
WantedBy=default.target
`, strings.Join(c.Listings, ", "), workDirLine, pathLine, quoteSystemdArg(c.EnvPath), strings.Join(execParts, " "))

	var env strings.Builder
	fmt.Fprintf(&env, "LMX_API_URL=%s\n", quoteSystemdEnvValue(c.APIURL))
	fmt.Fprintf(&env, "LMX_API_KEY=%s\n", quoteSystemdEnvValue(c.APIKey))
	if c.TargetKey != "" {
		fmt.Fprintf(&env, "LMX_RENT_TARGET_KEY=%s\n", quoteSystemdEnvValue(c.TargetKey))
	}
	if c.DiscoveryKey != "" {
		fmt.Fprintf(&env, "EMX_API_KEY=%s\n", quoteSystemdEnvValue(c.DiscoveryKey))
	}
	return unit, env.String()
}

func rentUserLingering() bool {
	out, err := exec.Command("loginctl", "show-user", strconv.Itoa(os.Getuid()), "-p", "Linger", "--value").Output()
	return err == nil && strings.TrimSpace(string(out)) == "yes"
}

func handleRentInstallService(args cliArgs) error {
	listings := args.positional[min(2, len(args.positional)):]
	if len(listings) == 0 {
		return cliError{"missing_listing", "lmx rent install-service needs at least one listing ID.", []string{"Find your listing IDs with lmx rent list --mine.", "Then run lmx rent install-service <listingId> [--target http://127.0.0.1:7810]."}, nil}
	}
	for _, id := range listings {
		if strings.TrimSpace(id) == "" || strings.ContainsAny(id, " \t\r\n") {
			return cliError{"invalid_option", fmt.Sprintf("Invalid listing ID %q.", id), nil, nil}
		}
	}

	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx rent install-service needs a LocalMaxxing API key (prefer a rental-host key: lmx auth login --key-stdin).")
	}

	target := openAIBaseURL(firstNonEmpty(opt(args, "target"), gatewayURL(args)))
	if parsed, err := url.Parse(target); err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
		return cliError{"invalid_option", "--target must be an http(s) base URL, e.g. http://127.0.0.1:7810.", nil, nil}
	}

	var hostFlags []string
	hostFlags = append(hostFlags, "--target", target)
	if opt(args, "relay-url") != "" {
		relayURL, err := rentRelayURL(args)
		if err != nil {
			return err
		}
		hostFlags = append(hostFlags, "--relay-url", relayURL)
	}
	if opt(args, "max-concurrency") != "" {
		maxConc, err := intOption(args, 4, 1, "max-concurrency")
		if err != nil {
			return err
		}
		hostFlags = append(hostFlags, "--max-concurrency", strconv.Itoa(maxConc))
	}
	for _, m := range optValues(args, "model") {
		hostFlags = append(hostFlags, "--model", m)
	}
	for _, sc := range optValues(args, "shared-cache") {
		if !sliceContainsString(listings, sc) {
			return cliError{"invalid_option", "--shared-cache " + sc + " is not one of the listings this host serves.", nil, nil}
		}
		hostFlags = append(hostFlags, "--shared-cache", sc)
	}

	targetKey := firstNonEmpty(opt(args, "target-key"), os.Getenv("LMX_RENT_TARGET_KEY"))
	if keyFile := opt(args, "target-key-file"); keyFile != "" {
		data, err := os.ReadFile(expandHome(keyFile))
		if err != nil {
			return cliError{"file_read_failed", "Could not read --target-key-file: " + err.Error(), nil, nil}
		}
		targetKey = strings.TrimSpace(string(data))
	}

	exePath, err := os.Executable()
	if err != nil {
		return fmt.Errorf("locate lmx executable: %w", err)
	}
	if resolved, rErr := filepath.EvalSymlinks(exePath); rErr == nil {
		exePath = resolved
	}
	home, _ := os.UserHomeDir()

	svcName, svcPath, envPath, err := rentSystemdPaths(opt(args, "name"))
	if err != nil {
		return err
	}

	cfg := rentServiceUnitConfig{
		ServiceName:  svcName,
		BinaryPath:   exePath,
		UserHome:     home,
		PathEnv:      os.Getenv("PATH"),
		EnvPath:      envPath,
		APIURL:       apiURL(args),
		APIKey:       key,
		TargetKey:    targetKey,
		DiscoveryKey: strings.TrimSpace(os.Getenv("EMX_API_KEY")),
		Listings:     listings,
		HostFlags:    hostFlags,
	}

	if runtime.GOOS == "darwin" {
		label, plistPath, macEnvPath, runnerPath, lErr := rentLaunchdPaths(opt(args, "name"))
		if lErr != nil {
			return lErr
		}
		cfg.ServiceName = label
		cfg.EnvPath = macEnvPath
		logPath := filepath.Join(filepath.Dir(macEnvPath), strings.TrimPrefix(label, "com.localmaxxing.")+".log")
		plistText, runnerText, macEnvText := buildRentLaunchdPlist(cfg, label, runnerPath, logPath)
		if hasFlag(args, "dry-run") {
			if hasFlag(args, "json") || !humanOutput(args) {
				printJSON(args, map[string]any{
					"serviceName":  label,
					"servicePath":  plistPath,
					"envPath":      macEnvPath,
					"runnerPath":   runnerPath,
					"listings":     listings,
					"target":       target,
					"hasTargetKey": targetKey != "",
					"unit":         plistText,
				})
				return nil
			}
			fmt.Printf("# %s\n%s\n# %s (0600, keys redacted)\nLMX_API_URL=%s\nLMX_API_KEY=%s...\n",
				plistPath, plistText, macEnvPath, apiURL(args), key[:min(10, len(key))])
			return nil
		}
		if err := os.MkdirAll(filepath.Dir(macEnvPath), 0o700); err != nil {
			return err
		}
		if err := os.WriteFile(macEnvPath, []byte(macEnvText), 0o600); err != nil {
			return err
		}
		if err := os.WriteFile(runnerPath, []byte(runnerText), 0o700); err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(plistPath), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(plistPath, []byte(plistText), 0o600); err != nil {
			return err
		}
		started := false
		if !hasFlag(args, "no-start") {
			domain := fmt.Sprintf("gui/%d", os.Getuid())
			_ = exec.Command("launchctl", "bootout", domain, plistPath).Run()
			if out, bErr := exec.Command("launchctl", "bootstrap", domain, plistPath).CombinedOutput(); bErr != nil {
				if out2, lErr2 := exec.Command("launchctl", "load", "-w", plistPath).CombinedOutput(); lErr2 != nil {
					return cliError{"launchd_failed", fmt.Sprintf("launchctl bootstrap/load failed: %s / %s", strings.TrimSpace(string(out)), strings.TrimSpace(string(out2))), nil, nil}
				}
			}
			started = true
		}
		if hasFlag(args, "json") || !humanOutput(args) {
			printJSON(args, map[string]any{
				"serviceName": label,
				"servicePath": plistPath,
				"envPath":     macEnvPath,
				"runnerPath":  runnerPath,
				"listings":    listings,
				"target":      target,
				"started":     started,
			})
			return nil
		}
		fmt.Printf("Installed macOS LaunchAgent %s (env: %s, started=%v).\n", plistPath, macEnvPath, started)
		return nil
	}

	unitText, envText := buildRentSystemdUnit(cfg)

	if hasFlag(args, "dry-run") {
		if hasFlag(args, "json") || !humanOutput(args) {
			printJSON(args, map[string]any{
				"serviceName":   svcName,
				"servicePath":   svcPath,
				"envPath":       envPath,
				"listings":      listings,
				"target":        target,
				"hasTargetKey":  targetKey != "",
				"unit":          unitText,
			})
			return nil
		}
		fmt.Printf("# %s\n%s\n# %s (0600, keys redacted)\nLMX_API_URL=%s\nLMX_API_KEY=%s...\n",
			svcPath, unitText, envPath, apiURL(args), key[:min(10, len(key))])
		if targetKey != "" {
			fmt.Println("LMX_RENT_TARGET_KEY=<redacted>")
		}
		return nil
	}

	if runtime.GOOS != "linux" {
		return cliError{"unsupported_platform", "lmx rent install-service supports Linux systemd and macOS launchd (use --dry-run to view the command).", nil, nil}
	}

	if err := os.MkdirAll(filepath.Dir(envPath), 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(envPath, []byte(envText), 0o600); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(svcPath), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(svcPath, []byte(unitText), 0o600); err != nil {
		return err
	}

	if out, err := exec.Command("systemctl", "--user", "daemon-reload").CombinedOutput(); err != nil {
		return cliError{"systemd_failed", fmt.Sprintf("systemctl --user daemon-reload: %v (%s)", err, strings.TrimSpace(string(out))), nil, nil}
	}
	enableArgs := []string{"--user", "enable", svcName}
	if !hasFlag(args, "no-start") {
		enableArgs = []string{"--user", "enable", "--now", svcName}
	}
	if out, err := exec.Command("systemctl", enableArgs...).CombinedOutput(); err != nil {
		return cliError{"systemd_failed", fmt.Sprintf("systemctl %s: %v (%s)", strings.Join(enableArgs, " "), err, strings.TrimSpace(string(out))), nil, nil}
	}
	if !rentUserLingering() {
		_ = exec.Command("loginctl", "enable-linger", strconv.Itoa(os.Getuid())).Run()
	}
	linger := rentUserLingering()

	if hasFlag(args, "json") || !humanOutput(args) {
		printJSON(args, map[string]any{
			"serviceName": svcName,
			"servicePath": svcPath,
			"envPath":     envPath,
			"listings":    listings,
			"target":      target,
			"started":     !hasFlag(args, "no-start"),
			"lingering":   linger,
		})
		return nil
	}
	fmt.Printf("Installed %s (env: %s, started=%v, linger=%v).\n", svcPath, envPath, !hasFlag(args, "no-start"), linger)
	if !linger {
		fmt.Println("To start at boot and stay running after logout, run: sudo loginctl enable-linger $USER")
	}
	return nil
}

func handleRentUninstallService(args cliArgs) error {
	if runtime.GOOS == "darwin" {
		label, plistPath, envPath, runnerPath, err := rentLaunchdPaths(opt(args, "name"))
		if err != nil {
			return err
		}
		domain := fmt.Sprintf("gui/%d", os.Getuid())
		if exec.Command("launchctl", "bootout", domain, plistPath).Run() != nil {
			_ = exec.Command("launchctl", "unload", plistPath).Run()
		}
		removedPlist := os.Remove(plistPath) == nil
		removedEnv := os.Remove(envPath) == nil
		_ = os.Remove(runnerPath)
		if hasFlag(args, "json") || !humanOutput(args) {
			printJSON(args, map[string]any{
				"serviceName": label,
				"servicePath": plistPath,
				"envPath":     envPath,
				"removed":     removedPlist || removedEnv,
			})
			return nil
		}
		fmt.Printf("Removed %s and %s.\n", plistPath, envPath)
		return nil
	}
	if runtime.GOOS != "linux" {
		return cliError{"unsupported_platform", "lmx rent uninstall-service supports Linux systemd and macOS launchd.", nil, nil}
	}
	svcName, svcPath, envPath, err := rentSystemdPaths(opt(args, "name"))
	if err != nil {
		return err
	}
	_ = exec.Command("systemctl", "--user", "disable", "--now", svcName).Run()
	removedUnit := os.Remove(svcPath) == nil
	removedEnv := os.Remove(envPath) == nil
	_ = exec.Command("systemctl", "--user", "daemon-reload").Run()
	if hasFlag(args, "json") || !humanOutput(args) {
		printJSON(args, map[string]any{
			"serviceName": svcName,
			"servicePath": svcPath,
			"envPath":     envPath,
			"removed":     removedUnit || removedEnv,
		})
		return nil
	}
	fmt.Printf("Removed %s and %s.\n", svcPath, envPath)
	return nil
}

func handleRentServiceStatus(args cliArgs) error {
	if runtime.GOOS == "darwin" {
		label, plistPath, envPath, _, err := rentLaunchdPaths(opt(args, "name"))
		if err != nil {
			return err
		}
		domainTarget := fmt.Sprintf("gui/%d/%s", os.Getuid(), label)
		out, runErr := exec.Command("launchctl", "print", domainTarget).CombinedOutput()
		if hasFlag(args, "json") || !humanOutput(args) {
			printJSON(args, map[string]any{
				"serviceName": label,
				"servicePath": plistPath,
				"envPath":     envPath,
				"loaded":      runErr == nil,
				"output":      strings.TrimSpace(string(out)),
			})
			return nil
		}
		if len(out) > 0 {
			fmt.Print(string(out))
		}
		return runErr
	}
	if runtime.GOOS != "linux" {
		return cliError{"unsupported_platform", "lmx rent service-status supports Linux systemd and macOS launchd.", nil, nil}
	}
	svcName, svcPath, envPath, err := rentSystemdPaths(opt(args, "name"))
	if err != nil {
		return err
	}
	if hasFlag(args, "json") || !humanOutput(args) {
		out, _ := exec.Command("systemctl", "--user", "show", svcName,
			"--property=LoadState,ActiveState,SubState,MainPID,ExecMainStartTimestamp,UnitFileState").Output()
		props := map[string]any{"serviceName": svcName, "servicePath": svcPath, "envPath": envPath, "lingering": rentUserLingering()}
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			if k, v, ok := strings.Cut(line, "="); ok {
				props[k] = v
			}
		}
		printJSON(args, props)
		return nil
	}
	cmd := exec.Command("systemctl", "--user", "status", "--no-pager", svcName)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}
