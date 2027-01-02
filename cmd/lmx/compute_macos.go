package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/LottoLottoLotto/localmaxxing-cli/internal/computetunnel"
)

const (
	tartContainerPrefix            = "tart:"
	macOSPFAnchorName              = "com.apple/000.lmx_compute"
	macOSPFAnchorFilePath          = "/etc/pf.anchors/com.localmaxxing.compute"
	macOSFirewallMarkerPath        = "/var/run/lmx-compute-firewall.ok"
	macOSFirewallMarkerVersion     = "v1-macos-pf-top-anchor"
	macOSFirewallLaunchDaemonLabel = "com.localmaxxing.compute-firewall"
	macOSFirewallLaunchDaemonPath  = "/Library/LaunchDaemons/com.localmaxxing.compute-firewall.plist"
)

// isTartContainerID reports whether a pod's containerID refers to a macOS Tart Virtualization.framework VM.
func isTartContainerID(containerID string) (string, bool) {
	vmName, ok := strings.CutPrefix(strings.TrimSpace(containerID), tartContainerPrefix)
	return vmName, ok && vmName != ""
}

// ── 1. macOS pfctl Firewall (com.apple/000.lmx_compute) ──────────────────────

// detectMacOSVMSubnets returns Apple vmnet shared NAT IPv4 /24 CIDRs (always including 192.168.64.0/24 and
// 192.168.65.0/24, plus any live bridge1* subnet or LMX_MACOS_VM_SUBNET override).
func detectMacOSVMSubnets(extraCSV string) []string {
	seen := map[string]bool{}
	var subnets []string
	addCIDR := func(raw string) {
		s := strings.TrimSpace(raw)
		if s == "" {
			return
		}
		_, ipNet, err := net.ParseCIDR(s)
		if err != nil || ipNet == nil || ipNet.IP.To4() == nil {
			return
		}
		norm := ipNet.String()
		if !seen[norm] {
			seen[norm] = true
			subnets = append(subnets, norm)
		}
	}
	addCIDR("192.168.64.0/24")
	addCIDR("192.168.65.0/24")
	for part := range strings.SplitSeq(firstNonEmpty(extraCSV, os.Getenv("LMX_MACOS_VM_SUBNET")), ",") {
		addCIDR(part)
	}
	if ifaces, err := net.Interfaces(); err == nil {
		for _, iface := range ifaces {
			if !strings.HasPrefix(iface.Name, "bridge1") {
				continue
			}
			addrs, aErr := iface.Addrs()
			if aErr != nil {
				continue
			}
			for _, addr := range addrs {
				ipNet, ok := addr.(*net.IPNet)
				if !ok || ipNet.IP.To4() == nil {
					continue
				}
				ip4 := ipNet.IP.To4().Mask(ipNet.Mask)
				ones, _ := ipNet.Mask.Size()
				if ones > 0 {
					addCIDR(fmt.Sprintf("%s/%d", ip4.String(), ones))
				}
			}
		}
	}
	return subnets
}

// buildMacOSComputePFRules builds an interface-independent OpenBSD/macOS PF sub-anchor ruleset for
// `com.apple/000.lmx_compute`. Matching on `<lmx_vmnet>` rather than `on bridge100` ensures `pfctl -nf`
// succeeds even at early boot before the first Tart VM dynamically creates `bridge100`.
func buildMacOSComputePFRules(vmSubnets []string) string {
	subnets := vmSubnets
	if len(subnets) == 0 {
		subnets = []string{"192.168.64.0/24", "192.168.65.0/24"}
	}
	var gateways []string
	for _, cidr := range subnets {
		ip, _, err := net.ParseCIDR(cidr)
		if err != nil || ip.To4() == nil {
			continue
		}
		gw := make(net.IP, 4)
		copy(gw, ip.To4())
		gw[3] = 1
		gwStr := gw.String()
		if !slices.Contains(gateways, gwStr) {
			gateways = append(gateways, gwStr)
		}
	}
	if len(gateways) == 0 {
		gateways = []string{"192.168.64.1", "192.168.65.1"}
	}

	return fmt.Sprintf(`# LocalMaxxing Compute macOS VM Isolation Anchor (%s)
# Evaluates alphabetically ahead of Apple's 100.InternetSharing / 250.ApplicationFirewall anchors
# without modifying /etc/pf.conf or disrupting vmnet NAT.
table <lmx_vmnet> const { %s }
table <lmx_private> const { 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 100.64.0.0/10, 169.254.0.0/16, 127.0.0.0/8, 224.0.0.0/4, 240.0.0.0/4 }

# 1. Allow vmnet DHCP (bootpd) and vmnet gateway DNS proxy (.1:53) for guest internet name resolution
pass in quick inet proto udp from any port 68 to any port 67 no state
pass in quick inet proto { tcp, udp } from <lmx_vmnet> to { %s } port 53 keep state

# 2. Allow host-initiated connections into guest VMs (SSH, JupyterLab, Web Terminal, MLX/OpenAI servers)
pass out quick inet from any to <lmx_vmnet> keep state

# 3. Block 100%% of guest-initiated connections to host services, sibling VMs, RFC1918 LAN, Tailscale CGNAT, and link-local
block drop in quick inet from <lmx_vmnet> to <lmx_private>

# 4. Block outbound SMTP spam, SMB/NetBIOS, SSDP, and mDNS abuse ports from guest VMs
block drop in quick inet proto tcp from <lmx_vmnet> to any port { 25, 465, 587, 2525, 137, 138, 139, 445 }
block drop in quick inet proto udp from <lmx_vmnet> to any port { 137, 138, 139, 445, 1900, 5353 }

# 5. Block IPv6 link-local neighbor discovery from reaching host services over vmnet bridges
block drop in quick inet6 from fe80::/10 to fe80::/10
`, macOSPFAnchorName, strings.Join(subnets, ", "), strings.Join(gateways, ", "))
}

func handleComputeSetupFirewallDarwin(args cliArgs) error {
	subnets := detectMacOSVMSubnets(opt(args, "vm-subnet"))
	rules := buildMacOSComputePFRules(subnets)
	if hasFlag(args, "dry-run") {
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{
				"anchor":     macOSPFAnchorName,
				"anchorPath": macOSPFAnchorFilePath,
				"vmSubnets":  subnets,
				"rules":      rules,
			})
			return nil
		}
		fmt.Print(rules)
		return nil
	}
	if os.Geteuid() != 0 {
		return cliError{
			"root_required",
			"Configuring the macOS PF VM isolation anchor requires root privileges.",
			[]string{"Re-run with: sudo lmx compute setup-firewall"},
			nil,
		}
	}
	pfctlPath, err := exec.LookPath("pfctl")
	if err != nil {
		if _, sErr := os.Stat("/sbin/pfctl"); sErr == nil {
			pfctlPath = "/sbin/pfctl"
		} else {
			return fmt.Errorf("pfctl not found on macOS: %w", err)
		}
	}
	if err := os.MkdirAll(filepath.Dir(macOSPFAnchorFilePath), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(macOSPFAnchorFilePath, []byte(rules), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", macOSPFAnchorFilePath, err)
	}
	if out, vErr := exec.Command(pfctlPath, "-nf", macOSPFAnchorFilePath).CombinedOutput(); vErr != nil {
		return fmt.Errorf("pfctl syntax validation failed: %v (%s)", vErr, strings.TrimSpace(string(out)))
	}
	if out, lErr := exec.Command(pfctlPath, "-a", macOSPFAnchorName, "-f", macOSPFAnchorFilePath).CombinedOutput(); lErr != nil {
		return fmt.Errorf("pfctl load anchor %s failed: %v (%s)", macOSPFAnchorName, lErr, strings.TrimSpace(string(out)))
	}
	// Enable PF packet filter if not already active (`pfctl -E` increments reference count or succeeds if enabled).
	if out, eErr := exec.Command(pfctlPath, "-E").CombinedOutput(); eErr != nil {
		low := strings.ToLower(string(out))
		if !strings.Contains(low, "already enabled") && !strings.Contains(low, "pf enabled") {
			_ = exec.Command(pfctlPath, "-e").Run()
		}
	}
	marker := fmt.Sprintf("%s %s\n", macOSFirewallMarkerVersion, time.Now().UTC().Format(time.RFC3339))
	_ = os.WriteFile(macOSFirewallMarkerPath, []byte(marker), 0o644)
	fmt.Printf("Firewall active on macOS PF anchor %s (subnets %v): blocked host INPUT, RFC1918/link-local/Tailscale-CGNAT egress, and SMTP/SMB/mDNS abuse ports; public internet allowed.\n",
		macOSPFAnchorName, subnets)
	return nil
}

func checkComputeFirewallActiveDarwin() bool {
	pfctlPath := "/sbin/pfctl"
	if p, err := exec.LookPath("pfctl"); err == nil {
		pfctlPath = p
	}
	if os.Geteuid() == 0 {
		if out, err := exec.Command(pfctlPath, "-a", macOSPFAnchorName, "-s", "rules").Output(); err == nil {
			if strings.Contains(string(out), "<lmx_vmnet>") && strings.Contains(string(out), "<lmx_private>") {
				return true
			}
		}
	}
	if b, err := os.ReadFile(macOSFirewallMarkerPath); err == nil {
		if strings.HasPrefix(strings.TrimSpace(string(b)), macOSFirewallMarkerVersion) {
			return true
		}
	}
	return false
}

// ── 2. macOS launchd Compute Service (LaunchAgent + Headless Boot LaunchDaemon) ──

func computeLaunchdPaths(accel string, systemDaemon bool, userHome string) (label, plistPath, envPath, runnerPath, logPath string) {
	suffix := ""
	a := strings.ToLower(strings.TrimSpace(accel))
	switch a {
	case "metal", "apple", "cpu":
		suffix = "-" + a
	}
	base := "lmx-compute-host" + suffix
	label = "com.localmaxxing." + base
	cfgDir := filepath.Join(firstNonEmpty(userHome, "/var/root"), ".config", "localmaxxing")
	if !systemDaemon {
		if xdg := strings.TrimSpace(os.Getenv("XDG_CONFIG_HOME")); xdg != "" {
			cfgDir = filepath.Join(xdg, "localmaxxing")
		}
		plistPath = filepath.Join(firstNonEmpty(userHome, "/tmp"), "Library", "LaunchAgents", label+".plist")
	} else {
		plistPath = filepath.Join("/Library", "LaunchDaemons", label+".plist")
	}
	envPath = filepath.Join(cfgDir, base+".env")
	runnerPath = filepath.Join(cfgDir, base+"-run.sh")
	logPath = filepath.Join(cfgDir, base+".log")
	return label, plistPath, envPath, runnerPath, logPath
}

func buildMacOSFirewallLaunchDaemonPlist(binaryPath string) string {
	return fmt.Sprintf(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>%s</string>
  <key>ProgramArguments</key>
  <array>
    <string>%s</string>
    <string>compute</string>
    <string>setup-firewall</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>StandardOutPath</key>
  <string>/var/log/lmx-compute-firewall.log</string>
  <key>StandardErrorPath</key>
  <string>/var/log/lmx-compute-firewall.log</string>
</dict>
</plist>
`, xmlEscapePlist(macOSFirewallLaunchDaemonLabel), xmlEscapePlist(binaryPath))
}

func buildComputeLaunchdPlist(c computeServiceUnitConfig, label, runnerPath, logPath string, systemDaemon bool) (plistContent, runnerScript, envContent string) {
	var shArgs []string
	shArgs = append(shArgs, strconv.Quote(c.BinaryPath), "compute", "host")
	for _, f := range c.HostFlags {
		shArgs = append(shArgs, strconv.Quote(f))
	}
	cmdStr := strings.Join(shArgs, " ")
	runnerScript = fmt.Sprintf("#!/bin/sh\nset -eu\nif [ -f %s ]; then\n  set -a\n  . %s\n  set +a\nfi\nif [ -x /usr/bin/caffeinate ]; then\n  exec /usr/bin/caffeinate -ism %s\nfi\nexec %s\n",
		strconv.Quote(c.EnvPath), strconv.Quote(c.EnvPath), cmdStr, cmdStr)

	envContent = fmt.Sprintf("LMX_API_URL=%s\nLMX_API_KEY=%s\n", quoteSystemdEnvValue(c.APIURL), quoteSystemdEnvValue(c.APIKey))

	workDir := firstNonEmpty(c.UserHome, "/tmp")
	pathVal := "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
	if cur := strings.TrimSpace(os.Getenv("PATH")); cur != "" && !strings.Contains(cur, "/opt/homebrew/bin") {
		pathVal = "/opt/homebrew/bin:/usr/local/bin:" + cur
	} else if cur != "" {
		pathVal = cur
	}
	userBlock := ""
	if systemDaemon && c.HostUser != "" {
		userBlock = fmt.Sprintf("  <key>UserName</key>\n  <string>%s</string>\n", xmlEscapePlist(c.HostUser))
	}
	homeBlock := ""
	if c.UserHome != "" {
		homeBlock = fmt.Sprintf("    <key>HOME</key>\n    <string>%s</string>\n", xmlEscapePlist(c.UserHome))
	}
	plistContent = fmt.Sprintf(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>%s</string>
%s  <key>ProgramArguments</key>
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
%s    <key>PATH</key>
    <string>%s</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>5</integer>
  <key>ExitTimeOut</key>
  <integer>45</integer>
  <key>StandardOutPath</key>
  <string>%s</string>
  <key>StandardErrorPath</key>
  <string>%s</string>
</dict>
</plist>
`, xmlEscapePlist(label), userBlock, xmlEscapePlist(runnerPath), xmlEscapePlist(workDir), homeBlock, xmlEscapePlist(pathVal), xmlEscapePlist(logPath), xmlEscapePlist(logPath))
	return plistContent, runnerScript, envContent
}

func handleComputeInstallServiceDarwin(args cliArgs, cfg computeServiceUnitConfig, uInfo *user.User) error {
	isRoot := os.Geteuid() == 0
	label, plistPath, envPath, runnerPath, logPath := computeLaunchdPaths(opt(args, "accelerator"), isRoot, uInfo.HomeDir)
	cfg.EnvPath = envPath
	plistText, runnerText, envText := buildComputeLaunchdPlist(cfg, label, runnerPath, logPath, isRoot)

	if hasFlag(args, "dry-run") {
		if hasFlag(args, "json") {
			printJSON(args, map[string]any{
				"serviceName":  label,
				"servicePath":  plistPath,
				"envPath":      envPath,
				"runnerPath":   runnerPath,
				"user":         cfg.HostUser,
				"systemDaemon": isRoot,
				"unit":         plistText,
			})
			return nil
		}
		fmt.Printf("# %s\n%s\n# %s (0600, API key redacted)\nLMX_API_URL=%s\nLMX_API_KEY=%s...\n",
			plistPath, plistText, envPath, cfg.APIURL, cfg.APIKey[:min(12, len(cfg.APIKey))])
		return nil
	}

	if err := os.MkdirAll(filepath.Dir(envPath), 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(envPath, []byte(envText), 0o600); err != nil {
		return err
	}
	if err := os.WriteFile(runnerPath, []byte(runnerText), 0o700); err != nil {
		return err
	}
	if isRoot && uInfo != nil {
		uid, uErr := strconv.Atoi(uInfo.Uid)
		gid, gErr := strconv.Atoi(uInfo.Gid)
		if uErr == nil && gErr == nil {
			_ = os.Chown(filepath.Dir(envPath), uid, gid)
			_ = os.Chown(envPath, uid, gid)
			_ = os.Chown(runnerPath, uid, gid)
		}
		// Install persistent boot PF firewall LaunchDaemon and activate PF immediately.
		_ = handleComputeSetupFirewallDarwin(args)
		fwPlist := buildMacOSFirewallLaunchDaemonPlist(cfg.BinaryPath)
		if err := os.WriteFile(macOSFirewallLaunchDaemonPath, []byte(fwPlist), 0o644); err == nil {
			_ = exec.Command("launchctl", "bootout", "system", macOSFirewallLaunchDaemonPath).Run()
			_ = exec.Command("launchctl", "bootstrap", "system", macOSFirewallLaunchDaemonPath).Run()
		}
	}

	if err := os.MkdirAll(filepath.Dir(plistPath), 0o755); err != nil {
		return err
	}
	plistPerm := os.FileMode(0o600)
	if isRoot {
		plistPerm = 0o644
	}
	if err := os.WriteFile(plistPath, []byte(plistText), plistPerm); err != nil {
		return err
	}

	started := false
	if !hasFlag(args, "no-start") {
		domain := fmt.Sprintf("gui/%d", os.Getuid())
		if isRoot {
			domain = "system"
		}
		_ = exec.Command("launchctl", "bootout", domain, plistPath).Run()
		if out, bErr := exec.Command("launchctl", "bootstrap", domain, plistPath).CombinedOutput(); bErr != nil {
			if out2, lErr2 := exec.Command("launchctl", "load", "-w", plistPath).CombinedOutput(); lErr2 != nil {
				return cliError{"launchd_failed", fmt.Sprintf("launchctl bootstrap/load failed: %s / %s", strings.TrimSpace(string(out)), strings.TrimSpace(string(out2))), nil, nil}
			}
		}
		started = true
	}
	if hasFlag(args, "json") {
		printJSON(args, map[string]any{
			"serviceName":  label,
			"servicePath":  plistPath,
			"envPath":      envPath,
			"runnerPath":   runnerPath,
			"user":         cfg.HostUser,
			"systemDaemon": isRoot,
			"started":      started,
		})
		return nil
	}
	if isRoot {
		fmt.Printf("Installed macOS LaunchDaemon %s (user=%s, boot PF firewall enabled, caffeinate active).\n", plistPath, cfg.HostUser)
	} else {
		fmt.Printf("Installed macOS LaunchAgent %s (caffeinate active; run `sudo lmx compute setup-firewall` once to enable PF VM isolation).\n", plistPath)
	}
	return nil
}

func handleComputeUninstallServiceDarwin(args cliArgs) error {
	isRoot := os.Geteuid() == 0
	home, _ := os.UserHomeDir()
	if su := os.Getenv("SUDO_USER"); isRoot && su != "" {
		if u, err := user.Lookup(su); err == nil && u.HomeDir != "" {
			home = u.HomeDir
		}
	}
	label, plistPath, envPath, runnerPath, _ := computeLaunchdPaths(opt(args, "accelerator"), isRoot, home)
	domain := fmt.Sprintf("gui/%d", os.Getuid())
	if isRoot {
		domain = "system"
	}
	_ = exec.Command("launchctl", "bootout", domain, plistPath).Run()
	_ = exec.Command("launchctl", "unload", "-w", plistPath).Run()
	_ = os.Remove(plistPath)
	_ = os.Remove(runnerPath)
	_ = os.Remove(envPath)
	if isRoot {
		_ = exec.Command("launchctl", "bootout", "system", macOSFirewallLaunchDaemonPath).Run()
		_ = os.Remove(macOSFirewallLaunchDaemonPath)
	}
	fmt.Printf("Removed macOS launchd service %s and credentials file.\n", label)
	return nil
}

func handleComputeServiceStatusDarwin(args cliArgs) error {
	isRoot := os.Geteuid() == 0
	home, _ := os.UserHomeDir()
	label, plistPath, _, _, _ := computeLaunchdPaths(opt(args, "accelerator"), isRoot, home)
	if !isRoot {
		if _, err := os.Stat(filepath.Join("/Library/LaunchDaemons", label+".plist")); err == nil {
			plistPath = filepath.Join("/Library/LaunchDaemons", label+".plist")
		}
	}
	domain := fmt.Sprintf("gui/%d", os.Getuid())
	if strings.HasPrefix(plistPath, "/Library/LaunchDaemons/") {
		domain = "system"
	}
	cmd := exec.Command("launchctl", "print", domain+"/"+label)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

// ── 3. Apple Silicon AGXAccelerator GPU Telemetry (Unprivileged ioreg) ───────

var (
	agxPerfStatsBlockRe = regexp.MustCompile(`"PerformanceStatistics"\s*=\s*\{([^}]*)\}`)
	agxKVIntRe          = regexp.MustCompile(`"([^"]+)"\s*=\s*(\d+)`)
)

// parseAppleAGXTelemetry extracts live GPU utilization (%) and Unified Memory in-use (MiB) from
// `ioreg -r -c AGXAccelerator -d 2` without requiring root/sudo privileges.
func parseAppleAGXTelemetry(ioregOut, chipName string, unifiedMemGb int) []map[string]any {
	matches := agxPerfStatsBlockRe.FindAllStringSubmatch(ioregOut, -1)
	if len(matches) == 0 {
		return nil
	}
	var best map[string]int64
	for _, m := range matches {
		kv := map[string]int64{}
		for _, pair := range agxKVIntRe.FindAllStringSubmatch(m[1], -1) {
			if n, err := strconv.ParseInt(pair[2], 10, 64); err == nil {
				kv[pair[1]] = n
			}
		}
		if len(kv) > len(best) {
			best = kv
		}
	}
	if len(best) == 0 {
		return nil
	}
	name := strings.TrimSpace(chipName)
	if name == "" {
		name = "Apple Silicon"
	}
	item := map[string]any{
		"index": 0,
		"name":  name,
	}
	for _, utilKey := range []string{"Device Utilization %", "GPU Activity (%)", "Renderer Utilization %"} {
		if v, ok := best[utilKey]; ok {
			item["utilPct"] = float64(min(100, max(0, v)))
			break
		}
	}
	for _, memKey := range []string{"In use system memory", "Alloc system memory"} {
		if bytesUsed, ok := best[memKey]; ok && bytesUsed >= 0 {
			item["memUsedMb"] = float64(bytesUsed) / (1024.0 * 1024.0)
			break
		}
	}
	if unifiedMemGb > 0 {
		item["memTotalMb"] = float64(unifiedMemGb * 1024)
	}
	return []map[string]any{item}
}

func collectAppleMetalTelemetry() []map[string]any {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return nil
	}
	out, err := exec.Command("ioreg", "-r", "-c", "AGXAccelerator", "-d", "2").Output()
	if err != nil || len(out) == 0 {
		out, err = exec.Command("ioreg", "-r", "-c", "IOGPU", "-d", "2").Output()
		if err != nil || len(out) == 0 {
			return nil
		}
	}
	hw := map[string]any{"cpu": detectCPU()}
	applyAppleHardware(hw)
	chip, _ := hw["cpu"].(string)
	memGb, _ := hw["unifiedMemoryGb"].(int)
	if memGb <= 0 {
		memGb = hostRAMGb()
	}
	items := parseAppleAGXTelemetry(string(out), chip, memGb)
	if len(items) > 0 {
		// Record unprivileged macOS kernel thermal pressure level (0=Nominal .. 4=Sleeping) when available.
		if tpOut, tpErr := exec.Command("sysctl", "-n", "kern.thermalpressure").Output(); tpErr == nil {
			if lvl, pErr := strconv.Atoi(strings.TrimSpace(string(tpOut))); pErr == nil && lvl >= 0 {
				items[0]["thermalPressureLevel"] = lvl
			}
		}
	}
	return items
}

// ── 4. Tart Metal VM Runtime (Apple Virtualization.framework) ────────────────

type tartPodProxyGroup struct {
	mu        sync.Mutex
	listeners []net.Listener
}

var (
	tartProxiesMu sync.Mutex
	tartProxies   = map[string]*tartPodProxyGroup{}
)

func registerTartPortForwarder(sessionID, listenAddr, targetAddr string) error {
	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		return err
	}
	tartProxiesMu.Lock()
	grp := tartProxies[sessionID]
	if grp == nil {
		grp = &tartPodProxyGroup{}
		tartProxies[sessionID] = grp
	}
	grp.mu.Lock()
	grp.listeners = append(grp.listeners, ln)
	grp.mu.Unlock()
	tartProxiesMu.Unlock()

	go func() {
		for {
			clientConn, aErr := ln.Accept()
			if aErr != nil {
				return
			}
			go func(src net.Conn) {
				defer src.Close()
				dst, dErr := net.DialTimeout("tcp", targetAddr, 8*time.Second)
				if dErr != nil {
					return
				}
				defer dst.Close()
				done := make(chan struct{}, 2)
				go func() {
					_, _ = io.Copy(dst, src)
					if tc, ok := dst.(*net.TCPConn); ok {
						_ = tc.CloseWrite()
					}
					done <- struct{}{}
				}()
				go func() {
					_, _ = io.Copy(src, dst)
					if tc, ok := src.(*net.TCPConn); ok {
						_ = tc.CloseWrite()
					}
					done <- struct{}{}
				}()
				<-done
				<-done
			}(clientConn)
		}
	}()
	return nil
}

func closeTartPortForwarders(sessionID string) {
	tartProxiesMu.Lock()
	grp := tartProxies[sessionID]
	delete(tartProxies, sessionID)
	tartProxiesMu.Unlock()
	if grp == nil {
		return
	}
	grp.mu.Lock()
	defer grp.mu.Unlock()
	for _, ln := range grp.listeners {
		_ = ln.Close()
	}
	grp.listeners = nil
}

func tartSessionRootDir(sessionID string) string {
	absRoot, err := filepath.Abs(computeDiskImageRoot)
	if err != nil {
		absRoot = computeDiskImageRoot
	}
	return filepath.Join(absRoot, "tart-"+sessionID)
}

func tartWorkspaceMountDir(sessionID string) string {
	return filepath.Join(tartSessionRootDir(sessionID), "workspace")
}

func tartExistingWorkspaceMountDir(sessionID string) string {
	if sessionID == "" {
		return ""
	}
	p := tartWorkspaceMountDir(sessionID)
	if st, err := os.Stat(p); err == nil && st.IsDir() {
		return p
	}
	return ""
}

type tartVMInfo struct {
	Name    string `json:"Name"`
	Source  string `json:"Source"`
	Disk    int    `json:"Disk"`
	Size    int    `json:"Size"`
	State   string `json:"State"`
	Running bool   `json:"Running"`
}

func listTartVMs() ([]tartVMInfo, error) {
	out, err := exec.Command("tart", "list", "--format", "json").Output()
	if err != nil {
		return nil, err
	}
	var items []tartVMInfo
	if err := json.Unmarshal(out, &items); err != nil {
		return nil, err
	}
	return items, nil
}

// isRemoteOCIImageRef enforces Host -> Rental isolation on Tart by rejecting bare local VM names
// (e.g. `my-private-mac-vm` in `~/.tart/vms`), requiring an explicit registry/repository OCI reference.
func isRemoteOCIImageRef(image string) bool {
	s := strings.TrimSpace(image)
	if s == "" || strings.HasPrefix(s, "/") || strings.HasPrefix(s, ".") {
		return false
	}
	host, rest, ok := strings.Cut(s, "/")
	if !ok || rest == "" {
		return false
	}
	return strings.Contains(host, ".") || strings.Contains(host, ":")
}

func pullTartImageIsolated(ctx context.Context, image string, creds *computeRegistryCreds) error {
	if !isRemoteOCIImageRef(image) {
		return fmt.Errorf("tart VM image %q must be a fully-qualified OCI registry image (e.g. ghcr.io/cirruslabs/macos-tahoe-base:latest); local host VMs cannot be cloned by renters", image)
	}
	// Strip host registry credentials from environment and use isolated TART_REGISTRY_* only when renter supplied creds.
	var cleanEnv []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "TART_REGISTRY_") || strings.HasPrefix(kv, "DOCKER_CONFIG=") {
			continue
		}
		cleanEnv = append(cleanEnv, kv)
	}
	tmpDockerCfg, err := os.MkdirTemp("", "lmx-tart-reg-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDockerCfg)
	_ = os.WriteFile(filepath.Join(tmpDockerCfg, "config.json"), []byte(`{"auths":{}}`), 0o600)
	cleanEnv = append(cleanEnv, "DOCKER_CONFIG="+tmpDockerCfg, "TART_NO_AUTO_PRUNE=1")

	if creds != nil && creds.RegistryHost != "" && creds.Username != "" && creds.Token != "" {
		loginCmd := exec.CommandContext(ctx, "tart", "login", "--username", creds.Username, "--password-stdin", creds.RegistryHost)
		loginCmd.Env = cleanEnv
		loginCmd.Stdin = strings.NewReader(creds.Token + "\n")
		if out, lErr := loginCmd.CombinedOutput(); lErr != nil {
			return fmt.Errorf("tart registry login (%s) failed: %v (%s)", creds.RegistryHost, lErr, lastBytes(strings.TrimSpace(string(out)), 240))
		}
		defer func() {
			logoutCmd := exec.Command("tart", "logout", creds.RegistryHost)
			logoutCmd.Env = cleanEnv
			_ = logoutCmd.Run()
		}()
	}

	pullCmd := exec.CommandContext(ctx, "tart", "pull", image)
	pullCmd.Env = cleanEnv
	if out, pErr := pullCmd.CombinedOutput(); pErr != nil {
		return fmt.Errorf("tart pull %s failed: %v (%s)", image, pErr, lastBytes(strings.TrimSpace(string(out)), 300))
	}
	return nil
}

// createTartWorkspaceVolume creates an isolated workspace mountpoint for a Tart VM, backed by an unprivileged
// kernel-enforced sparse APFS disk image (`hdiutil`) on macOS so disk quotas trigger exact ENOSPC without root.
func createTartWorkspaceVolume(sessionID string, diskGb int) (string, error) {
	rootDir := tartSessionRootDir(sessionID)
	wsDir := tartWorkspaceMountDir(sessionID)
	if err := os.MkdirAll(wsDir, 0o700); err != nil {
		return "", fmt.Errorf("create tart workspace dir: %w", err)
	}
	if runtime.GOOS == "darwin" && diskGb > 0 {
		if hdiutil, err := exec.LookPath("hdiutil"); err == nil {
			sparsePath := filepath.Join(rootDir, "workspace.sparseimage")
			_ = os.Remove(sparsePath)
			volLabel := "lmx-ws-" + sessionID[:min(12, len(sessionID))]
			if out, cErr := exec.Command(
				hdiutil, "create",
				"-size", fmt.Sprintf("%dg", max(1, diskGb)),
				"-type", "SPARSE",
				"-fs", "APFS",
				"-volname", volLabel,
				"-ov", sparsePath,
			).CombinedOutput(); cErr == nil {
				if out2, aErr := exec.Command(
					hdiutil, "attach",
					"-nobrowse",
					"-mountpoint", wsDir,
					sparsePath,
				).CombinedOutput(); aErr == nil {
					_ = os.WriteFile(filepath.Join(rootDir, "workspace.mounted"), []byte(sparsePath+"\n"), 0o600)
					return wsDir, nil
				} else {
					_ = os.Remove(sparsePath)
					if !allowUncappedLinuxDiskFallback && os.Getenv("LMX_ALLOW_UNCAPPED_DISK") != "1" {
						return "", fmt.Errorf("attach APFS sparseimage quota failed: %v (%s)", aErr, lastBytes(strings.TrimSpace(string(out2)), 200))
					}
				}
			} else if !allowUncappedLinuxDiskFallback && os.Getenv("LMX_ALLOW_UNCAPPED_DISK") != "1" {
				return "", fmt.Errorf("create APFS sparseimage quota failed: %v (%s)", cErr, lastBytes(strings.TrimSpace(string(out)), 200))
			}
		}
	}
	return wsDir, nil
}

func removeTartWorkspaceVolume(sessionID string) {
	if sessionID == "" {
		return
	}
	rootDir := tartSessionRootDir(sessionID)
	wsDir := tartWorkspaceMountDir(sessionID)
	if runtime.GOOS == "darwin" {
		if _, err := os.Stat(filepath.Join(rootDir, "workspace.mounted")); err == nil {
			if exec.Command("hdiutil", "detach", wsDir).Run() != nil {
				_ = exec.Command("hdiutil", "detach", "-force", wsDir).Run()
			}
		}
	}
	_ = os.RemoveAll(rootDir)
}

type persistedTartMeta struct {
	SessionID   string            `json:"sessionId"`
	MachineID   string            `json:"machineId"`
	VMName      string            `json:"vmName"`
	Image       string            `json:"image"`
	VolumeID    string            `json:"volumeId,omitempty"`
	VMIP        string            `json:"vmIp"`
	PID         int               `json:"pid"`
	BindLocal   bool              `json:"bindLocal"`
	HostPorts   map[int]int       `json:"hostPorts"`
	StartedUnix int64             `json:"startedUnix"`
	EnvKeys     []string          `json:"envKeys,omitempty"`
	Labels      map[string]string `json:"labels,omitempty"`
}

func buildTartGuestBootstrapScript(authKeys, hostPrivKey string, envVars map[string]string, jupyterTok, webTermPy, webTermTok, onStart string, has8888 bool) string {
	b64 := func(s string) string {
		return base64.StdEncoding.EncodeToString([]byte(s))
	}
	var envLines strings.Builder
	for k, v := range envVars {
		if !envNameRe.MatchString(k) || blockedPodEnvVars[strings.ToUpper(k)] {
			continue
		}
		sq := "'" + strings.ReplaceAll(v, "'", `'\''`) + "'"
		fmt.Fprintf(&envLines, "export %s=%s\n", k, sq)
	}
	randomAdminPass := randomHex16() + randomHex16()

	var sb strings.Builder
	sb.WriteString("set -eu\n")
	// 1. Disable default `admin:admin` password login by rotating password to cryptographic random entropy.
	fmt.Fprintf(&sb, "if command -v dscl >/dev/null 2>&1 && id admin >/dev/null 2>&1; then dscl . -passwd /Users/admin %s >/dev/null 2>&1 || true; fi\n", strconv.Quote(randomAdminPass))

	// 2. Resolve shared VirtioFS workspace (/Volumes/My Shared Files/workspace) and link convenient paths.
	sb.WriteString(`WS="/Volumes/My Shared Files/workspace"
if [ ! -d "$WS" ]; then
  WS="/Users/Shared/workspace"
  mkdir -p "$WS"
fi
if id admin >/dev/null 2>&1; then
  chown admin:staff "$WS" 2>/dev/null || true
  ln -sfn "$WS" /Users/admin/workspace 2>/dev/null || true
fi
mkdir -p /var/root /etc/profile.d /etc/ssh /etc/ssh/sshd_config.d /var/log
ln -sfn "$WS" /var/root/workspace 2>/dev/null || true
if [ ! -e /workspace ]; then
  ln -s "$WS" /workspace 2>/dev/null || {
    if [ -w /etc/synthetic.conf ] || [ "$(id -u)" = "0" ]; then
      grep -q '^workspace	' /etc/synthetic.conf 2>/dev/null || printf 'workspace\tVolumes/My Shared Files/workspace\n' >> /etc/synthetic.conf 2>/dev/null || true
      /System/Library/Filesystems/apfs.fs/Contents/Resources/apfs.util -t >/dev/null 2>&1 || true
    fi
  }
fi
`)

	// 3. Install pinned Ed25519 SSH host key & renter authorized_keys, disable password auth, and allow root + admin pubkey SSH.
	fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/ssh/lmx_host_ed25519_key\n", b64(hostPrivKey))
	sb.WriteString("chmod 600 /etc/ssh/lmx_host_ed25519_key\n")
	fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/ssh/lmx_authorized_keys\n", b64(strings.TrimSpace(authKeys)+"\n"))
	sb.WriteString(`chmod 644 /etc/ssh/lmx_authorized_keys
cat > /etc/ssh/sshd_config.d/00-lmx.conf <<'EOF'
HostKey /etc/ssh/lmx_host_ed25519_key
PasswordAuthentication no
KbdInteractiveAuthentication no
ChallengeResponseAuthentication no
PermitRootLogin prohibit-password
PubkeyAuthentication yes
StrictModes no
AuthorizedKeysFile /etc/ssh/lmx_authorized_keys
EOF
if ! grep -q 'sshd_config.d' /etc/ssh/sshd_config 2>/dev/null; then
  printf '\nInclude /etc/ssh/sshd_config.d/*.conf\n' >> /etc/ssh/sshd_config
fi
launchctl enable system/com.openssh.sshd >/dev/null 2>&1 || true
launchctl kickstart -k system/com.openssh.sshd >/dev/null 2>&1 || killall -HUP sshd >/dev/null 2>&1 || /usr/sbin/sshd -f /etc/ssh/sshd_config >/dev/null 2>&1 || true
`)

	// 4. Write environment & login shell profiles for both zsh (macOS default) and bash across admin & root.
	fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/profile.d/lmx-env.sh\n", b64(
		"export PATH=\"/opt/lmx/venv/bin:/opt/homebrew/bin:/usr/local/bin:$PATH\"\n"+
			"export LMX_WORKSPACE=\"$WS\"\n"+
			envLines.String(),
	))
	sb.WriteString(`chmod 644 /etc/profile.d/lmx-env.sh
for rc in /Users/admin/.zshenv /Users/admin/.zprofile /Users/admin/.bashrc /Users/admin/.profile /var/root/.zshenv /var/root/.zprofile /var/root/.bashrc /var/root/.profile; do
  dir=$(dirname "$rc")
  [ -d "$dir" ] || continue
  grep -q 'lmx-env.sh' "$rc" 2>/dev/null || printf '\n[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh\n[ -d "/Volumes/My Shared Files/workspace" ] && cd "/Volumes/My Shared Files/workspace" 2>/dev/null || true\n' >> "$rc"
done
`)

	// 5. Start Web Terminal on :7681, JupyterLab on :8888, /opt/lmx/start.sh, and optional renter onStartScript.
	if webTermPy != "" && webTermTok != "" {
		fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/lmx_webterm.py\n", b64(webTermPy))
		fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/lmx_webterm.tok\n", b64(webTermTok))
		sb.WriteString("chmod 644 /etc/lmx_webterm.py && chmod 600 /etc/lmx_webterm.tok\n")
		sb.WriteString(". /etc/profile.d/lmx-env.sh\nif command -v python3 >/dev/null 2>&1; then nohup python3 /etc/lmx_webterm.py >/var/log/lmx-webterm.log 2>&1 </dev/null & fi\n")
	}
	if has8888 && jupyterTok != "" {
		fmt.Fprintf(&sb, ". /etc/profile.d/lmx-env.sh\nif command -v jupyter >/dev/null 2>&1; then nohup jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=%s --notebook-dir=\"$WS\" >/var/log/jupyter.log 2>&1 </dev/null & fi\n", strconv.Quote(jupyterTok))
	}
	sb.WriteString("if [ -x /opt/lmx/start.sh ]; then . /etc/profile.d/lmx-env.sh && nohup /opt/lmx/start.sh >/var/log/lmx-start.log 2>&1 </dev/null & fi\n")
	if strings.TrimSpace(onStart) != "" {
		fmt.Fprintf(&sb, "printf '%%s' '%s' | base64 -d > /etc/lmx_onstart.sh\n", b64("#!/bin/sh\n"+onStart+"\n"))
		sb.WriteString("chmod 700 /etc/lmx_onstart.sh && . /etc/profile.d/lmx-env.sh && nohup sh /etc/lmx_onstart.sh >/var/log/lmx-onstart.log 2>&1 </dev/null &\n")
	}
	return sb.String()
}

func startTartComputeVM(ctx context.Context, o computeStartOpts) (*computeStartedPod, error) {
	if _, err := exec.LookPath("tart"); err != nil {
		return nil, fmt.Errorf("tart not found on PATH (install with `brew install cirruslabs/cli/tart` for Apple Silicon Metal VM hosting): %w", err)
	}
	if !isRemoteOCIImageRef(o.DockerImage) {
		return nil, fmt.Errorf("tart VM image %q must be a remote OCI registry reference (e.g. ghcr.io/cirruslabs/macos-tahoe-base:latest)", o.DockerImage)
	}
	if freeBytes := hostFreeDiskBytes(); freeBytes > 0 && freeBytes < 5*1024*1024*1024 {
		return nil, fmt.Errorf("insufficient host disk space (< 5 GB free on host filesystem)")
	}

	// Host -> Rental isolation: verify remote pull authorization for any non-approved custom OCI VM image.
	isCached := false
	if vms, err := listTartVMs(); err == nil {
		for _, v := range vms {
			if v.Name == o.DockerImage {
				isCached = true
				break
			}
		}
	}
	if !isCached || !isApprovedComputeTemplateImage(o.DockerImage) {
		if err := pullTartImageIsolated(ctx, o.DockerImage, o.RegistryAuth); err != nil {
			return nil, fmt.Errorf("VM image %s is not publicly pullable and was not authorized by renter registry credentials: %w", o.DockerImage, err)
		}
	}

	if err := os.MkdirAll(computeWorkspaceRoot, 0o700); err != nil {
		return nil, fmt.Errorf("create compute state dir: %w", err)
	}
	wsDir, err := createTartWorkspaceVolume(o.SessionID, o.DiskGb)
	if err != nil {
		return nil, err
	}
	cleanupOnErr := func(vmName string) {
		closeTartPortForwarders(o.SessionID)
		if vmName != "" {
			_ = exec.Command("tart", "stop", "--timeout", "3", vmName).Run()
			_ = exec.Command("tart", "delete", vmName).Run()
		}
		removeTartWorkspaceVolume(o.SessionID)
	}

	if o.VolumeRestore != nil {
		if err := restoreWorkspace(ctx, o.DockerImage, o.SessionID, o.VolumeRestore, o.Progress); err != nil {
			cleanupOnErr("")
			return nil, err
		}
	}

	// Pre-generate dedicated Ed25519 SSH host key on the host BEFORE VM boot so host key pinning is immediate.
	hostKeyFile := filepath.Join(tartSessionRootDir(o.SessionID), "host_ed25519")
	_ = os.Remove(hostKeyFile)
	_ = os.Remove(hostKeyFile + ".pub")
	if out, genErr := exec.Command("ssh-keygen", "-t", "ed25519", "-q", "-N", "", "-C", "lmx-tart-vm", "-f", hostKeyFile).CombinedOutput(); genErr != nil {
		cleanupOnErr("")
		return nil, fmt.Errorf("generate VM ssh host key: %v (%s)", genErr, strings.TrimSpace(string(out)))
	}
	hostPrivBytes, err := os.ReadFile(hostKeyFile)
	if err != nil {
		cleanupOnErr("")
		return nil, err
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

	vmName := "lmx-vm-" + o.SessionID
	_ = exec.Command("tart", "delete", vmName).Run()
	if out, cErr := exec.CommandContext(ctx, "tart", "clone", o.DockerImage, vmName).CombinedOutput(); cErr != nil {
		cleanupOnErr("")
		return nil, fmt.Errorf("tart clone %s failed: %v (%s)", o.DockerImage, cErr, lastBytes(strings.TrimSpace(string(out)), 300))
	}

	setArgs := []string{
		"set", vmName,
		"--cpu", strconv.Itoa(max(1, o.CPUCores)),
		"--memory", strconv.Itoa(max(2048, o.RAMGb*1024)),
	}
	if o.DiskGb > 50 {
		setArgs = append(setArgs, "--disk-size", strconv.Itoa(o.DiskGb))
	}
	if out, sErr := exec.CommandContext(ctx, "tart", setArgs...).CombinedOutput(); sErr != nil {
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("tart set resources failed: %v (%s)", sErr, lastBytes(strings.TrimSpace(string(out)), 240))
	}

	vmLogPath := filepath.Join(tartSessionRootDir(o.SessionID), "vm.log")
	vmLogFile, err := os.OpenFile(vmLogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		cleanupOnErr(vmName)
		return nil, err
	}
	runCmd := exec.Command(
		"tart", "run",
		"--no-graphics",
		"--no-audio",
		"--no-clipboard",
		"--dir=workspace:"+wsDir,
		vmName,
	)
	runCmd.Stdout = vmLogFile
	runCmd.Stderr = vmLogFile
	if err := runCmd.Start(); err != nil {
		_ = vmLogFile.Close()
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("tart run failed: %w", err)
	}
	vmPID := runCmd.Process.Pid
	go func() {
		_ = runCmd.Wait()
		_ = vmLogFile.Close()
	}()

	// Wait for VM IP assignment over vmnet.
	ipCtx, ipCancel := context.WithTimeout(ctx, 90*time.Second)
	ipOut, ipErr := exec.CommandContext(ipCtx, "tart", "ip", "--wait", "85", vmName).CombinedOutput()
	ipCancel()
	vmIP := strings.TrimSpace(string(ipOut))
	if ipErr != nil || net.ParseIP(vmIP) == nil {
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("tart ip lookup failed for %s: %v (%s)", vmName, ipErr, lastBytes(vmIP, 200))
	}

	// Wait for Tart Guest Agent readiness so we can harden SSH credentials BEFORE opening any host port forwarders.
	agentReady := false
	deadline := time.Now().Add(60 * time.Second)
	for time.Now().Before(deadline) {
		if ctx.Err() != nil {
			cleanupOnErr(vmName)
			return nil, ctx.Err()
		}
		probeCtx, pCancel := context.WithTimeout(ctx, 4*time.Second)
		pErr := exec.CommandContext(probeCtx, "tart", "exec", vmName, "true").Run()
		pCancel()
		if pErr == nil {
			agentReady = true
			break
		}
		time.Sleep(750 * time.Millisecond)
	}
	if !agentReady {
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("tart guest agent did not become ready inside %s within 60s", vmName)
	}

	has8888 := slices.Contains(o.ExposedPorts, 8888)
	jupyterToken := ""
	if has8888 {
		jupyterToken = randomHex16()
	}
	var webTermPy, webTermTok string
	if wtScriptPath, wtTokPath, tok, wtErr := writePodWebTerminal(o.SessionID); wtErr == nil && wtScriptPath != "" {
		if b, rErr := os.ReadFile(wtScriptPath); rErr == nil {
			webTermPy = string(b)
		}
		webTermTok = tok
		_ = os.Remove(wtScriptPath)
		_ = os.Remove(wtTokPath)
	}

	bootScript := buildTartGuestBootstrapScript(
		o.SSHPubKey,
		string(hostPrivBytes),
		o.EnvVars,
		jupyterToken,
		webTermPy,
		webTermTok,
		o.OnStartScript,
		has8888,
	)
	bootCtx, bootCancel := context.WithTimeout(ctx, 45*time.Second)
	bootCmd := exec.CommandContext(bootCtx, "tart", "exec", "-i", vmName, "sudo", "sh", "-s")
	bootCmd.Stdin = strings.NewReader(bootScript)
	bootOut, bootErr := bootCmd.CombinedOutput()
	bootCancel()
	if bootErr != nil {
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("tart guest hardening bootstrap failed: %v (%s)", bootErr, lastBytes(strings.TrimSpace(string(bootOut)), 300))
	}

	// Allocate host ports and wire local TCP forwarders (`127.0.0.1:<hostPort> -> <vmIP>:<guestPort>`).
	bindHost := "0.0.0.0"
	if o.BindLocalOnly {
		bindHost = "127.0.0.1"
	}
	reservedPorts := map[int]bool{}
	localSSHPort, err := pickFreeHostPort(o.SSHPort+o.PortSlot, o.BindLocalOnly, reservedPorts)
	if err != nil {
		cleanupOnErr(vmName)
		return nil, err
	}
	if err := registerTartPortForwarder(o.SessionID, net.JoinHostPort(bindHost, strconv.Itoa(localSSHPort)), net.JoinHostPort(vmIP, "22")); err != nil {
		cleanupOnErr(vmName)
		return nil, fmt.Errorf("bind tart SSH forwarder: %w", err)
	}
	hostPorts := map[int]int{22: localSSHPort}
	webURLs := map[string]string{}
	webTerminalURL := ""
	pubHost := firstNonEmpty(o.PublicHost, "127.0.0.1")

	if webTermPy != "" && webTermTok != "" {
		if wtHostPort, wtErr := pickFreeHostPort(27731+o.PortSlot*100, o.BindLocalOnly, reservedPorts); wtErr == nil {
			if registerTartPortForwarder(o.SessionID, net.JoinHostPort(bindHost, strconv.Itoa(wtHostPort)), net.JoinHostPort(vmIP, strconv.Itoa(computeWebTermPort))) == nil {
				hostPorts[computeWebTermPort] = wtHostPort
				webTerminalURL = fmt.Sprintf("http://%s:%d/?token=%s", pubHost, wtHostPort, webTermTok)
			}
		}
	}
	for _, p := range o.ExposedPorts {
		if p == 22 || p < 1024 || p > 60000 {
			continue
		}
		preferred := 20050 + p + o.PortSlot*100
		if preferred > 65000 {
			preferred = 32100 + (p % 10000)
		}
		hostPort, allocErr := pickFreeHostPort(preferred, o.BindLocalOnly, reservedPorts)
		if allocErr != nil {
			continue
		}
		if registerTartPortForwarder(o.SessionID, net.JoinHostPort(bindHost, strconv.Itoa(hostPort)), net.JoinHostPort(vmIP, strconv.Itoa(p))) != nil {
			continue
		}
		hostPorts[p] = hostPort
		urlStr := fmt.Sprintf("http://%s:%d", pubHost, hostPort)
		if p == 8888 && jupyterToken != "" {
			urlStr += "/?token=" + jupyterToken
		}
		webURLs[strconv.Itoa(p)] = urlStr
	}

	meta := persistedTartMeta{
		SessionID:   o.SessionID,
		MachineID:   o.MachineID,
		VMName:      vmName,
		Image:       o.DockerImage,
		VolumeID:    o.SaveVolumeID,
		VMIP:        vmIP,
		PID:         vmPID,
		BindLocal:   o.BindLocalOnly,
		HostPorts:   hostPorts,
		StartedUnix: time.Now().Unix(),
	}
	if rawMeta, mErr := json.MarshalIndent(meta, "", "  "); mErr == nil {
		_ = os.WriteFile(filepath.Join(tartSessionRootDir(o.SessionID), "meta.json"), rawMeta, 0o600)
	}

	return &computeStartedPod{
		ContainerID:        tartContainerPrefix + vmName,
		WebURLs:            webURLs,
		WebTerminalToken:   webTermTok,
		WebTerminalURL:     webTerminalURL,
		HostPorts:          hostPorts,
		SSHHostFingerprint: hostFP,
		SSHHostPublicKey:   hostPubKey,
	}, nil
}

func stopTartComputeVM(vmName, sessionID string, keepWorkspaceForSave bool) {
	if sessionID != "" {
		closeTartPortForwarders(sessionID)
	}
	if vmName != "" {
		stopCtx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
		_ = exec.CommandContext(stopCtx, "tart", "stop", "--timeout", "8", vmName).Run()
		cancel()
	}
	if sessionID != "" {
		if raw, err := os.ReadFile(filepath.Join(tartSessionRootDir(sessionID), "meta.json")); err == nil {
			var meta persistedTartMeta
			if json.Unmarshal(raw, &meta) == nil && meta.PID > 1 {
				if p, pErr := os.FindProcess(meta.PID); pErr == nil {
					_ = p.Signal(syscall.SIGTERM)
				}
			}
		}
	}
	if !keepWorkspaceForSave {
		if vmName != "" {
			_ = exec.Command("tart", "delete", vmName).Run()
		}
		removeTartWorkspaceVolume(sessionID)
	}
}

func runTartControlExec(ctx context.Context, vmName string, req computetunnel.ExecRequest) computetunnel.ExecResponse {
	if len(req.Command) == 0 {
		return computetunnel.ExecResponse{ExitCode: 2, Error: "empty command"}
	}
	var quoted []string
	for _, arg := range req.Command {
		quoted = append(quoted, "'"+strings.ReplaceAll(arg, "'", `'\''`)+"'")
	}
	shLine := `[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh; if [ -d "/Volumes/My Shared Files/workspace" ]; then cd "/Volumes/My Shared Files/workspace"; elif [ -d "$HOME/workspace" ]; then cd "$HOME/workspace"; fi; exec ` + strings.Join(quoted, " ")
	cmd := exec.CommandContext(ctx, "tart", "exec", vmName, "sudo", "sh", "-c", shLine)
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

func collectTartLogsTail(vmName string) string {
	sessionID := strings.TrimPrefix(vmName, "lmx-vm-")
	var buf strings.Builder
	if raw, err := os.ReadFile(filepath.Join(tartSessionRootDir(sessionID), "vm.log")); err == nil && len(raw) > 0 {
		s := strings.TrimSpace(string(raw))
		if len(s) > 6000 {
			s = s[len(s)-6000:]
		}
		if s != "" {
			buf.WriteString(s)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "tart", "exec", vmName, "sh", "-c", "for f in /var/log/lmx-start.log /var/log/lmx-onstart.log /var/log/jupyter.log; do [ -s $f ] && tail -n 35 $f; done; true").Output(); err == nil && len(out) > 0 {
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

func tartExitReason(vmName string) string {
	vms, err := listTartVMs()
	if err != nil {
		return ""
	}
	for _, v := range vms {
		if v.Name == vmName {
			if v.Running || strings.EqualFold(v.State, "running") {
				return ""
			}
			return fmt.Sprintf("vm_%s", strings.ToLower(firstNonEmpty(v.State, "stopped")))
		}
	}
	return "vm_removed"
}

func localDirBytes(dir string) int64 {
	if dir == "" {
		return 0
	}
	var total int64
	_ = filepath.WalkDir(dir, func(_ string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, iErr := d.Info(); iErr == nil {
			total += info.Size()
		}
		return nil
	})
	return total
}

func tartWorkspaceBytes(vmName string) int64 {
	sessionID := strings.TrimPrefix(vmName, "lmx-vm-")
	return localDirBytes(tartExistingWorkspaceMountDir(sessionID))
}

func tartTotalWritableBytes(vmName string) int64 {
	ws := tartWorkspaceBytes(vmName)
	vms, err := listTartVMs()
	if err != nil {
		return ws
	}
	for _, v := range vms {
		if v.Name == vmName && v.Size > 0 {
			// v.Size is sparse disk allocated GiB; workspace is measured precisely on host.
			return ws
		}
	}
	return ws
}

func readTartSSHFingerprintOnce(vmName string) string {
	sessionID := strings.TrimPrefix(vmName, "lmx-vm-")
	pubPath := filepath.Join(tartSessionRootDir(sessionID), "host_ed25519.pub")
	if out, err := exec.Command("ssh-keygen", "-lf", pubPath).Output(); err == nil {
		fields := strings.Fields(strings.TrimSpace(string(out)))
		if len(fields) >= 2 && strings.HasPrefix(fields[1], "SHA256:") {
			return fields[1]
		}
	}
	return ""
}

func commitAndPushTartSnapshot(ctx context.Context, vmName, repo string, creds *computeRegistryCreds) (string, error) {
	if creds == nil {
		return "", fmt.Errorf("snapshot push requires saved renter registry credentials (run `lmx compute registry add` first)")
	}
	if !isRemoteOCIImageRef(repo) {
		return "", fmt.Errorf("snapshot destination %q must be a remote OCI registry repository", repo)
	}
	if vms, err := listTartVMs(); err == nil {
		for _, v := range vms {
			if v.Name == repo {
				return "", fmt.Errorf("refusing to overwrite existing VM image %q on host; push to a new unique tag", repo)
			}
		}
	}
	var cleanEnv []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "TART_REGISTRY_") || strings.HasPrefix(kv, "DOCKER_CONFIG=") {
			continue
		}
		cleanEnv = append(cleanEnv, kv)
	}
	tmpCfg, err := os.MkdirTemp("", "lmx-tart-snap-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmpCfg)
	_ = os.WriteFile(filepath.Join(tmpCfg, "config.json"), []byte(`{"auths":{}}`), 0o600)
	cleanEnv = append(cleanEnv, "DOCKER_CONFIG="+tmpCfg)

	loginCmd := exec.CommandContext(ctx, "tart", "login", "--username", creds.Username, "--password-stdin", creds.RegistryHost)
	loginCmd.Env = cleanEnv
	loginCmd.Stdin = strings.NewReader(creds.Token + "\n")
	if out, lErr := loginCmd.CombinedOutput(); lErr != nil {
		return "", fmt.Errorf("tart registry login (%s) failed: %v (%s)", creds.RegistryHost, lErr, lastBytes(strings.TrimSpace(string(out)), 240))
	}
	defer func() {
		logoutCmd := exec.Command("tart", "logout", creds.RegistryHost)
		logoutCmd.Env = cleanEnv
		_ = logoutCmd.Run()
	}()

	pushCmd := exec.CommandContext(ctx, "tart", "push", vmName, repo)
	pushCmd.Env = cleanEnv
	out, pErr := pushCmd.CombinedOutput()
	if pErr != nil {
		return "", fmt.Errorf("tart push failed: %v (%s)", pErr, lastBytes(strings.TrimSpace(string(out)), 300))
	}
	for _, line := range strings.Split(string(out), "\n") {
		if idx := strings.Index(line, "sha256:"); idx >= 0 {
			cand := line[idx:]
			if sp := strings.IndexAny(cand, " \t\r\n"); sp > 0 {
				cand = cand[:sp]
			}
			if len(cand) >= 71 {
				return cand[:71], nil
			}
		}
	}
	return repo, nil
}

func prepullTartImages(images []string) {
	if _, err := exec.LookPath("tart"); err != nil {
		return
	}
	existing := map[string]bool{}
	if vms, err := listTartVMs(); err == nil {
		for _, v := range vms {
			existing[v.Name] = true
		}
	}
	for _, img := range images {
		if !isRemoteOCIImageRef(img) {
			continue
		}
		if free := hostFreeDiskBytes(); free > 0 && free < prepullMinFreeBytes {
			fmt.Printf("[prepull] under %d GB of free disk: %s and the rest are fetched when they are rented\n", int64(prepullMinFreeBytes>>30), img)
			return
		}
		if existing[img] {
			fmt.Printf("[prepull] cached tart image: %s\n", img)
			continue
		}
		t0 := time.Now()
		fmt.Printf("[prepull] pulling tart VM image %s...\n", img)
		out, err := exec.Command("tart", "pull", img).CombinedOutput()
		if err != nil {
			fmt.Fprintf(os.Stderr, "[prepull] failed %s: %v (%s)\n", img, err, lastBytes(strings.TrimSpace(string(out)), 240))
			continue
		}
		fmt.Printf("[prepull] ready: %s (%.1fs)\n", img, time.Since(t0).Seconds())
	}
}

func reattachOrCleanupTartVMs(machineID string, persisted map[string]persistedComputePodState) ([]persistedComputePodState, []unsavedComputePod) {
	absRoot, err := filepath.Abs(computeDiskImageRoot)
	if err != nil {
		absRoot = computeDiskImageRoot
	}
	entries, err := os.ReadDir(absRoot)
	if err != nil {
		return nil, nil
	}
	var reattached []persistedComputePodState
	var unsaved []unsavedComputePod
	for _, ent := range entries {
		if !ent.IsDir() || !strings.HasPrefix(ent.Name(), "tart-") {
			continue
		}
		sid := strings.TrimPrefix(ent.Name(), "tart-")
		raw, rErr := os.ReadFile(filepath.Join(absRoot, ent.Name(), "meta.json"))
		if rErr != nil {
			continue
		}
		var meta persistedTartMeta
		if json.Unmarshal(raw, &meta) != nil || meta.SessionID == "" {
			continue
		}
		if machineID != "" && meta.MachineID != "" && meta.MachineID != machineID {
			continue
		}
		cid := tartContainerPrefix + meta.VMName
		if saved, ok := persisted[sid]; ok && tartExitReason(meta.VMName) == "" && net.ParseIP(meta.VMIP) != nil {
			// Restore host local TCP port forwarders for zero-downtime SIGHUP / daemon reload!
			bindHost := "0.0.0.0"
			if meta.BindLocal {
				bindHost = "127.0.0.1"
			}
			forwardOK := true
			for guestP, hostP := range meta.HostPorts {
				if registerTartPortForwarder(sid, net.JoinHostPort(bindHost, strconv.Itoa(hostP)), net.JoinHostPort(meta.VMIP, strconv.Itoa(guestP))) != nil {
					forwardOK = false
					break
				}
			}
			if forwardOK {
				saved.ContainerID = cid
				if saved.DockerImage == "" {
					saved.DockerImage = meta.Image
				}
				if saved.VolumeID == "" {
					saved.VolumeID = meta.VolumeID
				}
				reattached = append(reattached, saved)
				continue
			}
			closeTartPortForwarders(sid)
		}
		if meta.VolumeID != "" && tartExistingWorkspaceMountDir(sid) != "" {
			fmt.Printf("[volume] tart VM session %s was left with unsaved files by an earlier run; saving them\n", sid)
			stopTartComputeVM(meta.VMName, sid, true)
			unsaved = append(unsaved, unsavedComputePod{
				containerID: cid,
				sessionID:   sid,
				volumeID:    meta.VolumeID,
				image:       meta.Image,
			})
			continue
		}
		fmt.Printf("[cleanup] removing orphaned compute tart VM %s (session %s) from prior daemon run\n", meta.VMName, sid)
		stopTartComputeVM(meta.VMName, sid, false)
	}
	return reattached, unsaved
}
