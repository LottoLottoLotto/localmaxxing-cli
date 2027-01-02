package main

import (
	"archive/tar"
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/LottoLottoLotto/localmaxxing-cli/internal/computetunnel"
)

func TestMacOSPFRulesAndNativePfctlSyntax(t *testing.T) {
	rules := buildMacOSComputePFRules([]string{"192.168.64.0/24", "192.168.65.0/24"})
	for _, want := range []string{
		"table <lmx_vmnet> const { 192.168.64.0/24, 192.168.65.0/24 }",
		"100.64.0.0/10",
		"169.254.0.0/16",
		"pass out quick inet from any to <lmx_vmnet> keep state",
		"block drop in quick inet from <lmx_vmnet> to <lmx_private>",
		"25, 465, 587, 2525",
		"fe80::/10",
	} {
		if !strings.Contains(rules, want) {
			t.Fatalf("macOS PF rules missing %q:\n%s", want, rules)
		}
	}
	if strings.Contains(rules, "on bridge100") {
		t.Fatalf("macOS PF rules must not hardcode bridge100 (fails pfctl -nf at boot before first VM creates bridge100):\n%s", rules)
	}

	if runtime.GOOS == "darwin" {
		pfctl := "/sbin/pfctl"
		if p, err := exec.LookPath("pfctl"); err == nil {
			pfctl = p
		}
		tmp := filepath.Join(t.TempDir(), "lmx.pf.conf")
		if err := os.WriteFile(tmp, []byte(rules), 0o600); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command(pfctl, "-nf", tmp).CombinedOutput(); err != nil {
			t.Fatalf("pfctl -nf rejected generated rules: %v\n%s", err, string(out))
		}
	}
}

func TestComputeLaunchdPlistsAndCaffeinate(t *testing.T) {
	secret := "bhk_m5_ultra_secret_token_777"
	cfg := computeServiceUnitConfig{
		BinaryPath: "/opt/homebrew/bin/lmx",
		HostUser:   "studiohost",
		UserHome:   "/Users/studiohost",
		APIURL:     "https://www.localmaxxing.com",
		APIKey:     secret,
		EnvPath:    "/Users/studiohost/.config/localmaxxing/lmx-compute-host-metal.env",
		HostFlags:  []string{"--accelerator", "metal", "--price", "2.50"},
	}

	agentPlist, agentRunner, agentEnv := buildComputeLaunchdPlist(
		cfg,
		"com.localmaxxing.lmx-compute-host-metal",
		"/Users/studiohost/.config/localmaxxing/lmx-compute-host-metal-run.sh",
		"/Users/studiohost/.config/localmaxxing/lmx-compute-host-metal.log",
		false,
	)
	daemonPlist, _, _ := buildComputeLaunchdPlist(
		cfg,
		"com.localmaxxing.lmx-compute-host-metal",
		"/Users/studiohost/.config/localmaxxing/lmx-compute-host-metal-run.sh",
		"/Users/studiohost/.config/localmaxxing/lmx-compute-host-metal.log",
		true,
	)
	fwPlist := buildMacOSFirewallLaunchDaemonPlist("/opt/homebrew/bin/lmx")

	for name, doc := range map[string]string{
		"agentPlist":  agentPlist,
		"daemonPlist": daemonPlist,
		"agentRunner": agentRunner,
	} {
		if strings.Contains(doc, secret) {
			t.Fatalf("%s leaked API secret:\n%s", name, doc)
		}
	}
	if !strings.Contains(agentEnv, "LMX_API_KEY="+secret) {
		t.Fatalf("env missing secret:\n%s", agentEnv)
	}
	if !strings.Contains(agentRunner, "/usr/bin/caffeinate -ism") {
		t.Fatalf("compute runner missing caffeinate -ism:\n%s", agentRunner)
	}
	if !strings.Contains(agentPlist, "<key>ProcessType</key>\n  <string>Interactive</string>") {
		t.Fatalf("agentPlist missing ProcessType=Interactive:\n%s", agentPlist)
	}
	if strings.Contains(agentPlist, "<key>UserName</key>") {
		t.Fatalf("user LaunchAgent must not set UserName:\n%s", agentPlist)
	}
	if !strings.Contains(daemonPlist, "<key>UserName</key>\n  <string>studiohost</string>") {
		t.Fatalf("system LaunchDaemon missing UserName=studiohost:\n%s", daemonPlist)
	}
	if !strings.Contains(fwPlist, "<string>setup-firewall</string>") {
		t.Fatalf("firewall LaunchDaemon missing setup-firewall:\n%s", fwPlist)
	}

	if runtime.GOOS == "darwin" {
		dir := t.TempDir()
		for name, xmlText := range map[string]string{
			"agent.plist":  agentPlist,
			"daemon.plist": daemonPlist,
			"fw.plist":     fwPlist,
		} {
			p := filepath.Join(dir, name)
			if err := os.WriteFile(p, []byte(xmlText), 0o600); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command("/usr/bin/plutil", "-lint", p).CombinedOutput(); err != nil {
				t.Fatalf("plutil -lint failed on %s: %v (%s)", name, err, string(out))
			}
		}
	}
}

func TestParseAppleAGXTelemetryM5Ultra(t *testing.T) {
	sample := `+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x1000005c3, registered, matched, active, busy 0 (0 ms), retain 42>
    {
      "IOClass" = "AGXAcceleratorG17X"
      "PerformanceStatistics" = {"In use system memory"=137438953472,"Device Utilization %"=87,"Renderer Utilization %"=84,"Alloc system memory"=171798691840,"Tiler Utilization %"=12}
    }`
	items := parseAppleAGXTelemetry(sample, "Apple M5 Ultra", 512)
	if len(items) != 1 {
		t.Fatalf("expected 1 GPU telemetry item, got %d", len(items))
	}
	got := items[0]
	if got["name"] != "Apple M5 Ultra" {
		t.Fatalf("unexpected name: %#v", got["name"])
	}
	if got["utilPct"] != 87.0 {
		t.Fatalf("expected utilPct=87.0, got %#v", got["utilPct"])
	}
	if got["memUsedMb"] != 131072.0 {
		t.Fatalf("expected memUsedMb=131072.0 (128 GiB), got %#v", got["memUsedMb"])
	}
	if got["memTotalMb"] != 524288.0 {
		t.Fatalf("expected memTotalMb=524288.0 (512 GiB), got %#v", got["memTotalMb"])
	}
}

func TestTartHostToRentalImageIsolation(t *testing.T) {
	for _, bad := range []string{
		"my-private-mac-vm",
		"tahoe-personal-backup",
		"/Users/host/.tart/vms/secret",
		"./local-vm",
		"localfolder/vm",
	} {
		if isRemoteOCIImageRef(bad) {
			t.Fatalf("expected %q to be rejected as non-remote OCI VM ref", bad)
		}
	}
	for _, good := range []string{
		"ghcr.io/cirruslabs/macos-tahoe-base:latest",
		"ghcr.io/lottolottolotto/localmaxxing-compute:apple-mlx-r1",
		"registry.example.com:5000/team/macos-mlx:v1",
	} {
		if !isRemoteOCIImageRef(good) {
			t.Fatalf("expected %q to be accepted as remote OCI VM ref", good)
		}
	}
	if !isApprovedComputeTemplateImage("ghcr.io/cirruslabs/macos-tahoe-base:latest") {
		t.Fatal("expected official Cirrus Labs macOS Tahoe Tart base image to be approved")
	}
	if _, iso, err := validateComputeRuntime("tart"); err != nil || iso != "vm" {
		t.Fatalf("expected validateComputeRuntime(tart) -> vm, got iso=%q err=%v", iso, err)
	}
}

func TestTartMetalVMLifecycleWithMockTart(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Tart VM runtime targets macOS/Unix")
	}
	if _, err := exec.LookPath("ssh-keygen"); err != nil {
		t.Skip("ssh-keygen not installed")
	}

	tmp := t.TempDir()
	origWorkspaceRoot := computeWorkspaceRoot
	origDiskRoot := computeDiskImageRoot
	origUncapped := allowUncappedLinuxDiskFallback
	computeWorkspaceRoot = filepath.Join(tmp, "ws-root")
	computeDiskImageRoot = filepath.Join(tmp, "disk-root")
	allowUncappedLinuxDiskFallback = true
	defer func() {
		computeWorkspaceRoot = origWorkspaceRoot
		computeDiskImageRoot = origDiskRoot
		allowUncappedLinuxDiskFallback = origUncapped
	}()
	t.Setenv("LMX_ALLOW_UNCAPPED_DISK", "1")

	// Spin up a local echo TCP server simulating the guest VM's port 8000 (e.g. mlx_lm.server).
	guestLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer guestLn.Close()
	guestPort := guestLn.Addr().(*net.TCPAddr).Port
	go func() {
		for {
			c, aErr := guestLn.Accept()
			if aErr != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				_, _ = conn.Write([]byte("MLX_GUEST_OK\n"))
			}(c)
		}
	}()

	// Build a mock `tart` binary on PATH that records bootstrap scripts and VM lifecycle calls.
	binDir := filepath.Join(tmp, "bin")
	stateDir := filepath.Join(tmp, "tart-state")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		t.Fatal(err)
	}
	bootCaptured := filepath.Join(stateDir, "bootstrap.sh")
	setCaptured := filepath.Join(stateDir, "set.args")
	runCaptured := filepath.Join(stateDir, "run.args")

	// If running on macOS where createTartWorkspaceVolume might invoke `hdiutil`, provide a fast mock `hdiutil`
	// so unit tests don't mount kernel APFS devices in CI.
	mockHdiutil := filepath.Join(binDir, "hdiutil")
	_ = os.WriteFile(mockHdiutil, []byte("#!/bin/sh\nexit 0\n"), 0o755)

	mockTart := filepath.Join(binDir, "tart")
	tartScript := fmt.Sprintf(`#!/bin/sh
set -eu
STATE=%s
cmd="${1:-}"
shift || true
case "$cmd" in
  --version)
    echo "2.25.0"
    ;;
  list)
    printf '['
    first=1
    for f in "$STATE"/vm-*; do
      [ -e "$f" ] || continue
      vm=$(basename "$f" | sed 's/^vm-//')
      st=$(cat "$f")
      run=false
      [ "$st" = "running" ] && run=true
      [ "$first" = "1" ] || printf ','
      first=0
      printf '{"Name":"%%s","Source":"local","Disk":50,"Size":20,"State":"%%s","Running":%%s}' "$vm" "$st" "$run"
    done
    printf ']\n'
    ;;
  pull|login|logout)
    exit 0
    ;;
  clone)
    src="$1"; dst="$2"
    echo "stopped" > "$STATE/vm-$dst"
    ;;
  set)
    echo "$@" > %s
    ;;
  run)
    echo "$@" > %s
    for last; do vm="$last"; done
    echo "running" > "$STATE/vm-$vm"
    sleep 30
    ;;
  ip)
    echo "127.0.0.1"
    ;;
  exec)
    if [ "${1:-}" = "-i" ]; then
      shift
      vm="$1"; shift
      cat > %s
      exit 0
    fi
    vm="$1"; shift
    if [ "${1:-}" = "true" ]; then
      exit 0
    fi
    if [ "${1:-}" = "sudo" ] && [ "${2:-}" = "sh" ] && [ "${3:-}" = "-c" ]; then
      echo "EXEC_PWD_OK:$4"
      exit 0
    fi
    exit 0
    ;;
  push)
    echo "pushed layer sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    ;;
  stop)
    for last; do vm="$last"; done
    [ -f "$STATE/vm-$vm" ] && echo "stopped" > "$STATE/vm-$vm"
    ;;
  delete)
    vm="$1"
    rm -f "$STATE/vm-$vm"
    ;;
esac
`, strconv.Quote(stateDir), strconv.Quote(setCaptured), strconv.Quote(runCaptured), strconv.Quote(bootCaptured))
	if err := os.WriteFile(mockTart, []byte(tartScript), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	sid := "sessm5ultra01"
	started, err := startComputeContainer(ctx, computeStartOpts{
		MachineID:       "mach_m5_ultra",
		SessionID:       sid,
		DockerImage:     "ghcr.io/cirruslabs/macos-tahoe-base:latest",
		Runtime:         "tart",
		SSHPubKey:       "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockRenterKeyForM5Ultra user@mac",
		AcceleratorType: "metal",
		SSHPort:         22022,
		ExposedPorts:    []int{22, 8888, guestPort},
		EnvVars:         map[string]string{"MODEL": "mlx-community/Qwen3-235B-A22B-4bit"},
		OnStartScript:   "mlx_lm.server --port 8000",
		BindLocalOnly:   true,
		CPUCores:        24,
		RAMGb:           192,
		DiskGb:          80,
	})
	if err != nil {
		t.Fatalf("startComputeContainer(tart) failed: %v", err)
	}
	defer stopComputeContainer(started.ContainerID, sid)

	if started.ContainerID != "tart:lmx-vm-"+sid {
		t.Fatalf("unexpected ContainerID: %q", started.ContainerID)
	}
	if !strings.HasPrefix(started.SSHHostFingerprint, "SHA256:") || !strings.HasPrefix(started.SSHHostPublicKey, "ssh-ed25519 ") {
		t.Fatalf("expected pinned SSH host key & fingerprint, got fp=%q pub=%q", started.SSHHostFingerprint, started.SSHHostPublicKey)
	}

	// Verify `tart set` sized CPU (24), RAM (192*1024 = 196608 MB), and Disk (80 GB).
	setBytes, _ := os.ReadFile(setCaptured)
	if got := string(setBytes); !strings.Contains(got, "--cpu 24") || !strings.Contains(got, "--memory 196608") || !strings.Contains(got, "--disk-size 80") {
		t.Fatalf("unexpected tart set args: %s", got)
	}

	// Verify `tart run` disabled graphics, audio, and host clipboard sharing, and attached VirtioFS workspace.
	runBytes, _ := os.ReadFile(runCaptured)
	for _, flag := range []string{"--no-graphics", "--no-audio", "--no-clipboard", "--dir=workspace:"} {
		if !strings.Contains(string(runBytes), flag) {
			t.Fatalf("tart run missing %s: %s", flag, string(runBytes))
		}
	}

	// Verify guest hardening bootstrap script rotated admin password, disabled PasswordAuthentication, and set env.
	bootBytes, _ := os.ReadFile(bootCaptured)
	for _, check := range []string{
		"dscl . -passwd /Users/admin",
		"PasswordAuthentication no",
		"AuthorizedKeysFile /etc/ssh/lmx_authorized_keys",
		"/Volumes/My Shared Files/workspace",
	} {
		if !strings.Contains(string(bootBytes), check) {
			t.Fatalf("guest bootstrap missing %q:\n%s", check, string(bootBytes))
		}
	}

	// Verify live TCP port forwarder reaches the simulated guest port!
	fwdPort := started.HostPorts[guestPort]
	if fwdPort <= 0 {
		t.Fatalf("expected forwarded host port for guest port %d, got %v", guestPort, started.HostPorts)
	}
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", fwdPort), 3*time.Second)
	if err != nil {
		t.Fatalf("dial forwarded port %d: %v", fwdPort, err)
	}
	banner, _ := io.ReadAll(conn)
	_ = conn.Close()
	if strings.TrimSpace(string(banner)) != "MLX_GUEST_OK" {
		t.Fatalf("unexpected forwarded banner: %q", string(banner))
	}

	// Verify control-plane exec (`lmx compute exec` / MCP) dispatches via `tart exec`.
	execRes := runContainerControlExec(ctx, started.ContainerID, computetunnel.ExecRequest{Command: []string{"python3", "-c", "import mlx.core"}})
	if execRes.ExitCode != 0 || !strings.Contains(execRes.Stdout, "EXEC_PWD_OK:") {
		t.Fatalf("unexpected control exec response: %+v", execRes)
	}

	// Verify VirtioFS workspace byte accounting & volume archive streaming (excluding macOS .DS_Store).
	wsDir := tartExistingWorkspaceMountDir(sid)
	if err := os.WriteFile(filepath.Join(wsDir, "weights.safetensors"), bytes.Repeat([]byte("A"), 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wsDir, ".DS_Store"), []byte("junk"), 0o644); err != nil {
		t.Fatal(err)
	}
	if gotBytes := containerWorkspaceBytes(started.ContainerID); gotBytes < 4096 {
		t.Fatalf("expected workspace bytes >= 4096, got %d", gotBytes)
	}
	arch, err := openWorkspaceArchive("ghcr.io/cirruslabs/macos-tahoe-base:latest", sid, true)
	if err != nil {
		t.Fatalf("openWorkspaceArchive(tart): %v", err)
	}
	tr := tar.NewReader(arch)
	foundWeights := false
	for {
		hdr, tErr := tr.Next()
		if tErr == io.EOF {
			break
		}
		if tErr != nil {
			t.Fatalf("read workspace tar: %v", tErr)
		}
		if strings.HasSuffix(hdr.Name, ".DS_Store") {
			t.Fatalf("expected .DS_Store to be excluded from portable volume tar, got %s", hdr.Name)
		}
		if strings.HasSuffix(hdr.Name, "weights.safetensors") {
			foundWeights = true
		}
	}
	_ = arch.Close()
	if !foundWeights {
		t.Fatal("expected weights.safetensors in Tart workspace volume archive")
	}

	// Verify OCI VM snapshot (`tart push`) succeeds with renter credentials and refuses local overwrite.
	digest, err := commitAndPushContainerSnapshot(ctx, started.ContainerID, "ghcr.io/renter/m5-mlx-snap:v1", &computeRegistryCreds{
		RegistryHost: "ghcr.io",
		Username:     "renter",
		Token:        "ghp_mock",
	})
	if err != nil || !strings.HasPrefix(digest, "sha256:") {
		t.Fatalf("expected tart snapshot sha256 digest, got %q err=%v", digest, err)
	}

	// Verify teardown removes VM and closes TCP forwarders.
	stopComputeContainer(started.ContainerID, sid)
	if _, dErr := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", fwdPort), 250*time.Millisecond); dErr == nil {
		t.Fatal("expected forwarded port to be closed after stopComputeContainer")
	}
	if tartExistingWorkspaceMountDir(sid) != "" {
		t.Fatal("expected Tart workspace dir to be cleaned up after stopComputeContainer")
	}
}
