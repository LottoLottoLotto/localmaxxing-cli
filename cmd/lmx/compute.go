package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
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
	case "launch":
		return handleComputeLaunch(args)
	case "ssh":
		return handleComputeSSH(args)
	case "stop":
		return handleComputeStop(args)
	case "host":
		return handleComputeHost(args)
	case "setup-firewall":
		return handleComputeSetupFirewall(args)
	}
	return cliError{
		"unknown_subcommand",
		"Unknown compute subcommand: " + sub,
		[]string{"Use lmx compute ls, launch, sessions, ssh, stop, host, or setup-firewall."},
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
	if hasFlag(args, "online") {
		qs.Set("onlineOnly", "true")
	}
	endpoint := apiURL(args) + "/api/compute/machines"
	if enc := qs.Encode(); enc != "" {
		endpoint += "?" + enc
	}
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
			Status          string  `json:"status"`
			Live            bool    `json:"live"`
		} `json:"machines"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return err
	}
	if len(resp.Machines) == 0 {
		fmt.Println("No compute machines listed yet. Run `lmx compute host` to list yours.")
		return nil
	}
	fmt.Printf("%-26s %-10s %-26s %-10s %-14s %s\n", "ID", "STATUS", "GPU", "VRAM", "SPECS", "PRICE")
	for _, m := range resp.Machines {
		st := m.Status
		if m.Live && m.Status == "ONLINE" {
			st = "ONLINE"
		}
		price := "Free"
		if m.PricePerHourUSD > 0 {
			price = fmt.Sprintf("$%.2f/hr", m.PricePerHourUSD)
		}
		gpu := fmt.Sprintf("%dx %s", m.GPUCount, m.GPUModel)
		if len(gpu) > 25 {
			gpu = gpu[:25]
		}
		fmt.Printf("%-26s %-10s %-26s %-10s %-14s %s\n",
			m.ID, st, gpu, fmt.Sprintf("%d GB", m.VRAMGb),
			fmt.Sprintf("%dc/%dG/%dG", m.CPUCores, m.RAMGb, m.DiskGb), price)
	}
	return nil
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
		fmt.Printf("%s  %-12s  $%.4f (%ds)  %s\n", s.ID, s.Status, s.ChargedUSD, s.BilledSeconds, s.DockerImage)
		if s.SSHCommand != "" {
			fmt.Printf("  %s\n", s.SSHCommand)
		}
	}
	return nil
}

func readDefaultSSHPubKey(pathFlag string) (string, error) {
	if pathFlag != "" {
		b, err := os.ReadFile(pathFlag)
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(string(b)), nil
	}
	home, _ := os.UserHomeDir()
	for _, name := range []string{"id_ecdsa.pub", "id_ed25519.pub", "id_rsa.pub"} {
		p := filepath.Join(home, ".ssh", name)
		if b, err := os.ReadFile(p); err == nil {
			s := strings.TrimSpace(string(b))
			// Skip deprecated P-256 ECDSA keys (Dec 2026 NSA/NIST PQC advisory); allow P-384/P-521.
			if strings.HasPrefix(s, "ecdsa-sha2-nistp256 ") {
				continue
			}
			if s != "" {
				return s, nil
			}
		}
	}
	return "", fmt.Errorf("no SSH public key found in ~/.ssh/{id_ecdsa,id_ed25519,id_rsa}.pub; pass --ssh-key PATH")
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
	} else {
		body["templateId"] = firstNonEmpty(opt(args, "template"), "pytorch-cuda")
	}
	if d := opt(args, "disk"); d != "" {
		if n, err := strconv.Atoi(d); err == nil && n > 0 {
			body["diskGb"] = n
		}
	}
	if ms := opt(args, "max-spend"); ms != "" {
		if v, err := strconv.ParseFloat(ms, 64); err == nil && v > 0 {
			body["maxSpendUsd"] = v
		}
	}
	if blk := opt(args, "block"); blk != "" {
		n, err := strconv.Atoi(blk)
		if err != nil || n < 1 || n > 720 {
			return cliError{"invalid_argument", fmt.Sprintf("invalid --block %q (must be integer hours 1-720)", blk), nil, nil}
		}
		body["blockHours"] = n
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

	parsed, err := fetchJSON("POST", apiURL(args)+"/api/compute/sessions", key, body)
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
			ID         string `json:"id"`
			Status     string `json:"status"`
			SSHCommand string `json:"sshCommand"`
		} `json:"session"`
	}
	_ = json.Unmarshal(raw, &out)
	fmt.Printf("Launched compute session %s (status: %s)\n", out.Session.ID, out.Session.Status)
	if out.Session.SSHCommand != "" {
		fmt.Printf("Connect: %s\n", out.Session.SSHCommand)
	} else {
		fmt.Printf("Wait for host provisioning, then run:\n  lmx compute ssh %s\n", out.Session.ID)
	}
	return nil
}

func handleComputeSSH(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute ssh needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute ssh <sessionId>", nil, nil}
	}
	parsed, err := fetchJSON("GET", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID), key, nil)
	if err != nil {
		return err
	}
	raw, _ := json.Marshal(parsed)
	var out struct {
		Session struct {
			Status  string `json:"status"`
			SSHHost string `json:"sshHost"`
			SSHPort int    `json:"sshPort"`
		} `json:"session"`
	}
	_ = json.Unmarshal(raw, &out)
	if out.Session.SSHHost == "" || out.Session.SSHPort == 0 {
		return fmt.Errorf("session %s is %s and has no SSH endpoint yet", sessionID, out.Session.Status)
	}
	cmd := exec.Command("ssh", "-p", strconv.Itoa(out.Session.SSHPort), "-o", "StrictHostKeyChecking=accept-new", "root@"+out.Session.SSHHost)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func handleComputeStop(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute stop needs your LocalMaxxing API key.")
	}
	sessionID := positional(args, 2)
	if sessionID == "" {
		return cliError{"missing_argument", "Usage: lmx compute stop <sessionId>", nil, nil}
	}
	parsed, err := fetchJSON("POST", apiURL(args)+"/api/compute/sessions/"+url.PathEscape(sessionID)+"/stop", key, nil)
	if err != nil {
		return err
	}
	if hasFlag(args, "json") {
		printJSON(args, parsed)
		return nil
	}
	fmt.Printf("Stop requested for compute session %s.\n", sessionID)
	return nil
}

type detectedHostSpecs struct {
	GPUModel        string
	GPUCount        int
	VRAMGb          int
	AcceleratorType string
	CPUCores        int
	RAMGb           int
	DiskGb          int
}

func detectLocalComputeSpecs() detectedHostSpecs {
	specs := detectedHostSpecs{
		GPUModel:        "CPU",
		GPUCount:        1,
		VRAMGb:          8,
		AcceleratorType: "cpu",
		CPUCores:        runtime.NumCPU(),
		RAMGb:           16,
		DiskGb:          100,
	}
	// Detect NVIDIA GPU via nvidia-smi
	if out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").Output(); err == nil {
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		var totalMB int
		var name string
		count := 0
		for _, line := range lines {
			parts := strings.Split(line, ",")
			if len(parts) < 2 {
				continue
			}
			if name == "" {
				name = strings.TrimSpace(parts[0])
			}
			if mb, err := strconv.Atoi(strings.TrimSpace(parts[1])); err == nil {
				totalMB += mb
			}
			count++
		}
		if count > 0 && name != "" {
			specs.GPUModel = name
			specs.GPUCount = count
			specs.VRAMGb = max(1, (totalMB+512)/1024)
			specs.AcceleratorType = "cuda"
		}
	} else if matches, _ := filepath.Glob("/dev/tenstorrent/*"); len(matches) > 0 {
		specs.GPUModel = "Tenstorrent Blackhole"
		specs.GPUCount = len(matches)
		specs.VRAMGb = len(matches) * 32
		specs.AcceleratorType = "tenstorrent"
	}
	// Detect system RAM from /proc/meminfo
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(line, "MemTotal:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					if kb, err := strconv.Atoi(fields[1]); err == nil {
						specs.RAMGb = max(1, kb/(1024*1024))
					}
				}
				break
			}
		}
	}
	return specs
}

const (
	computeBridgeName    = "lmx-compute"
	computeBridgeIfName  = "lmx-compute0"
	computeWorkspaceRoot = "/tmp/lmx-compute-workspaces"
)

// reserveHostHeadroom leaves RAM and CPU cores for the host OS so a renter OOM or CPU peg
// never takes down the host machine.
func allocatablePodResources(specs detectedHostSpecs, overrideCores, overrideRAMGb int) (cores int, ramGb int, shmGb int) {
	if overrideCores > 0 {
		cores = min(overrideCores, max(1, specs.CPUCores-1))
	} else {
		reserveCores := max(2, specs.CPUCores/8)
		cores = max(1, specs.CPUCores-reserveCores)
	}
	if overrideRAMGb > 0 {
		ramGb = min(overrideRAMGb, max(1, specs.RAMGb-2))
	} else {
		reserveRAM := max(4, specs.RAMGb/8)
		ramGb = max(2, specs.RAMGb-reserveRAM)
	}
	shmGb = max(1, min(16, ramGb/4))
	return cores, ramGb, shmGb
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

// handleComputeSetupFirewall installs idempotent iptables rules blocking:
// 1. FORWARD (DOCKER-USER): all RFC1918 + link-local LAN egress from lmx-compute0 (public internet allowed).
// 2. INPUT: all new connections from lmx-compute0 to the host machine itself (protects host SSH, emx, etc.).
func handleComputeSetupFirewall(_ cliArgs) error {
	if err := ensureComputeNetwork(); err != nil {
		return err
	}
	if _, err := exec.LookPath("iptables"); err != nil {
		return fmt.Errorf("iptables not found on PATH: %w", err)
	}
	ensureRule := func(chain string, insertTop bool, rule ...string) error {
		checkArgs := append([]string{"-C", chain}, rule...)
		if exec.Command("iptables", checkArgs...).Run() == nil {
			return nil
		}
		var applyArgs []string
		if insertTop {
			applyArgs = append([]string{"-I", chain, "1"}, rule...)
		} else {
			applyArgs = append([]string{"-A", chain}, rule...)
		}
		if out, err := exec.Command("iptables", applyArgs...).CombinedOutput(); err != nil {
			return fmt.Errorf("iptables %s failed (run with sudo): %v (%s)", chain, err, strings.TrimSpace(string(out)))
		}
		return nil
	}

	// 1. FORWARD (DOCKER-USER): allow return traffic, block RFC1918 + link-local LAN egress.
	if err := ensureRule("DOCKER-USER", true, "-i", computeBridgeIfName, "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "RETURN"); err != nil {
		return err
	}
	for _, cidr := range []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16"} {
		if err := ensureRule("DOCKER-USER", false, "-i", computeBridgeIfName, "-d", cidr, "-j", "DROP"); err != nil {
			return err
		}
	}

	// 2. INPUT: block container -> host bridge IP connections (allow only established return traffic).
	if err := ensureRule("INPUT", true, "-i", computeBridgeIfName, "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"); err != nil {
		return err
	}
	if err := ensureRule("INPUT", false, "-i", computeBridgeIfName, "-j", "DROP"); err != nil {
		return err
	}

	fmt.Printf("Firewall active on %s: blocked RFC1918/link-local LAN egress AND host INPUT; public internet allowed.\n", computeBridgeIfName)
	return nil
}

func containerWorkspaceBytes(containerID string) int64 {
	if containerID == "" {
		return 0
	}
	out, err := exec.Command("docker", "exec", containerID, "du", "-sb", "/workspace").Output()
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(out))
	if len(fields) == 0 {
		return 0
	}
	n, _ := strconv.ParseInt(fields[0], 10, 64)
	return n
}

type computeStartOpts struct {
	SessionID       string
	DockerImage     string
	SSHPubKey       string
	GPUs            string
	AcceleratorType string
	SSHPort         int
	ExposedPorts    []int
	PublicHost      string
	BindLocalOnly   bool
	CPUCores        int
	RAMGb           int
	ShmGb           int
	DiskGb          int
}

func startComputeContainer(o computeStartOpts) (containerID string, webURLs map[string]string, err error) {
	if _, err := exec.LookPath("docker"); err != nil {
		return "", nil, fmt.Errorf("docker not found on PATH: %w", err)
	}
	if err := ensureComputeNetwork(); err != nil {
		return "", nil, err
	}
	// Skip docker pull when the image is already cached locally (e.g. via --prepull) for ~2s boots.
	if err := exec.Command("docker", "image", "inspect", o.DockerImage).Run(); err != nil {
		if out, err := exec.Command("docker", "pull", o.DockerImage).CombinedOutput(); err != nil {
			return "", nil, fmt.Errorf("docker pull failed: %v (%s)", err, strings.TrimSpace(string(out)))
		}
	}

	if err := os.MkdirAll(computeWorkspaceRoot, 0o700); err != nil {
		return "", nil, fmt.Errorf("create compute state dir: %w", err)
	}
	// Use a Docker named volume for /workspace so `docker volume rm -f` cleanly wipes
	// root-owned files created inside the container without requiring sudo on the host.
	volName := "lmx-ws-" + o.SessionID
	if out, err := exec.Command("docker", "volume", "create", volName).CombinedOutput(); err != nil {
		return "", nil, fmt.Errorf("create workspace volume: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	// Write authorized_keys to a host-owned file mounted read-only (ZERO shell interpolation of sshPubKey!).
	authKeyFile := filepath.Join(computeWorkspaceRoot, o.SessionID+".authorized_keys")
	if err := os.WriteFile(authKeyFile, []byte(strings.TrimSpace(o.SSHPubKey)+"\n"), 0o600); err != nil {
		_ = exec.Command("docker", "volume", "rm", "-f", volName).Run()
		return "", nil, fmt.Errorf("write authorized_keys: %w", err)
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

	containerName := "lmx-compute-" + o.SessionID
	// Bootstrap script contains ZERO untrusted inputs:
	// 1. Exports Docker's PID-1 env (CUDA, conda, PATH, etc.) into /etc/profile.d/lmx-env.sh & /etc/environment so sshd doesn't strip them.
	// 2. Sets /workspace as the default directory on interactive SSH login.
	// 3. Installs openssh-server only if missing (pre-baked images skip apt and boot in ~2s).
	// 4. Starts JupyterLab on :8888 in background if installed and port 8888 is exposed.
	// 5. Starts pubkey-only sshd reading the read-only mounted authorized_keys file.
	jupyterCmd := ""
	if has8888 && jupyterToken != "" {
		jupyterCmd = fmt.Sprintf(
			"if command -v jupyter >/dev/null 2>&1; then nohup jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=%s --notebook-dir=/workspace >/var/log/jupyter.log 2>&1 & fi && ",
			jupyterToken,
		)
	}
	bootCmd := "export DEBIAN_FRONTEND=noninteractive && mkdir -p /run/sshd /workspace /etc/profile.d && " +
		"env | grep -E '^(PATH|LD_LIBRARY_PATH|CUDA|NVIDIA|CONDA|VIRTUAL_ENV|HF_|TORCH|PYTHON|LANG|LC_)=' | sed \"s/'/'\\\\''/g; s/=/='/; s/$/'/; s/^/export /\" > /etc/profile.d/lmx-env.sh && " +
		"env | grep -E '^(PATH|LD_LIBRARY_PATH|CUDA|NVIDIA|CONDA|VIRTUAL_ENV|HF_|TORCH|PYTHON|LANG|LC_)=' > /etc/environment && " +
		"grep -q 'cd /workspace' /root/.bashrc 2>/dev/null || printf '\\n[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh\\ncd /workspace 2>/dev/null || true\\n' >> /root/.bashrc && " +
		"grep -q 'cd /workspace' /root/.profile 2>/dev/null || printf '\\n[ -f /etc/profile.d/lmx-env.sh ] && . /etc/profile.d/lmx-env.sh\\ncd /workspace 2>/dev/null || true\\n' >> /root/.profile && " +
		"(command -v sshd >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq openssh-server >/dev/null 2>&1)) && " +
		"ssh-keygen -A >/dev/null 2>&1 && " +
		"KEX_LIST=$(/usr/sbin/sshd -Q kex 2>/dev/null | grep -E '^(mlkem768x25519-sha256|sntrup761x25519-sha512(@openssh\\.com)?|curve25519-sha256(@libssh\\.org)?|ecdh-sha2-nistp384|ecdh-sha2-nistp521)$' | paste -sd, -) && " +
		"KEX_OPT=\"\" && [ -n \"$KEX_LIST\" ] && KEX_OPT=\"-o KexAlgorithms=$KEX_LIST\" ; " +
		jupyterCmd +
		"exec /usr/sbin/sshd -D -e $KEX_OPT -o PermitRootLogin=prohibit-password -o PasswordAuthentication=no -o StrictModes=no -o AuthorizedKeysFile=/etc/ssh/lmx_authorized_keys"

	bindPrefix := ""
	if o.BindLocalOnly {
		bindPrefix = "127.0.0.1:"
	}
	dockerArgs := []string{
		"run", "-d",
		"--name", containerName,
		"--restart", "no",
		"--network", computeBridgeName,
		"--security-opt", "no-new-privileges",
		"--cap-drop", "ALL",
		"--cap-add", "CHOWN",
		"--cap-add", "DAC_OVERRIDE",
		"--cap-add", "FOWNER",
		"--cap-add", "SETGID",
		"--cap-add", "SETUID",
		"--cap-add", "NET_BIND_SERVICE",
		"--cap-add", "SYS_CHROOT",
		"--cap-add", "AUDIT_WRITE",
		"--pids-limit", "512",
		"--ulimit", "nofile=65536:65536",
		"--cpus", strconv.Itoa(max(1, o.CPUCores)),
		"--memory", fmt.Sprintf("%dg", max(1, o.RAMGb)),
		"--memory-swap", fmt.Sprintf("%dg", max(1, o.RAMGb)),
		"--shm-size", fmt.Sprintf("%dg", max(1, o.ShmGb)),
		"--tmpfs", "/tmp:rw,nosuid,nodev,size=2g",
		"-v", authKeyFile + ":/etc/ssh/lmx_authorized_keys:ro",
		"-v", volName + ":/workspace:rw",
		"-w", "/workspace",
		"-p", fmt.Sprintf("%s%d:22", bindPrefix, o.SSHPort),
	}
	webURLs = map[string]string{}
	for _, p := range o.ExposedPorts {
		if p == 22 || p < 1024 || p > 60000 {
			continue
		}
		hostPort := 20000 + p
		if hostPort > 65000 {
			continue
		}
		dockerArgs = append(dockerArgs, "-p", fmt.Sprintf("%s%d:%d", bindPrefix, hostPort, p))
		pubHost := firstNonEmpty(o.PublicHost, "127.0.0.1")
		urlStr := fmt.Sprintf("http://%s:%d", pubHost, hostPort)
		if p == 8888 && jupyterToken != "" {
			urlStr += "/?token=" + jupyterToken
		}
		webURLs[strconv.Itoa(p)] = urlStr
	}
	if o.AcceleratorType == "cuda" {
		dockerArgs = append(dockerArgs, "--gpus", o.GPUs)
	} else if o.AcceleratorType == "tenstorrent" {
		dockerArgs = append(dockerArgs, "--device", "/dev/tenstorrent:/dev/tenstorrent")
	}
	dockerArgs = append(dockerArgs, o.DockerImage, "sh", "-c", bootCmd)

	var stdout, stderr bytes.Buffer
	cmd := exec.Command("docker", dockerArgs...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		_ = exec.Command("docker", "volume", "rm", "-f", volName).Run()
		_ = os.Remove(authKeyFile)
		return "", nil, fmt.Errorf("docker run failed: %v (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(stdout.String()), webURLs, nil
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

func prepullComputeImages(images []string) {
	for _, img := range images {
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
	if containerID != "" {
		_ = exec.Command("docker", "rm", "-f", containerID).Run()
	}
	if sessionID != "" {
		_ = exec.Command("docker", "volume", "rm", "-f", "lmx-ws-"+sessionID).Run()
		_ = os.Remove(filepath.Join(computeWorkspaceRoot, sessionID+".authorized_keys"))
	}
}

func handleComputeHost(args cliArgs) error {
	key := apiKey(args)
	if key == "" {
		return missingAPIKey("lmx compute host needs your LocalMaxxing API key.")
	}
	specs := detectLocalComputeSpecs()
	overrideCores, _ := strconv.Atoi(opt(args, "cpu-cores"))
	overrideRAM, _ := strconv.Atoi(opt(args, "ram-gb"))
	allocCores, allocRAM, allocShm := allocatablePodResources(specs, overrideCores, overrideRAM)
	title := firstNonEmpty(opt(args, "title"), fmt.Sprintf("%dx %s (%d GB)", specs.GPUCount, specs.GPUModel, specs.VRAMGb))
	price := 0.25
	if p := opt(args, "price"); p != "" {
		if v, err := strconv.ParseFloat(p, 64); err == nil && v >= 0 {
			price = v
		}
	}
	gpus := firstNonEmpty(opt(args, "gpus"), "all")
	directHost := opt(args, "direct-host")
	relayURL := firstNonEmpty(opt(args, "relay"), opt(args, "relay-url"))
	region := opt(args, "region")
	sshPort := 22022
	if sp := opt(args, "ssh-port"); sp != "" {
		if v, err := strconv.Atoi(sp); err == nil && v > 0 {
			sshPort = v
		}
	}

	machineID := opt(args, "machine-id")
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
			"isolationTier":   "docker",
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
		fmt.Printf("Registered compute machine %s (%s · $%.2f/hr)\n", machineID, title, price)
	} else {
		fmt.Printf("Resuming compute machine %s\n", machineID)
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	var activeSessionID string
	var activeContainerID string
	var activeTunnel *computetunnel.Client
	var activeDiskLimitBytes int64
	var leaseExpiresAt time.Time
	closeActiveTunnel := func() {
		if activeTunnel != nil {
			_ = activeTunnel.Close()
			activeTunnel = nil
		}
	}

	hbURL := apiURL(args) + "/api/compute/machines/" + url.PathEscape(machineID) + "/heartbeat"
	sendHeartbeat := func(body map[string]any) (map[string]any, error) {
		res, err := fetchJSON("POST", hbURL, key, body)
		if err != nil {
			return nil, err
		}
		return asObject(res), nil
	}

	// Clean up stale renter images older than 7 days on idle startup so host disk stays healthy.
	_ = exec.Command("docker", "image", "prune", "-f", "--filter", "until=168h").Run()
	if hasFlag(args, "prepull") || opt(args, "prepull-images") != "" {
		imgs := []string{"nvidia/cuda:12.4.1-base-ubuntu22.04"}
		if custom := opt(args, "prepull-images"); custom != "" {
			imgs = nil
			for _, part := range strings.Split(custom, ",") {
				if p := strings.TrimSpace(part); p != "" {
					imgs = append(imgs, p)
				}
			}
		}
		prepullComputeImages(imgs)
	}

	fmt.Printf("Hosting compute on %s (heartbeat 3s idle / 10s active; Ctrl+C to stop)...\n", apiURL(args))

	for {
		// Enforce local lease TTL if we lose server contact while hosting a container.
		if activeContainerID != "" && !leaseExpiresAt.IsZero() && time.Now().After(leaseExpiresAt) {
			fmt.Printf("[lease expired] stopping container %s\n", activeContainerID)
			closeActiveTunnel()
			stopComputeContainer(activeContainerID, activeSessionID)
			activeContainerID = ""
			activeSessionID = ""
			activeDiskLimitBytes = 0
		}
		// Enforce workspace disk quota watchdog.
		if activeContainerID != "" && activeDiskLimitBytes > 0 {
			used := containerWorkspaceBytes(activeContainerID)
			if used > activeDiskLimitBytes {
				fmt.Printf("[disk quota exceeded] %d > %d bytes; stopping session %s\n", used, activeDiskLimitBytes, activeSessionID)
				closeActiveTunnel()
				stopComputeContainer(activeContainerID, activeSessionID)
				_, _ = sendHeartbeat(map[string]any{
					"sessionUpdate": map[string]any{
						"sessionId":     activeSessionID,
						"status":        "FAILED",
						"failureReason": "disk_quota_exceeded",
					},
				})
				activeContainerID = ""
				activeSessionID = ""
				activeDiskLimitBytes = 0
				leaseExpiresAt = time.Time{}
			}
		}

		res, err := sendHeartbeat(map[string]any{"status": "ONLINE"})
		if err != nil {
			fmt.Fprintf(os.Stderr, "heartbeat error: %v\n", err)
		} else if action := asObject(res["action"]); action != nil {
			switch computeStringField(action, "type") {
			case "start":
				sid := computeStringField(action, "sessionId")
				img := computeStringField(action, "dockerImage")
				pub := computeStringField(action, "sshPublicKey")
				var exposed []int
				if rawPorts, ok := action["exposedPorts"].([]any); ok {
					for _, rp := range rawPorts {
						if n, ok := rp.(float64); ok && n > 0 {
							exposed = append(exposed, int(n))
						}
					}
				}
				diskReq := specs.DiskGb
				if d, ok := action["diskGb"].(float64); ok && d > 0 {
					diskReq = int(d)
				}
				if sid != "" && sid != activeSessionID {
					fmt.Printf("[start] provisioning session %s (%s · %dc/%dG RAM/%dG shm)...\n", sid, img, allocCores, allocRAM, allocShm)
					cid, webURLs, startErr := startComputeContainer(computeStartOpts{
						SessionID:       sid,
						DockerImage:     img,
						SSHPubKey:       pub,
						GPUs:            gpus,
						AcceleratorType: specs.AcceleratorType,
						SSHPort:         sshPort,
						ExposedPorts:    exposed,
						PublicHost:      directHost,
						BindLocalOnly:   relayURL != "",
						CPUCores:        allocCores,
						RAMGb:           allocRAM,
						ShmGb:           allocShm,
						DiskGb:          diskReq,
					})
					if startErr != nil {
						fmt.Fprintf(os.Stderr, "[start] failed: %v\n", startErr)
						_, _ = sendHeartbeat(map[string]any{
							"sessionUpdate": map[string]any{
								"sessionId":     sid,
								"status":        "FAILED",
								"failureReason": startErr.Error(),
							},
						})
					} else {
						hostAddr := firstNonEmpty(directHost, "127.0.0.1")
						pubSSHPort := sshPort
						if relayURL != "" {
							localTargets := map[int]string{
								22: fmt.Sprintf("127.0.0.1:%d", sshPort),
							}
							for _, p := range exposed {
								if p == 22 || p < 1024 || p > 60000 || 20000+p > 65000 {
									continue
								}
								localTargets[p] = fmt.Sprintf("127.0.0.1:%d", 20000+p)
							}
							dialCtx, dialCancel := context.WithTimeout(context.Background(), 15*time.Second)
							tun, tunErr := computetunnel.Dial(dialCtx, computetunnel.DialOptions{
								RelayURL:     relayURL,
								BearerToken:  key,
								MachineID:    machineID,
								SessionID:    sid,
								LocalTargets: localTargets,
							})
							dialCancel()
							if tunErr != nil {
								fmt.Fprintf(os.Stderr, "[tunnel] failed: %v\n", tunErr)
								stopComputeContainer(cid, sid)
								_, _ = sendHeartbeat(map[string]any{
									"sessionUpdate": map[string]any{
										"sessionId":     sid,
										"status":        "FAILED",
										"failureReason": "relay_tunnel_failed: " + tunErr.Error(),
									},
								})
								continue
							}
							activeTunnel = tun
							hostAddr = tun.PublicHost
							if p22, ok := tun.Ports[22]; ok {
								pubSSHPort = p22
							}
							for k, origURL := range webURLs {
								if cp, err := strconv.Atoi(k); err == nil {
									if pubP, ok := tun.Ports[cp]; ok {
										if u, uErr := url.Parse(origURL); uErr == nil {
											u.Host = fmt.Sprintf("%s:%d", tun.PublicHost, pubP)
											webURLs[k] = u.String()
										}
									}
								}
							}
							fmt.Printf("[tunnel] NAT reverse tunnel active via %s (ports: %v)\n", tun.PublicHost, tun.Ports)
						}
						activeSessionID = sid
						activeContainerID = cid
						activeDiskLimitBytes = int64(diskReq) * 1024 * 1024 * 1024
						leaseExpiresAt = time.Now().Add(5 * time.Minute)
						fmt.Printf("[running] session %s -> container %s (ssh -p %d root@%s)\n", sid, cid[:min(12, len(cid))], pubSSHPort, hostAddr)
						update := map[string]any{
							"sessionId":   sid,
							"status":      "RUNNING",
							"containerId": cid,
							"sshHost":     hostAddr,
							"sshPort":     pubSSHPort,
						}
						if len(webURLs) > 0 {
							update["webUrls"] = webURLs
						}
						_, _ = sendHeartbeat(map[string]any{"sessionUpdate": update})
					}
				}
			case "stop":
				sid := computeStringField(action, "sessionId")
				cid := firstNonEmpty(computeStringField(action, "containerId"), activeContainerID)
				fmt.Printf("[stop] tearing down session %s (%s)...\n", sid, cid)
				closeActiveTunnel()
				stopComputeContainer(cid, sid)
				activeContainerID = ""
				activeSessionID = ""
				leaseExpiresAt = time.Time{}
				_, _ = sendHeartbeat(map[string]any{
					"sessionUpdate": map[string]any{
						"sessionId": sid,
						"status":    "STOPPED",
					},
				})
			case "keepalive":
				if exp := computeStringField(action, "leaseExpiresAt"); exp != "" {
					if t, err := time.Parse(time.RFC3339, exp); err == nil {
						leaseExpiresAt = t
					}
				}
			}
		}

		pollInterval := 3 * time.Second
		if activeContainerID != "" {
			pollInterval = 10 * time.Second
		}
		select {
		case <-sigCh:
			fmt.Println("\nShutting down compute host...")
			closeActiveTunnel()
			if activeContainerID != "" {
				stopComputeContainer(activeContainerID, activeSessionID)
				_, _ = sendHeartbeat(map[string]any{
					"status": "OFFLINE",
					"sessionUpdate": map[string]any{
						"sessionId": activeSessionID,
						"status":    "STOPPED",
					},
				})
			} else {
				_, _ = sendHeartbeat(map[string]any{"status": "OFFLINE"})
			}
			return nil
		case <-time.After(pollInterval):
		}
	}
}
