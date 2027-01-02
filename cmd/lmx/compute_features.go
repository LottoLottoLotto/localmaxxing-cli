package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

const computeWebTermPort = 7681

// findMkfsExt4 locates mkfs.ext4 even when /usr/sbin or /sbin is omitted from non-root PATH.
func findMkfsExt4() string {
	if p, err := exec.LookPath("mkfs.ext4"); err == nil {
		return p
	}
	for _, candidate := range []string{"/usr/sbin/mkfs.ext4", "/sbin/mkfs.ext4"} {
		if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
			return candidate
		}
	}
	return ""
}

func trustedLoopHelperImage() string {
	// Must contain util-linux `losetup` supporting `-f --show` (do NOT include alpine/busybox losetup, which lacks `--show`).
	trusted := []string{
		"ubuntu:24.04",
		"ubuntu:22.04",
		"debian:bookworm-slim",
		"ghcr.io/lottolottolotto/localmaxxing-compute:pytorch-2.14.1-r2",
		"ghcr.io/lottolottolotto/localmaxxing-compute:tenstorrent-metal-r1",
	}
	for _, img := range trusted {
		if exec.Command("docker", "image", "inspect", img).Run() == nil {
			return img
		}
	}
	if exec.Command("docker", "pull", "-q", "debian:bookworm-slim").Run() == nil {
		return "debian:bookworm-slim"
	}
	return ""
}

func detachLoopDevice(loopDev string) {
	loopDev = strings.TrimSpace(loopDev)
	if !strings.HasPrefix(loopDev, "/dev/loop") {
		return
	}
	if os.Geteuid() == 0 {
		if exec.Command("losetup", "-d", loopDev).Run() == nil {
			return
		}
	}
	// Security: NEVER pass a renter's untrusted dockerImage to --privileged losetup!
	if img := trustedLoopHelperImage(); img != "" {
		_ = exec.Command("docker", "run", "--rm", "--privileged", "--network", "none", "-v", "/dev:/dev", "--entrypoint", "losetup", img, "-d", loopDev).Run()
	}
}

var allowUncappedLinuxDiskFallback bool

// createWorkspaceVolume creates `lmx-ws-<sessionID>` backed by a fixed-size sparse loopback ext4 filesystem
// on Linux (kernel-enforcing exact ENOSPC disk quotas without polling lag). On Linux when diskGb > 0, it fails
// closed rather than silently falling back to an uncapped volume unless `--allow-uncapped-disk` or
// `LMX_ALLOW_UNCAPPED_DISK=1` is explicitly set (non-Linux platforms like macOS fall back cleanly).
func createWorkspaceVolume(sessionID, dockerImage string, diskGb int) error {
	volName := "lmx-ws-" + sessionID
	_ = os.MkdirAll(computeDiskImageRoot, 0o700)

	if runtime.GOOS == "linux" && diskGb > 0 {
		var failReason string
		mkfs := findMkfsExt4()
		if mkfs == "" {
			failReason = "mkfs.ext4 not found (install e2fsprogs)"
		} else {
			absRoot, err := filepath.Abs(computeDiskImageRoot)
			if err != nil {
				failReason = fmt.Sprintf("resolve disk root: %v", err)
			} else {
				imgPath := filepath.Join(absRoot, sessionID+".ext4")
				loopMeta := filepath.Join(absRoot, sessionID+".loop")
				_ = os.Remove(imgPath)
				_ = os.Remove(loopMeta)
				f, createErr := os.OpenFile(imgPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
				if createErr != nil {
					failReason = fmt.Sprintf("create sparse image: %v", createErr)
				} else {
					sizeBytes := int64(diskGb) << 30
					truncErr := f.Truncate(sizeBytes)
					_ = f.Close()
					if truncErr != nil {
						failReason = fmt.Sprintf("truncate %d GiB image: %v", diskGb, truncErr)
					} else if mkErr := exec.Command(mkfs, "-q", "-F", "-m", "0", imgPath).Run(); mkErr != nil {
						failReason = fmt.Sprintf("mkfs.ext4 failed: %v", mkErr)
					} else {
						var loopDev string
						if os.Geteuid() == 0 {
							if out, lErr := exec.Command("losetup", "-f", "--show", imgPath).Output(); lErr == nil {
								loopDev = strings.TrimSpace(string(out))
							}
						}
						if loopDev == "" {
							// Security: NEVER execute a renter-supplied dockerImage with --privileged!
							helper := trustedLoopHelperImage()
							if helper == "" {
								failReason = "no trusted local helper image available for losetup"
							} else {
								out, lErr := exec.Command(
									"docker", "run", "--rm", "--privileged", "--network", "none",
									"-v", "/dev:/dev",
									"-v", absRoot+":"+absRoot+":rw",
									"--entrypoint", "losetup", helper, "-f", "--show", imgPath,
								).CombinedOutput()
								if lErr == nil {
									loopDev = strings.TrimSpace(string(out))
								} else {
									failReason = fmt.Sprintf("losetup attach failed: %v (%s)", lErr, strings.TrimSpace(string(out)))
								}
							}
						}
						if strings.HasPrefix(loopDev, "/dev/loop") {
							_ = os.WriteFile(loopMeta, []byte(loopDev+"\n"), 0o600)
							if out, vErr := exec.Command(
								"docker", "volume", "create",
								"--driver", "local",
								"--opt", "type=ext4",
								"--opt", "device="+loopDev,
								volName,
							).CombinedOutput(); vErr == nil {
								_ = out
								return nil
							} else {
								failReason = fmt.Sprintf("docker volume create ext4 on %s failed: %v (%s)", loopDev, vErr, strings.TrimSpace(string(out)))
							}
							detachLoopDevice(loopDev)
							_ = os.Remove(loopMeta)
						}
					}
					_ = os.Remove(imgPath)
				}
			}
		}
		if !allowUncappedLinuxDiskFallback && os.Getenv("LMX_ALLOW_UNCAPPED_DISK") != "1" {
			return fmt.Errorf("kernel-enforced ext4 loopback disk quota failed (%s); refusing to launch uncapped pod (pass --allow-uncapped-disk to override)", failReason)
		}
		fmt.Fprintf(os.Stderr, "[warn] loopback ext4 disk quota unavailable for session %s (%s); falling back to standard Docker volume\n", sessionID, failReason)
	}

	var stderr bytes.Buffer
	cmd := exec.Command("docker", "volume", "create", volName)
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("create workspace volume: %v (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

// removeWorkspaceVolume removes the Docker volume and detaches/unlinks any backing loopback ext4 image.
func removeWorkspaceVolume(sessionID string) {
	if sessionID == "" {
		return
	}
	volName := "lmx-ws-" + sessionID
	absRoot, err := filepath.Abs(computeDiskImageRoot)
	if err != nil {
		absRoot = computeDiskImageRoot
	}
	loopMeta := filepath.Join(absRoot, sessionID+".loop")
	imgPath := filepath.Join(absRoot, sessionID+".ext4")

	var loopDev string
	if raw, rErr := os.ReadFile(loopMeta); rErr == nil {
		parts := strings.Split(strings.TrimSpace(string(raw)), "\n")
		if len(parts) >= 1 {
			loopDev = strings.TrimSpace(parts[0])
		}
	}
	if loopDev == "" {
		if out, iErr := exec.Command("docker", "volume", "inspect", "--format", "{{index .Options \"device\"}}", volName).Output(); iErr == nil {
			cand := strings.TrimSpace(string(out))
			if strings.HasPrefix(cand, "/dev/loop") {
				loopDev = cand
			}
		}
	}

	_ = exec.Command("docker", "volume", "rm", "-f", volName).Run()
	if loopDev != "" {
		detachLoopDevice(loopDev)
	}
	_ = os.Remove(loopMeta)
	_ = os.Remove(imgPath)
}

// discoverHostHFCache inspects an EXPLICITLY opted-in `--hf-cache <dir>` directory and returns
// ONLY validated `models--Org--Repo` subdirectory paths (plus up to 32 `Org/Repo` IDs).
// Security: NEVER auto-defaults to the host user's personal `$HOME/.cache/huggingface/hub` or `$HF_HOME/hub`,
// and NEVER mounts the parent directory (so `datasets--*`, `token`, `stored_tokens`, `.locks`, or symlinks
// escaping the cache root can never leak into a renter container).
func discoverHostHFCache(explicitDir string, disabled bool) ([]string, []string) {
	hubDir := strings.TrimSpace(explicitDir)
	if disabled || hubDir == "" {
		return nil, nil
	}
	absHub, err := filepath.Abs(hubDir)
	if err != nil {
		return nil, nil
	}
	if resolved, rErr := filepath.EvalSymlinks(absHub); rErr == nil {
		absHub = resolved
	}
	home, _ := os.UserHomeDir()
	// Refuse dangerous broad directories or the host user's personal ~/.cache/huggingface root where HF tokens live.
	if absHub == "/" || absHub == "/etc" || absHub == "/root" || absHub == "/home" || (home != "" && (absHub == home || absHub == filepath.Join(home, ".ssh") || absHub == filepath.Join(home, ".config"))) {
		return nil, nil
	}
	entries, err := os.ReadDir(absHub)
	if err != nil {
		return nil, nil
	}
	type pair struct {
		id  string
		dir string
	}
	var found []pair
	for _, e := range entries {
		if !e.IsDir() || e.Type()&os.ModeSymlink != 0 || !strings.HasPrefix(e.Name(), "models--") {
			continue
		}
		repoPath := filepath.Join(absHub, e.Name())
		realRepo, rErr := filepath.EvalSymlinks(repoPath)
		if rErr != nil || !strings.HasPrefix(realRepo, absHub+string(os.PathSeparator)) {
			continue
		}
		snaps, sErr := os.ReadDir(filepath.Join(realRepo, "snapshots"))
		blobs, bErr := os.ReadDir(filepath.Join(realRepo, "blobs"))
		if sErr != nil || bErr != nil || len(snaps) == 0 || len(blobs) == 0 {
			continue
		}
		// models--Org--Repo -> Org/Repo
		rest := strings.TrimPrefix(e.Name(), "models--")
		org, repo, ok := strings.Cut(rest, "--")
		if !ok || org == "" || repo == "" {
			continue
		}
		modelID := org + "/" + strings.ReplaceAll(repo, "--", "/")
		found = append(found, pair{id: modelID, dir: realRepo})
	}
	slices.SortFunc(found, func(a, b pair) int {
		return strings.Compare(a.id, b.id)
	})
	if len(found) > 32 {
		found = found[:32]
	}
	if len(found) == 0 {
		return nil, nil
	}
	dirs := make([]string, len(found))
	models := make([]string, len(found))
	for i, p := range found {
		dirs[i] = p.dir
		models[i] = p.id
	}
	return dirs, models
}

// hfCacheBootSnippet links read-only host-cached Hugging Face models (/opt/lmx_hf_hub) into
// /root/.cache/huggingface/hub while keeping /root/.cache/huggingface/hub writable for new downloads.
func hfCacheBootSnippet() string {
	return "if [ -d /opt/lmx_hf_hub ]; then mkdir -p /root/.cache/huggingface/hub; " +
		"for d in /opt/lmx_hf_hub/models--*; do [ -d \"$d\" ] || continue; b=$(basename \"$d\"); " +
		"[ -e \"/root/.cache/huggingface/hub/$b\" ] || ln -s \"$d\" \"/root/.cache/huggingface/hub/$b\"; done; fi && "
}

const podWebTerminalPy = `#!/usr/bin/env python3
import base64, fcntl, hashlib, hmac, http.server, json, os, pty, select, signal, socket, socketserver, struct, termios, threading, urllib.parse

TOKEN_FILE = "/etc/lmx_webterm.tok"
TOKEN = open(TOKEN_FILE, "r").read().strip() if os.path.exists(TOKEN_FILE) else ""
PORT = 7681
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>LocalMaxxing Pod Terminal</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@xterm/xterm@5.5.0/css/xterm.min.css">
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; background: #0b0e14; overflow: hidden; font-family: system-ui, sans-serif; }
  #bar { height: 28px; background: #131822; border-bottom: 1px solid #232b3a; color: #9aa5b4; font-size: 12px; display: flex; align-items: center; justify-content: space-between; padding: 0 12px; box-sizing: border-box; }
  #status { color: #2dd4bf; font-weight: 600; }
  #term { width: 100%; height: calc(100% - 28px); padding: 4px; box-sizing: border-box; }
</style>
</head>
<body>
<div id="bar"><span>LocalMaxxing Compute · /workspace</span><span id="status">Connecting…</span></div>
<div id="term"></div>
<script src="https://cdn.jsdelivr.net/npm/@xterm/xterm@5.5.0/lib/xterm.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@xterm/addon-fit@0.10.0/lib/addon-fit.min.js"></script>
<script>
  const term = new Terminal({ cursorBlink: true, fontSize: 13.5, fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace', theme: { background: '#0b0e14', foreground: '#e6edf3' } });
  const fit = new FitAddon.FitAddon();
  term.loadAddon(fit);
  term.open(document.getElementById('term'));
  fit.fit();
  const params = new URLSearchParams(location.search);
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  const ws = new WebSocket(proto + location.host + '/ws?token=' + encodeURIComponent(params.get('token') || ''));
  ws.binaryType = 'arraybuffer';
  const st = document.getElementById('status');
  function sendResize() {
    fit.fit();
    if (ws.readyState === 1) ws.send(JSON.stringify({ type: 'resize', cols: term.cols, rows: term.rows }));
  }
  ws.onopen = () => { st.textContent = 'Connected'; st.style.color = '#2dd4bf'; sendResize(); term.focus(); };
  ws.onmessage = (ev) => { term.write(typeof ev.data === 'string' ? ev.data : new Uint8Array(ev.data)); };
  ws.onclose = () => { st.textContent = 'Disconnected'; st.style.color = '#f87171'; term.write('\\r\\n[session disconnected]\\r\\n'); };
  term.onData((d) => { if (ws.readyState === 1) ws.send(new TextEncoder().encode(d)); });
  window.addEventListener('resize', sendResize);
</script>
</body>
</html>"""

def ws_send(sock, payload, opcode=0x02):
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
        opcode = 0x01
    n = len(payload)
    hdr = bytearray([0x80 | opcode])
    if n < 126:
        hdr.append(n)
    elif n < 65536:
        hdr.append(126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(127)
        hdr.extend(struct.pack("!Q", n))
    sock.sendall(hdr + payload)

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def ws_recv(sock):
    b = recv_exact(sock, 2)
    if not b:
        return None, None
    opcode = b[0] & 0x0F
    masked = (b[1] & 0x80) != 0
    length = b[1] & 0x7F
    if length == 126:
        ext = recv_exact(sock, 2)
        if not ext: return None, None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = recv_exact(sock, 8)
        if not ext: return None, None
        length = struct.unpack("!Q", ext)[0]
    if length > 1048576:
        return 0x08, b""
    mask = recv_exact(sock, 4) if masked else b""
    data = recv_exact(sock, length)
    if data is None:
        return None, None
    if masked:
        data = bytes(data[i] ^ mask[i & 3] for i in range(length))
    return opcode, data

class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        tok = urllib.parse.parse_qs(u.query).get("token", [""])[0]
        if not TOKEN or not hmac.compare_digest(tok, TOKEN):
            self.send_response(403)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"forbidden")
            return
        if u.path != "/ws":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if not key:
            self.send_response(400); self.end_headers(); return
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.close_connection = True
        run_pty(self.connection)

def run_pty(sock):
    pid, master_fd = pty.fork()
    if pid == 0:
        try:
            os.chdir("/workspace")
        except Exception:
            pass
        os.environ.setdefault("TERM", "xterm-256color")
        os.execvp("/bin/bash", ["/bin/bash", "-l"])
    done = threading.Event()
    def reader():
        try:
            while not done.is_set():
                r, _, _ = select.select([master_fd], [], [], 25.0)
                if not r:
                    ws_send(sock, b"", opcode=0x09)
                    continue
                out = os.read(master_fd, 16384)
                if not out:
                    break
                ws_send(sock, out, opcode=0x02)
        except Exception:
            pass
        finally:
            done.set()
            try: sock.shutdown(socket.SHUT_RDWR)
            except Exception: pass
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        while not done.is_set():
            opcode, data = ws_recv(sock)
            if opcode is None or opcode == 0x08:
                break
            if opcode == 0x09:
                ws_send(sock, data, opcode=0x0A)
            elif opcode == 0x01:
                try:
                    msg = json.loads(data.decode("utf-8"))
                    if msg.get("type") == "resize":
                        rows = max(5, min(300, int(msg.get("rows", 24))))
                        cols = max(10, min(500, int(msg.get("cols", 80))))
                        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                except Exception:
                    os.write(master_fd, data)
            elif opcode == 0x02 and data:
                os.write(master_fd, data)
    except Exception:
        pass
    finally:
        done.set()
        try: os.close(master_fd)
        except Exception: pass
        try: os.kill(pid, signal.SIGHUP)
        except Exception: pass
        try: os.waitpid(pid, 0)
        except Exception: pass

if __name__ == "__main__":
    Server(("0.0.0.0", PORT), Handler).serve_forever()
`

func writePodWebTerminal(sessionID string) (scriptPath, tokenPath, token string, err error) {
	_ = os.MkdirAll(computeWorkspaceRoot, 0o700)
	token = randomHex16() + randomHex16()
	scriptPath = filepath.Join(computeWorkspaceRoot, sessionID+".webterm.py")
	tokenPath = filepath.Join(computeWorkspaceRoot, sessionID+".webterm.tok")
	if err := os.WriteFile(scriptPath, []byte(podWebTerminalPy), 0o644); err != nil {
		return "", "", "", err
	}
	if err := os.WriteFile(tokenPath, []byte(token+"\n"), 0o600); err != nil {
		_ = os.Remove(scriptPath)
		return "", "", "", err
	}
	return scriptPath, tokenPath, token, nil
}
