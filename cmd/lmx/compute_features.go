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

func loopHelperImage(preferred string) string {
	if preferred != "" && exec.Command("docker", "image", "inspect", preferred).Run() == nil {
		return preferred
	}
	for _, img := range []string{"ubuntu:24.04", "ubuntu:22.04", "debian:bookworm-slim"} {
		if exec.Command("docker", "image", "inspect", img).Run() == nil {
			return img
		}
	}
	return preferred
}

func detachLoopDevice(loopDev, helperImg string) {
	loopDev = strings.TrimSpace(loopDev)
	if !strings.HasPrefix(loopDev, "/dev/loop") {
		return
	}
	if os.Geteuid() == 0 {
		if exec.Command("losetup", "-d", loopDev).Run() == nil {
			return
		}
	}
	if img := loopHelperImage(helperImg); img != "" {
		// Bind-mount host /dev so dynamically allocated /dev/loopN nodes (> initial /dev snapshot) are visible.
		_ = exec.Command("docker", "run", "--rm", "--privileged", "--network", "none", "-v", "/dev:/dev", "--entrypoint", "losetup", img, "-d", loopDev).Run()
	}
}

// createWorkspaceVolume creates `lmx-ws-<sessionID>` backed by a fixed-size sparse loopback ext4 filesystem
// on Linux (kernel-enforcing exact ENOSPC disk quotas without polling lag), falling back cleanly to a
// standard Docker named volume when loopback mounting is unavailable (e.g. macOS / nested containers).
func createWorkspaceVolume(sessionID, dockerImage string, diskGb int) error {
	volName := "lmx-ws-" + sessionID
	_ = os.MkdirAll(computeDiskImageRoot, 0o700)

	if runtime.GOOS == "linux" && diskGb > 0 {
		if mkfs := findMkfsExt4(); mkfs != "" {
			absRoot, err := filepath.Abs(computeDiskImageRoot)
			if err == nil {
				imgPath := filepath.Join(absRoot, sessionID+".ext4")
				loopMeta := filepath.Join(absRoot, sessionID+".loop")
				_ = os.Remove(imgPath)
				_ = os.Remove(loopMeta)
				f, createErr := os.OpenFile(imgPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
				if createErr == nil {
					sizeBytes := int64(diskGb) << 30
					truncErr := f.Truncate(sizeBytes)
					_ = f.Close()
					if truncErr == nil && exec.Command(mkfs, "-q", "-F", "-m", "0", imgPath).Run() == nil {
						var loopDev string
						if os.Geteuid() == 0 {
							if out, lErr := exec.Command("losetup", "-f", "--show", imgPath).Output(); lErr == nil {
								loopDev = strings.TrimSpace(string(out))
							}
						}
						if loopDev == "" {
							helper := loopHelperImage(dockerImage)
							if helper != "" {
								// Bind-mount host /dev (-v /dev:/dev) so when LOOP_CTL_GET_FREE allocates a new
								// /dev/loopN on host devtmpfs (e.g. /dev/loop16 when snapd holds loop0..14),
								// losetup inside the container can immediately open /dev/loopN without ENOENT!
								out, lErr := exec.Command(
									"docker", "run", "--rm", "--privileged", "--network", "none",
									"-v", "/dev:/dev",
									"-v", absRoot+":"+absRoot+":rw",
									"--entrypoint", "losetup", helper, "-f", "--show", imgPath,
								).Output()
								if lErr == nil {
									loopDev = strings.TrimSpace(string(out))
								}
							}
						}
						if strings.HasPrefix(loopDev, "/dev/loop") {
							_ = os.WriteFile(loopMeta, []byte(loopDev+"\n"+dockerImage+"\n"), 0o600)
							if out, vErr := exec.Command(
								"docker", "volume", "create",
								"--driver", "local",
								"--opt", "type=ext4",
								"--opt", "device="+loopDev,
								volName,
							).CombinedOutput(); vErr == nil {
								_ = out
								return nil
							}
							detachLoopDevice(loopDev, dockerImage)
							_ = os.Remove(loopMeta)
						}
					}
					_ = os.Remove(imgPath)
				}
			}
		}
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

	var loopDev, helperImg string
	if raw, rErr := os.ReadFile(loopMeta); rErr == nil {
		parts := strings.Split(strings.TrimSpace(string(raw)), "\n")
		if len(parts) >= 1 {
			loopDev = strings.TrimSpace(parts[0])
		}
		if len(parts) >= 2 {
			helperImg = strings.TrimSpace(parts[1])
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
		detachLoopDevice(loopDev, helperImg)
	}
	_ = os.Remove(loopMeta)
	_ = os.Remove(imgPath)
}

// discoverHostHFCache inspects the host's Hugging Face Hub cache (or --hf-cache override) and returns
// the host hub directory plus up to 32 valid cached `org/repo` model IDs for read-only pod mounting.
func discoverHostHFCache(overrideDir string, disabled bool) (string, []string) {
	if disabled {
		return "", nil
	}
	hubDir := strings.TrimSpace(overrideDir)
	if hubDir == "" {
		if hfHome := strings.TrimSpace(os.Getenv("HF_HOME")); hfHome != "" {
			hubDir = filepath.Join(hfHome, "hub")
		} else if home, err := os.UserHomeDir(); err == nil && home != "" {
			hubDir = filepath.Join(home, ".cache", "huggingface", "hub")
		}
	}
	if hubDir == "" {
		return "", nil
	}
	absHub, err := filepath.Abs(hubDir)
	if err != nil {
		return "", nil
	}
	entries, err := os.ReadDir(absHub)
	if err != nil {
		return "", nil
	}
	var models []string
	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), "models--") {
			continue
		}
		repoPath := filepath.Join(absHub, e.Name())
		snaps, sErr := os.ReadDir(filepath.Join(repoPath, "snapshots"))
		blobs, bErr := os.ReadDir(filepath.Join(repoPath, "blobs"))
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
		models = append(models, modelID)
	}
	slices.Sort(models)
	if len(models) > 32 {
		models = models[:32]
	}
	if len(models) == 0 {
		return "", nil
	}
	return absHub, models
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
