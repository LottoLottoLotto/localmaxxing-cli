package computetunnel

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestComputeTunnelTCPAndHTTPForwarding(t *testing.T) {
	// 1. Start two local "container" services behind NAT:
	//    - a raw TCP echo server (simulating SSH on container port 22)
	//    - an HTTP server (simulating JupyterLab on container port 8888)
	echoLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer echoLn.Close()
	go func() {
		for {
			c, err := echoLn.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer conn.Close()
				_, _ = io.Copy(conn, conn)
			}(c)
		}
	}()

	httpBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Pod", "ok")
		_, _ = io.WriteString(w, "jupyter-live:"+r.URL.Path)
	}))
	defer httpBackend.Close()
	httpAddr := strings.TrimPrefix(httpBackend.URL, "http://")

	// 2. Start the Compute NAT reverse-tunnel relay server (with wildcard HTTPS proxy domain).
	srv, err := NewServer(ServerConfig{
		PublicHost:   "127.0.0.1",
		ProxyDomain:  "proxy.localmaxxing.com",
		BindHost:     "127.0.0.1",
		PortMin:      39100,
		PortMax:      39120,
		TunnelSecret: "test-secret-token",
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	relayHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, _, ok := srv.MatchProxyHost(r.Host); ok {
			srv.ServeProxyHTTP(w, r)
			return
		}
		srv.ServeHTTP(w, r)
	}))
	defer relayHTTP.Close()
	wsURL := "ws" + strings.TrimPrefix(relayHTTP.URL, "http")

	// 3. Unauthorized host is rejected.
	if _, err := Dial(context.Background(), DialOptions{
		RelayURL:     wsURL,
		BearerToken:  "wrong-token",
		MachineID:    "cm_1",
		SessionID:    "cs_1",
		LocalTargets: map[int]string{22: echoLn.Addr().String()},
	}); err == nil {
		t.Fatal("expected unauthorized error")
	}

	// 4. Authorized host opens reverse tunnel for ports 22 and 8888.
	client, err := Dial(context.Background(), DialOptions{
		RelayURL:    wsURL,
		BearerToken: "test-secret-token",
		MachineID:   "cm_1",
		SessionID:   "cs_1",
		LocalTargets: map[int]string{
			22:   echoLn.Addr().String(),
			8888: httpAddr,
		},
	})
	if err != nil {
		t.Fatalf("Dial failed: %v", err)
	}
	if client.PublicHost != "127.0.0.1" {
		t.Fatalf("unexpected publicHost: %q", client.PublicHost)
	}
	pubSSH := client.Ports[22]
	pubHTTP := client.Ports[8888]
	if pubSSH < 39100 || pubHTTP < 39100 || pubSSH == pubHTTP {
		t.Fatalf("unexpected allocated ports: %+v", client.Ports)
	}

	// 5. Renter connects to the relay's public SSH port (raw bidirectional TCP).
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", pubSSH), 3*time.Second)
	if err != nil {
		t.Fatalf("dial public SSH port: %v", err)
	}
	msg := "SSH-2.0-OpenSSH_10.2p1\r\n"
	if _, err := conn.Write([]byte(msg)); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, len(msg))
	if _, err := io.ReadFull(conn, buf); err != nil {
		t.Fatalf("read echoed bytes: %v", err)
	}
	if string(buf) != msg {
		t.Fatalf("got %q want %q", string(buf), msg)
	}
	_ = conn.Close()

	// 6. Renter hits the relay's public HTTP port (JupyterLab).
	resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/api/kernels", pubHTTP))
	if err != nil {
		t.Fatalf("GET public HTTP port: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != 200 || string(body) != "jupyter-live:/api/kernels" {
		t.Fatalf("unexpected HTTP response: %d %q", resp.StatusCode, string(body))
	}

	// 6b. Renter hits wildcard subdomain proxy (https://cs_1-8888.proxy.localmaxxing.com/api/kernels).
	if client.ProxyDomain != "proxy.localmaxxing.com" {
		t.Fatalf("expected ProxyDomain proxy.localmaxxing.com, got %q", client.ProxyDomain)
	}
	proxyReq, _ := http.NewRequest("GET", relayHTTP.URL+"/api/kernels?token=abc", nil)
	proxyReq.Host = "cs_1-8888.proxy.localmaxxing.com"
	proxyResp, err := http.DefaultClient.Do(proxyReq)
	if err != nil {
		t.Fatalf("wildcard proxy request failed: %v", err)
	}
	proxyBody, _ := io.ReadAll(proxyResp.Body)
	_ = proxyResp.Body.Close()
	if proxyResp.StatusCode != 200 || string(proxyBody) != "jupyter-live:/api/kernels" {
		t.Fatalf("unexpected wildcard proxy response: %d %q", proxyResp.StatusCode, string(proxyBody))
	}

	// 7. Close tunnel and verify relay releases ports & drops ActiveCount to 0.
	if err := client.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && srv.ActiveCount() > 0 {
		time.Sleep(20 * time.Millisecond)
	}
	if srv.ActiveCount() != 0 {
		t.Fatalf("expected 0 active tunnels after close, got %d", srv.ActiveCount())
	}
}

func TestComputeTunnelAuthEndpointAndProxyTokenProtection(t *testing.T) {
	httpBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "comfyui-ok")
	}))
	defer httpBackend.Close()
	httpAddr := strings.TrimPrefix(httpBackend.URL, "http://")

	// Mock control plane /api/compute/tunnel-auth verifying owner token + (machineId, sessionId) pair.
	controlPlane := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/compute/tunnel-auth" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer bhk_valid_owner" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		b, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(b), `"machineId":"cm_owner"`) || !strings.Contains(string(b), `"sessionId":"cs_tok"`) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer controlPlane.Close()

	srv, err := NewServer(ServerConfig{
		PublicHost:  "127.0.0.1",
		ProxyDomain: "proxy.localmaxxing.com",
		BindHost:    "127.0.0.1",
		PortMin:     39130,
		PortMax:     39150,
		SiteURL:     controlPlane.URL,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	relayHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, _, ok := srv.MatchProxyHost(r.Host); ok {
			srv.ServeProxyHTTP(w, r)
			return
		}
		srv.ServeHTTP(w, r)
	}))
	defer relayHTTP.Close()
	wsURL := "ws" + strings.TrimPrefix(relayHTTP.URL, "http")

	// Attacker passing random bearer token or wrong machineId is rejected by /api/compute/tunnel-auth.
	if _, err := Dial(context.Background(), DialOptions{
		RelayURL:     wsURL,
		BearerToken:  "bhk_valid_owner",
		MachineID:    "cm_wrong",
		SessionID:    "cs_tok",
		LocalTargets: map[int]string{8188: httpAddr},
	}); err == nil {
		t.Fatal("expected control plane to reject mismatched machineId")
	}

	// Legitimate owner dials with unguessable ProxyToken.
	client, err := Dial(context.Background(), DialOptions{
		RelayURL:     wsURL,
		BearerToken:  "bhk_valid_owner",
		MachineID:    "cm_owner",
		SessionID:    "cs_tok",
		ProxyToken:   "a1b2c3d4e5f6",
		LocalTargets: map[int]string{8188: httpAddr},
	})
	if err != nil {
		t.Fatalf("Dial with control plane auth failed: %v", err)
	}
	defer client.Close()

	// Bare sessionId subdomain without proxyToken is rejected with 403 Forbidden.
	bareReq, _ := http.NewRequest("GET", relayHTTP.URL+"/", nil)
	bareReq.Host = "cs_tok-8188.proxy.localmaxxing.com"
	bareResp, err := http.DefaultClient.Do(bareReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = bareResp.Body.Close()
	if bareResp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 without proxy token, got %d", bareResp.StatusCode)
	}

	// Full token-protected subdomain succeeds.
	tokReq, _ := http.NewRequest("GET", relayHTTP.URL+"/", nil)
	tokReq.Host = "cs_tok-a1b2c3d4e5f6-8188.proxy.localmaxxing.com"
	tokResp, err := http.DefaultClient.Do(tokReq)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(tokResp.Body)
	_ = tokResp.Body.Close()
	if tokResp.StatusCode != http.StatusOK || string(body) != "comfyui-ok" {
		t.Fatalf("expected 200 comfyui-ok, got %d %q", tokResp.StatusCode, string(body))
	}
}

func TestComputeTunnelPerIPLimitAndStoppedSessionEviction(t *testing.T) {
	echoLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer echoLn.Close()

	var mu sync.Mutex
	sessionActive := true
	controlPlane := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		mu.Lock()
		active := sessionActive
		mu.Unlock()
		if !active {
			http.Error(w, "session stopped", http.StatusConflict)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer controlPlane.Close()

	srv, err := NewServer(ServerConfig{
		PublicHost:      "127.0.0.1",
		BindHost:        "127.0.0.1",
		PortMin:         39160,
		PortMax:         39170,
		MaxTunnelsPerIP: 1,
		ReauthInterval:  40 * time.Millisecond,
		SiteURL:         controlPlane.URL,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	relayHTTP := httptest.NewServer(srv)
	defer relayHTTP.Close()
	wsURL := "ws" + strings.TrimPrefix(relayHTTP.URL, "http")

	c1, err := Dial(context.Background(), DialOptions{
		RelayURL:     wsURL,
		BearerToken:  "bhk_owner",
		MachineID:    "cm_1",
		SessionID:    "cs_1",
		LocalTargets: map[int]string{22: echoLn.Addr().String()},
	})
	if err != nil {
		t.Fatalf("first tunnel dial failed: %v", err)
	}
	defer c1.Close()

	// Second concurrent tunnel from same IP exceeds MaxTunnelsPerIP=1 (HTTP 429).
	if _, err := Dial(context.Background(), DialOptions{
		RelayURL:     wsURL,
		BearerToken:  "bhk_owner",
		MachineID:    "cm_1",
		SessionID:    "cs_2",
		LocalTargets: map[int]string{22: echoLn.Addr().String()},
	}); err == nil || !strings.Contains(err.Error(), "429") {
		t.Fatalf("expected HTTP 429 per-IP limit error, got: %v", err)
	}

	// Simulate session stopping on control plane -> reauthLoop automatically evicts tunnel & frees port!
	mu.Lock()
	sessionActive = false
	mu.Unlock()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && srv.ActiveCount() > 0 {
		time.Sleep(20 * time.Millisecond)
	}
	if srv.ActiveCount() != 0 {
		t.Fatalf("expected active tunnel to be evicted after session stop, still have %d", srv.ActiveCount())
	}
}
