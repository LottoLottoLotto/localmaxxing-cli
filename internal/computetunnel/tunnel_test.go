package computetunnel

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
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
