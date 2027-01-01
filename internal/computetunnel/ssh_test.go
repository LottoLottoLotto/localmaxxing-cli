package computetunnel

import (
	"bytes"
	"context"
	"crypto/rand"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// startRelay runs a relay that opens no TCP ports, as it runs behind an HTTPS proxy.
func startRelay(t *testing.T, change func(*ServerConfig)) (srv *Server, relayURL string) {
	t.Helper()
	cfg := ServerConfig{PublicHost: "relay.test", ProxyDomain: "pods.test", NoRawPorts: true, TunnelSecret: "secret"}
	if change != nil {
		change(&cfg)
	}
	srv, err := NewServer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, _, ok := srv.MatchProxyHost(r.Host); ok {
			srv.ServeProxyHTTP(w, r)
			return
		}
		srv.ServeHTTP(w, r)
	}))
	t.Cleanup(func() { srv.Close(); server.Close() })
	return srv, "ws" + strings.TrimPrefix(server.URL, "http")
}

// echoServer stands in for a pod's SSH server.
func echoServer(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			go func() { defer conn.Close(); io.Copy(conn, conn) }()
		}
	}()
	return listener.Addr().String()
}

func TestSSHOverHTTPS(t *testing.T) {
	_, relayURL := startRelay(t, nil)
	client, err := Dial(t.Context(), DialOptions{RelayURL: relayURL, BearerToken: "secret", MachineID: "m", SessionID: "CmSess", ProxyToken: "a1b2c3", LocalTargets: map[int]string{22: echoServer(t)}})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	if len(client.Ports) != 0 {
		t.Errorf("the relay opened ports %v", client.Ports)
	}

	host := SSHHost("CmSess", "a1b2c3", client.ProxyDomain)
	if host != "cmsess-a1b2c3-22.pods.test" || !IsSSHHost("CmSess", host, 443) {
		t.Fatalf("host %q", host)
	}
	conn, err := DialSSH(t.Context(), host, relayURL)
	if err != nil {
		t.Fatal(err)
	}
	// More than any single WebSocket message or default read limit, both ways at once (scp).
	sent := make([]byte, 5<<20)
	rand.Read(sent)
	go conn.Write(sent)
	received := make([]byte, len(sent))
	conn.SetReadDeadline(time.Now().Add(20 * time.Second))
	if _, err := io.ReadFull(conn, received); err != nil || !bytes.Equal(sent, received) {
		t.Fatalf("the transfer came back damaged: %v", err)
	}
	conn.Close()

	for _, wrong := range []string{"cmsess-22.pods.test", "cmsess-000000-22.pods.test", "other-a1b2c3-22.pods.test"} {
		if conn, err := DialSSH(t.Context(), wrong, relayURL); err == nil {
			conn.Close()
			t.Errorf("%s let a stranger in", wrong)
		}
	}
}

func TestIsSSHHost(t *testing.T) {
	for _, c := range []struct {
		host string
		port int
	}{{"compute.test", 30000}, {"compute.test", 443}, {"cmsess-a1-22.pods.test", 30000}, {"other-a1-22.pods.test", 443}, {"cmsess-a1-8888.pods.test", 443}} {
		if IsSSHHost("cmsess", c.host, c.port) {
			t.Errorf("%s:%d taken for an SSH address", c.host, c.port)
		}
	}
}

func TestNoRawPortsNeedsTheOtherWayIn(t *testing.T) {
	if _, err := NewServer(ServerConfig{PublicHost: "relay.test", NoRawPorts: true}); err == nil {
		t.Error("a relay nothing could be reached through was accepted")
	}
	_, relayURL := startRelay(t, nil)
	if client, err := Dial(t.Context(), DialOptions{RelayURL: relayURL, BearerToken: "secret", SessionID: "s", LocalTargets: map[int]string{22: "127.0.0.1:1"}}); err == nil {
		client.Close()
		t.Error("a pod without a token could be reached by its session id alone")
	}
}

// Behind a reverse proxy every connection comes from the proxy: the limit must count hosts, not the proxy.
func TestPerIPLimitCountsTheHostsBehindAProxy(t *testing.T) {
	srv, relayURL := startRelay(t, func(cfg *ServerConfig) {
		cfg.MaxTunnelsPerIP = 1
		cfg.ClientIP = func(r *http.Request) string { return strings.TrimPrefix(r.Header.Get("X-LMX-Machine-ID"), "ip-") }
	})
	dial := func(ctx context.Context, ip, session string) error {
		client, err := Dial(ctx, DialOptions{RelayURL: relayURL, BearerToken: "secret", MachineID: "ip-" + ip, SessionID: session, ProxyToken: "t", LocalTargets: map[int]string{22: "127.0.0.1:1"}})
		if err == nil {
			t.Cleanup(func() { client.Close() })
		}
		return err
	}
	if err := dial(t.Context(), "203.0.113.1", "s1"); err != nil {
		t.Fatal(err)
	}
	if err := dial(t.Context(), "203.0.113.2", "s2"); err != nil {
		t.Errorf("another host was refused: %v", err)
	}
	// A tunnel counts once the relay has registered it, just after it answered the host.
	registered := func() int {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.perIP)
	}
	for deadline := time.Now().Add(5 * time.Second); registered() < 2 && time.Now().Before(deadline); {
		time.Sleep(time.Millisecond)
	}
	if err := dial(t.Context(), "203.0.113.1", "s3"); err == nil {
		t.Error("the same host got past its limit")
	}
}
