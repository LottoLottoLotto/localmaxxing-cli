package computetunnel

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/coder/websocket"
)

// SSH over HTTPS: a session's port 22 as a WebSocket at https://<sessionId>-<proxyToken>-22.<proxyDomain>,
// for relays behind a proxy that carries nothing but HTTPS. SSH runs end to end inside it.

const (
	sshPort = 22
	// keepAliveInterval is well under the 100 seconds after which Cloudflare drops an idle WebSocket.
	keepAliveInterval = 30 * time.Second
)

// SSHHost is the name under which a session's SSH is reached, on port 443.
func SSHHost(sessionID, proxyToken, proxyDomain string) string {
	return fmt.Sprintf("%s-%s-%d.%s", strings.ToLower(sessionID), proxyToken, sshPort, proxyDomain)
}

// IsSSHHost reports whether an SSH endpoint of a session is one of SSHHost's, to be reached with DialSSH.
func IsSSHHost(sessionID, host string, port int) bool {
	label, _, _ := strings.Cut(host, ".")
	return port == 443 && strings.HasPrefix(label, strings.ToLower(sessionID)+"-") && strings.HasSuffix(label, fmt.Sprintf("-%d", sshPort))
}

func serveSSH(w http.ResponseWriter, r *http.Request, at *activeTunnel) {
	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		http.Error(w, "this address is for SSH: connect with `lmx compute ssh`", http.StatusUpgradeRequired)
		return
	}
	// No Origin check: the address holds a secret, and the SSH inside asks for the renter's key.
	ws, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
	if err != nil {
		return
	}
	proxyIntoYamux(at.ymux, sshPort, websocket.NetConn(r.Context(), ws, websocket.MessageBinary))
}

// DialSSH connects to a session's SSH server by its SSHHost. via is the relay's URL when it is not reached
// by that name (a local or self-hosted relay); empty means https://host.
func DialSSH(ctx context.Context, host, via string) (net.Conn, error) {
	target := &url.URL{Scheme: "wss", Host: host, Path: "/"}
	if via != "" {
		parsed, err := url.Parse(via)
		if err != nil || parsed.Host == "" {
			return nil, fmt.Errorf("computetunnel: %q is not a relay URL", via)
		}
		target = parsed
	}
	ws, response, err := websocket.Dial(ctx, target.String(), &websocket.DialOptions{Host: host})
	if err != nil {
		if response != nil {
			return nil, fmt.Errorf("the relay refused the SSH connection (HTTP %d): %w", response.StatusCode, err)
		}
		return nil, fmt.Errorf("cannot reach the relay: %w", err)
	}
	connCtx, cancel := context.WithCancel(context.Background())
	go func() {
		defer cancel()
		for {
			select {
			case <-connCtx.Done():
				return
			case <-time.After(keepAliveInterval):
				if ws.Ping(connCtx) != nil {
					return
				}
			}
		}
	}()
	return &sshConn{websocket.NetConn(connCtx, ws, websocket.MessageBinary), cancel}, nil
}

// sshConn ends the keepalive with the connection.
type sshConn struct {
	net.Conn
	cancel context.CancelFunc
}

func (c *sshConn) Close() error {
	err := c.Conn.Close()
	c.cancel()
	return err
}
