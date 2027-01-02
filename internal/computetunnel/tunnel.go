// Package computetunnel implements a WebSocket + yamux TCP reverse-tunnel for
// LocalMaxxing Compute hosts behind NAT. Hosts open a single outbound WebSocket
// to lmx-relay (/compute/tunnel); the relay allocates public TCP ports for SSH
// and web UIs (e.g. JupyterLab) and forwards incoming renter TCP connections
// over multiplexed yamux streams back to the host's local container ports.
package computetunnel

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	"github.com/hashicorp/yamux"
)

const (
	DefaultPortMin                    = 30000
	DefaultPortMax                    = 31000
	MaxPortsPerTunnel                 = 8
	MaxActiveTunnels                  = 1024
	DefaultMaxTunnelsPerIP            = 16
	DefaultReauthInterval             = 2 * time.Minute
	DefaultStreamWindowSize           = 8 * 1024 * 1024 // 8 MiB (~100 MiB/s per stream at 80ms RTT vs 3.2 MiB/s at yamux's 256 KiB default)
	DefaultProxyResponseHeaderTimeout = 110 * time.Second
)

// HandshakeResponse is sent by the relay as a single JSON WebSocket text frame
// right after WebSocket upgrade, before switching the connection to binary yamux.
type HandshakeResponse struct {
	PublicHost  string      `json:"publicHost"`
	ProxyDomain string      `json:"proxyDomain,omitempty"` // e.g. "proxy.localmaxxing.com" for https://<session>-<port>.<proxyDomain>
	Ports       map[int]int `json:"ports"`                 // containerPort -> allocated public TCP port on relay
	Error       string      `json:"error,omitempty"`
}

// AuthorizeFunc validates a connecting compute host's credentials.
// Returning nil allows the tunnel; returning an error rejects with 401/403.
type AuthorizeFunc func(ctx context.Context, bearerToken, machineID, sessionID string) error

// ServerConfig configures the Compute NAT reverse-tunnel relay server.
type ServerConfig struct {
	PublicHost      string
	ProxyDomain     string // optional wildcard HTTPS proxy base domain (e.g. "proxy.localmaxxing.com")
	BindHost        string // defaults to "0.0.0.0"
	PortMin         int
	PortMax         int
	MaxTunnels      int
	MaxTunnelsPerIP int           // max concurrent tunnels per client IP / IPv6 /64 (defaults to 16)
	ReauthInterval  time.Duration // periodic control-plane session liveness check (defaults to 2m)
	// NoRawPorts opens no public TCP ports: web ports are reached through ProxyDomain and SSH through a
	// WebSocket there (DialSSH), so everything can sit behind an HTTPS proxy. Needs ProxyDomain.
	NoRawPorts bool
	// ClientIP gives the address a request came from, for MaxTunnelsPerIP; nil takes the connection's own,
	// which behind a reverse proxy is the same for every host.
	ClientIP     func(*http.Request) string
	SiteURL      string // used by default authorizer if Authorize is nil
	TunnelSecret string // optional static shared secret (for self-hosted / dev)
	Authorize    AuthorizeFunc
	Logger       *slog.Logger
}

// Server accepts outbound host WebSockets on /compute/tunnel and exposes public
// TCP listeners (and optional wildcard HTTPS subdomain reverse-proxying) that
// forward renter connections to the host over yamux.
type Server struct {
	publicHost     string
	proxyDomain    string
	bindHost       string
	portMin        int
	portMax        int
	maxTunnels     int
	maxPerIP       int
	reauthInterval time.Duration
	noRawPorts     bool
	clientIP       func(*http.Request) string
	authorize      AuthorizeFunc
	logger         *slog.Logger

	mu         sync.Mutex
	usedPort   map[int]bool
	tunnels    map[*activeTunnel]struct{}
	bySession  map[string]*activeTunnel
	byProxyKey map[string]*activeTunnel
	perIP      map[string]int
	closed     bool
}

type activeTunnel struct {
	sessionID    string
	machineID    string
	proxyToken   string
	ipBucket     string
	allowedPorts map[int]bool
	ports        []int
	listeners    []net.Listener
	ymux         *yamux.Session
	answered     chan struct{} // closed once the host has its handshake response
	cancel       context.CancelFunc
}

// NewServer constructs a Compute NAT reverse-tunnel server.
func NewServer(cfg ServerConfig) (*Server, error) {
	pub := strings.TrimSpace(cfg.PublicHost)
	if pub == "" {
		return nil, errors.New("computetunnel: PublicHost is required")
	}
	pMin := cfg.PortMin
	if pMin <= 0 {
		pMin = DefaultPortMin
	}
	pMax := cfg.PortMax
	if pMax <= 0 {
		pMax = DefaultPortMax
	}
	if pMin > pMax || pMin < 1024 || pMax > 65535 {
		return nil, fmt.Errorf("computetunnel: invalid port range %d-%d", pMin, pMax)
	}
	maxT := cfg.MaxTunnels
	if maxT <= 0 {
		maxT = MaxActiveTunnels
	}
	maxIP := cfg.MaxTunnelsPerIP
	if maxIP <= 0 {
		maxIP = DefaultMaxTunnelsPerIP
	}
	reauthInt := cfg.ReauthInterval
	if reauthInt <= 0 {
		reauthInt = DefaultReauthInterval
	}
	bind := strings.TrimSpace(cfg.BindHost)
	if bind == "" {
		bind = "0.0.0.0"
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
	authFn := cfg.Authorize
	if authFn == nil {
		authFn = defaultAuthorizer(strings.TrimRight(cfg.SiteURL, "/"), strings.TrimSpace(cfg.TunnelSecret))
	}
	proxyDomain := strings.ToLower(strings.TrimPrefix(strings.TrimSpace(cfg.ProxyDomain), "."))
	if cfg.NoRawPorts && proxyDomain == "" {
		return nil, errors.New("computetunnel: without raw ports a ProxyDomain is required")
	}
	clientIP := cfg.ClientIP
	if clientIP == nil {
		clientIP = func(r *http.Request) string { return r.RemoteAddr }
	}
	return &Server{
		publicHost:     pub,
		proxyDomain:    proxyDomain,
		noRawPorts:     cfg.NoRawPorts,
		clientIP:       clientIP,
		bindHost:       bind,
		portMin:        pMin,
		portMax:        pMax,
		maxTunnels:     maxT,
		maxPerIP:       maxIP,
		reauthInterval: reauthInt,
		authorize:      authFn,
		logger:         logger,
		usedPort:       make(map[int]bool),
		tunnels:        make(map[*activeTunnel]struct{}),
		bySession:      make(map[string]*activeTunnel),
		byProxyKey:     make(map[string]*activeTunnel),
		perIP:          make(map[string]int),
	}, nil
}

func defaultAuthorizer(siteURL, tunnelSecret string) AuthorizeFunc {
	client := &http.Client{Timeout: 10 * time.Second}
	return func(ctx context.Context, bearerToken, machineID, sessionID string) error {
		if bearerToken == "" {
			return errors.New("missing bearer token")
		}
		if tunnelSecret != "" && subtle.ConstantTimeCompare([]byte(bearerToken), []byte(tunnelSecret)) == 1 {
			return nil
		}
		if siteURL == "" {
			return errors.New("unauthorized")
		}
		if machineID == "" || sessionID == "" {
			return errors.New("missing machine or session id")
		}
		// Verify via authenticated control-plane endpoint that the caller owns machineID AND sessionID belongs to machineID.
		payload, _ := json.Marshal(map[string]string{
			"machineId": machineID,
			"sessionId": sessionID,
		})
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, siteURL+"/api/compute/tunnel-auth", bytes.NewReader(payload))
		if err != nil {
			return err
		}
		req.Header.Set("Authorization", "Bearer "+bearerToken)
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			return fmt.Errorf("authorize check failed: %w", err)
		}
		defer resp.Body.Close()
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("control plane rejected host (%d)", resp.StatusCode)
		}
		return nil
	}
}

// ServeHTTP handles GET /compute/tunnel WebSocket upgrades from compute hosts.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	authHeader := strings.TrimSpace(r.Header.Get("Authorization"))
	token := ""
	if strings.HasPrefix(strings.ToLower(authHeader), "bearer ") {
		token = strings.TrimSpace(authHeader[7:])
	}
	machineID := strings.TrimSpace(r.Header.Get("X-LMX-Machine-ID"))
	sessionID := strings.TrimSpace(r.Header.Get("X-LMX-Session-ID"))
	proxyToken := strings.ToLower(strings.TrimSpace(r.Header.Get("X-LMX-Proxy-Token")))
	ports, err := parsePortsHeader(r.Header.Get("X-LMX-Ports"))
	if err != nil || len(ports) == 0 {
		http.Error(w, "invalid X-LMX-Ports header", http.StatusBadRequest)
		return
	}
	if len(ports) > MaxPortsPerTunnel {
		http.Error(w, fmt.Sprintf("too many ports (max %d)", MaxPortsPerTunnel), http.StatusBadRequest)
		return
	}

	if s.noRawPorts && proxyToken == "" {
		http.Error(w, "this relay needs X-LMX-Proxy-Token: update lmx", http.StatusBadRequest)
		return
	}

	ipBucket := clientIPBucket(s.clientIP(r))
	s.mu.Lock()
	overIPLimit := ipBucket != "" && s.perIP[ipBucket] >= s.maxPerIP
	s.mu.Unlock()
	if overIPLimit {
		http.Error(w, "too many active compute tunnels from this IP", http.StatusTooManyRequests)
		return
	}

	if err := s.authorize(r.Context(), token, machineID, sessionID); err != nil {
		s.logger.Warn("compute tunnel auth rejected", "machineId", machineID, "sessionId", sessionID, "error", err.Error())
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}

	allocated, listeners, err := s.allocateListeners(ports)
	if err != nil {
		http.Error(w, err.Error(), http.StatusServiceUnavailable)
		return
	}

	ws, err := websocket.Accept(w, r, &websocket.AcceptOptions{
		InsecureSkipVerify: true,
	})
	if err != nil {
		s.releaseListeners(allocated, listeners)
		return
	}
	ws.SetReadLimit(-1) // yamux handles framing & flow control

	tunnelCtx, tunnelCancel := context.WithCancel(context.Background())
	nc := websocket.NetConn(tunnelCtx, ws, websocket.MessageBinary)
	ymCfg := yamux.DefaultConfig()
	ymCfg.LogOutput = io.Discard
	ymCfg.EnableKeepAlive = true
	ymCfg.KeepAliveInterval = 20 * time.Second
	ymCfg.MaxStreamWindowSize = DefaultStreamWindowSize
	ymux, err := yamux.Server(nc, ymCfg)
	if err != nil {
		tunnelCancel()
		_ = nc.Close()
		s.releaseListeners(allocated, listeners)
		return
	}

	allocSlice := make([]int, 0, len(allocated))
	for _, pubPort := range allocated {
		allocSlice = append(allocSlice, pubPort)
	}
	allowedSet := make(map[int]bool, len(ports))
	for _, cp := range ports {
		allowedSet[cp] = true
	}
	at := &activeTunnel{
		sessionID:    sessionID,
		machineID:    machineID,
		proxyToken:   proxyToken,
		ipBucket:     ipBucket,
		allowedPorts: allowedSet,
		ports:        allocSlice,
		listeners:    listeners,
		ymux:         ymux,
		answered:     make(chan struct{}),
		cancel:       tunnelCancel,
	}
	if !s.registerTunnel(at) {
		tunnelCancel()
		_ = ymux.Close()
		s.releaseListeners(allocated, listeners)
		return
	}

	// Registered before the host hears of it, so that it can be reached and counts from then on. The answer is
	// text: no stream opens (binary yamux frames) until it is sent.
	hsBytes, _ := json.Marshal(HandshakeResponse{
		PublicHost:  s.publicHost,
		ProxyDomain: s.proxyDomain,
		Ports:       allocated,
	})
	hsCtx, hsCancel := context.WithTimeout(r.Context(), 10*time.Second)
	err = ws.Write(hsCtx, websocket.MessageText, hsBytes)
	hsCancel()
	if err != nil {
		s.cleanupTunnel(at)
		return
	}
	close(at.answered)

	s.logger.Info("compute tunnel opened", "machineId", machineID, "sessionId", sessionID, "ports", allocated)

	// Periodically re-verify with the control plane that the session is still active and the host key/machine is not suspended.
	go s.reauthLoop(tunnelCtx, at, token)

	var wg sync.WaitGroup
	for i, ln := range listeners {
		cPort := ports[i]
		wg.Add(1)
		go func(containerPort int, l net.Listener) {
			defer wg.Done()
			for {
				conn, acceptErr := l.Accept()
				if acceptErr != nil {
					return
				}
				go at.proxy(containerPort, conn)
			}
		}(cPort, ln)
	}

	// Block until the host disconnects or the relay shuts down.
	<-ymux.CloseChan()
	s.cleanupTunnel(at)
	wg.Wait()
	s.logger.Info("compute tunnel closed", "machineId", machineID, "sessionId", sessionID)
}

func (s *Server) reauthLoop(ctx context.Context, at *activeTunnel, token string) {
	if s.reauthInterval <= 0 {
		return
	}
	ticker := time.NewTicker(s.reauthInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			checkCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
			err := s.authorize(checkCtx, token, at.machineID, at.sessionID)
			cancel()
			if err != nil {
				s.logger.Info("evicting compute tunnel after re-auth rejection", "machineId", at.machineID, "sessionId", at.sessionID, "reason", err.Error())
				s.cleanupTunnel(at)
				return
			}
		}
	}
}

func clientIPBucket(remoteAddr string) string {
	host := strings.TrimSpace(remoteAddr)
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return host
	}
	if v4 := ip.To4(); v4 != nil {
		return v4.String()
	}
	// Group IPv6 addresses by /64 subnet to match internal/relay anti-DoS bucketing.
	masked := ip.Mask(net.CIDRMask(64, 128))
	return masked.String() + "/64"
}

func (s *Server) registerTunnel(at *activeTunnel) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || len(s.tunnels) >= s.maxTunnels {
		return false
	}
	if at.ipBucket != "" && s.perIP[at.ipBucket] >= s.maxPerIP {
		return false
	}
	if at.sessionID != "" {
		sid := strings.ToLower(at.sessionID)
		// Prevent a different machine from overwriting an active session's reverse tunnel.
		if existing, exists := s.bySession[sid]; exists && existing.machineID != at.machineID {
			return false
		}
		s.bySession[sid] = at
		if at.proxyToken != "" {
			s.byProxyKey[sid+"-"+at.proxyToken] = at
		}
	}
	s.tunnels[at] = struct{}{}
	if at.ipBucket != "" {
		s.perIP[at.ipBucket]++
	}
	return true
}

func (s *Server) allocateListeners(containerPorts []int) (map[int]int, []net.Listener, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, nil, errors.New("relay shutting down")
	}
	if len(s.tunnels) >= s.maxTunnels {
		return nil, nil, errors.New("max active compute tunnels reached")
	}
	if s.noRawPorts {
		return nil, nil, nil
	}
	allocated := make(map[int]int, len(containerPorts))
	listeners := make([]net.Listener, 0, len(containerPorts))
	rollback := func() {
		for _, ln := range listeners {
			_ = ln.Close()
		}
		for _, pubPort := range allocated {
			delete(s.usedPort, pubPort)
		}
	}
	for _, cPort := range containerPorts {
		var ln net.Listener
		var chosen int
		for p := s.portMin; p <= s.portMax; p++ {
			if s.usedPort[p] {
				continue
			}
			l, err := net.Listen("tcp", net.JoinHostPort(s.bindHost, strconv.Itoa(p)))
			if err != nil {
				continue
			}
			ln = l
			chosen = p
			break
		}
		if ln == nil {
			rollback()
			return nil, nil, errors.New("no free compute tunnel ports available")
		}
		s.usedPort[chosen] = true
		allocated[cPort] = chosen
		listeners = append(listeners, ln)
	}
	return allocated, listeners, nil
}

func (s *Server) releaseListeners(allocated map[int]int, listeners []net.Listener) {
	for _, ln := range listeners {
		_ = ln.Close()
	}
	s.mu.Lock()
	for _, p := range allocated {
		delete(s.usedPort, p)
	}
	s.mu.Unlock()
}

func (s *Server) cleanupTunnel(at *activeTunnel) {
	at.cancel()
	for _, ln := range at.listeners {
		_ = ln.Close()
	}
	_ = at.ymux.Close()
	s.mu.Lock()
	if _, existed := s.tunnels[at]; existed {
		delete(s.tunnels, at)
		if at.ipBucket != "" {
			if s.perIP[at.ipBucket] <= 1 {
				delete(s.perIP, at.ipBucket)
			} else {
				s.perIP[at.ipBucket]--
			}
		}
	}
	if at.sessionID != "" {
		sid := strings.ToLower(at.sessionID)
		if s.bySession[sid] == at {
			delete(s.bySession, sid)
		}
		if at.proxyToken != "" && s.byProxyKey[sid+"-"+at.proxyToken] == at {
			delete(s.byProxyKey, sid+"-"+at.proxyToken)
		}
	}
	for _, p := range at.ports {
		delete(s.usedPort, p)
	}
	s.mu.Unlock()
}

// MatchProxyHost reports whether `hostHeader` matches `<sessionId>-<port>.<proxyDomain>`
// and returns the lowercase sessionId and container port.
func (s *Server) MatchProxyHost(hostHeader string) (sessionID string, port int, ok bool) {
	if s.proxyDomain == "" {
		return "", 0, false
	}
	host := strings.ToLower(strings.TrimSpace(hostHeader))
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	suffix := "." + s.proxyDomain
	if !strings.HasSuffix(host, suffix) {
		return "", 0, false
	}
	sub := strings.TrimSuffix(host, suffix)
	if sub == "" || strings.Contains(sub, ".") {
		return "", 0, false
	}
	dash := strings.LastIndex(sub, "-")
	if dash <= 0 || dash >= len(sub)-1 {
		return "", 0, false
	}
	p, err := strconv.Atoi(sub[dash+1:])
	if err != nil || (p < 1024 && p != sshPort) || p > 60000 {
		return "", 0, false
	}
	return sub[:dash], p, true
}

// ServeProxyHTTP reverse-proxies HTTP and WebSocket requests addressed to
// `https://<sessionId>-<proxyToken>-<port>.<proxyDomain>` (or legacy `<sessionId>-<port>.<proxyDomain>`
// when no proxyToken was configured) over the session's yamux tunnel.
func (s *Server) ServeProxyHTTP(w http.ResponseWriter, r *http.Request) {
	subKey, port, ok := s.MatchProxyHost(r.Host)
	if !ok {
		http.NotFound(w, r)
		return
	}
	s.mu.Lock()
	at := s.byProxyKey[subKey]
	if at == nil {
		if candidate := s.bySession[subKey]; candidate != nil {
			if candidate.proxyToken != "" {
				s.mu.Unlock()
				http.Error(w, "forbidden: proxy token required in subdomain", http.StatusForbidden)
				return
			}
			at = candidate
		}
	}
	s.mu.Unlock()
	if at == nil || !at.allowedPorts[port] {
		http.Error(w, "compute session or port not available", http.StatusBadGateway)
		return
	}
	if port == sshPort {
		serveSSH(w, r, at)
		return
	}
	target, _ := url.Parse(fmt.Sprintf("http://127.0.0.1:%d", port))
	rp := httputil.NewSingleHostReverseProxy(target)
	rp.FlushInterval = -1 // stream SSE / WebSocket frames immediately
	rp.Transport = &http.Transport{
		DialContext: func(_ context.Context, _, _ string) (net.Conn, error) {
			stream, err := at.openStream()
			if err != nil {
				return nil, err
			}
			var hdr [2]byte
			binary.BigEndian.PutUint16(hdr[:], uint16(port))
			if _, err := stream.Write(hdr[:]); err != nil {
				_ = stream.Close()
				return nil, err
			}
			return stream, nil
		},
		DisableCompression:    true,
		ResponseHeaderTimeout: DefaultProxyResponseHeaderTimeout,
		IdleConnTimeout:       30 * time.Second,
		MaxConnsPerHost:       64,
	}
	rp.ErrorHandler = func(rw http.ResponseWriter, _ *http.Request, _ error) {
		http.Error(rw, "upstream compute pod unreachable", http.StatusBadGateway)
	}
	rp.ServeHTTP(w, r)
}

// Close closes all active compute tunnels and releases all TCP listeners.
func (s *Server) Close() {
	s.mu.Lock()
	s.closed = true
	list := make([]*activeTunnel, 0, len(s.tunnels))
	for at := range s.tunnels {
		list = append(list, at)
	}
	s.mu.Unlock()
	for _, at := range list {
		s.cleanupTunnel(at)
	}
}

// ActiveCount returns the number of currently open compute tunnels.
func (s *Server) ActiveCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.tunnels)
}

func (at *activeTunnel) openStream() (*yamux.Stream, error) {
	select {
	case <-at.answered:
	case <-at.ymux.CloseChan():
	}
	return at.ymux.OpenStream()
}

func (at *activeTunnel) proxy(containerPort int, renterConn net.Conn) {
	defer renterConn.Close()
	if tc, ok := renterConn.(*net.TCPConn); ok {
		_ = tc.SetKeepAlive(true)
		_ = tc.SetKeepAlivePeriod(30 * time.Second)
	}
	stream, err := at.openStream()
	if err != nil {
		return
	}
	defer stream.Close()
	var hdr [2]byte
	binary.BigEndian.PutUint16(hdr[:], uint16(containerPort))
	if _, err := stream.Write(hdr[:]); err != nil {
		return
	}
	pipeConns(renterConn, stream)
}

// Client is a host-side reverse tunnel for one ComputeSession.
type Client struct {
	PublicHost  string
	ProxyDomain string
	Ports       map[int]int // containerPort -> public TCP port on relay; empty when it opens none

	cancel           context.CancelFunc
	ymux             *yamux.Session
	done             chan struct{}
	activeStreams    atomic.Int64
	lastActivityUnix atomic.Int64
}

func (c *Client) ActiveStreams() int64 {
	if c == nil {
		return 0
	}
	return c.activeStreams.Load()
}

func (c *Client) LastActivityUnix() int64 {
	if c == nil {
		return 0
	}
	return c.lastActivityUnix.Load()
}

// ExecRequest describes a bounded non-interactive command execution inside a pod container
// delivered over control stream port 0 of the host's yamux session.
type ExecRequest struct {
	Command        []string `json:"command"`
	TimeoutSeconds int      `json:"timeoutSeconds,omitempty"`
}

// ExecResponse is returned by the host daemon after running ExecRequest inside the container.
type ExecResponse struct {
	ExitCode  int    `json:"exitCode"`
	Stdout    string `json:"stdout"`
	Stderr    string `json:"stderr"`
	Truncated bool   `json:"truncated,omitempty"`
	Error     string `json:"error,omitempty"`
}

// DialOptions configures a host-side reverse tunnel connection to lmx-relay.
type DialOptions struct {
	RelayURL     string // e.g. wss://compute.localmaxxing.com/compute/tunnel
	BearerToken  string // host's bhk_ API key (or shared tunnel secret)
	MachineID    string
	SessionID    string
	ProxyToken   string                                       // optional random token requiring <sessionId>-<proxyToken>-<port>.<proxyDomain>
	LocalTargets map[int]string                               // containerPort -> local host addr (e.g. 22 -> "127.0.0.1:22022")
	OnExec       func(ctx context.Context, req ExecRequest) ExecResponse // optional control-stream pod command executor
}

func normalizeRelayTunnelURL(raw string) string {
	s := strings.TrimSpace(raw)
	u, err := url.Parse(s)
	if err != nil || u.Host == "" {
		return s
	}
	if u.Path == "" || u.Path == "/" {
		u.Path = "/compute/tunnel"
	}
	return u.String()
}

// Dial opens an outbound WebSocket + yamux tunnel to the relay, receives the
// allocated public ports, and starts forwarding incoming streams to LocalTargets.
func Dial(ctx context.Context, opts DialOptions) (*Client, error) {
	relayTarget := normalizeRelayTunnelURL(opts.RelayURL)
	if relayTarget == "" {
		return nil, errors.New("computetunnel: RelayURL is required")
	}
	if len(opts.LocalTargets) == 0 {
		return nil, errors.New("computetunnel: LocalTargets is empty")
	}
	portStrs := make([]string, 0, len(opts.LocalTargets))
	for p := range opts.LocalTargets {
		portStrs = append(portStrs, strconv.Itoa(p))
	}
	hdr := http.Header{}
	if opts.BearerToken != "" {
		hdr.Set("Authorization", "Bearer "+opts.BearerToken)
	}
	if opts.MachineID != "" {
		hdr.Set("X-LMX-Machine-ID", opts.MachineID)
	}
	if opts.SessionID != "" {
		hdr.Set("X-LMX-Session-ID", opts.SessionID)
	}
	if opts.ProxyToken != "" {
		hdr.Set("X-LMX-Proxy-Token", opts.ProxyToken)
	}
	hdr.Set("X-LMX-Ports", strings.Join(portStrs, ","))

	ws, resp, err := websocket.Dial(ctx, relayTarget, &websocket.DialOptions{
		HTTPHeader: hdr,
	})
	if err != nil {
		if resp != nil {
			return nil, fmt.Errorf("relay dial failed (HTTP %d): %w", resp.StatusCode, err)
		}
		return nil, fmt.Errorf("relay dial failed: %w", err)
	}
	ws.SetReadLimit(-1)

	hsCtx, hsCancel := context.WithTimeout(ctx, 10*time.Second)
	msgType, raw, err := ws.Read(hsCtx)
	hsCancel()
	if err != nil {
		_ = ws.Close(websocket.StatusInternalError, "handshake read failed")
		return nil, fmt.Errorf("relay handshake read: %w", err)
	}
	if msgType != websocket.MessageText {
		_ = ws.Close(websocket.StatusUnsupportedData, "expected json handshake")
		return nil, errors.New("unexpected non-text handshake from relay")
	}
	var hs HandshakeResponse
	if err := json.Unmarshal(raw, &hs); err != nil {
		_ = ws.Close(websocket.StatusInternalError, "bad handshake")
		return nil, fmt.Errorf("invalid relay handshake json: %w", err)
	}
	if hs.Error != "" {
		_ = ws.Close(websocket.StatusNormalClosure, hs.Error)
		return nil, errors.New(hs.Error)
	}
	if hs.PublicHost == "" || (len(hs.Ports) == 0 && hs.ProxyDomain == "") {
		_ = ws.Close(websocket.StatusInternalError, "empty handshake")
		return nil, errors.New("relay returned empty publicHost or ports")
	}

	tunnelCtx, tunnelCancel := context.WithCancel(context.Background())
	nc := websocket.NetConn(tunnelCtx, ws, websocket.MessageBinary)
	ymCfg := yamux.DefaultConfig()
	ymCfg.LogOutput = io.Discard
	ymCfg.EnableKeepAlive = true
	ymCfg.KeepAliveInterval = 20 * time.Second
	ymCfg.MaxStreamWindowSize = DefaultStreamWindowSize
	ymux, err := yamux.Client(nc, ymCfg)
	if err != nil {
		tunnelCancel()
		_ = nc.Close()
		return nil, fmt.Errorf("yamux client init: %w", err)
	}

	targetsCopy := make(map[int]string, len(opts.LocalTargets))
	for k, v := range opts.LocalTargets {
		targetsCopy[k] = v
	}

	c := &Client{
		PublicHost:  hs.PublicHost,
		ProxyDomain: hs.ProxyDomain,
		Ports:       hs.Ports,
		cancel:      tunnelCancel,
		ymux:        ymux,
		done:        make(chan struct{}),
	}

	go func() {
		defer close(c.done)
		for {
			stream, err := ymux.Accept()
			if err != nil {
				return
			}
			go func(st net.Conn) {
				c.activeStreams.Add(1)
				c.lastActivityUnix.Store(time.Now().Unix())
				defer func() {
					c.activeStreams.Add(-1)
					c.lastActivityUnix.Store(time.Now().Unix())
				}()
				handleHostStream(&activityTrackingConn{Conn: st, lastUnix: &c.lastActivityUnix}, targetsCopy, opts.OnExec)
			}(stream)
		}
	}()

	return c, nil
}

// Close shuts down the reverse tunnel cleanly.
func (c *Client) Close() error {
	if c == nil {
		return nil
	}
	c.cancel()
	err := c.ymux.Close()
	<-c.done
	return err
}

// Done is closed when the tunnel disconnects or is closed.
func (c *Client) Done() <-chan struct{} {
	return c.done
}

func handleHostStream(stream net.Conn, targets map[int]string, onExec func(context.Context, ExecRequest) ExecResponse) {
	defer stream.Close()
	var hdr [2]byte
	if _, err := io.ReadFull(stream, hdr[:]); err != nil {
		return
	}
	cPort := int(binary.BigEndian.Uint16(hdr[:]))
	if cPort == 0 {
		if onExec == nil {
			_ = json.NewEncoder(stream).Encode(ExecResponse{ExitCode: 126, Error: "host_exec_unsupported"})
			return
		}
		var req ExecRequest
		if err := json.NewDecoder(io.LimitReader(stream, 64<<10)).Decode(&req); err != nil {
			_ = json.NewEncoder(stream).Encode(ExecResponse{ExitCode: 126, Error: "invalid_exec_request"})
			return
		}
		timeoutSec := req.TimeoutSeconds
		if timeoutSec <= 0 || timeoutSec > 25 {
			timeoutSec = 20
		}
		ctx, cancel := context.WithTimeout(context.Background(), time.Duration(timeoutSec)*time.Second)
		defer cancel()
		res := onExec(ctx, req)
		_ = json.NewEncoder(stream).Encode(res)
		return
	}
	addr, ok := targets[cPort]
	if !ok {
		return
	}
	local, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		return
	}
	defer local.Close()
	pipeConns(local, stream)
}

func pipeConns(a, b net.Conn) {
	var wg sync.WaitGroup
	wg.Add(2)
	copyHalf := func(dst, src net.Conn) {
		defer wg.Done()
		_, _ = io.Copy(dst, src)
		if cw, ok := dst.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		} else {
			_ = dst.Close()
		}
	}
	go copyHalf(a, b)
	go copyHalf(b, a)
	wg.Wait()
}

type activityTrackingConn struct {
	net.Conn
	lastUnix *atomic.Int64
}

func (a *activityTrackingConn) Read(p []byte) (int, error) {
	n, err := a.Conn.Read(p)
	if n > 0 && a.lastUnix != nil {
		a.lastUnix.Store(time.Now().Unix())
	}
	return n, err
}

func (a *activityTrackingConn) Write(p []byte) (int, error) {
	n, err := a.Conn.Write(p)
	if n > 0 && a.lastUnix != nil {
		a.lastUnix.Store(time.Now().Unix())
	}
	return n, err
}

func parsePortsHeader(raw string) ([]int, error) {
	seen := map[int]bool{}
	var out []int
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		p, err := strconv.Atoi(s)
		if err != nil || p < 1 || p > 65535 {
			return nil, fmt.Errorf("invalid port %q", s)
		}
		if !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	return out, nil
}

// ExecSession executes a bounded command inside the pod for sessionID over yamux control port 0.
func (s *Server) ExecSession(ctx context.Context, sessionID string, req ExecRequest) (ExecResponse, int) {
	s.mu.Lock()
	tun := s.bySession[sessionID]
	s.mu.Unlock()
	if tun == nil {
		return ExecResponse{Error: "Pod tunnel is not connected to relay"}, http.StatusNotFound
	}
	select {
	case <-tun.answered:
	case <-ctx.Done():
		return ExecResponse{Error: "Timed out waiting for tunnel handshake"}, http.StatusGatewayTimeout
	}

	stream, err := tun.ymux.Open()
	if err != nil {
		return ExecResponse{Error: "Failed to open control stream to host"}, http.StatusBadGateway
	}
	defer stream.Close()

	timeoutSec := req.TimeoutSeconds
	if timeoutSec <= 0 || timeoutSec > 25 {
		timeoutSec = 20
	}
	req.TimeoutSeconds = timeoutSec
	_ = stream.SetDeadline(time.Now().Add(time.Duration(timeoutSec+3) * time.Second))

	var portZero [2]byte
	if _, err := stream.Write(portZero[:]); err != nil {
		return ExecResponse{Error: "Failed to write control header"}, http.StatusBadGateway
	}
	if err := json.NewEncoder(stream).Encode(req); err != nil {
		return ExecResponse{Error: "Failed to send exec payload"}, http.StatusBadGateway
	}
	var resp ExecResponse
	if err := json.NewDecoder(io.LimitReader(stream, 2<<20)).Decode(&resp); err != nil {
		return ExecResponse{Error: "Timed out or failed reading exec output from host"}, http.StatusGatewayTimeout
	}
	if resp.Error != "" && resp.ExitCode == 126 {
		return resp, http.StatusNotImplemented
	}
	return resp, http.StatusOK
}

// ServeInternalExecHTTP handles POST /internal/compute/exec from the LocalMaxxing control plane.
func (s *Server) ServeInternalExecHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": "method not allowed", "code": "method_not_allowed"})
		return
	}
	var payload struct {
		SessionID      string   `json:"sessionId"`
		Command        []string `json:"command"`
		TimeoutSeconds int      `json:"timeoutSeconds"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&payload); err != nil || strings.TrimSpace(payload.SessionID) == "" || len(payload.Command) == 0 {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": "sessionId and non-empty command required", "code": "bad_request"})
		return
	}
	res, status := s.ExecSession(r.Context(), strings.TrimSpace(payload.SessionID), ExecRequest{
		Command:        payload.Command,
		TimeoutSeconds: payload.TimeoutSeconds,
	})
	w.WriteHeader(status)
	if status != http.StatusOK {
		code := "exec_failed"
		if status == http.StatusNotFound {
			code = "pod_tunnel_offline"
		} else if status == http.StatusGatewayTimeout {
			code = "exec_timeout"
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"error": res.Error, "code": code})
		return
	}
	_ = json.NewEncoder(w).Encode(res)
}
