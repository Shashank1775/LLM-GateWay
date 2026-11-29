package main

// The edge proxy: one address for clients, N gateways behind it.
//
// Per request:
//  1. Read the whole body once (≤ 8 MB), so the same bytes can be resent.
//  2. Pick an order of gateways (hash / round_robin / least_conn), healthy ones first.
//  3. Try them in that order. Move on only if a gateway gave no response at all.
//  4. Stream the chosen response back, flushing every read.
//
// Retry rules, and why:
//   - Retry only transport errors before response headers (refused, reset,
//     dial timeout). The gateway produced nothing, so resending is the only way
//     the client gets an answer. Repeating an LLM call is safe: worst case one
//     extra model call, the same trade NGINX's proxy_next_upstream made before.
//   - Never retry after headers reach the client: they're committed, and
//     replaying would splice two different answers into one response.
//   - Pass gateway 5xx through unchanged. All gateways share the same backends,
//     cache and Redis, so a 503 from one ("every backend down") would be a 503
//     from the next; retrying only multiplies load on something already failing.
//   - Stop if the client is gone: nobody is waiting for the answer.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const maxBody = 8 << 20 // bigger than any sane chat request; bounds edge memory per request

// ---- gateways and their health ----------------------------------------------

type Gateway struct {
	ID  string
	URL *url.URL

	inflight atomic.Int64

	mu     sync.Mutex
	up     bool
	fails  int // consecutive failures while up
	passes int // consecutive passes while down
}

// NewGateway starts a gateway as up. The cluster script starts the edge only
// after every gateway is healthy, and if one isn't, the first refused request
// or two failed checks take it out quickly.
func NewGateway(id, rawURL string) (*Gateway, error) {
	u, err := url.Parse(rawURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("gateway %s: bad url %q", id, rawURL)
	}
	return &Gateway{ID: id, URL: u, up: true}, nil
}

func (g *Gateway) Up() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.up
}

// observe records one health signal. Requiring fail-after failures in a row to
// go down and rise-after passes in a row to come back is hysteresis: a single
// slow check can't flap a gateway out and in.
func (g *Gateway) observe(ok bool, failAfter, riseAfter int) (changed, up bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if ok {
		g.fails = 0
		if !g.up {
			g.passes++
			if g.passes >= riseAfter {
				g.up, g.passes, changed = true, 0, true
			}
		}
	} else {
		g.passes = 0
		if g.up {
			g.fails++
			if g.fails >= failAfter {
				g.up, g.fails, changed = false, 0, true
			}
		}
	}
	return changed, g.up
}

// markDown takes a gateway out at once. Used for "connection refused": nothing
// is listening on that port, so the process is gone and waiting for a second
// signal would only send more requests into a wall.
func (g *Gateway) markDown() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.up {
		return false
	}
	g.up, g.fails, g.passes = false, 0, 0
	return true
}

// ---- proxy ----------------------------------------------------------------------

type Config struct {
	Policy         string // hash | round_robin | least_conn
	Retries        int    // extra gateways to try after the first
	VNodes         int
	HealthInterval time.Duration
	FailAfter      int
	RiseAfter      int
	Log            *log.Logger
}

type Proxy struct {
	cfg       Config
	gateways  []*Gateway
	byID      map[string]*Gateway
	ring      *Ring
	rr        atomic.Uint64
	transport *http.Transport
	health    *http.Client
	metrics   *Metrics
}

func NewProxy(gws []*Gateway, cfg Config) (*Proxy, error) {
	if len(gws) == 0 {
		return nil, errors.New("no gateways configured")
	}
	switch cfg.Policy {
	case "hash", "round_robin", "least_conn":
	default:
		return nil, fmt.Errorf("unknown policy %q (hash, round_robin, least_conn)", cfg.Policy)
	}
	if cfg.FailAfter < 1 {
		cfg.FailAfter = 1
	}
	if cfg.RiseAfter < 1 {
		cfg.RiseAfter = 1
	}
	if cfg.HealthInterval <= 0 {
		cfg.HealthInterval = 500 * time.Millisecond
	}
	if cfg.Log == nil {
		cfg.Log = log.New(io.Discard, "", 0)
	}
	p := &Proxy{cfg: cfg, gateways: gws, byID: map[string]*Gateway{}, metrics: NewMetrics()}
	ids := make([]string, len(gws))
	for i, g := range gws {
		if _, dup := p.byID[g.ID]; dup {
			return nil, fmt.Errorf("duplicate gateway id %s", g.ID)
		}
		p.byID[g.ID] = g
		ids[i] = g.ID
	}
	p.ring = NewRing(ids, cfg.VNodes)

	// One shared transport so connections to each gateway are pooled and reused.
	p.transport = &http.Transport{
		// 500 ms to connect: on loopback or a LAN a healthy gateway accepts in
		// well under a millisecond, so a slow dial means "dead or drowning", and
		// we'd rather move on to the next one than hold the client.
		DialContext: (&net.Dialer{Timeout: 500 * time.Millisecond, KeepAlive: 30 * time.Second}).DialContext,
		// Go's default keeps only 2 idle connections per host, which for a proxy
		// means opening a fresh TCP connection on almost every request under load.
		MaxIdleConns:        1024,
		MaxIdleConnsPerHost: 256,
		IdleConnTimeout:     90 * time.Second,
		// A model answer can legitimately take tens of seconds before the first
		// byte (the gateway's own backend deadline is 90 s).
		ResponseHeaderTimeout: 120 * time.Second,
		// Pass bytes through untouched: no transparent gzip, which would also
		// strip Content-Encoding and buffer the stream.
		DisableCompression: true,
	}
	// Health checks reuse the pool. Timeout = one interval, so a hung gateway
	// counts as a failure before the next round starts.
	p.health = &http.Client{Transport: p.transport, Timeout: cfg.HealthInterval}
	return p, nil
}

func (p *Proxy) logf(format string, args ...any) { p.cfg.Log.Printf(format, args...) }

// ---- choosing gateways -------------------------------------------------------

func (p *Proxy) rotated() []*Gateway {
	n := len(p.gateways)
	start := int(p.rr.Add(1) % uint64(n))
	out := make([]*Gateway, 0, n)
	out = append(out, p.gateways[start:]...)
	return append(out, p.gateways[:start]...)
}

// pick returns gateways to try, in order, and the route actually used (hash
// falls back to round_robin when there's no question to hash).
func (p *Proxy) pick(r *http.Request, body []byte) ([]*Gateway, string) {
	route := p.cfg.Policy
	var order []*Gateway
	switch p.cfg.Policy {
	case "hash":
		if r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/chat/completions") {
			if key, ok := RouteKey(apiKeyOf(r), body); ok {
				for _, id := range p.ring.Order(key) {
					order = append(order, p.byID[id])
				}
				break
			}
		}
		route, order = "round_robin", p.rotated()
	case "round_robin":
		order = p.rotated()
	case "least_conn":
		// Rotate first, then stable-sort: gateways with equal in-flight counts
		// keep the rotated order, so ties are spread instead of all hitting gw-1.
		order = p.rotated()
		load := make(map[*Gateway]int64, len(order))
		for _, g := range order {
			load[g] = g.inflight.Load() // snapshot: the sort needs stable values
		}
		sort.SliceStable(order, func(i, j int) bool { return load[order[i]] < load[order[j]] })
	}
	// Healthy first, unhealthy last (stable). Unhealthy ones aren't dropped:
	// if health checks are wrong, or everything is "down", a last-resort try
	// beats an instant 502.
	out := make([]*Gateway, 0, len(order))
	var down []*Gateway
	for _, g := range order {
		if g.Up() {
			out = append(out, g)
		} else {
			down = append(down, g)
		}
	}
	return append(out, down...), route
}

// ---- forwarding -----------------------------------------------------------------

// Hop-by-hop headers describe one TCP hop, not the request (RFC 9110 7.6.1),
// so a proxy must not forward them.
var hopHeaders = []string{"Connection", "Proxy-Connection", "Keep-Alive", "Proxy-Authenticate",
	"Proxy-Authorization", "Te", "Trailer", "Transfer-Encoding", "Upgrade"}

func copyHeaders(dst, src http.Header) {
	// Headers named in Connection are hop-by-hop too.
	var extra []string
	for _, v := range src.Values("Connection") {
		for _, f := range strings.Split(v, ",") {
			if f = strings.TrimSpace(f); f != "" {
				extra = append(extra, http.CanonicalHeaderKey(f))
			}
		}
	}
	for k, vs := range src {
		skip := false
		for _, h := range hopHeaders {
			if k == h {
				skip = true
				break
			}
		}
		for _, h := range extra {
			if k == h {
				skip = true
				break
			}
		}
		if !skip {
			dst[k] = append([]string(nil), vs...)
		}
	}
}

func (p *Proxy) send(r *http.Request, g *Gateway, body []byte) (*http.Response, error) {
	u := *g.URL
	u.Path = strings.TrimRight(g.URL.Path, "/") + r.URL.Path
	u.RawPath = ""
	u.RawQuery = r.URL.RawQuery
	// The client's context: if the client hangs up, the gateway request is
	// cancelled too, so the gateway stops working on an answer nobody wants.
	out, err := http.NewRequestWithContext(r.Context(), r.Method, u.String(), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	copyHeaders(out.Header, r.Header)
	if ip, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		if prior := r.Header.Get("X-Forwarded-For"); prior != "" {
			ip = prior + ", " + ip
		}
		out.Header.Set("X-Forwarded-For", ip)
	}
	g.inflight.Add(1)
	// RoundTrip, not Client.Do: no redirect following, no cookie jar; the
	// gateway's response goes back to the client exactly as sent.
	resp, err := p.transport.RoundTrip(out)
	if err != nil {
		g.inflight.Add(-1)
		return nil, err
	}
	return resp, nil
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/edge/health":
		p.serveHealth(w)
		return
	case "/edge/status":
		p.serveStatus(w)
		return
	case "/edge/metrics":
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		p.metrics.write(w, p.gateways)
		return
	}

	start := time.Now()
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			p.fail(w, http.StatusRequestEntityTooLarge, "request body is over 8 MB", start)
		} else if r.Context().Err() != nil {
			p.metrics.clientGone.Add(1)
		} else {
			p.fail(w, http.StatusBadRequest, "could not read request body", start)
		}
		return
	}

	order, route := p.pick(r, body)
	attempts := min(len(order), 1+p.cfg.Retries)
	var lastErr error
	for i, g := range order[:attempts] {
		if r.Context().Err() != nil {
			p.metrics.clientGone.Add(1)
			return
		}
		if i > 0 {
			p.metrics.retries.Add(1)
		}
		resp, err := p.send(r, g, body)
		if err != nil {
			if r.Context().Err() != nil { // our own cancellation, not the gateway's fault
				p.metrics.clientGone.Add(1)
				return
			}
			p.metrics.upstreamError(g.ID)
			p.requestFailed(g, err)
			lastErr = err
			continue
		}
		p.relay(w, r, g, resp, i+1, route, start)
		return
	}
	msg := "no gateway answered"
	if lastErr != nil {
		msg = fmt.Sprintf("no gateway answered after %d attempt(s); last error: %v", attempts, lastErr)
	}
	p.fail(w, http.StatusBadGateway, msg, start)
}

// requestFailed feeds a failed proxied request into the health state. Under
// traffic this notices a crash far faster than the next health-check round.
func (p *Proxy) requestFailed(g *Gateway, err error) {
	if errors.Is(err, syscall.ECONNREFUSED) {
		if g.markDown() {
			p.logf("gateway %s DOWN: connection refused on a request", g.ID)
		}
		return
	}
	if changed, _ := g.observe(false, p.cfg.FailAfter, p.cfg.RiseAfter); changed {
		p.logf("gateway %s DOWN: %d request/check failures in a row (last: %v)", g.ID, p.cfg.FailAfter, err)
	}
}

func (p *Proxy) relay(w http.ResponseWriter, r *http.Request, g *Gateway, resp *http.Response,
	attempt int, route string, start time.Time) {
	defer g.inflight.Add(-1)
	defer resp.Body.Close()

	h := w.Header()
	copyHeaders(h, resp.Header)
	h.Set("X-Edge-Gateway", g.ID)
	h.Set("X-Edge-Attempts", strconv.Itoa(attempt))
	h.Set("X-Edge-Route", route)
	w.WriteHeader(resp.StatusCode)
	p.metrics.request(g.ID, resp.StatusCode)

	// 32 KB reads, flushed after each: a read returns as soon as *any* bytes
	// arrive, so each SSE token goes out the moment the gateway sends it rather
	// than waiting for a buffer to fill.
	rc := http.NewResponseController(w)
	buf := make([]byte, 32<<10)
	broken := false
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				p.metrics.clientGone.Add(1)
				break
			}
			if ferr := rc.Flush(); ferr != nil {
				p.metrics.clientGone.Add(1)
				break
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			if r.Context().Err() != nil {
				p.metrics.clientGone.Add(1)
			} else {
				p.metrics.midstream.Add(1)
				p.logf("gateway %s broke mid-response after headers: %v", g.ID, rerr)
				broken = true
			}
			break
		}
	}
	p.metrics.observe(time.Since(start))
	if broken {
		// Abort instead of returning normally. A normal return would write the
		// final empty chunk, and the client would see a truncated answer as a
		// complete one. Aborting resets the connection, so the client sees an
		// error. (ErrAbortHandler is the stdlib's "abort quietly" signal.)
		panic(http.ErrAbortHandler)
	}
}

// fail answers in the gateways' own error shape, so clients parse one format
// whether the error came from a gateway or from the edge.
func (p *Proxy) fail(w http.ResponseWriter, code int, msg string, start time.Time) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": msg, "type": "edge_error"}})
	p.metrics.request("edge", code)
	p.metrics.observe(time.Since(start))
}

// ---- health checks ----------------------------------------------------------------

// RunHealth checks every gateway each interval until ctx is cancelled.
func (p *Proxy) RunHealth(ctx context.Context) {
	t := time.NewTicker(p.cfg.HealthInterval)
	defer t.Stop()
	for {
		p.CheckOnce(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// CheckOnce probes all gateways in parallel (so one hung gateway can't delay
// the verdict on the others) and waits for the round to finish.
func (p *Proxy) CheckOnce(ctx context.Context) {
	var wg sync.WaitGroup
	for _, g := range p.gateways {
		wg.Add(1)
		go func(g *Gateway) {
			defer wg.Done()
			ok, why := p.probe(ctx, g)
			if ctx.Err() != nil {
				return // shutting down; not the gateway's fault
			}
			if changed, up := g.observe(ok, p.cfg.FailAfter, p.cfg.RiseAfter); changed {
				if up {
					p.logf("gateway %s UP: %d health checks passed in a row", g.ID, p.cfg.RiseAfter)
				} else {
					p.logf("gateway %s DOWN: %d health checks failed in a row (last: %s)", g.ID, p.cfg.FailAfter, why)
				}
			}
		}(g)
	}
	wg.Wait()
}

func (p *Proxy) probe(ctx context.Context, g *Gateway) (bool, string) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(g.URL.String(), "/")+"/health", nil)
	if err != nil {
		return false, err.Error()
	}
	resp, err := p.health.Do(req)
	if err != nil {
		return false, err.Error()
	}
	// Drain so the connection goes back to the pool instead of being closed.
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, "status " + strconv.Itoa(resp.StatusCode)
	}
	return true, ""
}

// ---- edge endpoints ----------------------------------------------------------------

func (p *Proxy) upCount() int {
	n := 0
	for _, g := range p.gateways {
		if g.Up() {
			n++
		}
	}
	return n
}

// serveHealth is 200 while at least one gateway is up: then the edge can still
// answer. With zero up it is 503, so a load balancer in front can route away.
func (p *Proxy) serveHealth(w http.ResponseWriter) {
	up := p.upCount()
	code := http.StatusOK
	if up == 0 {
		code = http.StatusServiceUnavailable
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"ok": up > 0, "gateways_up": up, "gateways": len(p.gateways)})
}

func (p *Proxy) serveStatus(w http.ResponseWriter) {
	type gw struct {
		ID       string `json:"id"`
		URL      string `json:"url"`
		Up       bool   `json:"up"`
		Inflight int64  `json:"inflight"`
	}
	out := struct {
		Policy   string `json:"policy"`
		Retries  int    `json:"retries"`
		Gateways []gw   `json:"gateways"`
	}{Policy: p.cfg.Policy, Retries: p.cfg.Retries}
	for _, g := range p.gateways {
		out.Gateways = append(out.Gateways, gw{g.ID, g.URL.String(), g.Up(), g.inflight.Load()})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}
