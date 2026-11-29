package main

// Prometheus text exposition, written by hand. The format is a few lines of
// "name{labels} value", so a client library would be a dependency for very
// little; the Python gateways expose the same format, so one scraper reads both.

import (
	"fmt"
	"io"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

var latencyBuckets = []float64{0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30}

type reqKey struct{ gateway, code string }

type Metrics struct {
	retries    atomic.Uint64 // extra attempts on another gateway
	clientGone atomic.Uint64 // client disconnected before we finished
	midstream  atomic.Uint64 // gateway broke after headers were sent (can't retry)

	mu             sync.Mutex
	requests       map[reqKey]uint64
	upstreamErrors map[string]uint64
	bucketCounts   []uint64 // non-cumulative; summed when written
	latencySum     float64
	latencyCount   uint64
}

func NewMetrics() *Metrics {
	return &Metrics{
		requests:       map[reqKey]uint64{},
		upstreamErrors: map[string]uint64{},
		bucketCounts:   make([]uint64, len(latencyBuckets)),
	}
}

func (m *Metrics) request(gateway string, code int) {
	m.mu.Lock()
	m.requests[reqKey{gateway, fmt.Sprint(code)}]++
	m.mu.Unlock()
}

func (m *Metrics) upstreamError(gateway string) {
	m.mu.Lock()
	m.upstreamErrors[gateway]++
	m.mu.Unlock()
}

func (m *Metrics) observe(d time.Duration) {
	s := d.Seconds()
	m.mu.Lock()
	for i, b := range latencyBuckets {
		if s <= b {
			m.bucketCounts[i]++
			break
		}
	}
	m.latencySum += s
	m.latencyCount++
	m.mu.Unlock()
}

// write renders everything. Gauges (up, in-flight) are read live from the
// gateways rather than stored, so they can never drift from the real state.
func (m *Metrics) write(w io.Writer, gws []*Gateway) {
	m.mu.Lock()
	defer m.mu.Unlock()

	fmt.Fprintln(w, "# HELP edge_requests_total Responses sent to clients, by gateway and status code.")
	fmt.Fprintln(w, "# TYPE edge_requests_total counter")
	keys := make([]reqKey, 0, len(m.requests))
	for k := range m.requests {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].gateway != keys[j].gateway {
			return keys[i].gateway < keys[j].gateway
		}
		return keys[i].code < keys[j].code
	})
	for _, k := range keys {
		fmt.Fprintf(w, "edge_requests_total{gateway=%q,code=%q} %d\n", k.gateway, k.code, m.requests[k])
	}

	fmt.Fprintln(w, "# HELP edge_upstream_errors_total Requests a gateway failed to answer at all (no response headers).")
	fmt.Fprintln(w, "# TYPE edge_upstream_errors_total counter")
	ids := make([]string, 0, len(m.upstreamErrors))
	for id := range m.upstreamErrors {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		fmt.Fprintf(w, "edge_upstream_errors_total{gateway=%q} %d\n", id, m.upstreamErrors[id])
	}

	for _, c := range []struct {
		name, help string
		v          uint64
	}{
		{"edge_retries_total", "Extra attempts sent to another gateway.", m.retries.Load()},
		{"edge_client_gone_total", "Requests abandoned because the client disconnected.", m.clientGone.Load()},
		{"edge_midstream_errors_total", "Responses cut off because the gateway failed after sending headers.", m.midstream.Load()},
	} {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s counter\n%s %d\n", c.name, c.help, c.name, c.name, c.v)
	}

	fmt.Fprintln(w, "# HELP edge_gateway_up 1 if the gateway is in rotation.")
	fmt.Fprintln(w, "# TYPE edge_gateway_up gauge")
	for _, g := range gws {
		up := 0
		if g.Up() {
			up = 1
		}
		fmt.Fprintf(w, "edge_gateway_up{gateway=%q} %d\n", g.ID, up)
	}
	fmt.Fprintln(w, "# HELP edge_inflight Requests currently being proxied to the gateway.")
	fmt.Fprintln(w, "# TYPE edge_inflight gauge")
	for _, g := range gws {
		fmt.Fprintf(w, "edge_inflight{gateway=%q} %d\n", g.ID, g.inflight.Load())
	}

	fmt.Fprintln(w, "# HELP edge_request_seconds Time from request received to last byte sent (whole stream for SSE).")
	fmt.Fprintln(w, "# TYPE edge_request_seconds histogram")
	var cum uint64
	for i, b := range latencyBuckets {
		cum += m.bucketCounts[i]
		fmt.Fprintf(w, "edge_request_seconds_bucket{le=\"%g\"} %d\n", b, cum)
	}
	fmt.Fprintf(w, "edge_request_seconds_bucket{le=\"+Inf\"} %d\n", m.latencyCount)
	fmt.Fprintf(w, "edge_request_seconds_sum %g\n", m.latencySum)
	fmt.Fprintf(w, "edge_request_seconds_count %d\n", m.latencyCount)
}
