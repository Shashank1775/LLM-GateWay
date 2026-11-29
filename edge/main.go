// Command edge is the front door of the llm-gateway cluster: one address for
// clients, consistent-hash routing to the gateways, retries on gateway death,
// and streaming pass-through.
//
//	bin/edge -listen 127.0.0.1:8000 \
//	         -gateways gw-1=http://127.0.0.1:8001,gw-2=http://127.0.0.1:8002 \
//	         -policy hash
//
// Why Go for this piece: a proxy is mostly waiting on sockets. Goroutines make
// each connection a cheap blocking-style function (a few KB of stack, scheduled
// onto epoll/kqueue by the runtime), net/http is production grade, and the
// result is one static binary with no runtime to install.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func parseGateways(s string) ([]*Gateway, error) {
	var out []*Gateway
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, u, ok := strings.Cut(part, "=")
		if !ok {
			return nil, fmt.Errorf("gateway %q: want id=url", part)
		}
		g, err := NewGateway(strings.TrimSpace(id), strings.TrimSpace(u))
		if err != nil {
			return nil, err
		}
		out = append(out, g)
	}
	return out, nil
}

func main() {
	listen := flag.String("listen", "127.0.0.1:8000", "address to listen on")
	gateways := flag.String("gateways", "", "comma-separated id=url list, e.g. gw-1=http://127.0.0.1:8001")
	policy := flag.String("policy", "hash", "hash | round_robin | least_conn")
	retries := flag.Int("retries", 2, "extra gateways to try when one gives no response")
	vnodes := flag.Int("vnodes", 64, "ring points per gateway")
	interval := flag.Duration("health-interval", 500*time.Millisecond, "time between health-check rounds")
	failAfter := flag.Int("fail-after", 2, "consecutive failures before a gateway is taken out")
	riseAfter := flag.Int("rise-after", 2, "consecutive passes before it is put back")
	flag.Parse()

	logger := log.New(os.Stderr, "edge ", log.LstdFlags|log.Lmicroseconds)
	gws, err := parseGateways(*gateways)
	if err != nil {
		logger.Fatal(err)
	}
	p, err := NewProxy(gws, Config{Policy: *policy, Retries: *retries, VNodes: *vnodes,
		HealthInterval: *interval, FailAfter: *failAfter, RiseAfter: *riseAfter, Log: logger})
	if err != nil {
		logger.Fatal(err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	go p.RunHealth(ctx)

	srv := &http.Server{
		Addr:    *listen,
		Handler: p,
		// Bound slow header senders; no WriteTimeout, because an SSE stream can
		// legitimately run for minutes.
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	ids := make([]string, len(gws))
	for i, g := range gws {
		ids[i] = g.ID
	}
	logger.Printf("listening on %s, policy=%s, retries=%d, gateways=%s", *listen, *policy, *retries, strings.Join(ids, ","))

	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			logger.Fatal(err)
		}
	case <-ctx.Done():
		// Graceful: stop accepting, let in-flight requests (including streams)
		// finish for up to 30 s, then exit.
		logger.Printf("shutting down")
		sctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := srv.Shutdown(sctx); err != nil {
			logger.Printf("shutdown: %v", err)
		}
	}
}
