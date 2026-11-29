package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// upstream is a fake gateway that answers with its own id.
func upstream(t *testing.T, id string) *httptest.Server {
	t.Helper()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"gw":%q}`, id)
	}))
	t.Cleanup(s.Close)
	return s
}

func newProxy(t *testing.T, policy string, urls map[string]string, order ...string) *Proxy {
	t.Helper()
	var gws []*Gateway
	for _, id := range order {
		g, err := NewGateway(id, urls[id])
		if err != nil {
			t.Fatal(err)
		}
		gws = append(gws, g)
	}
	p, err := NewProxy(gws, Config{Policy: policy, Retries: 2, VNodes: 64,
		HealthInterval: 200 * time.Millisecond, FailAfter: 2, RiseAfter: 2})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func chat(q string) string {
	b, _ := json.Marshal(map[string]any{"model": "mock-model",
		"messages": []map[string]any{{"role": "user", "content": q}}})
	return string(b)
}

func post(t *testing.T, url, body string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer sk-test")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// 1. Every gateway exactly once, stable for the same key.
func TestRingOrderCompleteAndStable(t *testing.T) {
	ids := []string{"gw-1", "gw-2", "gw-3", "gw-4"}
	r := NewRing(ids, 64)
	for k := uint64(0); k < 1000; k++ {
		key := hash64(fmt.Sprint("key-", k))
		a, b := r.Order(key), NewRing(ids, 64).Order(key)
		if len(a) != len(ids) {
			t.Fatalf("order %v has %d entries, want %d", a, len(a), len(ids))
		}
		seen := map[string]bool{}
		for i, id := range a {
			if seen[id] {
				t.Fatalf("duplicate %s in %v", id, a)
			}
			seen[id] = true
			if b[i] != id {
				t.Fatalf("unstable order: %v vs %v", a, b)
			}
		}
	}
}

// 2. Removing one of 3 gateways moves only its keys, and it owned about a third.
func TestRingRemovalMovesOnlyOwnedKeys(t *testing.T) {
	before := NewRing([]string{"gw-1", "gw-2", "gw-3"}, 64)
	after := NewRing([]string{"gw-1", "gw-3"}, 64)
	const n = 10000
	owned := 0
	for i := 0; i < n; i++ {
		key := hash64(fmt.Sprint("q-", i))
		was, now := before.Order(key)[0], after.Order(key)[0]
		if was == "gw-2" {
			owned++
			continue
		}
		if was != now {
			t.Fatalf("key %d moved %s -> %s though gw-2 didn't own it", i, was, now)
		}
	}
	share := float64(owned) / n
	t.Logf("gw-2 owned %.1f%% of keys", share*100)
	if share < 0.25 || share > 0.42 {
		t.Fatalf("gw-2 owned %.1f%%, want roughly a third", share*100)
	}
}

// 3. Route key normalization and separation.
func TestRouteKey(t *testing.T) {
	k := func(apiKey, body string) uint64 {
		key, ok := RouteKey(apiKey, []byte(body))
		if !ok {
			t.Fatalf("no key for %s", body)
		}
		return key
	}
	base := k("sk-a", `{"model":"m","messages":[{"role":"user","content":"How do I reverse a list?"}]}`)
	if got := k("sk-a", `{"model":"m","messages":[{"role":"user","content":"  how DO i   reverse a list? "}]}`); got != base {
		t.Error("case/whitespace changed the key")
	}
	if got := k("sk-a", `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"How do I "},{"type":"text","text":"reverse a list?"}]}]}`); got != base {
		t.Error("content-parts shape changed the key")
	}
	if got := k("sk-b", `{"model":"m","messages":[{"role":"user","content":"How do I reverse a list?"}]}`); got == base {
		t.Error("different API keys share a key")
	}
	if got := k("sk-a", `{"model":"m2","messages":[{"role":"user","content":"How do I reverse a list?"}]}`); got == base {
		t.Error("different models share a key")
	}
	for _, bad := range []string{"not json", `{"model":"m","messages":[]}`, ""} {
		if _, ok := RouteKey("sk-a", []byte(bad)); ok {
			t.Errorf("got a key for %q", bad)
		}
	}
}

// 4. hash policy: all copies of a question on one gateway; questions spread.
func TestHashKeepsCopiesTogether(t *testing.T) {
	urls := map[string]string{}
	for _, id := range []string{"gw-1", "gw-2", "gw-3"} {
		urls[id] = upstream(t, id).URL
	}
	edge := httptest.NewServer(newProxy(t, "hash", urls, "gw-1", "gw-2", "gw-3"))
	defer edge.Close()

	where := map[int]string{}
	used := map[string]bool{}
	for c := 0; c < 5; c++ {
		for q := 0; q < 30; q++ {
			text := fmt.Sprintf("Question number %d about raft", q)
			if c%2 == 1 { // copies differ in case and spacing, like real users
				text = "  " + strings.ToUpper(text) + "   "
			}
			resp := post(t, edge.URL, chat(text))
			gw := resp.Header.Get("X-Edge-Gateway")
			resp.Body.Close()
			if resp.StatusCode != 200 || resp.Header.Get("X-Edge-Route") != "hash" {
				t.Fatalf("status %d route %q", resp.StatusCode, resp.Header.Get("X-Edge-Route"))
			}
			if prev, ok := where[q]; ok && prev != gw {
				t.Fatalf("question %d went to %s and %s", q, prev, gw)
			}
			where[q] = gw
			used[gw] = true
		}
	}
	if len(used) < 2 {
		t.Fatalf("30 questions all went to %v", used)
	}
}

// 5. A dead gateway: every request still succeeds, via retries.
func TestDeadGatewayRetried(t *testing.T) {
	dead := httptest.NewServer(http.NotFoundHandler())
	deadURL := dead.URL
	dead.Close() // port now refuses connections, like a SIGKILLed process
	urls := map[string]string{"gw-1": upstream(t, "gw-1").URL, "gw-2": deadURL, "gw-3": upstream(t, "gw-3").URL}
	p := newProxy(t, "hash", urls, "gw-1", "gw-2", "gw-3")
	edge := httptest.NewServer(p)
	defer edge.Close()

	for q := 0; q < 30; q++ {
		resp := post(t, edge.URL, chat(fmt.Sprint("question ", q)))
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("status %d: %s", resp.StatusCode, body)
		}
		if gw := resp.Header.Get("X-Edge-Gateway"); gw == "gw-2" {
			t.Fatal("answered by the dead gateway")
		}
	}
	if p.byID["gw-2"].Up() {
		t.Fatal("dead gateway still in rotation")
	}
	if p.metrics.retries.Load() == 0 {
		t.Fatal("expected at least one retry")
	}
	t.Logf("retries: %d", p.metrics.retries.Load())
}

// 6. Everything down: 502 in the gateways' error shape.
func TestAllDown502(t *testing.T) {
	urls := map[string]string{}
	for _, id := range []string{"gw-1", "gw-2"} {
		s := httptest.NewServer(http.NotFoundHandler())
		urls[id] = s.URL
		s.Close()
	}
	edge := httptest.NewServer(newProxy(t, "hash", urls, "gw-1", "gw-2"))
	defer edge.Close()
	resp := post(t, edge.URL, chat("anyone there?"))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status %d, want 502", resp.StatusCode)
	}
	var e struct {
		Error struct{ Message, Type string } `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&e); err != nil || e.Error.Type != "edge_error" {
		t.Fatalf("bad error body: %+v (%v)", e, err)
	}
}

// 7. SSE events are not held back by the edge.
func TestStreamingNotBuffered(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		fmt.Fprint(w, "data: one\n\n")
		w.(http.Flusher).Flush()
		time.Sleep(300 * time.Millisecond)
		fmt.Fprint(w, "data: two\n\n")
	}))
	defer up.Close()
	edge := httptest.NewServer(newProxy(t, "hash", map[string]string{"gw-1": up.URL}, "gw-1"))
	defer edge.Close()

	start := time.Now()
	resp := post(t, edge.URL, chat("stream please"))
	defer resp.Body.Close()
	br := bufio.NewReader(resp.Body)
	first, err := br.ReadString('\n')
	firstAt := time.Since(start)
	if err != nil || first != "data: one\n" {
		t.Fatalf("first line %q, err %v", first, err)
	}
	if firstAt >= 200*time.Millisecond {
		t.Fatalf("first event took %v; the edge buffered it", firstAt)
	}
	rest, _ := io.ReadAll(br)
	if !strings.Contains(string(rest), "data: two") {
		t.Fatalf("second event missing: %q", rest)
	}
	t.Logf("first event after %v, whole stream after %v", firstAt, time.Since(start))
}

// 8. Hysteresis: 2 fails to go down, 2 passes to come back.
func TestHealthHysteresis(t *testing.T) {
	var healthy atomic.Bool
	healthy.Store(true)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !healthy.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer s.Close()
	p := newProxy(t, "hash", map[string]string{"gw-1": s.URL}, "gw-1")
	g := p.byID["gw-1"]
	ctx := context.Background()

	steps := []struct {
		healthy bool
		wantUp  bool
		what    string
	}{
		{false, true, "one failed check keeps it in"},
		{false, false, "two failed checks take it out"},
		{true, false, "one pass keeps it out"},
		{true, true, "two passes bring it back"},
	}
	for _, st := range steps {
		healthy.Store(st.healthy)
		p.CheckOnce(ctx)
		if g.Up() != st.wantUp {
			t.Fatalf("%s: up=%v", st.what, g.Up())
		}
	}
}
