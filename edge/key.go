package main

// The route key answers one question: "is this the same question as that one?"
// Every copy of a question should reach the same gateway, so a burst of copies
// is merged by that gateway's in-memory single-flight instead of by Redis
// leases polled from three gateways.
//
// It only needs to be *close* to the gateway's cache key, not identical:
//   - The gateway also applies Unicode NFKC normalization; Go's standard library
//     has no NFKC, so two questions that differ only in Unicode form get
//     different route keys here.
//   - The gateway's namespace includes sampling params (temperature, max_tokens,
//     ...); the route key doesn't, so two requests the gateway treats as different
//     may share a gateway. That only costs a little load balance.
//
// A mismatch is never a correctness problem. If two equal questions land on
// different gateways, Redis coalescing still merges them across gateways, just
// with more round trips. That's the whole reason the key can be approximate.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"strings"
)

// hash64 is the first 8 bytes of sha256, big-endian. Used for both ring points
// and route keys, so they live in the same 64-bit space.
func hash64(s string) uint64 {
	sum := sha256.Sum256([]byte(s))
	return binary.BigEndian.Uint64(sum[:8])
}

type chatBody struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	} `json:"messages"`
}

// contentText flattens OpenAI message content: either a plain string or a list
// of {type, text} parts. Parts are joined with no separator, exactly like the
// gateway's message_text(), so both shapes of the same text agree.
func contentText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			b.WriteString(p.Text)
		}
		return b.String()
	}
	return ""
}

// normalize lowercases and collapses whitespace (strings.Fields also trims), so
// "How do I X?" and "how do i  x?" route together, as they hit together.
func normalize(s string) string {
	return strings.Join(strings.Fields(strings.ToLower(s)), " ")
}

// apiKeyOf returns the caller's API key. It is part of the route key because
// the gateway never shares answers across tenants; two tenants asking the same
// question aren't duplicates of each other.
func apiKeyOf(r *http.Request) string {
	if a := r.Header.Get("Authorization"); len(a) > 7 && strings.EqualFold(a[:7], "bearer ") {
		return strings.TrimSpace(a[7:])
	}
	return r.Header.Get("X-Api-Key")
}

// RouteKey hashes (api key, model, every message's role and normalized text).
// ok is false when the body isn't JSON or has no messages: there is no
// question to keep together, so the caller falls back to round robin.
func RouteKey(apiKey string, body []byte) (key uint64, ok bool) {
	var b chatBody
	if err := json.Unmarshal(body, &b); err != nil || len(b.Messages) == 0 {
		return 0, false
	}
	h := sha256.New()
	// NUL separators keep field boundaries unambiguous ("ab"+"c" != "a"+"bc").
	write := func(s string) { h.Write([]byte(s)); h.Write([]byte{0}) }
	write(apiKey)
	write(b.Model)
	for _, m := range b.Messages {
		write(m.Role)
		write(normalize(contentText(m.Content)))
	}
	return binary.BigEndian.Uint64(h.Sum(nil)[:8]), true
}
