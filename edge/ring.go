package main

// Consistent-hash ring over the gateways: the same idea the gateways use to
// place namespaces on cache nodes (llmgw/gateway/ring.py), here used to place
// questions on gateways.
//
// The ring always contains every configured gateway; health doesn't rebuild
// it. Order() returns the owner first and then the rest clockwise, and the
// proxy moves unhealthy gateways to the back. So when a gateway dies, each of
// its keys goes to the next gateway clockwise, and nobody else's keys move:
// exactly the "removing a node only moves its keys" property, with no rebuild.

import (
	"sort"
	"strconv"
)

type point struct {
	hash uint64
	id   string
}

type Ring struct {
	points []point // sorted by hash
	n      int     // distinct gateways
}

// NewRing puts vnodes points per gateway at hash64(id + "#" + i). Many points
// per gateway even out the gaps between them; with one point each, a gateway
// can easily own twice its share.
func NewRing(ids []string, vnodes int) *Ring {
	if vnodes < 1 {
		vnodes = 1
	}
	pts := make([]point, 0, len(ids)*vnodes)
	for _, id := range ids {
		for i := 0; i < vnodes; i++ {
			pts = append(pts, point{hash64(id + "#" + strconv.Itoa(i)), id})
		}
	}
	// Tie-break on id so the order is identical on every edge instance even in
	// the (astronomically unlikely) case of two equal hashes.
	sort.Slice(pts, func(i, j int) bool {
		if pts[i].hash != pts[j].hash {
			return pts[i].hash < pts[j].hash
		}
		return pts[i].id < pts[j].id
	})
	seen := map[string]bool{}
	for _, id := range ids {
		seen[id] = true
	}
	return &Ring{points: pts, n: len(seen)}
}

// Order returns every gateway exactly once: the owner of key first (the first
// point at or after key, wrapping around), then the others in clockwise order.
// The tail is the failover order, so retries also stay consistent per key.
func (r *Ring) Order(key uint64) []string {
	if len(r.points) == 0 {
		return nil
	}
	start := sort.Search(len(r.points), func(i int) bool { return r.points[i].hash >= key })
	out := make([]string, 0, r.n)
	seen := make(map[string]bool, r.n)
	for i := 0; i < len(r.points) && len(out) < r.n; i++ {
		p := r.points[(start+i)%len(r.points)]
		if !seen[p.id] {
			seen[p.id] = true
			out = append(out, p.id)
		}
	}
	return out
}
