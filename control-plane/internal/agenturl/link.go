package agenturl

import (
	"context"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

// ── A NODE WITH NO ADDRESS, REACHED DOWN ITS LINK ───────────────────────────
//
// A node that opens the node link (internal/nodelink) and has no port anyone
// can dial registers a base_url on the reserved host "<node_id>.nodelink"
// (LinkHost). Every request the control plane sends a node — a dispatch, a
// nested call, a cancel, a steer, a health probe — goes through NewClient, and
// a request for a link host is handed to the link carrier instead of being
// dialed. THE LINK IS A CARRIER: the node answers the same request on its own
// handler and the caller reads the same response, so no caller learns which
// carrier brought it.

// LinkHostSuffix marks a base_url host that is reached only down a node link.
const LinkHostSuffix = ".nodelink"

// LinkHost is the base_url host a link-only node registers: node_id.nodelink.
func LinkHost(nodeID string) string { return nodeID + LinkHostSuffix }

// LinkCarrier carries one HTTP request to a node down its link.
type LinkCarrier interface {
	RoundTripLink(node string, req *http.Request) (*http.Response, error)
}

var carrier atomic.Value // holds carrierBox

type carrierBox struct{ c LinkCarrier }

// SetLinkCarrier installs the control plane's link hub as the carrier.
func SetLinkCarrier(c LinkCarrier) { carrier.Store(carrierBox{c}) }

func carrierInstalled() bool {
	box, _ := carrier.Load().(carrierBox)
	return box.c != nil
}

// liveCarrier is a carrier that can say whether a node is linked now.
type liveCarrier interface {
	Live(node string) bool
}

// LinkLive says node holds a live link to this control plane now. A node
// that does is reachable whatever its last HTTP health probe said.
func LinkLive(node string) bool {
	box, _ := carrier.Load().(carrierBox)
	lc, ok := box.c.(liveCarrier)
	return ok && lc.Live(node)
}

// LinkNode is the node a URL host names when it is a link host.
func LinkNode(host string) (string, bool) {
	host = strings.ToLower(strings.TrimSpace(host))
	if i := strings.LastIndexByte(host, ':'); i >= 0 && !strings.Contains(host[i:], "]") {
		host = host[:i]
	}
	if !strings.HasSuffix(host, LinkHostSuffix) {
		return "", false
	}
	node := strings.TrimSuffix(host, LinkHostSuffix)
	return node, node != ""
}

// linkAware sends a link host's requests to the carrier and every other
// request to base.
type linkAware struct{ base http.RoundTripper }

func (l linkAware) RoundTrip(req *http.Request) (*http.Response, error) {
	if node, ok := LinkNode(req.URL.Host); ok {
		if box, _ := carrier.Load().(carrierBox); box.c != nil {
			return box.c.RoundTripLink(node, req)
		}
	}
	return l.base.RoundTrip(req)
}

// InstanceCarrier owns execution placement below public node.reasoner targets.
type InstanceCarrier interface {
	RegisterInstance(context.Context, *types.AgentNode) error
	RenewInstance(context.Context, string, string, string, time.Duration) (string, error)
	AssignExecution(context.Context, *types.Execution) (string, string, error)
	ReleaseAssignment(context.Context, string, string)
}

func instances() InstanceCarrier {
	box, _ := carrier.Load().(carrierBox)
	c, _ := box.c.(InstanceCarrier)
	return c
}
func RegisterInstance(ctx context.Context, a *types.AgentNode) error {
	if c := instances(); c != nil {
		return c.RegisterInstance(ctx, a)
	}
	return nil
}
func RenewInstance(ctx context.Context, node, id, phase string, ttl time.Duration) (string, error) {
	if c := instances(); c != nil {
		return c.RenewInstance(ctx, node, id, phase, ttl)
	}
	return phase, nil
}
func AssignExecution(ctx context.Context, e *types.Execution) (string, string, error) {
	if c := instances(); c != nil {
		return c.AssignExecution(ctx, e)
	}
	return e.InstanceID, "", nil
}
func ReleaseAssignment(ctx context.Context, node, exec string) {
	if c := instances(); c != nil {
		c.ReleaseAssignment(ctx, node, exec)
	}
}

func CheckInstance(node, id string) error {
	box, _ := carrier.Load().(carrierBox)
	if c, ok := box.c.(interface{ CheckInstance(string, string) error }); ok {
		return c.CheckInstance(node, id)
	}
	return nil
}

func InstanceEndpoint(node, id string) string {
	box, _ := carrier.Load().(carrierBox)
	if c, ok := box.c.(interface{ InstanceEndpoint(string, string) string }); ok {
		return c.InstanceEndpoint(node, id)
	}
	return ""
}

func HasInstances(node string) bool {
	box, _ := carrier.Load().(carrierBox)
	if c, ok := box.c.(interface{ HasInstances(string) bool }); ok {
		return c.HasInstances(node)
	}
	return false
}

func HasReadyInstance(node string) bool {
	box, _ := carrier.Load().(carrierBox)
	if c, ok := box.c.(interface{ HasReadyInstance(string) bool }); ok {
		return c.HasReadyInstance(node)
	}
	return false
}
