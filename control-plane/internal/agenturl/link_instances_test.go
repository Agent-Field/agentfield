package agenturl

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/stretchr/testify/require"
)

// plainCarrier carries requests only: it knows nothing of instances or liveness.
type plainCarrier struct{ nodes []string }

func (p *plainCarrier) RoundTripLink(node string, req *http.Request) (*http.Response, error) {
	p.nodes = append(p.nodes, node)
	return &http.Response{StatusCode: 204, Header: http.Header{}, Request: req}, nil
}

// instanceTestCarrier also places executions and reports instance facts.
type instanceTestCarrier struct {
	plainCarrier
	registered []string
	renewed    []string
	released   []string
	err        error
}

func (c *instanceTestCarrier) RegisterInstance(_ context.Context, a *types.AgentNode) error {
	c.registered = append(c.registered, a.InstanceID)
	return c.err
}
func (c *instanceTestCarrier) RenewInstance(_ context.Context, node, id, phase string, _ time.Duration) (string, error) {
	c.renewed = append(c.renewed, node+"/"+id+"/"+phase)
	return "agg-" + phase, c.err
}
func (c *instanceTestCarrier) AssignExecution(_ context.Context, e *types.Execution) (string, string, error) {
	return "boot-9", "ep", c.err
}
func (c *instanceTestCarrier) ReleaseAssignment(_ context.Context, node, exec string) {
	c.released = append(c.released, node+"/"+exec)
}
func (c *instanceTestCarrier) CheckInstance(node, id string) error {
	if id == "bad" {
		return errors.New("instance lost")
	}
	return nil
}
func (c *instanceTestCarrier) InstanceEndpoint(node, id string) string {
	return "http://" + id + "." + node + ".test"
}
func (c *instanceTestCarrier) HasInstances(node string) bool     { return node == "pooled" }
func (c *instanceTestCarrier) HasReadyInstance(node string) bool { return node == "pooled" }
func (c *instanceTestCarrier) Live(node string) bool             { return node == "live" }

func TestInstanceHelpersAreNoOpsWithoutACarrier(t *testing.T) {
	SetLinkCarrier(nil)
	ctx := context.Background()
	require.False(t, LinkLive("live"))
	require.NoError(t, RegisterInstance(ctx, &types.AgentNode{ID: "n", InstanceID: "b"}))
	phase, err := RenewInstance(ctx, "n", "b", "ready", time.Second)
	require.NoError(t, err)
	require.Equal(t, "ready", phase, "no carrier: the phase passes through")
	id, ep, err := AssignExecution(ctx, &types.Execution{InstanceID: "kept"})
	require.NoError(t, err)
	require.Equal(t, "kept", id)
	require.Empty(t, ep)
	ReleaseAssignment(ctx, "n", "e") // must not panic
	require.NoError(t, CheckInstance("n", "bad"))
	require.Empty(t, InstanceEndpoint("n", "b"))
	require.False(t, HasInstances("pooled"))
	require.False(t, HasReadyInstance("pooled"))
}

func TestInstanceHelpersWithACarrierThatKnowsNoInstances(t *testing.T) {
	c := &plainCarrier{}
	SetLinkCarrier(c)
	defer SetLinkCarrier(nil)
	ctx := context.Background()
	require.True(t, carrierInstalled())
	require.False(t, LinkLive("live"), "a carrier that cannot say is never live")
	require.NoError(t, RegisterInstance(ctx, &types.AgentNode{ID: "n"}))
	phase, err := RenewInstance(ctx, "n", "b", "draining", time.Second)
	require.NoError(t, err)
	require.Equal(t, "draining", phase)
	id, _, err := AssignExecution(ctx, &types.Execution{InstanceID: "kept"})
	require.NoError(t, err)
	require.Equal(t, "kept", id)
	require.NoError(t, CheckInstance("n", "bad"))
	require.Empty(t, InstanceEndpoint("n", "b"))
	require.False(t, HasInstances("pooled"))
	require.False(t, HasReadyInstance("pooled"))
}

func TestInstanceHelpersDelegateToTheCarrierAndSurfaceItsErrors(t *testing.T) {
	c := &instanceTestCarrier{}
	SetLinkCarrier(c)
	defer SetLinkCarrier(nil)
	ctx := context.Background()

	require.True(t, LinkLive("live"))
	require.False(t, LinkLive("other"))
	require.NoError(t, RegisterInstance(ctx, &types.AgentNode{ID: "n", InstanceID: "b1"}))
	require.Equal(t, []string{"b1"}, c.registered)
	phase, err := RenewInstance(ctx, "n", "b1", "ready", time.Second)
	require.NoError(t, err)
	require.Equal(t, "agg-ready", phase)
	require.Equal(t, []string{"n/b1/ready"}, c.renewed)
	id, _, err := AssignExecution(ctx, &types.Execution{})
	require.NoError(t, err)
	require.Equal(t, "boot-9", id)
	ReleaseAssignment(ctx, "n", "e1")
	require.Equal(t, []string{"n/e1"}, c.released)
	require.NoError(t, CheckInstance("n", "good"))
	require.EqualError(t, CheckInstance("n", "bad"), "instance lost")
	require.Equal(t, "http://b1.n.test", InstanceEndpoint("n", "b1"))
	require.True(t, HasInstances("pooled"))
	require.False(t, HasInstances("solo"))
	require.True(t, HasReadyInstance("pooled"))
	require.False(t, HasReadyInstance("solo"))

	c.err = errors.New("pool closed")
	require.EqualError(t, RegisterInstance(ctx, &types.AgentNode{}), "pool closed")
	_, err = RenewInstance(ctx, "n", "b1", "ready", time.Second)
	require.EqualError(t, err, "pool closed")
	_, _, err = AssignExecution(ctx, &types.Execution{})
	require.EqualError(t, err, "pool closed")
}

func TestLinkAwareRoutesLinkHostsToTheCarrierAndFallsBackOtherwise(t *testing.T) {
	var base int
	rt := linkAware{base: roundTripFn(func(*http.Request) (*http.Response, error) {
		base++
		return &http.Response{StatusCode: 200, Header: http.Header{}}, nil
	})}
	req, _ := http.NewRequest(http.MethodGet, "http://worker.nodelink:80/x", nil)

	SetLinkCarrier(nil)
	res, err := rt.RoundTrip(req)
	require.NoError(t, err)
	require.Equal(t, 200, res.StatusCode, "no carrier installed: the base transport answers")
	require.Equal(t, 1, base)

	c := &plainCarrier{}
	SetLinkCarrier(c)
	defer SetLinkCarrier(nil)
	res, err = rt.RoundTrip(req)
	require.NoError(t, err)
	require.Equal(t, 204, res.StatusCode)
	require.Equal(t, []string{"worker"}, c.nodes)

	plain, _ := http.NewRequest(http.MethodGet, "http://example.com/x", nil)
	_, err = rt.RoundTrip(plain)
	require.NoError(t, err)
	require.Equal(t, 2, base)
	require.Equal(t, []string{"worker"}, c.nodes, "an ordinary host never reaches the carrier")
}

func TestLinkNodeAndLinkHost(t *testing.T) {
	require.Equal(t, "worker.nodelink", LinkHost("worker"))
	for host, want := range map[string]string{"worker.nodelink": "worker", " Worker.NodeLink:8080 ": "worker"} {
		node, ok := LinkNode(host)
		require.True(t, ok, host)
		require.Equal(t, want, node)
	}
	for _, host := range []string{".nodelink", "example.com", "worker.nodelink.evil.com"} {
		_, ok := LinkNode(host)
		require.False(t, ok, host)
	}
}

type roundTripFn func(*http.Request) (*http.Response, error)

func (f roundTripFn) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
