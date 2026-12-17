package nodelink

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/Agent-Field/agentfield/control-plane/pkg/types"
	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"
)

// Dispatch is a dispatch delivery's payload: the HTTP dispatch's body and
// headers, unchanged.
type Dispatch struct {
	Reasoner string
	Input    json.RawMessage
	Headers  map[string]string
}

// HTTPRequest is an http delivery's request: method, path with query,
// headers and body.
type HTTPRequest struct {
	Method  string
	Path    string
	Headers map[string]string
	Body    []byte
}

// Outcome is how a delivery ended: the node's ack, or expiry.
type Outcome struct {
	Outcome string
	Result  json.RawMessage
	Error   string
}

// Delivery is one thing the control plane sends down a node's link.
type Delivery struct {
	InstanceID string

	Kind        string
	ExecutionID string
	// Dedupe is the trigger's idempotency key, carried to the node so it can
	// dedupe on it as well as on the execution id.
	Dedupe   string
	Dispatch *Dispatch
	Reason   string
	// Message is a steer delivery's note.
	Message string
	// HTTP is an http delivery's request.
	HTTP *HTTPRequest
	// TTL is how long the delivery waits for an ack; zero is the kind's
	// default (dispatch 10 minutes, cancel 1 hour).
	TTL time.Duration
	// OnSettle runs once, on the first ack or on expiry. nil is fine.
	OnSettle func(Outcome)
}

type pending struct {
	id         string
	node       string
	d          Delivery
	sentAt     time.Time
	tries      int
	expires    time.Time
	settled    bool
	generation string
}

type agentGetter interface {
	GetAgent(ctx context.Context, id string) (*types.AgentNode, error)
}

// Hub holds every live link and every delivery waiting on one.
type Hub struct {
	// Router is the control plane's own router; up-frames re-enter it.
	Router http.Handler
	// APIKey is the control plane's API key: a node may authenticate with it,
	// and re-entered up-frames carry it.
	APIKey string
	// InternalToken is the control plane's internal token; a node may
	// authenticate with it too.
	InternalToken string
	// Agents is where a link's node must already be registered.
	Agents agentGetter
	// Pipe serves the harness-entry frames (pipe.go). nil refuses them.
	Pipe *Pipe

	// RedeliverAfter is how long a sent delivery waits for its ack before it
	// is sent again (default 30s). PingEvery and PongWait are the WebSocket
	// keepalive (default 20s and 45s). Sweep is the outbox's tick (1s).
	RedeliverAfter time.Duration
	PingEvery      time.Duration
	PongWait       time.Duration
	Sweep          time.Duration

	poolMu      sync.Mutex
	pools       map[string]*instancePool
	poolErr     error
	mu          sync.Mutex
	links       map[string]*link
	activeLinks map[*link]struct{}
	queue       map[string][]*pending
	byID        map[string]*pending
	once        sync.Once
	stopCh      chan struct{}
	wg          sync.WaitGroup
}

type link struct {
	id       string
	node     string
	instance string
	version  string
	accepts  map[string]bool
	conn     *websocket.Conn
	wmu      sync.Mutex
	done     chan struct{}
}

func (h *Hub) init() {
	h.once.Do(func() {
		h.links = map[string]*link{}
		h.activeLinks = map[*link]struct{}{}
		h.queue = map[string][]*pending{}
		h.byID = map[string]*pending{}
		h.stopCh = make(chan struct{})
		if h.RedeliverAfter <= 0 {
			h.RedeliverAfter = 30 * time.Second
		}
		if h.PingEvery <= 0 {
			h.PingEvery = 20 * time.Second
		}
		if h.PongWait <= 0 {
			h.PongWait = 45 * time.Second
		}
		if h.Sweep <= 0 {
			h.Sweep = time.Second
		}
		h.loadPools()
		h.watchTerminals()
		h.wg.Add(1)
		go h.sweep()
	})
}

// closeWait bounds how long Close waits for link handlers and background
// loops, so a stalled handler cannot hold up server shutdown.
var closeWait = 10 * time.Second

// Close stops the sweeper, closes every link with 1012 (service restart),
// and waits (up to closeWait) for the link handlers, the sweeper and the
// terminal watcher to return, so a link drop no longer writes to storage the
// caller is about to close. Goroutines a link starts for its pipes are not
// waited for.
func (h *Hub) Close() {
	h.init()
	h.mu.Lock()
	select {
	case <-h.stopCh:
	default:
		close(h.stopCh)
	}
	links := make([]*link, 0, len(h.activeLinks))
	for l := range h.activeLinks {
		links = append(links, l)
	}
	h.mu.Unlock()
	for _, l := range links {
		l.write(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseServiceRestart, "restart"))
		_ = l.conn.Close()
	}
	done := make(chan struct{})
	go func() {
		h.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(closeWait):
		logger.Logger.Warn().Dur("waited", closeWait).Msg("nodelink: link handlers still running at shutdown; not waiting longer")
	}
}

// Live says node holds a link now.
func (h *Hub) Live(node string) bool {
	h.init()
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, l := range h.links {
		if l.node == node {
			return true
		}
	}
	return false
}

// LiveFor says node holds a link now that serves deliveries of kind. A link
// whose hello named no kinds serves the original two, dispatch and cancel.
func (h *Hub) LiveFor(node, kind string) bool {
	h.init()
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, l := range h.links {
		if l.node == node && linkAccepts(l, kind) {
			return true
		}
	}
	return false
}

// Links is every node with a live link and its instance, for status pages.
func (h *Hub) Links() map[string]string {
	h.init()
	h.mu.Lock()
	defer h.mu.Unlock()
	out := make(map[string]string, len(h.links))
	for _, l := range h.links {
		out[l.node] = l.instance
	}
	return out
}

// A legacy execution can have a boot ID for restart cleanup, but its
// deliveries still use the logical node's single socket.
func (h *Hub) deliveryInstance(node, instance string) string {
	if instance != "" && !h.HasInstances(node) {
		return ""
	}
	return instance
}

// Deliver queues d for node and pushes it at once when the node is linked.
// It returns the delivery id. A delivery is pushed again every
// RedeliverAfter, and on every reconnect, until an ack settles it or it
// expires.
func (h *Hub) Deliver(node string, d Delivery) string {
	h.init()
	ttl := d.TTL
	if ttl <= 0 {
		ttl = 10 * time.Minute
		if d.Kind == KindCancel {
			ttl = time.Hour
		}
	}
	if d.InstanceID == "" {
		d.InstanceID = h.ExecutionInstance(context.Background(), node, d.ExecutionID)
	}
	d.InstanceID = h.deliveryInstance(node, d.InstanceID)
	p := &pending{id: newID("dlv_"), node: node, d: d, expires: time.Now().Add(ttl)}
	h.mu.Lock()
	key := instanceKey(node, d.InstanceID)
	l := h.links[key]
	if l == nil && d.InstanceID == "" {
		for _, candidate := range h.links {
			if candidate.node == node {
				l = candidate
				p.d.InstanceID = l.instance
				break
			}
		}
	}
	key = instanceKey(node, p.d.InstanceID)
	h.queue[key] = append(h.queue[key], p)
	h.byID[p.id] = p
	h.mu.Unlock()
	if l != nil {
		h.push(l, p)
	}
	return p.id
}

// Pending is how many deliveries wait for node, for tests and status.
func (h *Hub) Pending(node string) int {
	h.init()
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, q := range h.queue {
		for _, p := range q {
			if p.node == node {
				n++
			}
		}
	}
	return n
}

func (h *Hub) push(l *link, p *pending) {
	h.mu.Lock()
	if p.settled || (p.d.InstanceID != "" && instanceKey(p.node, p.d.InstanceID) != instanceKey(l.node, l.instance)) || h.links[instanceKey(l.node, l.instance)] != l {
		h.mu.Unlock()
		return
	}
	p.generation = l.id
	p.sentAt = time.Now()
	p.tries++
	tries := p.tries
	h.mu.Unlock()
	body := DeliverBody{Kind: p.d.Kind, IdempotencyKey: p.d.Dedupe, Reason: p.d.Reason, Message: p.d.Message}
	if p.d.Dispatch != nil {
		body.Reasoner, body.Input, body.Headers = p.d.Dispatch.Reasoner, p.d.Dispatch.Input, p.d.Dispatch.Headers
	}
	if p.d.HTTP != nil {
		body.Method, body.Path, body.Headers, body.Body = p.d.HTTP.Method, p.d.HTTP.Path, p.d.HTTP.Headers, p.d.HTTP.Body
	}
	raw, err := Encode(Frame{T: TDeliver, ID: p.id, Exec: p.d.ExecutionID}, body)
	if err != nil {
		h.settle(p.id, Outcome{Outcome: OutcomeRejected, Error: err.Error()})
		return
	}
	if err := l.write(websocket.TextMessage, raw); err != nil {
		return
	}
	logger.Logger.Info().Str("node_id", l.node).Str("link_id", l.id).Str("delivery_id", p.id).Str("kind", p.d.Kind).Str("execution_id", p.d.ExecutionID).Int("attempt", tries).Msg("nodelink: delivered over link")
}

// settle ends a delivery once. A second ack for it (a node that got a
// redelivery and acked both) changes nothing.
func (h *Hub) settle(id string, o Outcome) bool {
	h.mu.Lock()
	p := h.byID[id]
	if p == nil || p.settled {
		h.mu.Unlock()
		return false
	}
	p.settled = true
	delete(h.byID, id)
	key := instanceKey(p.node, p.d.InstanceID)
	q := h.queue[key]
	if len(q) == 0 {
		key = p.node
		q = h.queue[key]
	}
	for i, x := range q {
		if x == p {
			h.queue[key] = append(q[:i:i], q[i+1:]...)
			break
		}
	}
	if len(h.queue[key]) == 0 {
		delete(h.queue, key)
	}
	h.mu.Unlock()
	if p.d.OnSettle != nil {
		p.d.OnSettle(o)
	}
	return true
}

// sweep redelivers what is unacked and expires what is too old.
func (h *Hub) sweep() {
	defer h.wg.Done()
	t := time.NewTicker(h.Sweep)
	defer t.Stop()
	for {
		select {
		case <-h.stopCh:
			return
		case <-t.C:
		}
		h.expireInstances()
		now := time.Now()
		var expired []string
		type send struct {
			l *link
			p *pending
		}
		var sends []send
		h.mu.Lock()
		for node, q := range h.queue {
			l := h.links[node]
			for _, p := range q {
				switch {
				case now.After(p.expires):
					expired = append(expired, p.id)
				// An http delivery already on this link is not sent again on a
				// timer: a synchronous reasoner may work for minutes, and the
				// node dedupes on the delivery id anyway. It goes again only
				// on a new link (adopt clears sentAt).
				case l != nil && p.d.Kind == KindHTTP && !p.sentAt.IsZero():
				case l != nil && (p.sentAt.IsZero() || now.Sub(p.sentAt) >= h.RedeliverAfter):
					sends = append(sends, send{l, p})
				}
			}
		}
		h.mu.Unlock()
		for _, id := range expired {
			h.settle(id, Outcome{Outcome: OutcomeExpired})
		}
		for _, s := range sends {
			h.push(s.l, s.p)
		}
	}
}

func (l *link) write(kind int, raw []byte) error {
	l.wmu.Lock()
	defer l.wmu.Unlock()
	_ = l.conn.SetWriteDeadline(time.Now().Add(10 * time.Second))
	return l.conn.WriteMessage(kind, raw)
}

func (l *link) send(f Frame, body any) error {
	raw, err := Encode(f, body)
	if err != nil {
		return err
	}
	return l.write(websocket.TextMessage, raw)
}

var upgrader = websocket.Upgrader{
	ReadBufferSize:  32 << 10,
	WriteBufferSize: 32 << 10,
	// A node is not a browser. Any request carrying an Origin is refused
	// before the upgrade (see Handler), so the check here can pass.
	CheckOrigin: func(*http.Request) bool { return true },
}

// authorized says the upgrade carries the API key or the internal token, in
// Authorization: Bearer or X-API-Key. NEVER the query string. A control plane
// with neither configured lets every node link, as it lets every call in.
func (h *Hub) authorized(r *http.Request) bool {
	if h.APIKey == "" && h.InternalToken == "" {
		return true
	}
	got := strings.TrimSpace(r.Header.Get("X-API-Key"))
	if bearer, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer "); ok {
		got = strings.TrimSpace(bearer)
	}
	if got == "" {
		return false
	}
	for _, want := range []string{h.APIKey, h.InternalToken} {
		if want != "" && subtle.ConstantTimeCompare([]byte(got), []byte(want)) == 1 {
			return true
		}
	}
	return false
}

// Handler is GET /api/v1/nodes/:node_id/link.
func (h *Hub) Handler() gin.HandlerFunc {
	h.init()
	return func(c *gin.Context) {
		node := c.Param("node_id")
		if c.GetHeader("Origin") != "" {
			c.JSON(http.StatusForbidden, gin.H{"error": "a node link is not opened from a browser"})
			return
		}
		if !h.authorized(c.Request) {
			c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthorized"})
			return
		}
		if h.Agents != nil {
			if a, err := h.Agents.GetAgent(c.Request.Context(), node); err != nil || a == nil {
				c.JSON(http.StatusNotFound, gin.H{"error": "node not registered; register before opening a link"})
				return
			}
		}
		conn, err := upgrader.Upgrade(c.Writer, c.Request, nil)
		if err != nil {
			return
		}
		conn.SetReadLimit(MaxFrame)
		h.serve(node, c.GetHeader("X-Agent-Instance-ID"), conn)
	}
}

func (h *Hub) serve(node, instance string, conn *websocket.Conn) {
	// Naming the logical node is the legacy single-socket convention.
	if instance == node {
		instance = ""
	}
	l := &link{id: newID("lnk_"), node: node, instance: instance, conn: conn, done: make(chan struct{})}
	h.mu.Lock()
	select {
	case <-h.stopCh:
		h.mu.Unlock()
		_ = conn.Close()
		return
	default:
		h.activeLinks[l] = struct{}{}
		h.wg.Add(1)
	}
	h.mu.Unlock()
	defer func() {
		h.mu.Lock()
		delete(h.activeLinks, l)
		h.mu.Unlock()
		h.wg.Done()
	}()
	defer close(l.done)
	if err := l.send(Frame{T: TWelcome}, Welcome{LinkID: l.id, HeartbeatS: int(h.PingEvery.Seconds()), MaxFrame: MaxFrame}); err != nil {
		_ = conn.Close()
		return
	}
	_ = conn.SetReadDeadline(time.Now().Add(h.PongWait))
	conn.SetPongHandler(func(string) error { return conn.SetReadDeadline(time.Now().Add(h.PongWait)) })
	go func() {
		t := time.NewTicker(h.PingEvery)
		defer t.Stop()
		for {
			select {
			case <-l.done:
				return
			case <-t.C:
				if err := l.write(websocket.PingMessage, nil); err != nil {
					return
				}
			}
		}
	}()
	helloed := false
	for {
		_, raw, err := conn.ReadMessage()
		if err != nil {
			break
		}
		_ = conn.SetReadDeadline(time.Now().Add(h.PongWait))
		f, err := Decode(raw)
		if err != nil {
			logger.Logger.Debug().Err(err).Str("node_id", node).Msg("nodelink: bad frame")
			continue
		}
		if !helloed && f.T != THello {
			continue
		}
		if helloed {
			h.mu.Lock()
			current := h.links[instanceKey(node, l.instance)] == l
			h.mu.Unlock()
			if !current {
				break
			}
		}
		switch f.T {
		case THello:
			var hello Hello
			_ = json.Unmarshal(f.Body, &hello)
			// The upgrade header opts into pooling. A legacy hello can also
			// carry a boot ID and must keep the single socket for the node.
			l.version = hello.Version
			if len(hello.Accepts) > 0 {
				l.accepts = map[string]bool{}
				for _, k := range hello.Accepts {
					l.accepts[k] = true
				}
			}
			if helloed {
				continue
			}
			h.poolMu.Lock()
			p := h.pool(node)
			i := p.Instances[l.instance]
			if l.instance != "" && l.instance != node {
				if i == nil {
					i = &Instance{ID: l.instance}
					p.Instances[l.instance] = i
				}
				if i.Lost || (!i.LeaseExpiry.IsZero() && time.Now().After(i.LeaseExpiry)) {
					h.poolMu.Unlock()
					_ = conn.Close()
					return
				}
				i.HasLink = true
				i.LinkID = l.id
				i.Ready = true
				i.LeaseExpiry = time.Now().Add(h.PongWait)
				i.DisconnectedAt = time.Time{}
				_ = h.savePool(context.Background(), node)
			}
			h.poolMu.Unlock()
			h.adopt(l)
			helloed = true
			logger.Logger.Info().Str("node_id", node).Str("instance_id", l.instance).Str("link_id", l.id).Int("inflight", len(hello.Inflight)).Msg("nodelink: link up")
			code, msg := h.lease(l, hello.Inflight, nil)
			_ = l.send(Frame{T: TOK, Seq: f.Seq}, OKBody{Code: code, Error: msg})
			h.flush(l)
		case TAck:
			var ack Ack
			_ = json.Unmarshal(f.Body, &ack)
			if ack.Outcome == "" {
				ack.Outcome = OutcomeAccepted
			}
			h.mu.Lock()
			pending := h.byID[f.ID]
			owns := h.links[instanceKey(node, l.instance)] == l && pending != nil && pending.generation == l.id && (pending.d.InstanceID == "" || instanceKey(node, pending.d.InstanceID) == instanceKey(node, l.instance))
			h.mu.Unlock()
			if owns {
				h.settle(f.ID, Outcome(ack))
			}
		case THeartbeat:
			var hb Heartbeat
			_ = json.Unmarshal(f.Body, &hb)
			if hb.Phase == "draining" {
				_, _ = h.RenewInstance(context.Background(), node, l.instance, "draining", h.PongWait)
			}
			code, msg := h.lease(l, hb.Inflight, hb.HealthScore)
			_ = l.send(Frame{T: TOK, Seq: f.Seq}, OKBody{Code: code, Error: msg})
		case TStatus, TProgress:
			body := f.Body
			if f.T == TProgress {
				body = asRunning(body)
			}
			var status map[string]any
			_ = json.Unmarshal(body, &status)
			if status == nil {
				status = map[string]any{}
			}
			if l.instance != "" && l.instance != node {
				status["instance_id"] = l.instance
			}
			body, _ = json.Marshal(status)
			code, msg := h.reenter(context.Background(), http.MethodPost, "/api/v1/executions/"+url.PathEscape(f.Exec)+"/status", body, l.instance)
			_ = l.send(Frame{T: TOK, Seq: f.Seq, Exec: f.Exec}, OKBody{Code: code, Error: msg})
		case TLog:
			code, msg := h.reenter(context.Background(), http.MethodPost, "/api/v1/executions/"+url.PathEscape(f.Exec)+"/logs", f.Body, "")
			_ = l.send(Frame{T: TOK, Seq: f.Seq, Exec: f.Exec}, OKBody{Code: code, Error: msg})
		default:
			if h.Pipe == nil || !h.Pipe.frame(l, f) {
				_ = l.send(Frame{T: TOK, Seq: f.Seq, Exec: f.Exec}, OKBody{Code: http.StatusNotImplemented, Error: "this control plane does not take " + f.T + " frames"})
			}
		}
	}
	h.drop(l)
	_ = conn.Close()
	logger.Logger.Info().Str("node_id", node).Str("link_id", l.id).Msg("nodelink: link down")
}

// adopt replaces only this boot's connection. Siblings remain linked.
func (h *Hub) adopt(l *link) {
	h.mu.Lock()
	key := instanceKey(l.node, l.instance)
	old := h.links[key]
	h.links[key] = l
	if key != l.node {
		for _, p := range h.queue[l.node] {
			p.d.InstanceID = l.instance
			h.queue[key] = append(h.queue[key], p)
		}
		delete(h.queue, l.node)
	}
	// Everything sent on an older link and not acked goes again now.
	for _, p := range h.queue[instanceKey(l.node, l.instance)] {
		p.sentAt = time.Time{}
	}
	h.mu.Unlock()
	if old != nil && old != l {
		_ = old.conn.Close()
	}
}

func (h *Hub) drop(l *link) {
	h.mu.Lock()
	key := instanceKey(l.node, l.instance)
	current := h.links[key] == l
	if current {
		delete(h.links, key)
	}
	h.mu.Unlock()
	if current {
		h.poolMu.Lock()
		if p := h.pools[l.node]; p != nil {
			if i := p.Instances[l.instance]; i != nil {
				i.LinkID = ""
				i.DisconnectedAt = time.Now()
				_ = h.savePool(context.Background(), l.node)
			}
		}
		h.poolMu.Unlock()
	}
	if h.Pipe != nil {
		h.Pipe.unsubscribe(l)
	}
}

// flush pushes everything waiting for l's node, oldest first.
func (h *Hub) flush(l *link) {
	h.mu.Lock()
	q := append([]*pending(nil), h.queue[instanceKey(l.node, l.instance)]...)
	h.mu.Unlock()
	for _, p := range q {
		h.push(l, p)
	}
}

// lease is a heartbeat re-entered as the lease PATCH, with inflight.
func (h *Hub) lease(l *link, inflight []string, score *int) (int, string) {
	phase := "ready"
	h.poolMu.Lock()
	if p := h.pools[l.node]; p != nil {
		if i := p.Instances[l.instance]; i != nil {
			if i.Lost || time.Now().After(i.LeaseExpiry) {
				h.poolMu.Unlock()
				return http.StatusConflict, "node instance lost"
			}
			i.LeaseExpiry = time.Now().Add(h.PongWait)
			if i.Draining {
				phase = "draining"
			}
		}
	}
	h.poolMu.Unlock()
	body := map[string]any{"phase": phase, "inflight": inflight}
	if l.instance != "" && l.instance != l.node {
		body["instance_id"] = l.instance
	}
	if l.version != "" {
		body["version"] = l.version
	}
	if score != nil {
		body["health_score"] = *score
	}
	raw, _ := json.Marshal(body)
	return h.reenter(context.Background(), http.MethodPatch, "/api/v1/nodes/"+url.PathEscape(l.node)+"/status", raw, l.instance)
}

// reenter routes link frames and local expiry updates through the HTTP handlers.
func (h *Hub) reenter(ctx context.Context, method, path string, body []byte, instance string) (int, string) {
	if h.Router == nil {
		return http.StatusServiceUnavailable, "no router"
	}
	req := httptest.NewRequestWithContext(ctx, method, path, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-AgentField-Source", "nodelink")
	if instance != "" {
		req.Header.Set("X-Agent-Instance-ID", instance)
	}
	if h.APIKey != "" {
		req.Header.Set("X-API-Key", h.APIKey)
	}
	req.RemoteAddr = "127.0.0.1:0"
	rec := httptest.NewRecorder()
	h.Router.ServeHTTP(rec, req)
	if rec.Code >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(rec.Body, 600))
		return rec.Code, strings.TrimSpace(string(raw))
	}
	return rec.Code, ""
}

// asRunning makes a progress body a non-terminal status body.
func asRunning(body json.RawMessage) json.RawMessage {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil || m == nil {
		m = map[string]any{}
	}
	m["status"] = "running"
	raw, _ := json.Marshal(m)
	return raw
}

func newID(prefix string) string {
	b := make([]byte, 10)
	_, _ = rand.Read(b)
	return prefix + hex.EncodeToString(b)
}

func linkAccepts(l *link, kind string) bool {
	if l == nil {
		return false
	}
	if l.accepts == nil {
		return kind == KindDispatch || kind == KindCancel
	}
	return l.accepts[kind]
}
func (h *Hub) LiveInstanceFor(node, instance, kind string) bool {
	h.init()
	instance = h.deliveryInstance(node, instance)
	h.mu.Lock()
	defer h.mu.Unlock()
	if instance != "" {
		return linkAccepts(h.links[instanceKey(node, instance)], kind)
	}
	for _, l := range h.links {
		if l.node == node && linkAccepts(l, kind) {
			return true
		}
	}
	return false
}
