# Multiple processes under one node

Public targets stay `node.reasoner`. A Go SDK process creates one boot UUID,
shared by its Agent objects, and reuses it in registration, link hello,
heartbeats, execution status callbacks and shutdown. A reconnect replaces only
that boot's socket. Clients that omit instance identity, or use the logical node
ID as their instance identity, retain the single replacement socket.

Instance leases, readiness, draining, reserved execution counts and build affinity
are stored separately from the logical node's capability registration in
`node_instance_pools`. Replicas must register the same version and capability
contract while an existing boot's lease remains live. A version change can join
once prior boots are lost. Each process needs its own private workspace; a shared
volume does not transfer goroutines, credentials or approval waiters.

New builds reserve the ready, healthy, non-draining instance with the least
unfinished work; ties rotate. The reservation and affinity are serialized and
persisted before execution delivery. A transport acknowledgment or HTTP 202 does
not finish that work. Terminal execution events release reservations, and the
next assignment reconciles terminal statuses from storage with bounded SQL reads
that omit payloads.

Affinity uses the first execution on that logical node in the parent chain as
the build root. It does not use the run ID: a factory's long-lived execution may
launch several independent builds in one run. Calls back into the same node
through another node still find their earlier build ancestor. Assignments survive
a control-plane restart; reconnects preserve delivery and execution identities.
Unacknowledged deliveries never move to a sibling. Cancel, steer and approval
callbacks carry the execution's assigned boot identity. Transcript subscriptions
are per boot; deletion waits for every currently subscribed instance to acknowledge.

Shutdown enters `draining` before notifying the server. New roots are refused;
assigned descendants, approvals, cancel, steer and status traffic continue. Leases
and the link stay up until work settles. The existing SDK shutdown deadline
(`AGENTFIELD_SHUTDOWN_TIMEOUT`, default 30 seconds) also bounds paused approvals.
At that deadline the SDK cancels remaining work, allows the existing settlement
window, reports stopped and closes its listener and link.

The Go link sends an ownership heartbeat every 10 seconds. A disconnected boot
immediately stops receiving new roots. The hub's existing 45-second websocket
read timeout and 45-second reconnect allowance are retained; the allowance starts
when disconnect is detected. An instance also loses ownership when its status
lease expires (the existing node lease duration applies, default five minutes).
Loss fails its reserved nonterminal executions, including approvals, through the
normal status handler with `status_reason: node_instance_lost` and the error
`node instance lost: <boot-id>`. Late status updates and reconnects from that boot
are rejected. Retry creates a new attempt; work is never silently migrated.

These primitives assume one control plane. A network partition does not prove
that a worker stopped performing external effects. Integrators must make effects
such as pushes or PR creation safe to retry. Automatic workspace migration and
multi-control-plane link routing are outside this implementation.

The former registration orphan-reap switch
(`AGENTFIELD_AGENT_ORPHAN_REAP_ENABLED`, YAML
`agentfield.node_health.agent_orphan_reap_enabled`) remains parseable for config
compatibility. Registering a sibling no longer starts that reap, regardless of
its value. Confirmed instance loss is always terminalized. `AGENTFIELD_AGENT_DRAIN_GRACE`
(YAML `agentfield.node_health.agent_drain_grace`) continues to control the existing
logical-node offline/restart admission wait; it does not delay instance loss.
