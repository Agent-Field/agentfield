# Node Suspension Admin API

Operators can suspend an agent node to immediately stop it from receiving or initiating new executions across control-plane restarts and replicas, without cancelling executions already in flight or modifying the node's tags, DIDs, or credentials.

## Authentication

All three routes are mounted unconditionally (whether or not DID authorization is enabled):

- **Mutating routes (`POST /suspend`, `POST /resume`)** require a dedicated admin token (`features.did.authorization.admin_token` / `AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN`) passed via `X-Admin-Token: <token>`. When no admin token is configured, these routes fail closed with HTTP `403` `{"error":"admin_token_required"}` (and a startup warning is logged) so API-key holders cannot suspend or resume nodes. Missing or invalid tokens return `403`.
- **Read route (`GET /suspended`)** uses `AdminTokenAuth`: it requires `X-Admin-Token` when configured and falls back to the global API key (`X-API-Key` / `Authorization: Bearer <key>`, returning `401` when missing or invalid) when no admin token is set.

## Endpoints

### Suspend a node

```http
POST /api/v1/admin/nodes/{node_id}/suspend
Content-Type: application/json
X-Admin-Token: <admin-token>

{
  "reason": "Investigating unexpected tool calls",
  "actor": "oncall@example.com"
}
```

Response (`200 OK`):

```json
{
  "node_id": "worker-1",
  "suspended": true,
  "reason": "Investigating unexpected tool calls",
  "actor": "oncall@example.com",
  "suspended_at": "2026-12-15T19:00:00Z"
}
```

- Returns `404` if `node_id` is unknown.
- Idempotent: suspending an already-suspended node updates `reason` and `actor`, preserves the original `suspended_at`, and does not publish a duplicate `node_suspended` event.
- Applies to all versions of `node_id`. Heartbeats, lease renewals, status refreshes, lifecycle updates, and re-registrations (including new versions or auto-approved tags) never clear a suspension.
- Publishes a `node_suspended` event on the node event bus (and observability webhook forwarder) with `{"node_id", "reason", "actor"}` when the node transitions from active to suspended.

### Resume a node

```http
POST /api/v1/admin/nodes/{node_id}/resume
Content-Type: application/json
X-Admin-Token: <admin-token>

{
  "actor": "oncall@example.com"
}
```

Response (`200 OK`):

```json
{
  "node_id": "worker-1",
  "suspended": false
}
```

- Resuming a node that is not currently suspended is a `200 OK` no-op.
- When an active suspension is cleared, publishes a `node_resumed` event with `{"node_id", "reason", "actor"}`.

### List suspended nodes

```http
GET /api/v1/admin/nodes/suspended
X-Admin-Token: <admin-token>
```

Response (`200 OK`):

```json
{
  "suspended": [
    {
      "node_id": "worker-1",
      "reason": "Investigating unexpected tool calls",
      "actor": "oncall@example.com",
      "suspended_at": "2026-12-15T19:00:00Z"
    }
  ]
}
```

## Node Responses & Enforcement

- `GET /api/v1/nodes` and `GET /api/v1/nodes/{node_id}` include `"suspension": {"reason", "actor", "suspended_at"}` while a node is suspended and omit it otherwise.
- **Target enforcement (hard guarantee)**: every execution targeting a suspended node is refused before dispatch across sync and async execute routes, queued/paused-then-resumed/draining-held/restart-retried dispatch paths, cron/webhook triggers, legacy `/reasoners` and `/skills` routes, session start routes, and all versions of the node.
- **Caller enforcement (best-effort without DID auth)**: blocking outbound calls from a suspended caller is enforced when the caller is cryptographically verified via DID authentication (`did:web` or `did:key`) or carries a parent execution / workflow context referencing an execution owned by that node. Without DID authentication enabled, caller attribution relies on client-supplied execution context and is therefore best-effort; blocking the target remains the hard guarantee.
- **Fail-closed on storage errors**: if the control plane cannot verify suspension state due to a database error, the request fails closed with HTTP `503` `{"error":"suspension_check_failed"}`.
- Refused calls return HTTP `403` without echoing the operator's internal `reason` (the reason remains visible to administrators via `GET /api/v1/admin/nodes/suspended`):

```json
{
  "error": "agent_suspended",
  "node_id": "worker-1",
  "message": "agent is suspended"
}
```
