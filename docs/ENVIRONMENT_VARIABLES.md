# Environment Variables

This repo supports running AgentField in multiple modes (local binary, Docker, Kubernetes). Most configuration is loaded via a YAML config file and can be overridden via environment variables.

AgentField uses Viper with the prefix `AGENTFIELD` and maps nested config keys using `_` (for example `storage.mode` → `AGENTFIELD_STORAGE_MODE`).

## Control Plane (Server)

### Core

- `AGENTFIELD_PORT` (optional): HTTP port for the control plane (default: `8080`).
- `AGENTFIELD_HOST` (optional): bind host for HTTP and admin gRPC. Empty or unset by default binds all interfaces. Overrides YAML `agentfield.host`; `--host` overrides both, including an explicitly empty value. Use `127.0.0.1` for IPv4 loopback or unbracketed `::1` for IPv6 loopback. Port settings and advertised URLs are unchanged.
- `AGENTFIELD_CONFIG_FILE` (optional): Path to `agentfield.yaml` (in containers this is typically `/etc/agentfield/config/agentfield.yaml`).
- `AGENTFIELD_HOME` (recommended in containers): Base directory where AgentField stores local state (SQLite DB, Bolt DB, keys, logs). In Kubernetes, mount a PVC and set `AGENTFIELD_HOME=/data`.

### Run ownership

| Variable | Description |
| --- | --- |
| `AGENTFIELD_RUN_OWNER_REQUIRE_PROOF` | Require a proof of owner consent when an HTTP caller names an owner. Overrides YAML `agentfield.run_owner.require_proof`. Defaults to false. |
| `AGENTFIELD_RUN_OWNER_PROOF_KEY` | Signing secret for proofs of owner consent, used verbatim and at least 16 bytes. Overrides YAML `agentfield.run_owner.proof_key`. When unset, the control plane uses a generated key in its data directory. |

### Coding harness (CodeAF)

The SDK default is `codeaf`; `aforge` is an alias unless a legacy binary is
explicitly pinned. `af codeaf ensure` installs CodeAF v0.8.2 as
`$AGENTFIELD_HOME/bin/codeaf[.exe]`, with `.codeaf.version` beside it. Downloads
are raw executables verified against embedded SHA-256 pins (128 MiB maximum).
CLI/skill/package installs, node launch and Desktop provision it best-effort.
The Python-agent, Go-agent and cloud control-plane images ship CodeAF at
`/usr/local/bin/codeaf`, failing their build if download or verification fails.

SDK harness calls with no model credential fail before binary resolution,
download or launch, with this message:

```text
Harness provider 'codeaf' needs a model key and none is configured. Set OPENROUTER_API_KEY (https://openrouter.ai/keys), or choose another harness provider with the provider option or AGENTFIELD_HARNESS_PROVIDER.
```

The check honors the effective child environment and saved/connected profile
credentials. See the [credential contract](harness-providers.md#default-codeaf)
for the key ladder and once-per-process warnings.

- `AGENTFIELD_HARNESS_PROVIDER`: Explicit SDK provider config wins over this
  variable; blank values are ignored; the built-in default is `codeaf`.
- `AGENTFIELD_CODEAF_BASE_URL`: Full release directory override, version included;
  trailing slash is accepted. Default:
  `https://github.com/Agent-Field/CodeAF/releases/download/v0.8.2`. The mirror
  serves `codeaf-<os>-<arch>[.exe]`; embedded pins still apply.
- `AGENTFIELD_SKIP_CODEAF`: Opt out of all CodeAF downloads, including explicit
  ensure, automatic CLI hooks and SDK lazy installation. Truthy values are
  `1`, `true`, `yes`, `on` (case-insensitive).
- `AGENTFIELD_SKIP_AFORGE`: Legacy opt-out also skips CodeAF with the same truthy
  values. The legacy `af aforge ensure` command retains its original behavior.
- `CODEAF_BIN`: Explicit CodeAF executable override, after the SDK's per-call or
  configured binary option, before managed lookup/download and PATH fallback.
- `AFORGE_BIN`: Pins the legacy adapter for `aforge` or an implicit default
  provider. Explicit `codeaf` overrides it. Without a pin, `aforge` runs CodeAF;
  doctor checks CodeAF read-only, then legacy aforge, and reports its version.
- `AGENTFIELD_CODEAF_COMMAND`: `exec` (default) or `do`; invalid values warn and
  fall back to `exec`. `do` is unattended with `--yes-spend` and explicit worker,
  plan and check models; its own per-task spending limit still applies.
- `AGENTFIELD_AFORGE_COMMAND`: Fallback when `AGENTFIELD_CODEAF_COMMAND` is blank
  or unset; otherwise defaults to `exec`.
- `CODEAF_MODEL` / `AFORGE_MODEL`: Model fallbacks after the explicit option, in
  that order, then `~deepseek/deepseek-v4-flash-latest`. Per-call environment values
  override process values; blank is unset. One leading `openrouter/` is stripped.
- `CODEAF_MAX_CONCURRENT`: Positive integer subprocess cap, default `8`;
  when unset, use `AFORGE_MAX_CONCURRENT`. Invalid or non-positive values use `8`.
- `CODEAF_EXEC_REASONING`: CodeAF reasoning setting (`off`, `low`, `medium`, `high`);
  the SDK's model variant handling maps to this variable.
- `CODEAF_HOME`: Child state root, default `$AGENTFIELD_HOME/codeaf`
  (`~/.agentfield/codeaf`), created separately from the user's `~/.codeaf`.
- `CODEAF_NO_UPDATE_CHECK`: Defaults to `1` in SDK children.
- `CODEAF_TELEMETRY`: Defaults to `off` when `CI` or `DO_NOT_TRACK` is truthy, or
  `AGENTFIELD_TELEMETRY_ENABLED` is false (`0`, `false`, `no`, `off`). Otherwise
  left unset. Caller/per-call settings override all child defaults.
- `CODEAF_MODELS` / `AFORGE_MODELS`: Inherited model-panel settings are removed
  from CodeAF children unless explicitly supplied by the per-call overlay.
- `AGENTFIELD_HARNESS_TIMEOUT_SECONDS`: Outer timeout, default `1800` seconds.
  Includes first-use provisioning and waiting on shared downloads. Execution gets
  the remaining time, with an inner timeout five seconds shorter (minimum one
  second). A provisioning timeout leaves the shared download running.
- `AGENTFIELD_AFORGE_BASE_URL`: Retained for legacy `af aforge ensure`, default
  `https://agentfield.ai/downloads/aforge/v0.1.0`; serves gzip assets and checksums.

SDK managed lookup uses only `$AGENTFIELD_HOME/bin/codeaf[.exe]`; an unwritable
location is reported as a download failure. State creation at
`$AGENTFIELD_HOME/codeaf` is best effort; the child still receives that path.
A user-installed CodeAF on PATH is a late fallback and is never modified.

Shell-installer equivalents: `--no-codeaf` / `CODEAF_MODE=none` (default `auto`),
with `--no-aforge` / `AFORGE_MODE=none` kept as opt-out aliases. PowerShell
supports `-NoCodeaf` and `-NoAforge`, plus the same mode variables. Opting out
exports both skip variables for every later af/skill/tray child process.

### Storage

AgentField supports:
- **local** (SQLite + BoltDB, stored under `AGENTFIELD_HOME`)
- **postgres** (PostgreSQL + pgvector)

Common:
- `AGENTFIELD_STORAGE_MODE`: `local` (default) or `postgres`.

Local storage (usually not needed if `AGENTFIELD_HOME` is set):
- `AGENTFIELD_STORAGE_LOCAL_DATABASE_PATH`: SQLite path.
- `AGENTFIELD_STORAGE_LOCAL_KV_STORE_PATH`: BoltDB path.

PostgreSQL storage:
- `AGENTFIELD_POSTGRES_URL` (preferred) or `AGENTFIELD_STORAGE_POSTGRES_URL`: PostgreSQL DSN/URL (examples below).
- Alternatively, individual fields:
  - `AGENTFIELD_STORAGE_POSTGRES_HOST`
  - `AGENTFIELD_STORAGE_POSTGRES_PORT`
  - `AGENTFIELD_STORAGE_POSTGRES_DATABASE`
  - `AGENTFIELD_STORAGE_POSTGRES_USER`
  - `AGENTFIELD_STORAGE_POSTGRES_PASSWORD`
  - `AGENTFIELD_STORAGE_POSTGRES_SSLMODE`

Example DSNs:
- `postgres://agentfield:agentfield@postgres:5432/agentfield?sslmode=disable`
- `postgresql://agentfield:agentfield@postgres:5432/agentfield?sslmode=disable`

### API Authentication (optional)

If set, the control plane requires an API key for most endpoints.

- `AGENTFIELD_API_KEY` or `AGENTFIELD_API_AUTH_API_KEY`: API key checked by the control plane.

It is optional only for a control plane used from the machine it runs on. The
endpoints that install packages or read and write credentials — package
install/update/uninstall, the secret store, agent `env` and agent `config` —
additionally require the caller to be on the local host while no key is set, and
refuse everything else with `401`. That covers the default single-user setup
without a key, and means any other topology needs one:

- another machine on the network, including a browser on your laptop pointed at
  a control plane running on a server
- a container, where a client on the host reaches the server through a bridge
  network rather than loopback
- anything behind a reverse proxy or tunnel

The reverse-proxy case needs a key for a different reason than the others: the
check looks at the connection's real peer address, so if the proxy runs on the
same host as the control plane, every forwarded request already looks local and
the restriction protects nothing. Forwarded headers such as `X-Forwarded-For`
are deliberately ignored here — trusting them would let any caller claim to be
local — so a proxied deployment must set a key.

Clients send the key as the `X-API-Key` header (or `Authorization: Bearer`). For
the CLI, `af auth login` stores it and every later command sends it
automatically.

### UI

- `AGENTFIELD_UI_ENABLED` (default: `true`)
- `AGENTFIELD_UI_MODE` (default: `embedded`)

### Anonymous Telemetry

Anonymous usage telemetry is enabled by default to help us improve AgentField. It records coarse product signals such as startup, agent registration, SDK language, runtime type, storage mode, and execution status buckets. Events use a pseudonymous, installation-scoped identifier; it represents an AgentField installation, not a person or account.

The telemetry payload does not include prompts, inputs, outputs, logs, secrets, API keys, IP addresses, hostnames, user IDs, DIDs, or raw error text. Sending is best-effort and does not affect control-plane or execution behavior.

Every event carries a `usage_context` property describing where the control plane is running — `ci` when a CI environment variable is set to a truthy value (`CI`, `GITHUB_ACTIONS`, `GITLAB_CI`, `BUILDKITE`, `CIRCLECI`, or `JENKINS_URL`), `server` for a container or Kubernetes runtime, and `dev_or_local` otherwise. A CI variable set to `false`, `0`, `no`, or `off` is treated as not-CI. A CI job typically starts on a fresh volume and mints a new install ID, so without this property its activity is indistinguishable from a real first-time user's; filter on it when reading product metrics. Set `AGENTFIELD_TELEMETRY_ENABLED=false` in CI to opt out of reporting entirely.

An execution's terminal outcome is reported once. If a lifecycle event is republished — for example when an agent SDK retries a status callback after a lost response — the control plane suppresses the repeat rather than counting the execution twice.

- `AGENTFIELD_TELEMETRY_ENABLED` (default: `true`): Set to `false` to disable anonymous usage telemetry.
- `AGENTFIELD_TELEMETRY_ENDPOINT` (default: `https://agentfield.ai/api/oss/telemetry`): Hosted anonymous telemetry endpoint.
- `AGENTFIELD_TELEMETRY_INSTALL_ID` (optional): Stable externally managed installation ID. Use a random, opaque value—not an email, account name, hostname, or other identifying value. The control plane hashes it before sending.
- `AGENTFIELD_TELEMETRY_INSTALL_ID_PATH` (optional): Path for the persisted local install ID.
- `AGENTFIELD_TELEMETRY_TIMEOUT` (default: `800ms`): Per-event send timeout. Failures are ignored.

### Logging

- `AGENTFIELD_LOG_LEVEL` (default: `info`): Minimum severity written to stderr — `debug`, `info`, `warn` or `error`. Equivalent YAML: `logging.level`. The `--verbose` flag on `af` overrides both. A value that is not one of those four is reported once at `warn` on startup (`unrecognized log level, falling back to info`) and the server runs at `info`. Successful HTTP requests are logged at `debug`; a `404` at `info` (a request for a route that does not exist is routine noise, not an operator signal); the other 4xx responses at `warn` and 5xx at `error`, so failures stay visible at the default level and alerting keyed on `warn` is not tripped by scanners. Every request is logged, including the ones rejected before they reach a route: a disallowed `Origin` is answered with `403` by the CORS middleware and still produces one `warn` line.
- `AGENTFIELD_LOG_REDACT_PAYLOADS` (default: `true`): When `true`, execution inputs/outputs and agent response bodies are kept out of log events and internal event-bus payloads; log lines carry the media type, byte length and a short keyed digest (an HMAC under a key minted at process start, so the digest correlates repeats within a run without committing to the plaintext) instead. Set to `false` only for local debugging. Equivalent YAML: `logging.redact_payloads`.

### Miscellaneous control-plane knobs

- `AGENTFIELD_MAX_CONCURRENT_PER_AGENT` (default: `0`): Maximum concurrent executions dispatched to one agent; `0` means unlimited.
- `AGENTFIELD_EXEC_ASYNC_WORKERS` (default: the greater of the available CPU count and `16`): Worker count for asynchronous execution and restart jobs, which are I/O-bound; non-positive values use the default.
- `AGENTFIELD_EXEC_ASYNC_QUEUE_CAPACITY` (default: `1024`): Additional admitted asynchronous work beyond the worker count; `workers + queue_capacity` bounds work across preparation, queue wait, and worker dispatch. Admitted but undispatched executions report `queued`. A paused execution pins a worker and reservation for up to 24 hours. Non-positive values use the default. Requests arriving once admission is saturated are rejected with `503`, a `Retry-After` header and a `retry_after` field, and no execution row is persisted for them.
- `AGENTFIELD_MAX_EXECUTE_BODY_BYTES` (default: `33554432`, 32 MiB): Maximum request body size, in bytes, for POST routes under `/api/v1/execute`. Oversize requests are rejected with `413` before any execution is persisted; other routes are not capped by this setting.
- `AGENTFIELD_REGISTRATION_AGENT_ENDPOINT_STRICT` (default: `false`): Additionally deny agent endpoints resolving to loopback, RFC1918, ULA, CGNAT, benchmark (`198.18.0.0/15`), IPv4 `0.0.0.0/8`, or IPv6 unspecified addresses. Default mode supports localhost/desktop, Docker Compose, `host.docker.internal`, Kubernetes and public/serverless agents. Equivalent YAML: `agentfield.registration.agent_endpoint_strict` in `config/agentfield.yaml` (or the file selected by `AGENTFIELD_CONFIG_FILE`).
- `AGENTFIELD_REGISTRATION_AGENT_ENDPOINT_ALLOWED_HOSTS` (default: empty): Comma-separated strict-mode exceptions: case-insensitive hostnames, `*.suffix` subdomain wildcards (excluding the suffix itself), or CIDRs matched against resolved addresses, including `localhost`. To allow localhost through CIDRs, include both `127.0.0.0/8` and `::1/128`; every resolved address must pass the policy. This also covers control-plane-managed local node probes. An explicitly empty variable clears YAML exceptions. Equivalent YAML: `agentfield.registration.agent_endpoint_allowed_hosts` (list). These exceptions never permit link-local, instance metadata (including embedded IPv4 forms and metadata hostnames), multicast or broadcast destinations, which are always denied. Validation checks registration and actual dial addresses; cross-origin redirects are refused. Agent endpoints must use HTTP(S), may include a path prefix, and must omit userinfo, query, fragment, whitespace and traversal/encoded separators. Existing invalid nodes remain listable; re-register them with a valid endpoint before dispatch.
- `AGENTFIELD_MAX_REGISTER_BODY_BYTES` (default: `8388608`, 8 MiB): Maximum request body size, in bytes, for node registration POST routes (`/api/v1/nodes`, `/api/v1/nodes/register`, and `/api/v1/nodes/register-serverless`). Oversize requests are rejected with `413` before registration handling begins.
- `AGENTFIELD_SHUTDOWN_TIMEOUT` (default: `30s`): Grace period for draining the control-plane HTTP server. Accepts bare seconds (`30`) and Go duration strings (`30s`, `5m`). The same budget is shared with `StopAsyncWorkerPool`, which is guaranteed a fresh budget of at least 5s, so total shutdown can exceed this value. See the [Kubernetes shutdown and drain recipe](deploying-on-kubernetes.md).
- `AGENTFIELD_SHUTDOWN_MIN_DELAY` (default: `0`): Control-plane-only delay between SIGTERM/SIGINT and closing the listener; zero preserves existing timing. Accepts bare seconds or a Go duration; invalid or negative values warn and keep the current value. This name is reserved for the control plane so future SDKs do not acquire another dual-meaning shutdown variable. Equivalent YAML: `agentfield.shutdown_min_delay`. It also affects `af server`, the code path the desktop app launches, so a value in `~/.agentfield/agentfield.yaml` slows local Ctrl+C too. See the [Kubernetes shutdown and drain recipe](deploying-on-kubernetes.md).
- `AGENTFIELD_AGENT_RESTART_GRACE` (default: `15s`): How long an execution waits for an agent process to return during a coordinated restart; a negative duration disables the wait.
- `AGENTFIELD_AGENT_DRAIN_GRACE` (default: `60s`): Logical-node offline/restart admission wait, and the delay before orphan reap, for nodes that do not join an instance pool (Python and TypeScript SDKs). Pooled instances (Go SDK) use their lease and link reconnect allowance instead. Equivalent YAML: `agentfield.node_health.agent_drain_grace`. See [node instances](node-instances.md).
- `AGENTFIELD_AGENT_ORPHAN_REAP_ENABLED` (default: `true`): Gates the restart orphan reap for nodes that do not join an instance pool (Python and TypeScript SDKs). Pooled instances (Go SDK) never start it: distinct boot IDs are sibling instances, and confirmed instance loss is terminalized independently of this flag. Equivalent YAML: `agentfield.node_health.agent_orphan_reap_enabled`. See [node instances](node-instances.md).
- `AGENTFIELD_RESUME_INTERRUPTED_RUNS` (default: `false`): Automatically hand interrupted run roots to new workflow-scope restarts. Equivalent YAML: `agentfield.node_health.resume_interrupted_runs`.
- `AGENTFIELD_RESUME_INTERRUPTED_MAX_ATTEMPTS` (default: `1`): Maximum automatic handoffs in one restart lineage.
- `AGENTFIELD_RESUME_INTERRUPTED_WINDOW` (default: `1h`): Startup-sweep recency window.
- `AGENTFIELD_RESUME_INTERRUPTED_LIMIT` (default: `25`): Maximum startup-sweep candidates.
- `AGENTFIELD_RESUME_INTERRUPTED_DELAY` (default: `15s`): How long the control plane waits for a replacement agent instance to register before dispatching each successor. The delay applies both to the startup sweep and to every inline handoff; set it to at least the time an agent pod takes to become ready.

For Kubernetes, set `terminationGracePeriodSeconds` above the SDK drain window so the departing pod can return accepted work. Keep the agent `version` stable across rolling updates: changing it creates a separate versioned registration, so its work is recovered only by the stale sweep rather than this re-registration drain timer.

Rate limiting is off by default and has no dedicated environment-variable overrides. Configure the YAML-only `agentfield.rate_limit` block with `enabled`, `execute_rps`, `execute_burst`, `discovery_rps`, `discovery_burst`, `bulk_status_rps`, `bulk_status_burst`, `global_rps`, and `global_burst`.

Execution cleanup also has YAML keys `agentfield.execution_cleanup.max_retries` (default `0`) and `retry_backoff` (default `30s`), with environment overrides `AGENTFIELD_EXECUTION_MAX_RETRIES` and `AGENTFIELD_EXECUTION_RETRY_BACKOFF`. Despite its name, `max_retries` only rewinds stale workflow rows to `pending`; nothing re-dispatches those rows, so do not rely on it for execution retries.

### Execution cleanup and retention (control plane)

- `AGENTFIELD_EXECUTION_CLEANUP_ENABLED` (default: `true`): Runs stale-execution maintenance, terminal-row retention and payload garbage collection. Cleanup is on unless `agentfield.execution_cleanup.enabled` is set explicitly to `false`.
- `AGENTFIELD_EXECUTION_CLEANUP_INTERVAL` (default: `5m`): Interval between cleanup passes. Zero or negative values fall back to the default rather than spinning the ticker.
- `AGENTFIELD_EXECUTION_STALE_TIMEOUT` (default: `30m`): Age after which an inactive running execution is marked timed out.
- `AGENTFIELD_EXECUTION_RETENTION_PERIOD` (default: `0s`): How long finished execution rows are kept. `0s` keeps them forever — deletion is opt-in; `72h` prunes finished rows older than three days.
- `AGENTFIELD_EXECUTION_CLEANUP_BATCH_SIZE` (default: `200`): Maximum finished execution rows removed in one database transaction.
- `AGENTFIELD_EXECUTION_PRESERVE_RECENT` (default: `1h`): Window of recent executions that retention never deletes.
- `AGENTFIELD_PAYLOAD_ORPHAN_GRACE` (default: `1h`): Minimum age before an unreferenced payload file may be swept, so in-flight writes are not removed.
- `AGENTFIELD_AGENT_CALL_TIMEOUT` (default: `90s`): Timeout for HTTP calls from the control plane to agent nodes. Set to `0s` or a negative duration such as `-1s` to disable the timeout through the dispatch layer. Equivalent YAML: `agentfield.execution_queue.agent_call_timeout`.

All durations use Go duration syntax (`30s`, `5m`, `72h`). The same settings are available in YAML under `agentfield.execution_cleanup`; environment variables take precedence. `AGENTFIELD_EXECUTION_MAX_RETRIES` and `AGENTFIELD_EXECUTION_RETRY_BACKOFF` are described under Miscellaneous control-plane knobs above. The effective values are logged once at startup.

### CORS (HTTP API)

These map to `api.cors.*` in config. When set via env, use comma-separated values.

- `AGENTFIELD_API_CORS_ALLOWED_ORIGINS` (comma-separated)
- `AGENTFIELD_API_CORS_ALLOWED_METHODS` (comma-separated)
- `AGENTFIELD_API_CORS_ALLOWED_HEADERS` (comma-separated): Include `X-Admin-Token` when browser clients access admin or `/debug/pprof/*` endpoints.
- `AGENTFIELD_API_CORS_EXPOSED_HEADERS` (comma-separated)
- `AGENTFIELD_API_CORS_ALLOW_CREDENTIALS` (`true`/`false`)

### DID server identity

The control plane's DID identity (master seed, root DID, and every agent and component DID) is stored in the database. By default, a new registry's public ID is derived deterministically from the absolute `AGENTFIELD_HOME` path, so replicas that share a home path and database converge on one identity; if two start at once, the second adopts the identity the first stored. On later boots the control plane adopts the stored registry, so moving `AGENTFIELD_HOME` keeps the same identity.

- `AGENTFIELD_DID_SERVER_ID` (default: unset): An unpinned startup first selects a registry matching the current home path; otherwise it adopts the sole stored registry. If several registries remain and none matches the current home, startup refuses, lists the stored IDs, and asks you to pin one. On an empty database, a set value names the first registry; otherwise the new registry's public ID is derived from the absolute `AGENTFIELD_HOME` path. On later boots it pins which stored registry this control plane owns. Once registries exist, a pinned ID that matches none of them stops startup. Replicas with different home paths should pin the same stored ID. Equivalent YAML: `features.did.server_id`.
- If agent DIDs remain but their server's `did_registry` row is missing, startup refuses to create a new identity. Restore the row or database from a backup; the master seed exists only there. If permanently lost, revoke its agents with `UPDATE agent_dids SET status = 'revoked' WHERE agentfield_server_id = '<server ID>';` and restart.
- DIDs from other registries in the same database stay resolvable so their credentials still verify, but only the active registry's identities can sign.
- At startup every stored identity is checked against the master seed. A component whose DID cannot be re-derived is retired and gets a new DID when its agent registers again. An agent whose DID cannot be re-derived is refused keys. If it cannot be recovered, revoke it so the node gets a new identity on its next registration (the old identity cannot sign new credentials; historical signatures can still verify with retained public keys or a self-contained `did:key`):

  ```sql
  UPDATE agent_dids SET status = 'revoked' WHERE did = '<agent DID from the startup log>';
  ```

  Then restart the control plane. Revoked rows are kept so their keys are never issued again.

#### Component retirement recovery

Startup quarantines a component whose DID cannot be re-derived, and attempts to retire it without issuing its key. If that write fails transiently, the next registration retries retirement. If it continues to fail, fix database write access or stop the control plane, back up the database, and run the exact statement from the error (substitute the named component DID):

```sql
UPDATE component_dids SET status = 'retired' WHERE did = '<component DID from the error>';
```

Restart and register the agent again to allocate a fresh component DID. Retired rows remain reserved and cannot be reused. Normal component deregistration also retires every duplicate row with the same agent DID, component type, and function name.

#### Lost-root recovery

If startup reports that the root DID does not match its master seed, stop the control plane and back up the database before changing identity state. Restore the original encryption passphrase (`features.did.keystore.encryption_passphrase` in the configuration) if it changed; use the original database backup if the seed is corrupted. Restart with that passphrase and database to preserve the root and agent identities. Changing the home directory or revoking agents alone cannot repair an inconsistent root.

If the original seed/passphrase is permanently lost, an explicit destructive identity reset is required. Stop every replica using this registry, back up the database, replace `<server ID>` below with the affected `did_registry.agentfield_server_id` (escape any SQL quotes), and run both statements in one transaction:

```sql
BEGIN;
UPDATE agent_dids SET status = 'revoked' WHERE agentfield_server_id = '<server ID>';
DELETE FROM did_registry WHERE agentfield_server_id = '<server ID>';
COMMIT;
```

Keep the revoked agent and component rows so their identities remain reserved. Restart with the same `features.did.server_id` / `AGENTFIELD_DID_SERVER_ID` if this was the only registry; on an empty registry table that ID names the new registry. If other registries remain, remove the pin to the deleted ID and select an existing healthy registry explicitly. The next agent registration creates new identities. Old signatures retain their original issuers and can still be checked with retained public keys or a self-contained `did:key`, but the lost identities cannot sign new credentials.

To restore server availability while arranging recovery, set `features.did.enabled: false` in `config/agentfield.yaml` (or the file selected by `AGENTFIELD_CONFIG_FILE`), or set `AGENTFIELD_FEATURES_DID_ENABLED=false`, and restart. This bypasses DID initialization and disables DID/VC operations without resetting identity data. Restore the setting after recovery.

#### DID system defaults and `AGENTFIELD_FEATURES_DID_*`

The DID system and execution receipts (`features.did.vc_requirements.persist_execution_vc`) are on by default for every control-plane entry point, including `af server` (the desktop app and the tray run it too) and `agentfield-server`; no YAML block or environment variable is needed to get agent DIDs and execution VCs. To opt out, set `features.did.enabled: false` in the config file the server reads, or set `AGENTFIELD_FEATURES_DID_ENABLED=false` in the server's own environment, and restart. `af server` reads `agentfield.yaml` from `$HOME/.agentfield`, then `<binary dir>/config`, `./config` and `.`; when the desktop app or the tray starts it, use `~/.agentfield/agentfield.yaml`, because an exported variable does not reach that process. `agentfield-server` reads `config/agentfield.yaml` or the file selected by `AGENTFIELD_CONFIG_FILE`; this keeps existing identity data and only skips DID/VC operations. To keep DIDs but turn off execution receipts only, set `features.did.vc_requirements.require_vc_execution: false` and `features.did.vc_requirements.persist_execution_vc: false` in YAML (or `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION=false` and `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC=false`), or pass `--no-vc-execution` to `af server` / `agentfield-server`.

When execution receipts are enabled, the control plane issues the execution VC itself as soon as an execution reaches a terminal status (`succeeded`, `failed`, `cancelled`, or `timeout`) across synchronous calls, asynchronous status callbacks, cancellations, stale/orphan/held-call reaping, and external ARD invocations. Issuance runs asynchronously and best-effort on a bounded queue with multi-minute retry backoff, bounded drain on shutdown, and a startup plus periodic sweep (7-day lookback) to recover missed receipts so issuing never blocks or fails an execution; it is idempotent per `execution_id`. On `POST /api/v1/execution/vc`, when an execution row exists in the control plane, the stored receipt always takes its status, caller, target, input/output hashes, timing, and trigger provenance from the control plane's record rather than the request body (and non-terminal calls are not persisted); when no execution row exists (local, non-routed calls, including local sub-calls under an existing `workflow_id`), requests whose `execution_id` belongs to a stored execution are refused with `409 Conflict`, and requests targeting an existing stored workflow are refused with `403 Forbidden` unless the posting agent already has a stored execution in that workflow. With DID authentication enabled (`features.did.authorization.did_auth_enabled: true`), that `403` guard enforces authentication: a new `execution_id` under a stored workflow must come from a cryptographically verified caller DID matching the posting agent. With DID authentication off (the default), the `403` check is a consistency check on the request body and unverified `X-Caller-Agent-ID` / `X-Agent-Node-ID` header (which is not verified per-agent even when a shared API key is configured), not caller authentication; it also applies only to workflow IDs already stored in the control plane (an unstored client-chosen workflow ID can receive request-sourced receipts before a run is created). Accepted request-sourced receipts are signed by the control plane with `audit.metadata.facts_source: "request"`, never change the control-plane-signed workflow VC on either `GET /api/v1/did/workflow/:workflow_id/vc-chain` or `POST /api/v1/did/workflow/:workflow_id/vc` (whose status, step counts, and component list come only from control-plane-stored executions), and are reported by both CLI `verify` and `verify-audit` per receipt as "facts reported by the caller" with `caller_reported_facts: true`, a `facts_source_request` warning, and a score below 100. On `POST /api/v1/did/workflow/:workflow_id/vc`, the control plane builds and signs the workflow VC solely from stored execution VCs for that workflow (reusing the chain/export builder); `execution_vc_ids`, `session_id`, and `status` in the request body are accepted for compatibility but ignored for what gets signed, and a workflow with no stored execution VCs returns `404 Not Found` without writing a row. An export made before this version has a workflow summary that is not signed by the control plane and is reported as such (`issuer_trusted: false` on the workflow summary; offline verification can still pin `--issuer`), while its per-step execution receipts are still checked. Offline CLI verification (`af vc verify` / `af verify`) without `--issuer` checks integrity and signatures, exits `0` with `valid: true`, and reports `issuer_trusted: false` with a warning; pass `--issuer <control-plane DID>` (record `issuer_did` from `GET /api/v1/did/issuer-public-key` when you set the server up) to pin the signer and fail verification if signed by anyone else. Because `valid` stays `true` (and `issuer_trusted` stays `true` when verified with a trusted issuer or server-side `verify-audit`) for validly signed request-sourced receipts, verifiers and automated gates that accept only control-plane-observed facts should require `caller_reported_facts: false` (or inspect per-receipt `component_results[].caller_reported` / `facts_source`) rather than checking `valid` or `issuer_trusted` alone. Recording a non-empty `caller_did` on routed executions requires DID request authentication (`features.did.authorization.did_auth_enabled`, which defaults to `false`); with DID auth off or on direct user/API calls, `caller_did` is left empty. With DID authentication on, the SDKs sign every receipt post and the control plane verifies signed request bodies up to 1 MiB (`maxBodySize` in control-plane/internal/server/middleware/did_auth.go), so a receipt whose embedded input and output exceed that is refused with 413 and not recorded. Every execution receipt and workflow VC is signed by the control plane's DID, naming the agent that ran it and the verified caller (when present). The control plane ensures the target node's DID when available, retrying transient errors; only a quarantined or permanently broken agent identity produces a receipt with an empty `target_did` and `agent_node_id` in metadata.

The `features.did.*` settings below bind to `AGENTFIELD_FEATURES_DID_*` variables in both `af server` and `agentfield-server`, with the defaults shown; each overrides the YAML at the path given. The boolean variables marked "explicit" are applied as given, including `false`; when unset, the default wins. Use `AGENTFIELD_DID_SERVER_ID` above to set the server ID: `features.did.server_id` has no explicit `AGENTFIELD_FEATURES_DID_*` binding (a YAML file that sets `features.did.server_id` can still be overridden through the generic mapping, as before).

- `AGENTFIELD_FEATURES_DID_ENABLED` (default: `true`; an explicit `false` is honored): Enables the DID system. Equivalent YAML: `features.did.enabled`.
- `AGENTFIELD_FEATURES_DID_METHOD` (default: `did:key`): DID method for issued identities. Equivalent YAML: `features.did.method`.
- `AGENTFIELD_FEATURES_DID_KEY_ALGORITHM` (default: `Ed25519`): Key algorithm for the master seed and derived keys. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.key_algorithm`.
- `AGENTFIELD_FEATURES_DID_DERIVATION_METHOD` (default: `BIP32`): Key derivation method. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.derivation_method`.
- `AGENTFIELD_FEATURES_DID_KEY_ROTATION_DAYS` (default: `90`): Key rotation interval in days. Equivalent YAML: `features.did.key_rotation_days`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_REGISTRATION` (default: `true`; an explicit `false` is honored): Require a VC for agent registration. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.vc_requirements.require_vc_registration`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_EXECUTION` (default: `true`; an explicit `false` is honored): Require a VC for agent execution. Equivalent YAML: `features.did.vc_requirements.require_vc_execution`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_REQUIRE_VC_CROSS_AGENT` (default: `true`; an explicit `false` is honored): Require a VC for agent-to-agent calls. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.vc_requirements.require_vc_cross_agent`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORE_INPUT_OUTPUT` (default: `false`): Store execution inputs and outputs in the execution VC instead of hashes. Equivalent YAML: `features.did.vc_requirements.store_input_output`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_HASH_SENSITIVE_DATA` (default: `true`; an explicit `false` is honored): Hash sensitive fields in execution VCs. Equivalent YAML: `features.did.vc_requirements.hash_sensitive_data`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_PERSIST_EXECUTION_VC` (default: `true`; an explicit `false` is honored): Persist an execution VC for every execution. Equivalent YAML: `features.did.vc_requirements.persist_execution_vc`.
- `AGENTFIELD_FEATURES_DID_VC_REQUIREMENTS_STORAGE_MODE` (default: `inline`): Where execution VCs are stored. Equivalent YAML: `features.did.vc_requirements.storage_mode`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_TYPE` (default: `local`): Keystore implementation. Equivalent YAML: `features.did.keystore.type`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_PATH` (default: `./data/keys`): Keystore directory; the default resolves to `$AGENTFIELD_HOME/data/keys` (`~/.agentfield/data/keys` when `AGENTFIELD_HOME` is unset). Equivalent YAML: `features.did.keystore.path`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION` (default: `AES-256-GCM`): Symmetric encryption for stored keys. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.keystore.encryption`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_ENCRYPTION_PASSPHRASE` (default: unset): When set, the master seed is encrypted at rest under a key derived from this passphrase; when unset, master-seed encryption is not enabled. Keep it stable: the seed can only be recovered with the original passphrase. Equivalent YAML: `features.did.keystore.encryption_passphrase`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_ENABLED` (default: `true`; an explicit `false` is honored): Keystore backups. Accepted; not used by the control plane yet. Equivalent YAML: `features.did.keystore.backup_enabled`.
- `AGENTFIELD_FEATURES_DID_KEYSTORE_BACKUP_INTERVAL` (default: `24h`): Interval between keystore backups (Go duration). Accepted; not used by the control plane yet. Equivalent YAML: `features.did.keystore.backup_interval`.

### Authorization (VC-Based Permissions)

When enabled, the control plane issues DID identities to agents and enforces tag-based access policies on agent-to-agent calls.

- `AGENTFIELD_AUTHORIZATION_ENABLED` (default: `false`): Enable VC-based authorization.
- `AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN` (recommended): Separate token for admin operations, `/api/v1/settings/observability-webhook*`, and `/debug/pprof/*`; clients send it in `X-Admin-Token`. Without it, those endpoints rely on the global API key, so do not expose pprof outside trusted networks unless authentication is configured.
- `AGENTFIELD_AUTHORIZATION_TAG_APPROVAL_MODE` (default: `auto`): Approval mode for proposed tags that match no rule in `tag_approval_rules.rules`: `auto` (approved immediately), `manual` (an admin must approve them before the agent becomes ready), or `forbidden` (registration with those tags is rejected). Equivalent YAML: `features.did.authorization.tag_approval_rules.default_mode`.
- `AGENTFIELD_AUTHORIZATION_DEFAULT_DENY` (default: `false`): When `true`, the tag policy middleware returns HTTP 403 for any request where no access policy matches the `(caller_tags, target_tags, function)` tuple. Default is `false`, preserving the existing behavior of allowing unmatched requests. The unmatched tuple is logged at `DEBUG` in both modes for diagnosis. Equivalent YAML: `features.did.authorization.default_deny`.

### Observability Webhook (Outbound Event Feed)

Configure the global outbound observability webhook from YAML (`observability.webhook.*`) or environment variables. Environment variables work even with `AGENTFIELD_CONFIG_FILE=/dev/null`. When a URL is set from YAML or environment variables, the webhook is managed by config: `GET /api/v1/settings/observability-webhook` reports `"managed_by_config": true` without returning the secret (header values are masked as `"***"`), and `POST`/`DELETE` return `409 Conflict`.

- `AGENTFIELD_OBSERVABILITY_WEBHOOK_URL`: Target HTTP(S) URL for batched event delivery. Equivalent YAML: `observability.webhook.url`. (For in-cluster or private-IP receivers, allowlist the destination host/CIDR via `AGENTFIELD_WEBHOOK_ALLOWED_HOSTS`.)
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_SECRET`: Optional secret used to sign each batch body with `X-AgentField-Signature: sha256=<hex>`. Equivalent YAML: `observability.webhook.secret`.
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_HEADERS`: Optional JSON object of custom HTTP headers sent on every delivery (for example `{"Authorization":"Bearer token"}`). Invalid JSON causes startup to fail. Equivalent YAML: `observability.webhook.headers`.
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_ENABLED` (default: `true` when a URL is set): Accepts `true`, `false`, `1`, or `0`; any other value fails startup. Set to `false` to keep the webhook config-managed while pausing outbound delivery. Equivalent YAML: `observability.webhook.enabled`.
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE` (default: `true`): Accepts `true`, `false`, `1`, or `0`; any other value fails startup. Automatically redrives eligible dead-letter queue entries in the background on startup, any config change (URL, headers, secret, or enabled flag), receiver recovery, and periodic sweeps. Set to `false` to require manual redrive via `POST /api/v1/settings/observability-webhook/redrive`. Equivalent YAML: `observability.webhook.auto_redrive`.
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_INTERVAL` (default: `1m`): Positive Go duration (for example `30s`, `1m`) between periodic background sweeps of eligible dead-letter queue entries while the webhook receiver is healthy. Equivalent YAML: `observability.webhook.auto_redrive_interval`.
- `AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE_MAX_RETRIES` (default: `10`, minimum: `1`): Integer `>= 1` specifying automatic redrive attempts beyond initial delivery attempts (`MaxAttempts`). Receiver-wide errors (`401`, `403`, `404`, `407`, `408`, `429`, `5xx`, network/timeout errors) are treated as outages and drain automatically on recovery without parking rows; payload-level 4xx rejections (`400`, `413`, `422`, etc.) stay in the DLQ and are parked once `retry_count >= MaxAttempts + auto_redrive_max_retries` (reported in `dead_letter_parked_count` on the status endpoint) while manual redrive still attempts every row. Equivalent YAML: `observability.webhook.auto_redrive_max_retries`.

While the webhook receiver is down, events are routed directly to the dead-letter queue so nothing is dropped; an in-memory spill buffer bounded by event count absorbs short bursts while switching to direct DLQ writes, and graceful shutdown flushes queued events to the DLQ for up to 5 s. Once the webhook receiver answers again (or on startup, config change, or periodic sweep), eligible rows in the dead-letter queue are resent automatically (oldest first, in batches, preserving each event's `event_id`) unless `observability.webhook.auto_redrive` / `AGENTFIELD_OBSERVABILITY_WEBHOOK_AUTO_REDRIVE` is turned off; manual redrive via `POST /api/v1/settings/observability-webhook/redrive` remains available at any time. Because redriven outage events can arrive after newer live events—and when several control-plane replicas share one PostgreSQL DLQ, each replica may redrive the same rows—the webhook receiver must accept out-of-order and duplicate delivery and deduplicate by `event_id`. A receiver that answers a receiver-wide status such as `403` or `5xx` for one particular event (for example a firewall rule matching its content) holds delivery of the events queued behind it until the receiver stops refusing it or the dead-letter queue is cleared; check `last_error` on the status endpoint.

Each forwarded event includes a unique UUID `event_id` (stable across retries and dead-letter queue redrives). Forwarded event sources include `execution` (with `parent_execution_id`, `caller_did`, and `target_did` using `did:web` when known), `node`, `reasoner`, `system`, `access` (`access_decision` with optional `failed_constraint`), `identity` (`agent_tags_approved`, `agent_tags_rejected`, `agent_tags_revoked`, `did_registered` with `method: "key" | "web"`), and `credential` (`execution_credential_issued`, `workflow_credential_issued`).

### Connector (External Management API)

The connector API provides token-authenticated management endpoints for external systems (CI/CD, orchestration platforms, dashboards).

- `AGENTFIELD_CONNECTOR_ENABLED` (default: `false`): Set to `true` to expose the `/connector/*` endpoints.
- `AGENTFIELD_CONNECTOR_TOKEN` (optional): Bearer token required for all `/connector/*` endpoints.

Capabilities are granted one variable at a time. Each accepts `true` (full
access), `readonly` (GET only — writes are rejected with HTTP 403) or `false`.
**A capability that is not set is disabled**, so grant only what the connector
needs. These map to `features.connector.capabilities.<name>` in the YAML config.

- `AGENTFIELD_CONNECTOR_CAP_POLICY_MANAGEMENT`
- `AGENTFIELD_CONNECTOR_CAP_TAG_MANAGEMENT`
- `AGENTFIELD_CONNECTOR_CAP_DID_MANAGEMENT`
- `AGENTFIELD_CONNECTOR_CAP_REASONER_MANAGEMENT`
- `AGENTFIELD_CONNECTOR_CAP_STATUS_READ`
- `AGENTFIELD_CONNECTOR_CAP_OBSERVABILITY_CONFIG`
- `AGENTFIELD_CONNECTOR_CAP_CONFIG_MANAGEMENT`

Example:
```
AGENTFIELD_CONNECTOR_ENABLED=true
AGENTFIELD_CONNECTOR_TOKEN=my-secret-token
AGENTFIELD_CONNECTOR_CAP_STATUS_READ=true
AGENTFIELD_CONNECTOR_CAP_REASONER_MANAGEMENT=readonly
AGENTFIELD_CONNECTOR_CAP_DID_MANAGEMENT=false
```

## Agent Nodes

### Structured logging (SDKs)

- `AGENTFIELD_LOGS_ENABLED` (default: `true`): Enables Python, Go, and TypeScript agent-node stdout/stderr capture and the `/agentfield/v1/logs` endpoint. This controls capture, not control-plane execution-log dispatch.
- `AGENTFIELD_LOG_STDOUT` (read by Python, Go, and TypeScript; default: on): Controls whether structured execution records are mirrored to stdout as JSON. Set to `0`, `false`, `no`, or `off` (case-insensitive, surrounding whitespace ignored) to suppress the mirror; control-plane dispatch continues unchanged for records carrying an execution ID. Any other value — including `1`, `true`, `yes`, an unset variable and a set-but-empty one — keeps the mirror on, so a typo cannot silently drop log output. All three SDKs skip control-plane dispatch for a record with no execution id, so such records are stdout-only and disabling the mirror drops them entirely. Because the node-log ring behind `GET /agentfield/v1/logs` is fed by the process's captured stdout, disabling the mirror also removes structured records from that ring.
- `AGENTFIELD_LOG_QUEUE` (Python only; default: on): Defers SDK logger writes to a dedicated writer when logging from a running event loop to stdout backed by a real file descriptor. Set to `0`, `false`, `no`, or `off` (case-insensitive, surrounding whitespace ignored) to restore inline synchronous writes; any other value, including an unset or set-but-empty value, keeps deferral enabled. Calls outside a running event loop and writes to captures such as `StringIO` remain inline unless an SDK log backlog already exists. Structured and human-readable SDK logger lines share the FIFO and retain their relative order, but ordering between those lines and a user's own bare `print()` calls is not guaranteed.
- `AGENTFIELD_LOG_QUEUE_SIZE` (Python only; default: `1024` lines): Maximum number of pending SDK logger lines. Integers below 1 are clamped to 1 and non-integers use the default. When stdout back-pressure fills the queue, the oldest pending lines are discarded without blocking the producer; once a later line can be written to the same output destination, a structured `log.dropped` warning reports the number discarded for that destination.
- `AGENTFIELD_LOG_QUEUE_FLUSH_SECONDS` (Python only; default: `2.0` seconds): Bounds the interpreter-exit wait for pending SDK logger lines. Negative values are clamped to zero; invalid and non-finite values use the default. A permanently stalled stdout therefore cannot hang normal interpreter shutdown. `os._exit()` bypasses Python's exit handlers and this flush; use `AGENTFIELD_LOG_QUEUE=false` when a process requires inline writes before such an exit.
- `AGENTFIELD_LOG_TRUNCATE` (Python default: `200` characters): Truncates human-readable plain log messages and visible plain-log payloads. It does not truncate structured records.
- `AGENTFIELD_LOG_PAYLOADS` (Python default: `false`): Shows payloads in human-readable plain logs when `true`. Structured execution attributes are unaffected.
- `AGENTFIELD_LOG_MAX_LINE_BYTES` (default: `16384`): Maximum process-log line size in bytes. Python clamps every integer below 256 (including zero and negatives) to 256; Go and TypeScript instead reject values below 256 and use the 16384-byte default. Python and Go reject non-integers, while TypeScript prefix-parses them (`512abc` becomes `512`). Thus a value of `100` yields an effective cap of 256 in Python and 16384 in Go and TypeScript: in those two SDKs there is no minimum, only a rejection *upward* to the default, so asking for a smaller cap silently gives you a 64x larger one. In Python this cap applies both to the stdout/stderr tee feeding `/agentfield/v1/logs` and to structured-mirror elision; the mirror elides attributes, then the message or entire record as needed so the complete JSON envelope remains valid JSON within the cap.
- `AGENTFIELD_LOG_BUFFER_BYTES` (default: `4194304`): Approximate total byte capacity of the in-memory process-log capture ring; oldest entries are discarded when full.

Agent nodes run as separate processes/pods and register with the control plane. The most important Kubernetes-specific concept is:

- The **control plane must be able to reach the agent** at the URL the agent registers (its callback/public URL).
- In Kubernetes, this should usually be a `Service` DNS name (for example `http://my-agent.default.svc.cluster.local:8001`).

The same concept applies to **Docker**:

- If the control plane runs in a container and the agent runs on your host, set the agent’s callback/public URL to `host.docker.internal` (or the Docker host gateway on Linux).
- If both run in the same Docker network/Compose project, set the callback/public URL to the agent service name (for example `http://demo-go-agent:8001`).

### Graceful shutdown (Go & TypeScript SDK agents)

- `AGENTFIELD_SHUTDOWN_TIMEOUT` (default: `30s`): How long a Go or TypeScript **agent node** waits for its in-flight executions to drain during graceful shutdown, triggered by SIGTERM or SIGINT. The Go SDK also exposes `POST /shutdown`; this is not a TypeScript SDK route. The setting accepts bare seconds (`30`) or a duration string (`30s`, `5m`); an invalid value logs a warning and falls back to the default. In the Go SDK, `Config.ShutdownTimeout` takes precedence over this variable.

When the deadline expires the agent cancels whatever is still running and allows up to 5 additional seconds for those executions to settle and report terminal status. Total shutdown time is therefore the configured timeout, plus up to 5 seconds of post-cancel settlement, plus the time required to notify the control plane.

Note that this is the **agent-node** meaning of the variable. The control plane reads the same variable name for a different purpose — the grace period for draining its own HTTP server (see "Miscellaneous control-plane knobs" above). They are separate processes, so one exported value applies to each independently; give them different values by setting the variable per process rather than globally.

The Python SDK's equivalent setting is documented under "Python SDK agents" below.

In Kubernetes, set the agent pod's `terminationGracePeriodSeconds` at least 15 seconds higher than `AGENTFIELD_SHUTDOWN_TIMEOUT` to cover five seconds of post-cancel settlement and ten seconds of callback/process-exit headroom.

### Go SDK agents (example: `examples/go_agent_nodes`)

- `AGENTFIELD_URL` (optional): Control plane base URL (example: `http://agentfield:8080`).
- `AGENTFIELD_TOKEN` (optional): Bearer token (use this if you enable `AGENTFIELD_API_KEY` on the control plane).
- `AGENT_NODE_ID` (optional): Node id (default varies by example).
- `AGENT_LISTEN_ADDR` (optional): Listen address (default: `:8001`).
- `AGENT_PUBLIC_URL` (recommended in Docker/Kubernetes): Public URL the control plane will call back to (example: `http://my-agent:8001`).

### Python SDK agents

- `AGENTFIELD_URL` (recommended): Control plane base URL.
- `AGENT_NODE_ID` (optional): Node id.
- `AGENT_CALLBACK_URL` (recommended in Docker/Kubernetes): URL the control plane will call back to (examples: `http://my-agent:8001`, or for host-run agents with Dockerized control plane: `http://host.docker.internal:8001`).
- `AGENTFIELD_LOG_STDOUT`: see "Structured logging (SDKs)" above; it applies to the Python, Go, and TypeScript SDKs alike.
- `AGENTFIELD_SHUTDOWN_TIMEOUT` (optional, default `30s`): Graceful-shutdown budget for both direct HTTP requests and control-plane-dispatched reasoners. Accepts bare seconds (`30`), seconds (`30s`), or minutes (`5m`). `app.serve(timeout_graceful_shutdown=N)` remains supported and sets both budgets unless this environment variable is explicitly set; when both are set, the `serve()` argument still controls uvicorn's direct-HTTP drain while this variable controls dispatched reasoners.
- `AGENTFIELD_DISABLE_IP_DETECTION` (optional, default off): Set to `1`, `true` or `yes` (case-insensitive, surrounding whitespace ignored) to stop the Python SDK from probing the cloud metadata services (`169.254.169.254` for AWS/Azure, `metadata.google.internal` for GCP) and `https://api.ipify.org` for the node's public address. On Kubernetes those requests are typically denied by a `NetworkPolicy` and show up as deny-log noise. In detail:
  - **What it disables.** The probe is one step of callback-URL discovery (`_detect_container_ip()`, whose only caller is `_build_callback_candidates()`), and it only runs when the SDK believes it is inside a container — `/.dockerenv` exists, `/proc/1/cgroup` mentions docker/containerd/kubepods, any `KUBERNETES_*` variable is set, or `CONTAINER` / `DOCKER_CONTAINER` / `RAILWAY_ENVIRONMENT` is set. This variable gates that single call site, so with it on the SDK makes no metadata or `api.ipify.org` request on any code path.
  - **When you would set it.** Discovery already skips the probe on its own as soon as it has a callback URL to start from — the `callback_url=` constructor argument or `AGENT_CALLBACK_URL` — so most deployments need nothing. Note also that in the current SDK an agent started with `app.serve()` only enters callback discovery when it was constructed with `callback_url=...`; given `AGENT_CALLBACK_URL`, or neither, `serve()` derives `base_url` itself and never calls the discovery helpers. Set this variable when you want the no-egress guarantee to hold regardless of how the agent is constructed, or when your code calls `_build_callback_candidates()` / `_resolve_callback_url()` / `AgentFieldHandler.register_with_agentfield_server()` directly.
  - **What it does not disable.** It is not a network kill switch. The SDK still determines its local address with a UDP `socket.connect()` toward `8.8.8.8:80`, which only asks the kernel which interface would be used — no packets are sent and no DNS lookup happens — and the agent still registers and heartbeats against the control plane as usual.
  - **What it costs.** Only the public-IP entry disappears from the callback candidate list. The Railway internal hostname, the node's local-network address, the container hostname, `host.docker.internal` and the localhost fallbacks are all still offered.

Many Python examples also require model provider credentials (for example `OPENAI_API_KEY`), depending on the `AIConfig` you choose.

### Graceful shutdown (Python SDK)

On SIGTERM or a graceful `POST /shutdown`, the node immediately stops heartbeats, notifies the control plane that it is stopping, and drains in-progress reasoners before closing the callback client. A reasoner still running when `AGENTFIELD_SHUTDOWN_TIMEOUT` expires is cancelled and receives a terminal `cancelled` status whose reason identifies shutdown, so the execution is not left running indefinitely.

`af stop` waits **at least** the node's shutdown budget, not exactly that duration: its total wait also includes the initial HTTP request and, when needed, the signal fallback after the budget expires.

For Kubernetes, set `terminationGracePeriodSeconds` to a value greater than the shutdown budget. This leaves time for the terminal callback and normal process teardown after the reasoner drain. `app.serve()` owns the production uvicorn-aware signal lifecycle.

### Harness process budget (Go SDK)

These settings apply to every Go SDK harness provider, including legacy Aforge,
and to doctor version probes. They are SDK environment settings with no
control-plane YAML mapping; other SDKs are unchanged.

- `AGENTFIELD_HARNESS_CHILD_GOMAXPROCS` (optional): Child-only `GOMAXPROCS`,
  used only when neither the parent environment nor the caller's environment map
  explicitly sets `GOMAXPROCS`. A positive integer applies everywhere. Unset (or
  invalid), children get `2` only inside a cgroup whose PID/thread limit is
  known and at most 4,096; elsewhere nothing is set, because `GOMAXPROCS` also
  caps a child's own `go build` / `go test` parallelism. `0` or `off`
  (case-insensitive) disables it. Per-call environment values override the
  parent setting.
  An explicit empty/unset `GOMAXPROCS` is respected.
- `AGENTFIELD_HARNESS_PID_WATERMARK` (optional, default `70`): Integer percentage
  `1`–`100`, read from the node's environment, not the child overlay. `0`
  disables admission; invalid values use `70`. On Linux, at or above this
  percentage of the own cgroup's PID/thread limit, child launches wait in FIFO
  order within the SDK process, polling every 100 ms. The call timeout includes
  this wait; a call with no timeout waits at most 10 minutes. Unlimited,
  unreadable or zero-limit cgroups and other platforms skip admission.

The existing provider concurrency caps remain in force. Admission does not
reserve future threads or coordinate separate SDK processes. One log per wait
reports usage, budget and queued calls; a deadline reports `timed out waiting
for process headroom` with the budget numbers, without a fresh harness retry.
`harness.ProcessBudget()` exposes `Known`, `Budget`, `InUse`, and the local
`Waiting` count. See the [Go SDK documentation](../sdk/go/README.md#harness-process-budget).

### OpenCode harness runs (all SDKs)

Python, Go, and TypeScript OpenCode harness runs use the generated per-run agent configuration by default.

- `AGENTFIELD_OPENCODE_INLINE_SYSTEM_PROMPT` (optional): Set to `1`, `true`, `yes`, or `on` (case-insensitive, surrounding whitespace ignored) to opt into the legacy inline system-prompt transport for rollback or compatibility testing. This does not change authentication handling or add credentials to the prompt. A value in the per-call harness environment takes precedence over the ambient process environment.
- `AGENTFIELD_OPENCODE_STEPS` (optional, default `500`): Positive integer serialized as the generated OpenCode agent's `steps`. Invalid, non-numeric, zero, and negative values are ignored. A value in the per-call harness environment takes precedence over the ambient process environment. This setting is independent of the harness `max_turns` option.

### MiniMax video generation

- `MINIMAX_API_KEY`: API key used by the Python SDK's MiniMax media provider.
- `MINIMAX_BASE_URL` (optional): API base URL. Defaults to `https://api.minimax.io/v1`; use `https://api.minimaxi.com/v1` for the China endpoint.

MiniMax video models are routed with the `minimax/` model prefix. The model suffix is sent unchanged to the video generation API.

### WaveSpeedAI media generation

- `WAVESPEED_API_KEY`: API key used by the Python SDK's WaveSpeedAI media provider. `AIConfig(wavespeed_api_key=...)` takes precedence when set.

WaveSpeedAI image, audio, and video models are routed with the `wavespeed/` model prefix (for example `wavespeed/bytedance/seedream-v5.5`). The model suffix is sent unchanged as the model id, and extra keyword arguments are sent as model inputs.

### OpenRouter attribution

OpenRouter attribution is request metadata, not authentication. AgentField SDKs send these as `HTTP-Referer`, `X-OpenRouter-Title`, and `X-Title` for OpenRouter requests.

- `AGENTFIELD_OPENROUTER_SITE_URL` (default: `https://agentfield.ai`)
- `AGENTFIELD_OPENROUTER_APP_NAME` (default: `AgentField AI`)
- `OR_SITE_URL`, `OR_APP_NAME`: LiteLLM-compatible attribution env vars.
- `AGENTFIELD_OPENROUTER_ATTRIBUTION=false`: Disable OpenRouter attribution headers/env propagation.

Explicit SDK config or explicit request headers win over env defaults. `AGENTFIELD_API_KEY`, SDK `api_key` / `apiKey`, Go `WithAPIKey`, and the `X-API-Key` header are only for AgentField control-plane authentication and are not used for OpenRouter attribution.

### Infron

- `INFRON_API_KEY`: API key for the Infron gateway. When it is the only gateway key set, the Go SDK's `ai.DefaultConfig()` points at `https://llm.onerouter.pro/v1` (`onerouter.pro` is the domain Infron serves its gateway from). `OPENAI_API_KEY` and `OPENROUTER_API_KEY` both keep precedence over it, so adding this key never reroutes an existing deployment.

Infron is OpenAI-compatible and serves the standard `<provider>/<model>` ids, so a model moves across by prefix alone (`infron/moonshotai/kimi-k2.6`). The `infron/` prefix is a routing marker only and is stripped before the request is sent, since the gateway serves the bare id.

Attribution is sent as `HTTP-Referer` and `X-Title`:

- `AGENTFIELD_INFRON_SITE_URL` (default: `https://agentfield.ai`)
- `AGENTFIELD_INFRON_APP_NAME` (default: `AgentField AI`)
- `AGENTFIELD_INFRON_ATTRIBUTION=false`: Disable Infron attribution headers.

When the `AGENTFIELD_INFRON_*` vars are unset, these OpenRouter attribution values are used as fallbacks, so a deployment that already declares its identity keeps it after switching gateways: `AGENTFIELD_OPENROUTER_SITE_URL`, `OR_SITE_URL`, `AGENTFIELD_OPENROUTER_APP_NAME`, `OR_APP_NAME`. The opt-out travels with them: when `AGENTFIELD_OPENROUTER_ATTRIBUTION=false`, these values are not inherited and the Infron defaults apply instead. To control Infron attribution specifically, set the `AGENTFIELD_INFRON_*` vars explicitly or disable it with `AGENTFIELD_INFRON_ATTRIBUTION=false`.

### IO Intelligence (io.net)

- `IONET_API_KEY`: API key for IO Intelligence. When it is the only provider key set, the Go SDK's `ai.DefaultConfig()` points at `https://api.intelligence.io.solutions/api/v1`. `OPENAI_API_KEY`, `INFRON_API_KEY` and `OPENROUTER_API_KEY` all keep precedence over it, so adding this key never reroutes an existing deployment. When `AI_MODEL` is unset, the model defaults to `meta-llama/Llama-3.3-70B-Instruct` (io.net serves no `gpt-4o`, so the global fallback would 404; io.net rotates its catalog, so if that id is ever retired, set `AI_MODEL` to any current id from `GET /models`); routing through a custom `AI_BASE_URL` the SDK cannot recognize as io.net requires setting `AI_MODEL`.

IO Intelligence is OpenAI-compatible (Chat Completions) and serves Hugging Face-style `org/name` model ids, so a model moves across by id alone (`meta-llama/Llama-3.3-70B-Instruct`; the exact list comes from `GET /models` on the configured base URL). An `ionet/` prefix is accepted as a routing marker for callers that select the gateway by model string, and is stripped before the request is sent, since the endpoint serves the bare id. The marker rewrites the model string only — it never reroutes a request on its own; the base URL still follows the provider-key precedence above.

### Runcrate

- `RUNCRATE_API_KEY`: API key for Runcrate. When it is the only provider key set, the Go SDK's `ai.DefaultConfig()` points at `https://api.runcrate.ai/v1`. `OPENAI_API_KEY`, `INFRON_API_KEY`, `IONET_API_KEY` and `OPENROUTER_API_KEY` all keep precedence over it, so adding this key never reroutes an existing deployment. When `AI_MODEL` is unset, the model defaults to `deepseek-ai/DeepSeek-V4.1-Flash` (Runcrate serves open-weight models only, so the global `gpt-4o` fallback would 404); routing through a custom `AI_BASE_URL` the SDK cannot recognize as Runcrate requires setting `AI_MODEL`.

Runcrate is OpenAI-compatible (Chat Completions) and serves Hugging Face-style `org/name` model ids (`deepseek-ai/DeepSeek-V4.1-Flash`, `zai-org/GLM-5.3`; the exact list comes from `GET /models` on the configured base URL). A `runcrate/` prefix is accepted as a routing marker for callers that select the gateway by model string, and is stripped before the request is sent, since the endpoint serves the bare id. The marker rewrites the model string only and never reroutes a request on its own; the base URL still follows the provider-key precedence above.

### CloudGPU

- `CLOUDGPU_API_KEY`: API key for CloudGPU. When it is the only provider key set, the Go SDK's `ai.DefaultConfig()` points at `https://cloudgpu.app/v1`. `OPENAI_API_KEY`, `INFRON_API_KEY`, `IONET_API_KEY`, `RUNCRATE_API_KEY` and `OPENROUTER_API_KEY` all keep precedence over it, so adding this key never reroutes an existing deployment. When `AI_MODEL` is unset, the model defaults to `deepseek-v4-flash`; routing through a custom `AI_BASE_URL` the SDK cannot recognize as CloudGPU requires setting `AI_MODEL`.

CloudGPU is OpenAI-compatible (Chat Completions) and serves bare model ids (`deepseek-v4-flash`, `glm-5.3`, `kimi-k3`; the exact list comes from `GET /models` on the configured base URL). A `cloudgpu/` prefix is accepted as a routing marker for callers that select the gateway by model string, and is stripped before the request is sent, since the endpoint serves the bare id. The marker rewrites the model string only and never reroutes a request on its own; the base URL still follows the provider-key precedence above.

### TrustedRouter

- `TRUSTEDROUTER_API_KEY`: API key for TrustedRouter. When it is the only provider key set, the Go SDK's `ai.DefaultConfig()` points at `https://api.trustedrouter.com/v1`. `OPENAI_API_KEY`, `INFRON_API_KEY`, `IONET_API_KEY`, `RUNCRATE_API_KEY`, `CLOUDGPU_API_KEY` and `OPENROUTER_API_KEY` all keep precedence over it, so adding this key never reroutes an existing deployment. When `AI_MODEL` is unset, the model defaults to `deepseek/deepseek-v4-flash`; routing through a custom `AI_BASE_URL` the SDK cannot recognize as TrustedRouter requires setting `AI_MODEL`.

TrustedRouter is OpenAI-compatible (Chat Completions) and serves `vendor/name` model ids (`deepseek/deepseek-v4-flash`, `google/gemini-4-hydrogen`, `z-ai/glm-5.4`). Any chat model id from the public list at `https://api.trustedrouter.com/v1/models` works in `AI_MODEL`. Ids are sent unchanged, including `trustedrouter/auto` and other models published under `trustedrouter/`.

Attribution is sent as `X-Title: AgentField AI` and `HTTP-Referer: https://agentfield.ai`, with no configured values. `AGENTFIELD_OPENROUTER_ATTRIBUTION=false` disables it.

### Harness (SDKs)

- `AGENTFIELD_HARNESS_DEPTH`: Marks subprocesses running inside an AgentField
  harness session. The SDKs set it to `1` for a first-level child and increment
  an inherited numeric value for nested sessions. An explicit per-call `env`
  value wins over the derived depth.

### LLM observability (Python SDK)

- `AGENTFIELD_LITELLM_CALLBACKS`: Comma-separated LiteLLM callback names. When
  unset or empty, AgentField registers nothing. Setting it also opts into the
  execution-correlation metadata stamp for `app.ai` text completions.
- `AGENTFIELD_LITELLM_METADATA=true`: Opt into the execution-correlation stamp
  without configuring an AgentField-managed callback. Set it to `false` to
  disable the stamp while retaining callback registration. When neither
  observability variable is configured, stamping is off.

See [LLM observability](llm-observability.md) for metadata fields, scope, and
callback behavior.

### Tracing (control plane)

- `AGENTFIELD_TRACING_ENABLED`: Set to `true` or `1` to enable tracing. Setting any of the endpoint variables below also enables it.
- `AGENTFIELD_TRACING_EXPORTER`: `otlp-http` (default) or `otlp-grpc`. For any other value, the control plane logs a startup warning, continues running, and leaves tracing disabled.
- `AGENTFIELD_TRACING_ENDPOINT`: AgentField-native endpoint setting (the env equivalent of `features.tracing.endpoint` in YAML).
- `OTEL_EXPORTER_OTLP_ENDPOINT`: Standard generic OTLP endpoint.
- `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`: Standard trace-specific OTLP endpoint.
- `AGENTFIELD_TRACING_INSECURE`: Set to `true` or `1` to force plaintext transport for a bare `host:port` endpoint. An explicit `http://` URL is already plaintext; `https://` retains TLS.
- `OTEL_SERVICE_NAME`: Service name attached to exported spans (default `agentfield`).

Endpoint precedence, highest first: `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`, then `AGENTFIELD_TRACING_ENDPOINT`. When none is set, the default is `localhost:4318` for `otlp-http` and `localhost:4317` for `otlp-grpc`.

Each endpoint accepts either a bare `host:port` or a full `http://` / `https://` URL. For an invalid endpoint or unsupported scheme, the control plane logs a startup warning, continues running, and leaves tracing disabled. For HTTP export a URL without a path sends the trace signal to `/v1/traces`.

For a local OpenTelemetry Collector, use `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. For Langfuse through an OTel Collector, point this variable at the collector's OTLP/HTTP listener and configure the collector's authenticated Langfuse export pipeline; use `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces` when specifying the trace signal URL directly.
