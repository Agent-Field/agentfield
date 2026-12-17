# Floo Integration

This pack ships a deterministic Go capability node that wraps the remote Floo MCP server.

Floo - build and run production web apps with your agent: hosting, Postgres, auth, scheduled jobs and storage, managed through MCP. Use the node when an AgentField agent needs to build, deploy, or manage an app on Floo through those MCP tools instead of calling the MCP server directly.

Docs: https://getfloo.com/docs/guides/mcp

## Capability Node

Required env:

```bash
export FLOO_KEY=<your Floo API key>
```

Useful capabilities:

- `health`: confirm the Floo MCP server answers `tools/list` for the configured key.
- `list_tools`: list the tools exposed by the Floo MCP server (40 tools covering apps, deploys, Postgres, auth, scheduled jobs, and storage).
- `call_tool`: call one Floo tool by name with an arguments object. This is an explicit provider call: the node forwards the name and arguments unchanged and returns the tool result.

These are Floo MCP calls over Streamable HTTP to `https://api.getfloo.com/mcp`, authenticated with `Authorization: Bearer $FLOO_KEY`. They only wrap explicit Floo tool operations.

## No Trigger Source

Floo is not a webhook source in this pack, so there is no `contracts/trigger-source.yaml`. Runs start from an AgentField agent calling the capabilities above.
