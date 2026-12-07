# Product

AgentField control plane web UI: the embedded admin interface served at `/ui/` by the Go control plane.
Scope of this file: the web client in `control-plane/web/client/` only. The Electron desktop app has its own
`DESIGN.md` at the repo root; it does not apply to this surface.

> Lines marked *(inferred)* are working assumptions, not settled decisions.

## Platform

web

## Stack

React 19 + TypeScript + Vite, Tailwind 3 with CSS-variable tokens in `src/index.css`, Radix primitives
(shadcn-style kit in `src/components/ui/`), TanStack Query and Virtual, lucide and Phosphor icons. Embedded in the
Go binary; served from the control plane at `/ui`.

## Users

- Engineers who build and run agent nodes (Python/Go SDK "reasoners") and need to see what ran, why it failed, and
  what each node exposes. Comfortable with GitHub, JSON, logs and IDs; not necessarily infra experts.
- Scene *(inferred)*: a desktop browser beside an editor and terminal, often during an incident or while
  iterating on an agent; long sessions; light and dark both used.

## Product Purpose

A Kubernetes-style control plane for AI agents: it routes calls between agent nodes, records every execution as a
run (a tree of steps and child calls), and attaches identity, provenance and policy to each. The UI answers:
is the fleet healthy, what ran, what failed and why, what does this node expose, who may call what.

## Positioning

Open-source infrastructure. The embedded UI is a lightweight, trustworthy developer convenience, not the primary
surface for org-wide analytics. Craft bar *(inferred)*: Linear, Honeycomb, Vercel and
Datadog log explorer at their best: quiet, dense, instant.

## Operating Context

- Data scale: millions of executions; runs from 1 step to 100+ steps with nested child calls.
- Live updates over SSE; runs log pages by cursor; histograms come from minute rollups.
- Desktop widths first (1512×945 reference); must reflow at narrow widths without horizontal page scroll.

## Capabilities and Constraints

- Real data only. When a field is missing, show nothing and list the gap; never invent zeros or sample rows.
- Every visual value comes from the theme tokens (`src/index.css`, `tailwind.config.js`). No raw colours or sizes
  in views.
- Status is never colour alone: each status carries a glyph or shape and a text label.
- Hit areas at least 40 px on desktop for interactive rows and facets.
- No disabled buttons; use `aria-disabled` plus a reason. No focus rings on text fields. No sparkle icons.

## Brand Commitments

- Calm, precise, trustworthy. Density over decoration; feedback over flourish.
- One family (Inter) for UI; monospace only for IDs, code, JSON and measurements.
- Brand accent *(inferred)*: the existing AgentField blue (`--brand-*`) for focus, selection and primary actions.

## Product Principles

1. Runs are a log you query, not a table you page.
2. The cause comes first: a failed thing leads with why it failed and what to do next.
3. Quiet UI: one-line rows, detail on hover or in a side panel, values as text plus a unit.
4. Same fact, same words, same component on every page.
5. One primary action per view.

## Accessibility & Inclusion

WCAG 2.2 AA in both themes; status palette distinguishable under deuteranopia (plus glyphs); full keyboard model on
Runs (`/`, `j`/`k`, Enter, Esc, `[`/`]`, `t`, `c`); reduced motion honoured everywhere.
