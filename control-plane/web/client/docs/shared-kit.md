# Shared kit: what the integrated redesign promoted

The five screen redesigns (Dashboard, Runs, Run detail, Agent nodes, Access management) each built some parts for
themselves. When two screens did one job two ways, one answer moved to a shared place, every caller moved to it, and
the other answer was deleted. `src/test/kitGuards.test.ts` fails if a screen brings a copy back.

| Job | Canonical | Replaced | Why it won |
| --- | --- | --- | --- |
| Say whether an agent node works | `utils/nodeHealth.ts` (`nodeHealth`, `HEALTH_ORDER`, `healthReason`) | Dashboard's online/offline/held from `isNodeOnline`; the header strip's `isNodeOnline` count | Reads heartbeat and health check apart, so a node that beats but can't be reached is "Unreachable", never "Offline · heartbeat now". The header, Dashboard and Agent nodes now count the same "ready". |
| Show a node's state | `StatusChip` (`health=`) and the node's face (`NodeAvatar health=`) | `HealthDot`, `HEALTH_FILL`, `HEALTH_INK` (deleted in the dense pass) | Glyph, tint and a short word in one chip; the face carries the state where a row has no room. |
| Say how long something took | `utils/duration.ts` `formatDuration` | `traceModel.formatSpan`, `nodeHealth.formatMs` ("74 ms"), `runsPageUtils.formatDuration`, `RunTrace.formatDuration` | Run detail's version: rounds (an average never shows a float), no space before the unit, drops a zero part ("2m", "3h"). Days added from the Runs version. |
| One metric | `StatTile`/`StatTiles` in `components/kit/StatTile.tsx` (`size="sm"` for a side column) | `Figure` (deleted in the dense pass) | A tinted glyph, the value and a real trend under it, still `dt`/`dd` in one `dl`. |
| Counts and rates in narrow columns | `formatCount`, `formatRate` in `utils/numberFormat.ts` | Agent nodes' copies in `nodeHealth.ts` | Moved out of the health model so other screens can reach them. |

Deleted outright: `components/kit/RunWaterfall.tsx`, `RunCause.tsx` and `runTree.ts`. The Run detail redesign
replaced them with `components/runDetail/` and nothing imported them.

Renamed so a name means one thing: `runLogQuery.formatMs` → `formatQueryDuration` (query syntax the parser reads
back, `duration:>1.5s`, not display), `runLogQuery.formatSpan` → `formatTimeRange` (a time range, not a duration).

Theme fix: `tailwind.config.js` declared `transitionDuration` twice; the second replaced the first, so
`duration-fast`, `duration-fill` and `duration-enter` generated nothing. One key now, reading `--dur-*`.

## Dense pass

The first redesign read as verbose. This pass replaced sentences with glyphs, faces and chips and added
the pieces below. Each has one home; `kitGuards.test.ts` fails on a second definition.

| Piece | Home | Used on |
| --- | --- | --- |
| Node identity: hue from the id (WorkAF `hueFromName`, 12-hue ring), `--id-<hue>-fill/-ink` tokens in `index.css` | `components/kit/identity.ts` | Every node face, waterfall bars, the run's by-node breakdown |
| `NodeAvatar` / `NodeName` / `AnyAgentAvatar`: the WorkAF agent tile (F10) in the node's hue; the face says the state | `components/kit/NodeAvatar.tsx` | Dashboard, Runs, Run detail, Agent nodes, Access |
| `StatusChip`: glyph + tone tint + short word for a run status, a node health, or a stated tone | `components/kit/StatusChip.tsx` | Everywhere a state was a sentence or a dot |
| Succeeded with blocks: a succeeded run some of whose calls an access policy refused or held. `StatusChip status=… blocked=…` (or the API's `display_status` `succeeded_with_blocks`) draws it warning amber with a barred shield, titled "Run finished, but N calls were blocked by policy."; `StatusMark`/`StatusIcon` read the same value. It normalizes to succeeded, so terminal checks hold; `runDisplayStatus` and `blockedRunTitle` in `utils/status.ts` | `components/kit/StatusMark.tsx`, `utils/status.ts` | Runs list and preview, Run detail header, node Recent runs |
| `Sparkline`: bars on one scale, failures stacked, identity or ok tone | `components/kit/Sparkline.tsx` | Dashboard tiles and node tiles, Agent nodes rows, node detail (replaced `CallBars`) |
| `StatTile`/`StatTiles` | `components/kit/StatTile.tsx` | Dashboard KPIs, node detail load |
| `IconCount`: an icon and a count, the noun in the label | `components/kit/Kit.tsx` | Runs steps, Agent nodes reasoners/skills/sessions, Run detail |
| `DataFields`: JSON read as typed fields with folds; the JSON view stays one press away | `components/kit/DataFields.tsx` | Run detail call panel |
| `.af-chip[data-size=sm][data-mono]`: a function name, a tag or a limit inside a row | `styles/kit.css` | Access rules and approvals |
| Rule parts (`PartyFaces`, `VerdictGlyph`, `FnChips`, `LimitChips`, `WaitsChip`) | `components/authorization/RuleParts.tsx` | Access rules, approval cards |
| `ErrorGroups`: failure groups as rows (cause, count bars, runs, first and last seen, reasoners), each opening Runs filtered to that cause; `ERROR_BARS` is its bar count. The new/rising rule (`groupTrend`, `FAILING`) and the Runs link (`runsLink`) live beside it in `failureGroups.ts`; `pages/dashboard/devDashboard.ts` re-exports them | `components/kit/ErrorGroups.tsx`, `components/kit/failureGroups.ts` | Dashboard, node detail |

Decisions:

- `--status-success-fill` is green (light 152 38% 46%, dark 152 34% 50%), not grey, so a success bar reads as success
  in the 24 h histogram. Checked with the dataviz validator against error, warning and info fills: CVD ΔE ≥ 9.3 light,
  ≥ 8.5 dark.
- Sentences stay for screen readers, search and the hover (`title`, `sr-only`); the row shows the parts.
- The 12-hue ring collides on a 13-node fleet (two nodes can share a hue). The face carries a monogram, so two nodes
  in one hue still differ.

## Later kit additions

| Piece | Home | What changed |
| --- | --- | --- |
| `NodeAvatar` monogram | `components/kit/NodeAvatar.tsx` (`monogram(id)`) | Two letters from the telling words of the id (skips service, agent, node, api…); one letter at `xs`. State is a corner badge: amber needs you, red ×, grey dash. |
| Quiet tile | `StatTile quiet` | A zero (or `quiet`) tile shrinks to its own width, heading-size grey value, no trend. Not quiet when `alert` is set: a zero that is a gap stays loud. |
| Tile delta | `StatTile delta` → `.af-tile-delta` | The context beside the value is always meta size and muted; callers no longer style it. |
| `Hint` | `components/kit/Kit.tsx` | A page or section's explaining sentence behind an ⓘ (Radix tooltip). Renders nothing when empty. |
| Danger button | `.af-btn[data-variant=danger]` | An action that takes something away; the destructive token, never a raw red. |

Deleted: `components/ui/Sparkline.tsx` and `normalizeForSparkline` (every trend draws with the kit bars),
`ToneBadge`, the `Stat`/`StatRow`/`StatArrow` strip and `charts/ReceiptWaffle.tsx`. `kitGuards.test.ts` fails on
each.

## Not promoted yet

- Runs' `TimeSeries`/`TimeOverview`/`TimeBus`, `DurationMeter` and the 24 px slider handle: one caller each today.
- Agent nodes' `StatusNote`: one caller today.
- Older duration formatters outside the five screens: `ExecutionStatusBar`, `ExecutionPerformanceStrip`,
  `PlaygroundPage` (local) and `ui/data-formatters.formatDurationHumanReadable`.
- `utils/numberFormat.formatNumber` ("1.4K") and `formatCount` ("1.4k") are two compact-count answers.
