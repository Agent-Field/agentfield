import { useMemo, useState } from "react";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDownToLine, ArrowUpToLine, Code2, GitBranch, SlidersHorizontal, TriangleAlert, Unplug } from "lucide-react";
import { Section, Skel } from "@/components/kit/Kit";
import { ArmCharts, ArmChip, CompareTable, HistoryList, SplitBar, type ArmMeta } from "@/components/kit/ArmCompare";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { cn } from "@/lib/utils";
import {
  getNodeCompare,
  getNodeTraffic,
  getTrafficHistory,
  putNodeTraffic,
  type CompareWindow,
  type NodeTraffic as Traffic,
  type TrafficVersion,
} from "@/services/trafficApi";
import { historyWeight } from "./trafficHistory";

/*
 * Traffic between versions of one node, on its page, only when it has more than one version: the split now, each
 * version's golden signals side by side, and every change with its reason. Ramp, Promote and Roll back go through
 * one confirm that names the change and asks why.
 */

const PRESETS = [0, 1, 5, 10, 25, 50, 100];

const v = (s: string) => (s ? `v${s.replace(/^v/, "")}` : "unversioned");

/** The baseline is the oldest version still holding weight, else the oldest; the candidate is the newest. */
function roles(versions: TrafficVersion[]): { control: TrafficVersion; candidate: TrafficVersion } {
  const byAge = [...versions].sort((a, b) => Date.parse(a.registered_at) - Date.parse(b.registered_at));
  const candidate = byAge[byAge.length - 1];
  const control = byAge.find((x) => x !== candidate && x.weight > 0) ?? byAge[0];
  return { control, candidate };
}

function ordered(t: Traffic): TrafficVersion[] {
  const { control, candidate } = roles(t.versions);
  const rest = t.versions.filter((x) => x !== control && x !== candidate);
  return [control, ...rest, candidate];
}

function VersionChips({ x, fallback }: { x: TrafficVersion; fallback: boolean }) {
  const chips = [];
  if (x.lifecycle_status === "offline" || x.health_status === "inactive")
    chips.push(
      <span key="off" className="af-status-chip" data-tone="error">
        <Unplug aria-hidden />
        offline
      </span>,
    );
  if (fallback)
    chips.push(
      <span key="fb" className="af-status-chip" data-tone="warning" title="A weight-0 version is serving: no weighted version can take calls">
        <TriangleAlert aria-hidden />
        fallback
      </span>,
    );
  if (x.weight_source === "code")
    chips.push(
      <span key="code" className="af-status-chip" data-tone="info" title="Weight declared in the node's code">
        <Code2 aria-hidden />
        code {x.code_weight}
      </span>,
    );
  if (x.drift)
    chips.push(
      <span key="drift" className="af-status-chip" data-tone="gold" title={`Code declares ${x.code_weight}; the control plane overrides it with ${x.override_weight}`}>
        <Code2 aria-hidden />
        code {x.code_weight} · here {x.override_weight} · drift
      </span>,
    );
  return <>{chips}</>;
}

export function NodeTraffic({ nodeId }: { nodeId: string }) {
  const [window, setWindow] = useState<CompareWindow>("1h");
  const [dialog, setDialog] = useState<null | { mode: "ramp" | "promote" | "rollback"; percent: number }>(null);
  const traffic = useQuery({
    queryKey: ["node-traffic", nodeId],
    queryFn: ({ signal }) => getNodeTraffic(nodeId, signal),
    refetchInterval: 15_000,
    retry: false,
  });
  const multi = !!traffic.data?.multi_version;
  const compare = useQuery({
    queryKey: ["node-compare", nodeId, window],
    queryFn: ({ signal }) => getNodeCompare(nodeId, window, signal),
    enabled: multi,
    refetchInterval: 15_000,
    placeholderData: keepPreviousData,
  });
  const history = useQuery({
    queryKey: ["node-traffic-history", nodeId],
    queryFn: ({ signal }) => getTrafficHistory(nodeId, signal),
    enabled: multi,
    refetchInterval: 30_000,
  });

  const t = traffic.data;
  const versions = useMemo(() => (t && multi ? ordered(t) : []), [t, multi]);
  if (traffic.isLoading) return <Skel className="h-24 w-full" />;
  if (!t || !multi) return null;

  const { candidate, control } = roles(t.versions);
  const arms: ArmMeta[] = versions.map((x, i) => ({
    key: x.version,
    letter: String.fromCharCode(65 + i),
    name: v(x.version),
    share: x.traffic_share,
    runsTo: `/runs?list=1&version=${encodeURIComponent(`${nodeId}@${x.version}`)}`,
    state: <VersionChips x={x} fallback={x.weight === 0 && x.traffic_share > 0} />,
  }));
  const custom = t.weights_mode !== "even";
  const joined = custom && candidate.weight === 0 && candidate.override_weight === null;
  const candShare = Math.round(candidate.traffic_share);

  return (
    <Section
      id="traffic"
      title={
        <span className="inline-flex items-center gap-2">
          <GitBranch aria-hidden className="size-4 text-muted-foreground" />
          Traffic
        </span>
      }
      count={`${versions.length} versions`}
      actions={
        <span className="flex flex-wrap items-center gap-1.5">
          <span className="af-status-chip" data-tone="neutral" title={t.routing_mode === "run" ? "Each run stays on one version" : "Each call picks a version"}>
            {t.routing_mode === "run" ? "sticky per run" : "per call"}
          </span>
          {joined ? (
            <span className="af-status-chip" data-tone="gold" title="A new version joined with no traffic">
              {v(candidate.version)} joined · 0%
            </span>
          ) : null}
          <button type="button" className="af-btn" data-size="sm" onClick={() => setDialog({ mode: "rollback", percent: 0 })} title={`Send nothing to ${v(candidate.version)}`}>
            <ArrowDownToLine aria-hidden />
            Roll back
          </button>
          <button type="button" className="af-btn" data-size="sm" onClick={() => setDialog({ mode: "promote", percent: 100 })} title={`Send everything to ${v(candidate.version)}`}>
            <ArrowUpToLine aria-hidden />
            Promote
          </button>
          <button
            type="button"
            className="af-btn"
            data-variant="primary"
            data-size="sm"
            onClick={() => setDialog({ mode: "ramp", percent: PRESETS.find((p) => p > candShare) ?? 100 })}
          >
            <SlidersHorizontal aria-hidden />
            Ramp
          </button>
        </span>
      }
    >
      <div className="flex flex-col gap-4 px-2">
        <p className="m-0 flex flex-wrap items-center gap-1.5 text-meta text-muted-foreground" data-testid="traffic-weights-mode">
          <span className="af-status-chip" data-tone={custom ? "info" : "neutral"}>
            {custom ? "Custom weights" : "Even split — no weights set"}
          </span>
          {custom
            ? "Weights set here or in code decide the split. A new version starts at 0% until you ramp it."
            : "Every live version gets an equal share, and a new version joins the split. Ramp to set weights."}
        </p>
        <SplitBar shares={versions.map((x) => x.traffic_share)} labels={versions.map((x) => v(x.version))} />
        <div className="flex items-center justify-between gap-3">
          <span className="text-meta text-muted-foreground">
            {t.observed ? `${t.observed.total.toLocaleString()} calls · ${t.observed.window}` : ""}
          </span>
          <SegmentedControl
            size="sm"
            value={window}
            onValueChange={(w) => setWindow(w as CompareWindow)}
            options={[
              { value: "1h", label: "1 h" },
              { value: "24h", label: "24 h" },
              { value: "7d", label: "7 d" },
            ]}
          />
        </div>
        {compare.data ? (
          <>
            <CompareTable arms={arms} stats={compare.data.arms} windowLabel={compare.data.window} />
            <ArmCharts arms={arms} stats={compare.data.arms} bucketSeconds={compare.data.bucket_seconds} />
          </>
        ) : (
          <Skel className="h-40 w-full" />
        )}
        <div className="flex flex-col gap-1">
          <h3 className="af-label m-0 px-2">History</h3>
          <HistoryList
            items={history.data?.items ?? []}
            describe={(e) => ({
              label: <ArmChip index={Math.max(0, versions.findIndex((x) => x.version === e.payload.version))} name={v(String(e.payload.version ?? ""))} />,
              from: historyWeight(e.payload, "from"),
              to: historyWeight(e.payload, "to"),
            })}
          />
        </div>
      </div>
      {dialog ? (
        <RampDialog
          nodeId={nodeId}
          traffic={t}
          control={control}
          candidate={candidate}
          versions={versions}
          initial={dialog}
          onClose={() => setDialog(null)}
        />
      ) : null}
    </Section>
  );
}

function RampDialog({
  nodeId,
  traffic,
  control,
  candidate,
  versions,
  initial,
  onClose,
}: {
  nodeId: string;
  traffic: Traffic;
  control: TrafficVersion;
  candidate: TrafficVersion;
  versions: TrafficVersion[];
  initial: { mode: "ramp" | "promote" | "rollback"; percent: number };
  onClose: () => void;
}) {
  const qc = useQueryClient();
  const [percent, setPercent] = useState(initial.percent);
  const [reason, setReason] = useState("");
  const [allowNone, setAllowNone] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tried, setTried] = useState(false);

  // Planned weights: the candidate gets `percent`, the control the rest, any other version 0.
  const planned: Record<string, number> = {};
  for (const x of versions) planned[x.version] = 0;
  planned[candidate.version] = percent;
  planned[control.version] = 100 - percent;
  const nowShares = versions.map((x) => x.traffic_share);
  const nextShares = versions.map((x) => planned[x.version]);
  const noTraffic = nextShares.every((s) => s === 0);
  const codeOwned = [candidate, control].filter((x) => x.code_weight !== null);
  const verb =
    initial.mode === "promote" ? "Promote" : initial.mode === "rollback" ? "Roll back" : percent === 0 ? "Drain" : "Send";
  const action =
    percent === 100
      ? `${verb === "Send" ? "Send" : verb} · 100% to ${v(candidate.version)}`
      : percent === 0
        ? `${verb === "Send" ? "Drain" : verb} · 0% to ${v(candidate.version)}`
        : `Send ${percent}% to ${v(candidate.version)}`;

  const submit = async () => {
    setTried(true);
    if (!reason.trim()) return;
    if (noTraffic && !allowNone) return;
    setBusy(true);
    setError(null);
    try {
      await putNodeTraffic(nodeId, { weights: planned, reason: reason.trim(), allow_no_traffic: allowNone || undefined });
      await Promise.all([
        qc.invalidateQueries({ queryKey: ["node-traffic", nodeId] }),
        qc.invalidateQueries({ queryKey: ["node-traffic-history", nodeId] }),
        qc.invalidateQueries({ queryKey: ["node-compare", nodeId] }),
      ]);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>
            {initial.mode === "promote" ? "Promote" : initial.mode === "rollback" ? "Roll back" : "Ramp"} {v(candidate.version)}
          </DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <span className="af-label">Now</span>
            <SplitBar shares={nowShares} labels={versions.map((x) => v(x.version))} className="h-5 opacity-60" />
            <span className="af-label mt-1">After</span>
            <SplitBar shares={nextShares} labels={versions.map((x) => v(x.version))} />
          </div>
          <div className="flex flex-col gap-2">
            <span className="flex items-center justify-between">
              <span className="af-label">
                <ArmChip index={versions.indexOf(candidate)} name={v(candidate.version)} />
              </span>
              <span className="af-figure text-heading font-semibold text-foreground">{percent}%</span>
            </span>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Presets">
              {PRESETS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className={cn("af-btn af-figure", p === percent && "bg-press text-foreground")}
                  data-size="sm"
                  aria-pressed={p === percent}
                  onClick={() => setPercent(p)}
                >
                  {p}%
                </button>
              ))}
            </div>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={percent}
              onChange={(e) => setPercent(Number(e.target.value))}
              aria-label={`Share for ${v(candidate.version)}`}
              className="w-full accent-[hsl(var(--line-3))]"
            />
            <span className="text-meta text-muted-foreground">
              <ArmChip index={0} name={v(control.version)} /> gets {100 - percent}%
              {versions.length > 2 ? " · others 0%" : ""}
            </span>
          </div>
          {codeOwned.length ? (
            <p className="m-0 flex flex-wrap items-center gap-1.5 text-meta text-muted-foreground">
              {codeOwned.map((x) => (
                <span key={x.version} className="af-status-chip" data-tone="gold">
                  <Code2 aria-hidden />
                  {v(x.version)} code {x.code_weight} → here {planned[x.version]}
                </span>
              ))}
              Overrides code until cleared.
            </p>
          ) : null}
          <label className="flex flex-col gap-1.5">
            <span className="af-label">Reason</span>
            <Input
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Canary after deploy"
              aria-invalid={tried && !reason.trim() ? true : undefined}
              autoFocus
            />
            {tried && !reason.trim() ? <span className="text-meta text-status-error">Add a reason</span> : null}
          </label>
          {noTraffic ? (
            <label className="flex items-center gap-2 text-meta text-foreground">
              <input type="checkbox" checked={allowNone} onChange={(e) => setAllowNone(e.target.checked)} />
              <TriangleAlert aria-hidden className="size-3.5 text-status-warning" />
              No version takes calls. Allow anyway
            </label>
          ) : null}
          {error ? <p className="m-0 text-meta text-status-error">{error}</p> : null}
          <div className="flex items-center justify-between gap-2">
            <span className="text-meta text-muted-foreground">{traffic.routing_mode === "run" ? "Runs stay on one version" : "Each call picks"}</span>
            <span className="flex gap-2">
              <button type="button" className="af-btn" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="af-btn"
                data-variant={initial.mode === "rollback" ? "danger" : "primary"}
                onClick={() => void submit()}
                aria-disabled={busy || undefined}
              >
                {busy ? "Saving…" : action}
              </button>
            </span>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
