import { useState } from "react";
import { Link, useParams } from "react-router";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Building2, CirclePause, CirclePlay, SlidersHorizontal, TriangleAlert, Unplug } from "lucide-react";
import { ErrorState, Section, Skel } from "@/components/kit/Kit";
import { ArmCharts, ArmChip, CompareTable, HistoryList, SplitBar, type ArmMeta } from "@/components/kit/ArmCompare";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { cn } from "@/lib/utils";
import { CopyChip } from "@/pages/agentNodes/CopyChip";
import {
  getRoute,
  getRouteHistory,
  getRouteStats,
  routeAsCode,
  updateRoute,
  type CompareWindow,
  type Route,
  type RouteArm,
  type RouteStatus,
} from "@/services/trafficApi";
import { RouteStatusChip, routeCurl, routeSdk, runsForRoute, stickyLabel } from "./routeModel";
import { SchemaDiff } from "./SchemaDiff";

/*
 * One route, read like the node page: who it is and how to call it (copy chips), the split now, each arm's golden
 * signals side by side, the input check, and every change with its reason.
 */

function ArmState({ state }: { state: "ok" | "missing" | "offline" }) {
  if (state === "missing")
    return (
      <span className="af-status-chip" data-tone="error" title="Not registered: calls skip this arm">
        <TriangleAlert aria-hidden />
        missing
      </span>
    );
  if (state === "offline")
    return (
      <span className="af-status-chip" data-tone="error">
        <Unplug aria-hidden />
        offline
      </span>
    );
  return null;
}

export function RouteDetail() {
  const { name = "" } = useParams();
  const [window, setWindow] = useState<CompareWindow>("1h");
  const [edit, setEdit] = useState<null | { title: string; weights?: number[]; status?: RouteStatus }>(null);
  const route = useQuery({ queryKey: ["route", name], queryFn: ({ signal }) => getRoute(name, signal), refetchInterval: 15_000 });
  const stats = useQuery({
    queryKey: ["route-stats", name, window],
    queryFn: ({ signal }) => getRouteStats(name, window, signal),
    refetchInterval: 15_000,
    placeholderData: keepPreviousData,
  });
  const history = useQuery({ queryKey: ["route-history", name], queryFn: ({ signal }) => getRouteHistory(name, signal), refetchInterval: 30_000 });

  if (route.error) return <ErrorState title={`Couldn't load ${name}`} reason={(route.error as Error).message} onRetry={() => route.refetch()} />;
  const r = route.data;
  if (!r) return <Skel className="mt-6 h-96 w-full" />;

  const arms: ArmMeta[] = r.arms.map((a, i) => ({
    key: a.id,
    letter: String.fromCharCode(65 + i),
    name: a.label,
    share: a.share,
    runsTo: runsForRoute(r.name, a.id),
    state: <ArmState state={a.state} />,
  }));
  const fields = r.check.fields.map((f) => f.field);
  const origin = globalThis.location?.origin ?? "";
  const breached = stats.data?.breached ?? [];

  return (
    <article aria-label={`Route ${r.name}`} className="mx-auto flex w-full max-w-6xl flex-col gap-5">
      <header className="flex flex-col gap-3 pb-1 pt-4">
        <div className="flex items-center justify-between gap-3">
          <Link to="/routes" className="af-btn -ml-2.5 text-muted-foreground" data-size="sm">
            <ArrowLeft aria-hidden />
            Routes
          </Link>
          <span className="flex items-center gap-1.5">
            {r.status === "live" ? (
              <button type="button" className="af-btn" data-size="sm" onClick={() => setEdit({ title: "Pause · all to A", status: "paused" })}>
                <CirclePause aria-hidden />
                Pause
              </button>
            ) : (
              <button type="button" className="af-btn" data-variant="primary" data-size="sm" onClick={() => setEdit({ title: r.status === "draft" ? "Launch" : "Resume", status: "live" })}>
                <CirclePlay aria-hidden />
                {r.status === "draft" ? "Launch" : "Resume"}
              </button>
            )}
            <button type="button" className="af-btn" data-variant={r.status === "live" ? "primary" : undefined} data-size="sm" onClick={() => setEdit({ title: "Change split", weights: r.arms.map((a) => a.weight) })}>
              <SlidersHorizontal aria-hidden />
              Change split
            </button>
          </span>
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
            <h1 className="af-title truncate font-mono" translate="no">
              {r.name}
            </h1>
            <RouteStatusChip status={r.status} />
            <span className="af-status-chip" data-tone="neutral" title="The control plane owns this route">
              <Building2 aria-hidden />
              owned here
            </span>
            {!r.check.compatible ? (
              <span className="af-status-chip" data-tone="error">
                <TriangleAlert aria-hidden />
                inputs differ
              </span>
            ) : null}
            {breached.length ? (
              <span className="af-status-chip" data-tone="error" title="An arm is over the guardrail">
                <TriangleAlert aria-hidden />
                guardrail · {breached.map((b) => b.toUpperCase()).join(", ")}
              </span>
            ) : null}
          </div>
          <p className="af-meta">
            <span>{r.arms.length} arms</span>
            <span className="af-sep" aria-hidden>
              ·
            </span>
            <span>sticky {stickyLabel(r.stickiness)}</span>
            {r.guardrail ? (
              <>
                <span className="af-sep" aria-hidden>
                  ·
                </span>
                <span>
                  guard &gt; {r.guardrail.max_error_pct}% over {r.guardrail.min_runs} runs
                </span>
              </>
            ) : null}
            <span className="af-sep" aria-hidden>
              ·
            </span>
            <span>by {r.created_by}</span>
          </p>
        </div>
        {r.conflict ? (
          <p
            role="alert"
            className="m-0 flex items-start gap-2 rounded-md border border-rule bg-field px-3 py-2 text-body text-foreground"
            data-testid="route-conflict"
          >
            <TriangleAlert aria-hidden className={cn("mt-0.5 size-4 shrink-0", r.conflict.shadowed ? "text-status-error" : "text-status-warning")} />
            <span>{r.conflict.message}</span>
          </p>
        ) : null}
        <div className="flex flex-wrap items-center gap-1.5">
          <CopyChip label="name" value={r.name} />
          <CopyChip label="curl" value={routeCurl(origin, r.name, fields)} display={`POST …/execute/${r.name}`} />
          <CopyChip label="SDK" value={routeSdk(r.name)} display={`app.call("${r.name}")`} />
          <CopyChip label="code" value={routeAsCode({ ...r, arms: r.arms })} display="route.json" />
        </div>
      </header>

      <Section title="Split" count={r.status === "paused" ? "paused · all to A" : undefined}>
        <div className="flex flex-col gap-4 px-2">
          <SplitBar shares={r.arms.map((a) => a.share)} labels={r.arms.map((a) => a.label)} />
          <div className="flex items-center justify-between gap-3">
            <span className="text-meta text-muted-foreground">{stats.data ? `${stats.data.arms.reduce((n, a) => n + a.runs, 0).toLocaleString()} finished · ${stats.data.window}` : ""}</span>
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
          {stats.data ? (
            <>
              <CompareTable arms={arms} stats={stats.data.arms} windowLabel={stats.data.window} />
              <ArmCharts arms={arms} stats={stats.data.arms} bucketSeconds={stats.data.bucket_seconds} />
            </>
          ) : (
            <Skel className="h-40 w-full" />
          )}
        </div>
      </Section>

      <Section title="Inputs" count={r.check.compatible ? "match" : "differ"} to={runsForRoute(r.name)} toLabel="Runs">
        <div className="px-2">
          <SchemaDiff check={r.check} arms={r.arms} />
        </div>
      </Section>

      <Section title="History" count={history.data?.items.length}>
        <HistoryList
          items={history.data?.items ?? []}
          describe={(e) => {
            const arms = (e.payload.arms as RouteArm[] | undefined) ?? [];
            const prev = (e.payload.previous_arms as RouteArm[] | undefined) ?? [];
            const kind = e.kind.replace("route_", "").replace("_", " ");
            return {
              label: <span className="af-status-chip" data-tone="neutral">{kind}</span>,
              from: prev.length ? `${prev.map((a) => a.weight).join("/")} · ${String(e.payload.previous_status ?? "")}` : undefined,
              to: arms.length ? `${arms.map((a) => a.weight).join("/")} · ${String(e.payload.status ?? "")}` : "deleted",
            };
          }}
        />
      </Section>

      {edit ? <EditDialog route={r} title={edit.title} weights={edit.weights} status={edit.status} onClose={() => setEdit(null)} /> : null}
    </article>
  );
}

const SPLITS: Record<number, { label: string; w: number[] }[]> = {
  2: [
    { label: "100/0", w: [100, 0] },
    { label: "90/10", w: [90, 10] },
    { label: "50/50", w: [50, 50] },
    { label: "10/90", w: [10, 90] },
    { label: "0/100", w: [0, 100] },
  ],
  3: [
    { label: "100/0/0", w: [100, 0, 0] },
    { label: "80/10/10", w: [80, 10, 10] },
    { label: "34/33/33", w: [34, 33, 33] },
  ],
};

function EditDialog({ route, title, weights, status, onClose }: { route: Route; title: string; weights?: number[]; status?: RouteStatus; onClose: () => void }) {
  const qc = useQueryClient();
  const [w, setW] = useState<number[]>(weights ?? route.arms.map((a) => a.weight));
  const [reason, setReason] = useState("");
  const [tried, setTried] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const total = w.reduce((a, b) => a + b, 0);
  const shares = w.map((x) => (total ? (x * 100) / total : 0));
  const submit = async () => {
    setTried(true);
    if (!reason.trim() || (weights && total === 0)) return;
    setBusy(true);
    setError(null);
    try {
      await updateRoute(route.name, {
        reason: reason.trim(),
        ...(status ? { status } : {}),
        ...(weights ? { arms: route.arms.map((a, i) => ({ id: a.id, target: a.target, version: a.version, weight: w[i] })) } : {}),
      });
      await Promise.all(["route", "route-history", "routes", "route-stats"].map((k) => qc.invalidateQueries({ queryKey: [k] })));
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
            {title} <span className="font-mono">{route.name}</span>
          </DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-4">
          {weights ? (
            <>
              <div className="flex flex-col gap-1.5">
                <span className="af-label">Now</span>
                <SplitBar shares={route.arms.map((a) => a.share)} className="h-5 opacity-60" />
                <span className="af-label mt-1">After</span>
                <SplitBar shares={shares} />
              </div>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Presets">
                {(SPLITS[route.arms.length] ?? []).map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    className={cn("af-btn af-figure", p.w.every((x, i) => x === w[i]) && "bg-press")}
                    data-size="sm"
                    onClick={() => setW(p.w)}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <div className="flex flex-col gap-1.5">
                {route.arms.map((a, i) => (
                  <label key={a.id} className="flex items-center gap-3">
                    <span className="min-w-0 flex-1">
                      <ArmChip index={i} name={a.label} />
                    </span>
                    <Input
                      type="number"
                      min={0}
                      max={10000}
                      value={w[i]}
                      onChange={(e) => setW(w.map((x, j) => (j === i ? Math.max(0, Math.round(Number(e.target.value) || 0)) : x)))}
                      className="af-figure h-8 w-20 text-right"
                      aria-label={`Weight for arm ${String.fromCharCode(65 + i)}`}
                    />
                    <span className="af-figure w-12 text-right text-meta text-muted-foreground">{Math.round(shares[i])}%</span>
                  </label>
                ))}
              </div>
              {tried && total === 0 ? <span className="text-meta text-status-error">One arm needs weight</span> : null}
            </>
          ) : (
            <p className="m-0 text-body text-foreground">
              {status === "paused" ? "Every call goes to arm A." : status === "live" ? "Calls split by weight." : ""}
            </p>
          )}
          <label className="flex flex-col gap-1.5">
            <span className="af-label">Reason</span>
            <Input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="B looks steady at 50%" autoFocus aria-invalid={tried && !reason.trim() ? true : undefined} />
            {tried && !reason.trim() ? <span className="text-meta text-status-error">Add a reason</span> : null}
          </label>
          {error ? <p className="m-0 text-meta text-status-error">{error}</p> : null}
          <div className="flex justify-end gap-2">
            <button type="button" className="af-btn" onClick={onClose}>
              Cancel
            </button>
            <button type="button" className="af-btn" data-variant={status === "paused" ? "danger" : "primary"} onClick={() => void submit()} aria-disabled={busy || undefined}>
              {busy ? "Saving…" : weights ? `Apply ${w.join("/")}` : title}
            </button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
