import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Check, Plus, Search, TriangleAlert, X } from "lucide-react";
import { PageHeader, SkelRows } from "@/components/kit/Kit";
import { ArmChip, SplitBar } from "@/components/kit/ArmCompare";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { cn } from "@/lib/utils";
import { CopyChip } from "@/pages/agentNodes/CopyChip";
import { checkRouteArms, createRoute, getRouteTargets, routeAsCode, type RouteArm, type RouteStatus, type RouteTarget, type SchemaCheck } from "@/services/trafficApi";
import { routeCurl, routeSdk } from "./routeModel";
import { SchemaDiff } from "./SchemaDiff";

/*
 * New route, one mission per step: name it, pick 2-3 arms (inputs checked as you pick), set the split and how calls
 * stick, then launch or keep a draft. The last step shows the endpoint to call before anything is saved.
 */

const STEPS = ["Name", "Arms", "Split", "Launch"] as const;
const NAME_RE = /^[a-z][a-z0-9_-]{0,62}\.[a-z][a-z0-9_]{0,62}$/;

type Schema = { props: Record<string, string>; required: Set<string> };

function parse(raw: unknown): Schema {
  const out: Schema = { props: {}, required: new Set() };
  const s = raw as { properties?: Record<string, { type?: string | string[]; anyOf?: { type?: string }[]; $ref?: string }>; required?: string[] } | null;
  for (const [k, p] of Object.entries(s?.properties ?? {})) {
    const t = Array.isArray(p.type) ? [...p.type].sort().join("|") : p.type ?? (p.anyOf ? p.anyOf.map((a) => a.type ?? "").sort().join("|") : p.$ref ? "object" : "any");
    out.props[k] = t;
  }
  for (const r of s?.required ?? []) out.required.add(r);
  return out;
}

/** Client-side first pass of the server's check: a required field missing elsewhere, or a type that differs. */
function conflicts(a: Schema, b: Schema): boolean {
  for (const f of new Set([...Object.keys(a.props), ...Object.keys(b.props), ...a.required, ...b.required])) {
    const ta = a.props[f] ?? (a.required.has(f) ? "any" : undefined);
    const tb = b.props[f] ?? (b.required.has(f) ? "any" : undefined);
    if (ta && tb && ta !== tb) return true;
    if ((a.required.has(f) || b.required.has(f)) && (!ta || !tb)) return true;
  }
  return false;
}

type Draft = RouteArm & { node: string; reasoner: string; versions: string[] };

export function RouteCreate() {
  const navigate = useNavigate();
  const [step, setStep] = useState(0);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [arms, setArms] = useState<Draft[]>([]);
  const [query, setQuery] = useState("");
  const [sticky, setSticky] = useState<"run" | "key">("run");
  const [keyPath, setKeyPath] = useState("");
  const [guard, setGuard] = useState(false);
  const [check, setCheck] = useState<SchemaCheck | null>(null);
  const [busy, setBusy] = useState<RouteStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tried, setTried] = useState(false);

  const targets = useQuery({ queryKey: ["route-targets"], queryFn: ({ signal }) => getRouteTargets(signal), staleTime: 30_000 });
  const all = targets.data?.targets ?? [];
  const schemas = useMemo(() => new Map(all.map((t) => [t.target, parse((t as RouteTarget & { input_schema?: unknown }).input_schema)])), [all]);
  const nodeIds = useMemo(() => new Set(all.map((t) => t.node)), [all]);

  const armsKey = arms.map((a) => `${a.id}:${a.target}@${a.version ?? ""}`).join(",");
  useEffect(() => {
    if (arms.length < 2) {
      setCheck(null);
      return;
    }
    const ctl = new AbortController();
    checkRouteArms(arms.map(({ id, target, version, weight }) => ({ id, target, version: version || undefined, weight })), ctl.signal)
      .then(setCheck)
      .catch(() => undefined);
    return () => ctl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [armsKey]);

  const prefix = name.split(".")[0];
  const nameError = !name ? "Name it" : !NAME_RE.test(name) ? "Use group.action, lowercase" : nodeIds.has(prefix) ? `“${prefix}” is a node` : null;
  const fields = check?.fields.map((f) => f.field) ?? [...(schemas.get(arms[0]?.target ?? "")?.required ?? [])];
  const total = arms.reduce((n, a) => n + a.weight, 0);
  const shares = arms.map((a) => (total ? (a.weight * 100) / total : 0));
  const stickiness = sticky === "key" && keyPath ? `key:${keyPath}` : "run";
  const stepOk = [!nameError, arms.length >= 2 && (check?.compatible ?? false), total > 0 && (sticky === "run" || !!keyPath), true];

  const add = (t: RouteTarget) => {
    if (arms.length >= 3) return;
    const id = "abc"[arms.length];
    const used = arms.filter((a) => a.target === t.target).map((a) => a.version ?? "");
    // A reasoner only some versions of its node serve is pinned to them: unpinned, the node's weights could send the
    // call to a version without it.
    const nodeVersions = new Set(all.filter((x) => x.node === t.node).flatMap((x) => x.versions));
    const partial = t.versions.length === 1 && nodeVersions.size > 1;
    const version = used.length ? t.versions.find((v) => !used.includes(v)) ?? "" : partial ? t.versions[0] : "";
    const next = [...arms, { id, target: t.target, node: t.node, reasoner: t.reasoner, versions: t.versions, version, weight: 0 }];
    const even = Math.floor(100 / next.length);
    setArms(next.map((a, i) => ({ ...a, id: "abc"[i], weight: i === 0 ? 100 - even * (next.length - 1) : even })));
  };
  const remove = (i: number) => setArms(arms.filter((_, j) => j !== i).map((a, j) => ({ ...a, id: "abc"[j] })));
  const first = arms[0] ? schemas.get(arms[0].target) : undefined;

  const save = async (status: RouteStatus) => {
    setBusy(status);
    setError(null);
    try {
      const r = await createRoute({
        name,
        description: description || undefined,
        arms: arms.map(({ id, target, version, weight }) => ({ id, target, version: version || undefined, weight })),
        stickiness,
        status,
        guardrail: guard ? { max_error_pct: 5, min_runs: 50 } : undefined,
        reason: status === "live" ? "Launched" : "Draft",
      });
      navigate(`/routes/${encodeURIComponent(r.name)}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const next = () => {
    setTried(true);
    if (stepOk[step]) {
      setTried(false);
      setStep(step + 1);
    }
  };

  const shown = all.filter((t) => !query || t.target.toLowerCase().includes(query.toLowerCase()));
  const origin = globalThis.location?.origin ?? "";

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-5">
      <PageHeader
        title="New route"
        meta={[name ? <span className="font-mono">{name}</span> : "One name, split across reasoners"]}
        actions={
          <Link to="/routes" className="af-btn" data-size="sm">
            <ArrowLeft aria-hidden />
            Routes
          </Link>
        }
      >
        <ol className="m-0 flex list-none items-center gap-1 p-0" aria-label="Steps">
          {STEPS.map((s, i) => (
            <li key={s} className="flex items-center gap-1">
              <button
                type="button"
                className={cn("af-btn", i === step ? "bg-press text-foreground" : "text-muted-foreground")}
                data-size="sm"
                aria-current={i === step ? "step" : undefined}
                onClick={() => (i < step || stepOk.slice(0, i).every(Boolean) ? setStep(i) : undefined)}
              >
                <span className={cn("inline-flex size-4 items-center justify-center rounded-full text-nano", i < step ? "bg-status-success text-white" : "bg-field")}>
                  {i < step ? <Check aria-hidden className="size-3" /> : i + 1}
                </span>
                {s}
              </button>
              {i < STEPS.length - 1 ? <span className="h-px w-6 bg-rule" aria-hidden /> : null}
            </li>
          ))}
        </ol>
      </PageHeader>

      <section className="af-panel flex flex-col gap-4 px-2">
        {step === 0 ? (
          <>
            <label className="flex max-w-md flex-col gap-1.5">
              <span className="af-section-title">Name</span>
              <Input value={name} onChange={(e) => setName(e.target.value.trim().toLowerCase())} placeholder="invoice.process" className="font-mono" autoFocus />
              <span className={cn("text-meta", tried && nameError ? "text-status-error" : "text-muted-foreground")}>
                {nameError && (tried || name) ? nameError : `Callers use POST …/execute/${name || "group.action"}`}
              </span>
            </label>
            <label className="flex max-w-md flex-col gap-1.5">
              <span className="af-label">Note · optional</span>
              <Input value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Try the v2 intake" />
            </label>
          </>
        ) : null}

        {step === 1 ? (
          <>
            <div className="flex items-center justify-between gap-3">
              <span className="af-section-title">Arms · {arms.length}/3</span>
              {check ? <span className="af-status-chip" data-tone={check.compatible ? "ok" : "error"}>{check.compatible ? "inputs match" : "inputs differ"}</span> : null}
            </div>
            {arms.length ? (
              <ul className="m-0 flex list-none flex-col gap-1 p-0">
                {arms.map((a, i) => (
                  <li key={a.id} className="flex min-h-row items-center gap-3 rounded-md bg-field px-2">
                    <ArmChip index={i} name={a.target} />
                    {a.versions.length > 1 ? (
                      <span className="flex items-center gap-1" role="group" aria-label={`Version for arm ${String.fromCharCode(65 + i)}`}>
                        {["", ...a.versions].map((v) => (
                          <button
                            key={v || "any"}
                            type="button"
                            className={cn("af-btn af-figure", (a.version ?? "") === v ? "bg-press text-foreground" : "text-muted-foreground")}
                            data-size="sm"
                            onClick={() => setArms(arms.map((x, j) => (j === i ? { ...x, version: v } : x)))}
                          >
                            {v ? `v${v}` : "any version"}
                          </button>
                        ))}
                      </span>
                    ) : a.versions[0] ? (
                      <span className="af-figure text-meta text-muted-foreground" title={a.version ? "Only this version serves it" : undefined}>
                        {a.version ? "pinned " : ""}v{a.versions[0]}
                      </span>
                    ) : null}
                    <span className="flex-1" />
                    <button type="button" className="af-icon-btn" aria-label={`Remove arm ${String.fromCharCode(65 + i)}`} onClick={() => remove(i)}>
                      <X aria-hidden className="size-4" />
                    </button>
                  </li>
                ))}
              </ul>
            ) : null}
            {check && arms.length >= 2 ? <SchemaDiff check={check} arms={arms.map((a) => ({ ...a, label: a.version ? `${a.target}@${a.version}` : a.target }))} /> : null}
            {arms.length < 3 ? (
              <div className="flex flex-col gap-2">
                <label className="relative flex max-w-md items-center">
                  <Search aria-hidden className="pointer-events-none absolute left-2.5 size-4 text-muted-foreground" />
                  <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a reasoner" className="pl-8" aria-label="Find a reasoner" />
                </label>
                {targets.isLoading ? (
                  <SkelRows label="Loading reasoners" count={4} />
                ) : (
                  <ul className="m-0 flex max-h-80 list-none flex-col overflow-y-auto p-0">
                    {shown.map((t) => {
                      const differs = first && arms[0]?.target !== t.target ? conflicts(first, schemas.get(t.target) ?? parse(null)) : false;
                      const taken = arms.filter((a) => a.target === t.target).length >= Math.max(1, t.versions.length);
                      return (
                        <li key={t.target} className="flex min-h-row items-center gap-3 border-t border-rule px-1 first:border-t-0">
                          <NodeAvatar id={t.node} size="xs" />
                          <span className="min-w-0 truncate font-mono text-body text-foreground">{t.target}</span>
                          <span className="hidden min-w-0 truncate text-meta text-muted-foreground md:inline">{t.fields.slice(0, 4).join(" · ")}</span>
                          {t.versions.length > 1 ? <span className="af-figure text-meta text-muted-foreground">{t.versions.length} versions</span> : null}
                          <span className="flex-1" />
                          {differs ? (
                            <span className="af-status-chip" data-tone="warning" title="Inputs differ from arm A">
                              <TriangleAlert aria-hidden />
                              inputs differ
                            </span>
                          ) : arms.length ? (
                            <span className="af-status-chip" data-tone="ok">
                              <Check aria-hidden />
                              fits
                            </span>
                          ) : null}
                          <button type="button" className="af-btn" data-size="sm" onClick={() => add(t)} aria-disabled={taken || undefined} title={taken ? "Already an arm" : undefined}>
                            <Plus aria-hidden />
                            Add
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            ) : null}
            {tried && !stepOk[1] ? <span className="text-meta text-status-error">{arms.length < 2 ? "Pick 2 or 3 arms" : "Arms must take the same input"}</span> : null}
          </>
        ) : null}

        {step === 2 ? (
          <>
            <span className="af-section-title">Split</span>
            <SplitBar shares={shares} labels={arms.map((a) => a.target)} />
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Presets">
              {(arms.length === 2
                ? [
                    [50, 50],
                    [90, 10],
                    [99, 1],
                  ]
                : [
                    [34, 33, 33],
                    [80, 10, 10],
                  ]
              ).map((p) => (
                <button
                  key={p.join("/")}
                  type="button"
                  className={cn("af-btn af-figure", p.every((x, i) => arms[i]?.weight === x) && "bg-press")}
                  data-size="sm"
                  onClick={() => setArms(arms.map((a, i) => ({ ...a, weight: p[i] })))}
                >
                  {p.join("/")}
                </button>
              ))}
            </div>
            {arms.map((a, i) => (
              <label key={a.id} className="flex max-w-xl items-center gap-3">
                <span className="min-w-0 flex-1">
                  <ArmChip index={i} name={a.version ? `${a.target}@${a.version}` : a.target} />
                </span>
                <Input
                  type="number"
                  min={0}
                  max={10000}
                  value={a.weight}
                  onChange={(e) => setArms(arms.map((x, j) => (j === i ? { ...x, weight: Math.max(0, Math.round(Number(e.target.value) || 0)) } : x)))}
                  className="af-figure h-8 w-20 text-right"
                  aria-label={`Weight for arm ${String.fromCharCode(65 + i)}`}
                />
                <span className="af-figure w-12 text-right text-meta text-muted-foreground">{Math.round(shares[i])}%</span>
              </label>
            ))}
            <div className="flex flex-col gap-2">
              <span className="af-label">Sticky</span>
              <SegmentedControl
                size="sm"
                value={sticky}
                onValueChange={(v) => setSticky(v as "run" | "key")}
                options={[
                  { value: "run", label: "Per run" },
                  { value: "key", label: "Per key" },
                ]}
              />
              {sticky === "key" ? (
                <span className="flex flex-wrap items-center gap-1.5">
                  {fields.map((f) => (
                    <button key={f} type="button" className={cn("af-btn font-mono", keyPath === f && "bg-press text-foreground")} data-size="sm" onClick={() => setKeyPath(f)}>
                      {f}
                    </button>
                  ))}
                  <Input value={keyPath} onChange={(e) => setKeyPath(e.target.value.trim())} placeholder="customer.id" className="h-8 w-40 font-mono" aria-label="Input path" />
                </span>
              ) : (
                <span className="text-meta text-muted-foreground">A run stays on one arm</span>
              )}
            </div>
            <label className="flex items-center gap-2 text-body text-foreground">
              <input type="checkbox" checked={guard} onChange={(e) => setGuard(e.target.checked)} />
              Flag an arm over 5% errors · 50 runs
            </label>
            {tried && !stepOk[2] ? <span className="text-meta text-status-error">{total === 0 ? "One arm needs weight" : "Pick the key"}</span> : null}
          </>
        ) : null}

        {step === 3 ? (
          <>
            <span className="af-section-title font-mono">{name}</span>
            <SplitBar shares={shares} labels={arms.map((a) => a.target)} />
            <ul className="m-0 flex list-none flex-col gap-1 p-0">
              {arms.map((a, i) => (
                <li key={a.id} className="flex items-center gap-3">
                  <ArmChip index={i} name={a.version ? `${a.target}@${a.version}` : a.target} />
                  <span className="af-figure text-meta text-muted-foreground">{Math.round(shares[i])}%</span>
                </li>
              ))}
            </ul>
            <p className="af-meta">
              <span>sticky {sticky === "key" ? `per ${keyPath}` : "per run"}</span>
              <span className="af-sep" aria-hidden>
                ·
              </span>
              <span>{check?.compatible ? "inputs match" : "inputs unchecked"}</span>
              {guard ? (
                <>
                  <span className="af-sep" aria-hidden>
                    ·
                  </span>
                  <span>guard 5% · 50 runs</span>
                </>
              ) : null}
            </p>
            <div className="flex flex-wrap items-center gap-1.5">
              <CopyChip label="curl" value={routeCurl(origin, name, fields)} display={`POST …/execute/${name}`} />
              <CopyChip label="SDK" value={routeSdk(name)} display={`app.call("${name}")`} />
              <CopyChip
                label="code"
                value={routeAsCode({ name, description, stickiness, guardrail: guard ? { max_error_pct: 5, min_runs: 50 } : undefined, arms })}
                display="route.json"
              />
            </div>
            {error ? <p className="m-0 text-meta text-status-error">{error}</p> : null}
          </>
        ) : null}

        <div className="flex items-center justify-between gap-2 border-t border-rule pt-3">
          <button type="button" className="af-btn" onClick={() => (step ? setStep(step - 1) : navigate("/routes"))}>
            {step ? "Back" : "Cancel"}
          </button>
          {step < 3 ? (
            <button type="button" className="af-btn" data-variant="primary" onClick={next}>
              Next · {STEPS[step + 1]}
            </button>
          ) : (
            <span className="flex gap-2">
              <button type="button" className="af-btn" onClick={() => void save("draft")} aria-disabled={!!busy || undefined}>
                {busy === "draft" ? "Saving…" : "Save draft"}
              </button>
              <button type="button" className="af-btn" data-variant="primary" onClick={() => void save("live")} aria-disabled={!!busy || undefined}>
                {busy === "live" ? "Launching…" : "Launch"}
              </button>
            </span>
          )}
        </div>
      </section>
    </div>
  );
}
