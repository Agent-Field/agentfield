import { CircleCheck, TriangleAlert } from "lucide-react";
import { ArmChip } from "@/components/kit/ArmCompare";
import { cn } from "@/lib/utils";
import type { RouteArm, SchemaCheck } from "@/services/trafficApi";

/* Each input field across a route's arms: its type per arm, required marked, conflicts red, optional extras quiet. */

export function SchemaDiff({ check, arms }: { check: SchemaCheck; arms: (RouteArm & { label?: string })[] }) {
  if (!check.fields.length && !check.missing.length) return <p className="m-0 text-meta text-muted-foreground">No declared inputs</p>;
  return (
    <div className="flex flex-col gap-2">
      <p className="m-0 flex items-center gap-1.5 text-meta">
        {check.compatible ? (
          <span className="af-status-chip" data-tone="ok">
            <CircleCheck aria-hidden />
            inputs match
          </span>
        ) : (
          <span className="af-status-chip" data-tone="error">
            <TriangleAlert aria-hidden />
            inputs differ
          </span>
        )}
        {check.missing.length ? <span className="text-status-error">not registered: {check.missing.map((m) => m.toUpperCase()).join(", ")}</span> : null}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[480px] border-collapse">
          <thead>
            <tr className="text-left text-meta text-muted-foreground">
              <th className="px-2 py-1 font-normal">Field</th>
              {arms.map((a, i) => (
                <th key={a.id} className="px-2 py-1 font-normal">
                  <ArmChip index={i} name={a.label ?? a.target} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {check.fields.map((f) => (
              <tr key={f.field} className="border-t border-rule">
                <td className={cn("px-2 py-1 font-mono text-meta", f.status === "conflict" ? "text-status-error" : "text-foreground")}>
                  {f.field}
                  {f.status === "conflict" ? <TriangleAlert aria-label="conflict" className="ml-1 inline size-3" /> : null}
                </td>
                {arms.map((a) => {
                  const x = f.arms[a.id];
                  return (
                    <td key={a.id} className={cn("px-2 py-1 font-mono text-meta", !x?.type ? "text-muted-foreground" : f.status === "conflict" ? "text-status-error" : "text-foreground")}>
                      {x?.type ? `${x.type}${x.required ? " *" : ""}` : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="m-0 text-nano text-muted-foreground">* required</p>
    </div>
  );
}
