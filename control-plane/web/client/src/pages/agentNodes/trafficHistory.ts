/*
 * One side of a traffic_weight_changed history entry, as History shows it. A version with no override and no code
 * weight routes on the even split, whatever weight is stored, so that side reads "even", not the stale number.
 */
export function historyWeight(payload: Record<string, unknown>, side: "from" | "to"): string {
  const overrideKey = side === "from" ? "previous_override" : "override";
  const weight = payload[side === "from" ? "previous_weight" : "weight"];
  if (overrideKey in payload && payload[overrideKey] == null && payload.code_weight == null) return "even";
  return weight == null ? "—" : String(weight);
}
