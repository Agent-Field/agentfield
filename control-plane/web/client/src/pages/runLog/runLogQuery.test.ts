import { describe, expect, it } from "vitest";
import {
  chipsFor,
  DEFAULT_QUERY,
  excludesFailures,
  parseDurationToken,
  parseQuery,
  parseTokens,
  shiftWindow,
  toSearchParams,
  windowFor,
} from "./runLogQuery";

const at = (iso: string) => new Date(iso);

describe("URL state", () => {
  it("reads the default query from an empty URL", () => {
    expect(parseQuery(new URLSearchParams())).toEqual(DEFAULT_QUERY);
  });

  it("round-trips every field through the URL", () => {
    const q = {
      ...DEFAULT_QUERY,
      range: "custom" as const,
      from: "2026-12-04T10:00:00.000Z",
      to: "2026-12-04T11:00:00.000Z",
      status: ["failed", "timeout"],
      agent: ["intake"],
      reasoner: ["process_invoice"],
      text: "invoice 42",
      minMs: 30_000,
      sort: "longest" as const,
      run: "run_abc",
    };
    expect(parseQuery(toSearchParams(q))).toEqual(q);
  });

  it("leaves defaults out of the URL", () => {
    expect(toSearchParams(DEFAULT_QUERY).toString()).toBe("");
  });

  it("keeps the old ?search= and ?status= deep links working", () => {
    const q = parseQuery(new URLSearchParams("search=abc&status=failed,cancelled"));
    expect(q.text).toBe("abc");
    expect(q.status).toEqual(["failed", "cancelled"]);
  });

  it("falls back to 24 h when a custom range has no valid bounds", () => {
    expect(parseQuery(new URLSearchParams("range=custom&from=nope")).range).toBe("24h");
  });
});

describe("query tokens", () => {
  const facets = {
    status: ["succeeded", "failed", "timeout"],
    agent: ["billing-eu", "billing-us", "intake"],
    reasoner: ["process_invoice"],
  };

  it("splits key:value tokens from free text", () => {
    expect(parseTokens("status:failed agent:intake late invoice", facets)).toEqual({
      status: ["failed"],
      agent: ["intake"],
      reasoner: [],
      text: "late invoice",
    });
  });

  it("expands a wildcard against real values", () => {
    expect(parseTokens("agent:billing-*", facets).agent).toEqual(["billing-eu", "billing-us"]);
  });

  it("reads a duration token", () => {
    expect(parseTokens("duration:>30s", facets)).toMatchObject({ minMs: 30_000 });
    expect(parseTokens("duration:<2m", facets)).toMatchObject({ maxMs: 120_000 });
  });

  it("keeps an unknown key as text", () => {
    expect(parseTokens("model:gpt", facets).text).toBe("model:gpt");
  });

  it("parses durations in ms, s, m and h", () => {
    expect(parseDurationToken(">500ms")).toEqual({ minMs: 500 });
    expect(parseDurationToken("<1.5h")).toEqual({ maxMs: 5_400_000 });
    expect(parseDurationToken("10s..1m")).toEqual({ minMs: 10_000, maxMs: 60_000 });
    expect(parseDurationToken("fast")).toBeNull();
  });
});

describe("time window", () => {
  const now = at("2026-12-04T21:14:37.000Z");

  it("aligns a relative window to the next whole minute so counts are exact", () => {
    expect(windowFor({ ...DEFAULT_QUERY, range: "1h" }, now)).toEqual({
      from: at("2026-12-04T20:15:00.000Z"),
      to: at("2026-12-04T21:15:00.000Z"),
    });
  });

  it("uses the stored bounds for a custom window", () => {
    const q = { ...DEFAULT_QUERY, range: "custom" as const, from: "2026-12-01T00:00:00.000Z", to: "2026-12-02T00:00:00.000Z" };
    expect(windowFor(q, now)).toEqual({ from: at("2026-12-01T00:00:00.000Z"), to: at("2026-12-02T00:00:00.000Z") });
  });

  it("shifts the window back and forward by its own span", () => {
    const back = shiftWindow({ ...DEFAULT_QUERY, range: "1h" }, -1, now);
    expect(back).toMatchObject({
      range: "custom",
      from: "2026-12-04T19:15:00.000Z",
      to: "2026-12-04T20:15:00.000Z",
    });
    const forward = shiftWindow(back, 1, now);
    expect(forward).toMatchObject({ from: "2026-12-04T20:15:00.000Z", to: "2026-12-04T21:15:00.000Z" });
  });

  it("never shifts a window past now", () => {
    const q = shiftWindow({ ...DEFAULT_QUERY, range: "1h" }, 1, now);
    expect(q.to).toBe("2026-12-04T21:15:00.000Z");
  });
});

describe("cause and list state", () => {
  it("round-trips a cause id and an open list through the URL, and drops a malformed cause", () => {
    const q = { ...DEFAULT_QUERY, cause: "0123456789abcdef", list: true };
    expect(parseQuery(toSearchParams(q))).toEqual(q);
    expect(parseQuery(new URLSearchParams("cause=nothex")).cause).toBeUndefined();
  });

  it("counts a cause as a filter and clears it with the rest", async () => {
    const { isFiltered, clearFilters, chipsFor } = await import("./runLogQuery");
    const q = { ...DEFAULT_QUERY, cause: "0123456789abcdef", reasoner: ["triage_ticket"], range: "7d" as const };
    expect(isFiltered(q)).toBe(true);
    expect(chipsFor(q, "401 Unauthorized")[0].label).toBe("cause:401 Unauthorized");
    const cleared = clearFilters(q);
    expect(isFiltered(cleared)).toBe(false);
    expect(cleared.range).toBe("7d");
  });
});

describe("Succeeded with blocks", () => {
  it("names its chip in words, not the raw token", () => {
    const chips = chipsFor({ ...DEFAULT_QUERY, status: ["succeeded_with_blocks", "failed"] });
    expect(chips.map((c) => c.label)).toEqual(["Succeeded with blocks", "status:failed"]);
  });

  it("hides failures only when the status filter leaves out every failing status", () => {
    expect(excludesFailures(DEFAULT_QUERY)).toBe(false);
    expect(excludesFailures({ ...DEFAULT_QUERY, status: ["succeeded_with_blocks"] })).toBe(true);
    expect(excludesFailures({ ...DEFAULT_QUERY, status: ["succeeded", "succeeded_with_blocks"] })).toBe(true);
    expect(excludesFailures({ ...DEFAULT_QUERY, status: ["succeeded_with_blocks", "timeout"] })).toBe(false);
  });
});
