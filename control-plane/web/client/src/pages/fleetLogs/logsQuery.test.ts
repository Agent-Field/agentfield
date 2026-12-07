import { describe, expect, it } from "vitest";
import {
  applyTokens,
  chipsOf,
  EMPTY_QUERY,
  flattenAttributes,
  logsHref,
  parseLogsQuery,
  parseTokens,
  toLogsParams,
  windowEndingAt,
  windowFor,
} from "./logsQuery";

describe("logs URL state", () => {
  it("round-trips every field through the URL", () => {
    const q = {
      ...EMPTY_QUERY,
      node: ["intake", "payments"],
      level: ["error"],
      reasoner: ["pay_vendor"],
      version: ["v2"],
      status: ["failed"],
      run: "run_1",
      execution: "exec_1",
      pattern: "Vendor … refused: HTTP 503",
      text: "refused",
      range: "custom" as const,
      from: "2026-12-04T00:00:00.000Z",
      to: "2026-12-05T00:00:00.000Z",
      view: "patterns" as const,
      wrap: true,
      density: "compact" as const,
      live: true,
      line: 42,
    };
    expect(parseLogsQuery(toLogsParams(q))).toEqual(q);
  });

  it("drops a custom range without valid edges and keeps the default unset", () => {
    expect(parseLogsQuery(new URLSearchParams("range=custom&from=x&to=y")).range).toBeUndefined();
    expect(parseLogsQuery(new URLSearchParams("")).range).toBeUndefined();
    expect(toLogsParams(EMPTY_QUERY).toString()).toBe("");
  });

  it("builds links from other pages", () => {
    expect(logsHref({ run: "run_1" })).toBe("/logs?run=run_1");
    expect(logsHref({ node: ["intake"], level: ["error"] })).toBe("/logs?node=intake&level=error");
  });

  it("ends a relative window on the next minute and a default window at the last line", () => {
    const now = Date.parse("2026-12-05T10:00:30Z");
    const w = windowFor({ ...EMPTY_QUERY, range: "1h" }, now);
    expect(w.to.toISOString()).toBe("2026-12-05T10:01:00.000Z");
    expect(w.from.toISOString()).toBe("2026-12-05T09:01:00.000Z");
    const last = windowEndingAt(Date.parse("2026-12-04T19:39:12Z"));
    expect(last.to).toBe("2026-12-04T19:41:00.000Z");
    expect(last.from).toBe("2026-12-03T19:41:00.000Z");
  });
});

describe("query bar tokens", () => {
  it("splits filters from free text, with quoted values", () => {
    expect(parseTokens('node:intake level:ERROR refused by vendor pattern:"Vendor … refused"')).toEqual([
      { key: "node", value: "intake" },
      { key: "level", value: "error" },
      { key: "pattern", value: "Vendor … refused" },
      { key: "text", value: "refused by vendor" },
    ]);
    expect(parseTokens("http://x:1 color:red")).toEqual([{ key: "text", value: "http://x:1 color:red" }]);
  });

  it("adds list values once, replaces single values, appends text, and removes chips one by one", () => {
    let q = applyTokens({ ...EMPTY_QUERY, node: ["intake"], text: "a" }, parseTokens("node:intake node:payments run:r1 run:r2 b"));
    expect(q.node).toEqual(["intake", "payments"]);
    expect(q.run).toBe("r2");
    expect(q.text).toBe("a b");
    const chips = chipsOf(q);
    expect(chips.map((c) => c.label)).toEqual(["node:intake", "node:payments", "run:r2", '"a b"']);
    q = chips[0].remove(q);
    expect(q.node).toEqual(["payments"]);
    q = chips[2].remove(q);
    expect(q.run).toBeUndefined();
  });
});

describe("attributes", () => {
  it("flattens one level and keeps nested values as JSON", () => {
    expect(flattenAttributes('{"a":"x","b":{"c":1},"d":2}')).toEqual([
      { key: "a", value: "x" },
      { key: "b", value: '{"c":1}' },
      { key: "d", value: "2" },
    ]);
    expect(flattenAttributes("not json")).toEqual([{ key: "attributes", value: "not json" }]);
    expect(flattenAttributes(undefined)).toEqual([]);
  });
});

describe("links from failure groups", () => {
  it("searches the cause's longest fragment over the span it was seen", async () => {
    const { causeLogsHref } = await import("./logsQuery");
    const href = causeLogsHref("Client error '401 Unauthorized' for url 'http://cp:…/api/…/executions/…'", "2026-11-09T10:00:30Z", "2026-11-10T11:00:00Z");
    const p = new URL(href, "http://x").searchParams;
    expect(p.get("text")).toBe("Client error '401 Unauthorized' for url 'http://cp");
    expect(p.get("level")).toBe("error");
    expect(p.get("from")).toBe("2026-11-09T09:59:00.000Z");
    expect(p.get("to")).toBe("2026-11-10T11:01:00.000Z");
  });
});
