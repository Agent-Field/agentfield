import { describe, expect, it } from "vitest";
import { groupCount, toBars } from "./RunTimeline";

describe("timeline counts", () => {
  it("counts blocked runs under Succeeded too, and stacks them apart", () => {
    const [bar] = toBars({
      from: "2026-12-05T00:00:00Z",
      to: "2026-12-05T01:00:00Z",
      bucket_seconds: 3600,
      total: 5,
      buckets: [{ start: "2026-12-05T00:00:00Z", total: 5, counts: { succeeded: 3, succeeded_with_blocks: 2 } }],
    } as never);
    expect(bar.groups.succeeded).toBe(3);
    expect(bar.groups.blocks).toBe(2);
    expect(bar.up).toBe(5);
    expect(groupCount(bar, "succeeded")).toBe(5);
    expect(groupCount(bar, "blocks")).toBe(2);
  });
});
