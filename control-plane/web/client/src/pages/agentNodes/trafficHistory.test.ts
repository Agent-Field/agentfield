import { describe, expect, it } from "vitest";
import { historyWeight } from "./trafficHistory";

describe("historyWeight", () => {
  it("shows a cleared weight as the even split, not the stale stored number", () => {
    const cleared = { version: "2.0.0", previous_weight: 50, weight: 50, previous_override: 50, override: null, code_weight: null };
    expect(historyWeight(cleared, "from")).toBe("50");
    expect(historyWeight(cleared, "to")).toBe("even");
  });
  it("shows set weights and code weights as numbers", () => {
    const set = { previous_weight: 100, weight: 10, previous_override: null, override: 10, code_weight: null };
    expect(historyWeight(set, "from")).toBe("even");
    expect(historyWeight(set, "to")).toBe("10");
    expect(historyWeight({ previous_weight: 30, weight: 30, previous_override: null, override: null, code_weight: 30 }, "to")).toBe("30");
  });
  it("keeps entries written before overrides were recorded", () => {
    expect(historyWeight({ previous_weight: 0, weight: 20 }, "to")).toBe("20");
    expect(historyWeight({}, "from")).toBe("—");
  });
});
