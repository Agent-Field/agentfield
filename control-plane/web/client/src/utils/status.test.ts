import { describe, expect, it } from "vitest";
import { getWaitingReasonLabel } from "./status";

describe("getWaitingReasonLabel", () => {
  it("returns agent approval copy for waiting_for_agent_approval", () => {
    expect(getWaitingReasonLabel("waiting_for_agent_approval")).toEqual({
      label: "Awaiting Agent Approval",
      description:
        "Execution is held until the target agent's tags are approved",
    });
  });

  it("returns child call copy for awaiting_child", () => {
    expect(getWaitingReasonLabel("awaiting_child")).toEqual({
      label: "Waiting on Child",
      description: "Execution is waiting for a child call to resume",
    });
  });

  it("falls back to human input copy for unknown, null, or undefined reasons", () => {
    const expected = {
      label: "Awaiting Input",
      description: "Execution is paused waiting for human input",
    };
    expect(getWaitingReasonLabel(undefined)).toEqual(expected);
    expect(getWaitingReasonLabel(null)).toEqual(expected);
    expect(getWaitingReasonLabel("other_reason")).toEqual(expected);
  });
});
