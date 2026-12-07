import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { StatusChip } from "@/components/kit/StatusChip";
import { statusChipParts } from "@/components/kit/StatusMark";
import { isTerminalStatus, normalizeExecutionStatus, runDisplayStatus } from "@/utils/status";

const chipOf = (label: string) => screen.getByText(label).closest(".af-status-chip");

describe("StatusChip: succeeded with blocks", () => {
  it("a succeeded run with blocked calls reads Succeeded with blocks in the warning tone, titled with the count", () => {
    render(<StatusChip status="succeeded" blocked={137} />);
    const chip = chipOf("Succeeded with blocks");
    expect(chip?.getAttribute("data-tone")).toBe("warning");
    expect(chip?.getAttribute("title")).toBe("Run finished, but 137 calls were blocked by policy.");
    expect(chip?.querySelector("svg.lucide-shield-ban")).not.toBeNull();
  });

  it("reads the API's display status the same way", () => {
    render(<StatusChip status="succeeded_with_blocks" blocked={1} />);
    expect(chipOf("Succeeded with blocks")?.getAttribute("title")).toBe("Run finished, but 1 call was blocked by policy.");
  });

  it("a run with no blocked calls, or one that failed, keeps its own status", () => {
    render(
      <>
        <StatusChip status="succeeded" blocked={0} />
        <StatusChip status="failed" blocked={4} />
      </>,
    );
    expect(chipOf("Succeeded")?.getAttribute("data-tone")).toBe("ok");
    expect(chipOf("Failed")?.getAttribute("data-tone")).toBe("error");
    expect(screen.queryByText("Succeeded with blocks") === null).toBe(true);
  });

  it("stays distinct from failed and succeeded, and still counts as a finished success", () => {
    const blocks = statusChipParts("succeeded_with_blocks");
    expect([blocks.tone, statusChipParts("failed").tone, statusChipParts("succeeded").tone]).toEqual(["warning", "error", "ok"]);
    expect(normalizeExecutionStatus("succeeded_with_blocks")).toBe("succeeded");
    expect(isTerminalStatus("succeeded_with_blocks")).toBe(true);
    expect(runDisplayStatus({ status: "succeeded", blocked_calls: 2 })).toBe("succeeded_with_blocks");
    expect(runDisplayStatus({ status: "succeeded", display_status: "succeeded" })).toBe("succeeded");
  });
});
