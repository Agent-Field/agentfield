import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RunLogFailures, RunLogReasoners } from "@/services/runLogApi";
import { FailingList, FailingSummary } from "./FailingBlock";
import { ReasonersFold, ReasonerTable } from "./ReasonerTable";
import { PANEL_KEY, readPanel, SecondaryStrip, usePanel } from "./SecondaryStrip";

const group = (id: string, cause: string, count: number) => ({
  id,
  cause,
  example: cause,
  count,
  failed: count,
  timed_out: 0,
  reasoners: [{ value: "process_order", count }],
  agents: [{ value: "orders", count }],
  first_seen: "2026-12-06T10:00:00Z",
  last_seen: "2026-12-07T10:00:00Z",
  latest_run_id: `run-${id}`,
  last_24h: count,
  prev_24h: 0,
});

const failures: RunLogFailures = {
  from: "2026-12-06T12:00:00Z",
  to: "2026-12-07T12:00:00Z",
  groups: [group("a", "execution timed out", 247), group("b", "401 Unauthorized", 13)],
  total: 260,
  exact: true,
};

const reasoners: RunLogReasoners = {
  from: failures.from,
  to: failures.to,
  bucket_seconds: 600,
  source: "rollup",
  exact: true,
  truncated: false,
  reasoners: [
    {
      reasoner: "triage_ticket",
      agent: "support-service",
      runs: 40,
      failed: 2,
      timed_out: 0,
      running: 0,
      spark: [1, 2, 3],
      spark_failed: [0, 1, 0],
      duration_sample: 40,
      steps_p50: 3,
      nodes: ["support-service"],
      nodes_min: 1,
      nodes_max: 1,
      shape_sample: 5,
    },
  ],
};

function Harness({ onSelect = () => {} }: { onSelect?: (id: string | undefined) => void }) {
  const [panel, toggle] = usePanel();
  return (
    <SecondaryStrip
      folds={
        <>
          <FailingSummary data={failures} loading={false} open={panel === "failing"} onToggle={() => toggle("failing")} onShowLast={() => {}} />
          <ReasonersFold data={reasoners} open={panel === "reasoners"} onToggle={() => toggle("reasoners")} />
        </>
      }
    >
      {panel === "failing" ? (
        <FailingList data={failures} from={new Date(failures.from)} to={new Date(failures.to)} onSelect={onSelect} />
      ) : null}
      {panel === "reasoners" ? <ReasonerTable data={reasoners} now={Date.parse(failures.to)} onSelect={() => {}} /> : null}
    </SecondaryStrip>
  );
}

const fold = (name: RegExp) => screen.getByRole("button", { name });

describe("Runs secondary strip", () => {
  beforeEach(() => localStorage.clear());
  afterEach(() => vi.restoreAllMocks());

  it("starts folded: one line with the failing count and causes, no cause rows", () => {
    render(<Harness />);
    expect(fold(/Failing/).getAttribute("aria-expanded")).toBe("false");
    expect(fold(/Failing/).textContent).toContain("260");
    expect(fold(/Failing/).textContent).toContain("2 causes");
    expect(fold(/Reasoners/).textContent).toContain("1");
    expect(screen.queryByText("execution timed out")).toBeNull();
    expect(screen.queryByText("triage_ticket")).toBeNull();
  });

  it("opens one section at a time and remembers the choice", () => {
    const { unmount } = render(<Harness />);
    fireEvent.click(fold(/Failing/));
    expect(fold(/Failing/).getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("execution timed out")).toBeTruthy();
    expect(localStorage.getItem(PANEL_KEY)).toBe("failing");

    fireEvent.click(fold(/Reasoners/));
    expect(fold(/Failing/).getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("execution timed out")).toBeNull();
    expect(screen.getByText("triage_ticket")).toBeTruthy();
    unmount();

    render(<Harness />);
    expect(fold(/Reasoners/).getAttribute("aria-expanded")).toBe("true");
    fireEvent.click(fold(/Reasoners/));
    expect(screen.queryByText("triage_ticket")).toBeNull();
    expect(localStorage.getItem(PANEL_KEY)).toBe("none");
  });

  it("a cause row still filters the runs, and picking it again clears the filter", () => {
    const onSelect = vi.fn();
    const { rerender } = render(<FailingList data={failures} from={new Date(failures.from)} to={new Date(failures.to)} onSelect={onSelect} />);
    fireEvent.click(screen.getByText("execution timed out"));
    expect(onSelect).toHaveBeenLastCalledWith("a");
    rerender(<FailingList data={failures} selected="a" from={new Date(failures.from)} to={new Date(failures.to)} onSelect={onSelect} />);
    expect(screen.getByText("Showing")).toBeTruthy();
    fireEvent.click(screen.getByText("execution timed out"));
    expect(onSelect).toHaveBeenLastCalledWith(undefined);
  });

  it("with no failures says so on the line and offers the last one", () => {
    const onShowLast = vi.fn();
    const none: RunLogFailures = {
      ...failures,
      groups: [],
      total: 0,
      last_failure: { run_id: "r", agent: "orders", reasoner: "process_order", status: "failed", cause_id: "a", cause: "boom", at: "2026-12-05T10:00:00Z" },
    };
    render(<FailingSummary data={none} loading={false} open={false} onToggle={() => {}} onShowLast={onShowLast} />);
    expect(screen.getByText("No failures in range")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Show/ }));
    expect(onShowLast).toHaveBeenCalledTimes(1);
  });

  it("reads the stored choice safely, carrying over the old Reasoners fold", () => {
    expect(readPanel()).toBeNull();
    localStorage.setItem("agentfield.runs.reasonersOpen", "1");
    expect(readPanel()).toBe("reasoners");
    localStorage.setItem(PANEL_KEY, "none");
    expect(readPanel()).toBeNull();
    localStorage.setItem(PANEL_KEY, "bogus");
    expect(readPanel()).toBeNull();
    vi.spyOn(localStorage, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(readPanel()).toBeNull();
  });
});
