import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { RunLogView } from "@/components/runDetail/RunLogView";
import { buildTrace } from "@/components/runDetail/traceModel";

vi.mock("@tanstack/react-virtual", () => ({
  useVirtualizer: ({ count, estimateSize }: { count: number; estimateSize: () => number }) => ({
    getVirtualItems: () => Array.from({ length: count }, (_, index) => ({ index, key: index, start: index * estimateSize(), size: estimateSize() })),
    getTotalSize: () => count * estimateSize(),
    scrollToIndex: () => {},
  }),
}));

const T0 = Date.parse("2026-12-04T19:38:28.000Z");
const at = (ms: number) => new Date(T0 + ms).toISOString();

vi.mock("@/services/runLogApi", () => ({
  fetchRunLogLines: vi.fn(async () => ({
    run_id: "run_1",
    lines: [
      { event_id: 1, at: at(4), level: "debug", source: "sdk", message: "Cross-agent call to: payments.pay_vendor", execution_id: "ap", agent_node_id: "accounts-payable", reasoner: "submit_invoice" },
      { event_id: 2, at: at(12), level: "warning", source: "sdk", message: "payment refused", execution_id: "ap", agent_node_id: "accounts-payable", reasoner: "submit_invoice" },
      { event_id: 3, at: at(20), level: "info", source: "sdk", message: "screened vendor", execution_id: "cv", agent_node_id: "compliance", reasoner: "screen_vendor" },
    ],
  })),
}));

function model() {
  const step = (id: string, parent: string | undefined, agent: string, reasoner: string, start: number, ms: number) => ({
    execution_id: id,
    parent_execution_id: parent,
    agent_node_id: agent,
    reasoner_id: reasoner,
    status: "succeeded",
    started_at: at(start),
    duration_ms: ms,
    workflow_depth: parent ? 1 : 0,
  });
  return buildTrace([
    step("root", undefined, "intake", "process_invoice", 0, 300),
    step("ap", "root", "accounts-payable", "submit_invoice", 2, 30),
    step("cv", "root", "compliance", "screen_vendor", 18, 10),
  ])!;
}

describe("RunLogView", () => {
  it("interleaves every call's lines by time, filters by level, and selects a line's call", async () => {
    const onSelect = vi.fn();
    const onShowInTimeline = vi.fn();
    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient()}>
          <RunLogView runId="run_1" model={model()} live={false} selectedId={null} onSelect={onSelect} onShowInTimeline={onShowInTimeline} />
        </QueryClientProvider>
      </MemoryRouter>,
    );
    await waitFor(() => expect(screen.getAllByRole("option").length).toBe(3));
    const texts = screen.getAllByRole("option").map((o) => o.textContent ?? "");
    expect(texts[0]).toContain("0.004s");
    expect(texts[0]).toContain("submit_invoice");
    expect(texts[2]).toContain("screen_vendor");

    fireEvent.click(screen.getAllByRole("option")[2]);
    expect(onSelect).toHaveBeenCalledWith("cv");
    expect(onShowInTimeline).not.toHaveBeenCalled();

    // T on the active line, or the line's own button, switches to the Timeline with its call.
    fireEvent.keyDown(screen.getByRole("listbox"), { key: "t" });
    expect(onShowInTimeline).toHaveBeenLastCalledWith("cv");
    fireEvent.click(screen.getAllByRole("button", { name: "Show in timeline (T)" })[0]);
    expect(onShowInTimeline).toHaveBeenLastCalledWith("ap");
    expect(screen.getByRole("link", { name: /Open in Logs/ }).getAttribute("href")).toContain("/logs?run=run_1");

    fireEvent.change(screen.getByLabelText("Find in the run's logs"), { target: { value: "refused" } });
    expect(screen.getAllByRole("option").length).toBe(1);
    expect(screen.getByRole("status").textContent).toContain("1 of 3");
  });
});
