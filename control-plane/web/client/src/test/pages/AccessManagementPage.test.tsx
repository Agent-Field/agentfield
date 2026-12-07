import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { AccessManagementPage } from "@/pages/AccessManagementPage";

const pending = {
  agent_id: "agent-pending",
  proposed_tags: ["alpha"],
  approved_tags: [],
  lifecycle_status: "pending_approval",
  registered_at: "2026-04-01T00:00:00Z",
};
const ready = {
  agent_id: "agent-ready",
  proposed_tags: ["beta"],
  approved_tags: ["beta"],
  lifecycle_status: "ready",
  registered_at: "2026-04-02T00:00:00Z",
};

const pageState = vi.hoisted(() => ({
  adminToken: "admin-token" as string | null,
  invalidateQueries: vi.fn(),
  probeQuery: {} as Record<string, unknown>,
  policiesQuery: {} as Record<string, unknown>,
  tagsQuery: {} as Record<string, unknown>,
}));

vi.mock("@/contexts/AuthContext", () => ({
  useAuth: () => ({ adminToken: pageState.adminToken }),
}));

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({ invalidateQueries: pageState.invalidateQueries }),
}));

vi.mock("@/hooks/queries", () => ({
  ACCESS_MANAGEMENT_QUERY_KEY: "access-management",
  useAccessAdminRoutesProbe: () => pageState.probeQuery,
  useAccessPolicies: () => pageState.policiesQuery,
  useAgentTagSummaries: () => pageState.tagsQuery,
}));

vi.mock("@/components/authorization/AdminTokenControl", () => ({
  AdminTokenButton: ({ access, saved, onOpen }: { access?: string; saved: boolean; onOpen: () => void }) =>
    access === "token-required" || saved ? (
      <button type="button" onClick={onOpen}>
        {saved ? "Admin token" : "Add Admin Token"}
      </button>
    ) : null,
  AdminTokenDialog: ({ open, reason, onTokenSet }: { open: boolean; reason: string | null; onTokenSet: () => void }) =>
    open ? (
      <div role="dialog">
        <p>{reason ?? "no reason"}</p>
        <button type="button" onClick={onTokenSet}>
          Save token
        </button>
      </div>
    ) : null,
}));

vi.mock("@/components/authorization/PendingApprovals", () => ({
  PendingApprovals: ({
    pending: list,
    canAdmin,
    rulesKnown,
    rulesNote,
    onNeedToken,
  }: {
    pending: Array<{ agent_id: string }>;
    canAdmin: boolean;
    rulesKnown: boolean;
    rulesNote?: string;
    onNeedToken: (r: string) => void;
  }) => (
    <div>
      <div>Pending: {list.map((a) => a.agent_id).join(",") || "none"}</div>
      <div>Pending can admin: {String(canAdmin)}</div>
      <div>Rules known: {String(rulesKnown)}</div>
      <div>Rules note: {rulesNote ?? "none"}</div>
      <button type="button" onClick={() => onNeedToken("Approving needs the admin token.")}>
        Approve without token
      </button>
    </div>
  ),
}));

vi.mock("@/components/authorization/RuleList", () => ({
  RuleList: ({
    policies,
    needsToken,
    canAdmin,
    error,
    onRetry,
    onChanged,
  }: {
    policies: unknown[];
    needsToken: boolean;
    canAdmin: boolean;
    error: Error | null;
    onRetry: () => void;
    onChanged: () => void;
  }) => (
    <div>
      <div>Rules count: {policies.length}</div>
      <div>Rules need token: {String(needsToken)}</div>
      <div>Rules can admin: {String(canAdmin)}</div>
      <div>Rules error: {error?.message ?? "none"}</div>
      <button type="button" onClick={onRetry}>
        Retry rules
      </button>
      <button type="button" onClick={onChanged}>
        Rules changed
      </button>
    </div>
  ),
}));

vi.mock("@/components/authorization/AgentList", () => ({
  AgentList: ({ agents, title }: { agents: Array<{ agent_id: string }>; title: string }) => (
    <div>
      <div>Agent list: {title}</div>
      <div>Agents: {agents.map((a) => a.agent_id).join(",") || "none"}</div>
    </div>
  ),
}));

vi.mock("lucide-react", async (importOriginal) => ({
  ...(await importOriginal<typeof import("lucide-react")>()),
  RefreshCw: () => <span>refresh-icon</span>,
}));

describe("AccessManagementPage", () => {
  beforeEach(() => {
    pageState.adminToken = "admin-token";
    pageState.invalidateQueries.mockReset();
    pageState.probeQuery = { data: "token-required", isLoading: false, isSuccess: true, isError: false, isFetching: false, error: null };
    pageState.policiesQuery = {
      data: [{ id: 1, name: "policy-a" }],
      isLoading: false,
      isSuccess: true,
      isFetching: false,
      isError: false,
      error: null,
      refetch: vi.fn(),
    };
    pageState.tagsQuery = {
      data: [pending, ready],
      isLoading: false,
      isSuccess: true,
      isFetching: false,
      isError: false,
      error: null,
      refetch: vi.fn(),
    };
  });

  it("puts the waiting agent first and lists the rest as approved", () => {
    render(<AccessManagementPage />);

    expect(screen.getByRole("heading", { name: "Access management" })).toBeTruthy();
    expect(screen.getByText("Pending: agent-pending")).toBeTruthy();
    expect(screen.getByText("Rules known: true")).toBeTruthy();
    expect(screen.getByText("Rules count: 1")).toBeTruthy();
    expect(screen.getByText("Agent list: Approved agent nodes")).toBeTruthy();
    expect(screen.getByText("Agents: agent-ready")).toBeTruthy();
    expect(screen.getByText(/2 agent nodes/)).toBeTruthy();
    expect(screen.getByText(/1 rule\b/)).toBeTruthy();
  });

  it("titles the list plainly when nothing waits", () => {
    pageState.tagsQuery.data = [ready];
    render(<AccessManagementPage />);

    expect(screen.getByText("Pending: none")).toBeTruthy();
    expect(screen.getByText("Agent list: Agent nodes")).toBeTruthy();
  });

  it("refreshes every access query from the header and after a change", () => {
    render(<AccessManagementPage />);

    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    fireEvent.click(screen.getByRole("button", { name: "Rules changed" }));
    fireEvent.click(screen.getByRole("button", { name: "Retry rules" }));

    expect(pageState.invalidateQueries).toHaveBeenCalledTimes(2);
    expect(pageState.invalidateQueries).toHaveBeenCalledWith({ queryKey: ["access-management"] });
    expect(pageState.policiesQuery.refetch).toHaveBeenCalledTimes(1);
  });

  it("asks for the admin token in a dialog, with the reason, when the server needs one", () => {
    pageState.adminToken = null;
    render(<AccessManagementPage />);

    expect(screen.getByText("Rules need token: true")).toBeTruthy();
    expect(screen.getByText("Pending can admin: false")).toBeTruthy();
    expect(screen.getByText("Rules note: Add the admin token to see who could call it once approved.")).toBeTruthy();
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Approve without token" }));
    expect(screen.getByText("Approving needs the admin token.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Save token" }));
    expect(pageState.invalidateQueries).toHaveBeenCalledTimes(1);
  });

  it("opens the token dialog from the header control", () => {
    pageState.adminToken = null;
    render(<AccessManagementPage />);

    fireEvent.click(screen.getByRole("button", { name: "Add Admin Token" }));
    expect(screen.getByRole("dialog")).toBeTruthy();
    expect(screen.getByText("no reason")).toBeTruthy();
  });

  it("shows no token control when the server enforces none and none is saved", () => {
    pageState.probeQuery.data = "open";
    pageState.adminToken = null;
    render(<AccessManagementPage />);

    expect(screen.queryByRole("button", { name: /admin token/i })).toBeNull();
    expect(screen.getByText("Rules can admin: true")).toBeTruthy();
  });

  it("says why approval effects are missing when rules fail to load", () => {
    pageState.policiesQuery = { ...pageState.policiesQuery, data: undefined, isSuccess: false, isError: true, error: new Error("boom") };
    render(<AccessManagementPage />);

    expect(screen.getByText("Rules error: boom")).toBeTruthy();
    expect(screen.getByText("Rules note: Rules didn't load, so what approving changes can't be shown.")).toBeTruthy();
  });

  it("explains how to turn access control on when the server has it off", () => {
    pageState.probeQuery.data = "unavailable";
    render(<AccessManagementPage />);

    expect(screen.getByText("Access control is off on this server")).toBeTruthy();
    expect(screen.getByText("AGENTFIELD_AUTHORIZATION_ENABLED=true")).toBeTruthy();
    expect(screen.getByRole("link", { name: "tag-based authorization" }).getAttribute("href")).toBe(
      "/api/v1/agentic/kb/articles/identity/tag-authorization",
    );
    expect(screen.queryByText(/Pending:/)).toBeNull();
  });

  it("names an API key problem instead of showing access data", () => {
    pageState.probeQuery.data = "unauthorized";
    render(<AccessManagementPage />);

    expect(screen.getByText("Your API key was rejected")).toBeTruthy();
    expect(screen.queryByText(/Rules count/)).toBeNull();
  });
});
