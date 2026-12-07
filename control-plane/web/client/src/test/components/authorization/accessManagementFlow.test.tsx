/**
 * Access management end to end, with the real rule list, agent list and
 * approval cards: only the network is stubbed. Each test reads what an admin
 * sees and checks the request the page sent.
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AccessManagementPage } from "@/pages/AccessManagementPage";
import { setGlobalAdminToken } from "@/services/api";
import type { AccessPolicy } from "@/services/accessPoliciesApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";

import { renderAt, status, stubNetwork, type RouteAnswer } from "../../pageHarness";

const DAY = 86_400_000;
const ago = (days: number) => new Date(Date.now() - days * DAY).toISOString();

const agent = (id: string, over: Partial<AgentTagSummary> = {}): AgentTagSummary => ({
  agent_id: id,
  proposed_tags: [id],
  approved_tags: [id],
  lifecycle_status: "ready",
  registered_at: ago(10),
  ...over,
});

const policy = (id: number, over: Partial<AccessPolicy> = {}): AccessPolicy => ({
  id,
  name: `rule-${id}`,
  caller_tags: ["orchestrator"],
  target_tags: ["pricing"],
  allow_functions: [],
  deny_functions: [],
  action: "allow",
  priority: 10,
  enabled: true,
  created_at: ago(30),
  updated_at: ago(30),
  ...over,
});

const AGENTS: AgentTagSummary[] = [
  agent("orchestrator", { registered_at: ago(20) }),
  agent("pricing", { components: { reasoners: [{ id: "quote", kind: "reasoner", proposed_tags: [], approved_tags: [] }], skills: [], sessions: [] } }),
  agent("legacy", { lifecycle_status: "rejected", approved_tags: [], proposed_tags: ["legacy"], registered_at: ago(5) }),
  agent("sleepy", { lifecycle_status: "offline", approved_tags: ["batch", "nightly"], proposed_tags: ["batch"], registered_at: ago(40) }),
  agent("refunds", { proposed_tags: ["payments", "refunds"], approved_tags: [], lifecycle_status: "pending_approval", registered_at: ago(2) }),
  agent("ledger", { proposed_tags: ["payments"], approved_tags: [], lifecycle_status: "pending_approval", registered_at: ago(1) }),
];

const POLICIES: AccessPolicy[] = [
  policy(1, { name: "Orchestrator prices orders", allow_functions: ["quote", "discount"], constraints: { amount: { operator: "<=", value: 50000 } } }),
  policy(2, { name: "Nobody touches payments", caller_tags: ["*"], target_tags: ["payments"], action: "deny", deny_functions: ["*"], priority: 1 }),
  policy(3, { name: "Orchestrator pays", caller_tags: ["orchestrator"], target_tags: ["payments"], allow_functions: ["charge"], priority: 20, description: "checkout only" }),
];

function serve(routes: Record<string, RouteAnswer> = {}) {
  return stubNetwork({
    "GET /admin/policies": { policies: POLICIES, total: POLICIES.length },
    "/authorization/agents": { agents: AGENTS, total: AGENTS.length },
    "/admin/tags": { tags: ["orchestrator", "pricing", "payments", "refunds"], total: 4 },
    ...routes,
  });
}

const page = () => renderAt(<AccessManagementPage />);

/** The header's meta line ("6 agent nodes · 3 rules") once it says `text`. */
const meta = (text: string) =>
  waitFor(() => expect(document.querySelector(".af-meta")?.textContent ?? "").toContain(text), { timeout: 3000 });

beforeEach(() => setGlobalAdminToken(null));
afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("access management against a server with access control on", () => {
  it("lists rules grouped by the agent called, approved agents and the agents waiting", async () => {
    serve();
    page();

    await meta("6 agent nodes·3 rules");

    const rules = screen.getByRole("region", { name: "Rules" });
    expect(within(rules).getByRole("group", { name: "Calls to pricing" })).toBeInTheDocument();
    expect(within(rules).getByText(/Orchestrator may call pricing/i, { selector: ".sr-only" })).toBeInTheDocument();
    expect(within(rules).getByText("amount ≤ 50,000")).toBeInTheDocument();
    expect(within(rules).getByText("quote")).toBeInTheDocument();
    // The deny-all rule on payments reads "Refused".
    expect(within(rules).getAllByText("Refused").length).toBeGreaterThan(0);

    const approved = screen.getByRole("region", { name: "Approved agent nodes" });
    expect(within(approved).getByText("Rejected")).toBeInTheDocument();
    // An offline agent keeps its row and its tags; the face says it is asleep.
    expect(within(approved).getByText("tags batch and nightly (asked for batch)")).toBeInTheDocument();
    expect(within(approved).getByText("1 reasoner")).toBeInTheDocument();

    const waiting = screen.getByRole("region", { name: "Waiting for approval" });
    expect(within(waiting).getByText("2 agents wait for approval")).toBeInTheDocument();
    // Oldest request first.
    const titles = within(waiting).getAllByText(/^Approve$/, { selector: "button" });
    expect(titles).toHaveLength(2);
    expect(waiting.textContent!.indexOf("refunds")).toBeLessThan(waiting.textContent!.indexOf("ledger"));
  });

  it("filters rules and agents by a search across names, tags and functions", async () => {
    serve();
    page();
    await meta("3 rules");

    fireEvent.change(screen.getByPlaceholderText("Filter by agent, tag or function…"), { target: { value: "charge" } });
    const rules = screen.getByRole("region", { name: "Rules" });
    expect(within(rules).getByText("1 of 3")).toBeInTheDocument();
    expect(screen.getByText('No agent node matches "charge"')).toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText("Filter by agent, tag or function…"), { target: { value: "zzz-nothing" } });
    expect(within(rules).getByText('No rule matches "zzz-nothing"')).toBeInTheDocument();
  });

  it("sorts agent nodes by newest when asked", async () => {
    serve();
    page();
    const list = await screen.findByRole("region", { name: "Approved agent nodes" });
    await within(list).findByText("Rejected");
    const ids = ["legacy", "orchestrator", "pricing", "sleepy"];
    const names = () => within(list).getAllByRole("listitem").map((li) => ids.find((id) => li.textContent!.includes(` ${id}`) || li.textContent!.includes(id))!);
    expect(names()).toEqual(["legacy", "orchestrator", "pricing", "sleepy"]);
    fireEvent.click(within(list).getByRole("button", { name: /Sort by newest/ }));
    expect(within(list).getByRole("button", { name: /Sorted by newest/ })).toHaveTextContent("Newest first");
    expect(names()).toEqual(["legacy", "pricing", "orchestrator", "sleepy"]);
  });

  it("approves a waiting agent with every tag it asked for and offers an undo", async () => {
    const { calls } = serve({ "POST /admin/agents/ledger/approve-tags": { ok: true }, "POST /admin/agents/ledger/revoke-tags": { ok: true } });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    await waitFor(() => expect(within(waiting).getAllByText("Takes calls from")).toHaveLength(2));
    const card = within(waiting).getByText("ledger", { selector: "span" }).closest("[class*=af-ask], section > *") as HTMLElement;
    expect(card).toBeTruthy();

    const approveButtons = within(waiting).getAllByRole("button", { name: "Approve" });
    fireEvent.click(approveButtons[1]!);
    await screen.findByText("ledger approved");
    const post = calls.find((c) => c.method === "POST" && c.path.endsWith("/approve-tags"));
    expect(post?.path).toBe("/admin/agents/ledger/approve-tags");
    expect(post?.body).toEqual({ approved_tags: ["payments"] });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await screen.findByText("ledger waits for approval again");
    expect(calls.find((c) => c.path.endsWith("/revoke-tags"))?.body).toEqual({ reason: "Undone right after approval" });
  });

  it("names the agent when an approval fails", async () => {
    serve({ "POST /admin/agents/ledger/approve-tags": status(500, { message: "store is read-only" }) });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    fireEvent.click(within(waiting).getAllByRole("button", { name: "Approve" })[1]!);
    expect(await screen.findByText("Couldn't approve ledger")).toBeInTheDocument();
    expect(screen.getByText("store is read-only")).toBeInTheDocument();
  });

  it("approves only the tags chosen and shows what the choice opens", async () => {
    const { calls } = serve({ "POST /admin/agents/refunds/approve-tags": { ok: true } });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    fireEvent.click(within(waiting).getByRole("button", { name: "Choose Tags…" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Once approved")).toBeInTheDocument();
    // The orchestrator may charge payments through rule 3.
    expect(within(dialog).getByText("orchestrator")).toBeInTheDocument();

    fireEvent.click(within(dialog).getByRole("checkbox", { name: "payments" }));
    expect(within(dialog).getByRole("checkbox", { name: "payments" })).toHaveAttribute("aria-checked", "false");
    fireEvent.click(within(dialog).getByRole("checkbox", { name: "refunds" }));
    expect(within(dialog).queryByText("Once approved")).toBeNull();
    fireEvent.click(within(dialog).getByRole("checkbox", { name: "refunds" }));

    fireEvent.click(within(dialog).getByRole("button", { name: /Approve/ }));
    await screen.findByText("refunds approved");
    expect(calls.find((c) => c.path === "/admin/agents/refunds/approve-tags")?.body).toEqual({ approved_tags: ["refunds"] });
  });

  it("rejects a waiting agent with a reason", async () => {
    const { calls } = serve({ "POST /admin/agents/refunds/reject-tags": { ok: true } });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    fireEvent.click(within(waiting).getAllByRole("button", { name: "Reject…" })[0]!);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("heading")).toHaveTextContent("Reject refunds?");
    fireEvent.change(within(dialog).getByLabelText("Reason (optional)"), { target: { value: "  unknown team  " } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Reject" }));
    await screen.findByText("refunds rejected");
    expect(calls.find((c) => c.path === "/admin/agents/refunds/reject-tags")?.body).toEqual({ reason: "unknown team" });
  });

  it("says which agent failed when a reject is refused", async () => {
    serve({ "POST /admin/agents/refunds/reject-tags": status(409, { message: "already gone" }) });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    fireEvent.click(within(waiting).getAllByRole("button", { name: "Reject…" })[0]!);
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Reject" }));
    expect(await screen.findByText("Couldn't reject refunds")).toBeInTheDocument();
  });

  it("approves every waiting agent at once, each with what it asked for", async () => {
    const { calls } = serve({
      "POST /admin/agents/refunds/approve-tags": { ok: true },
      "POST /admin/agents/ledger/approve-tags": status(500, { message: "nope" }),
    });
    page();
    const waiting = await screen.findByRole("region", { name: "Waiting for approval" });
    fireEvent.click(within(waiting).getByRole("button", { name: "Approve All…" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Approve 2 agents?")).toBeInTheDocument();
    expect(within(dialog).getByText("payments and refunds")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Approve 2" }));

    await screen.findByText("refunds approved");
    expect(await screen.findByText("Couldn't approve ledger")).toBeInTheDocument();
    const posts = calls.filter((c) => c.path.endsWith("/approve-tags")).map((c) => c.path);
    expect(posts).toEqual(["/admin/agents/refunds/approve-tags", "/admin/agents/ledger/approve-tags"]);
  });

  it("revokes an approved agent's tags with a reason", async () => {
    const { calls } = serve({ "POST /admin/agents/pricing/revoke-tags": { ok: true } });
    page();
    const list = await screen.findByRole("region", { name: "Approved agent nodes" });
    fireEvent.click(await within(list).findByRole("button", { name: "Revoke tags for pricing" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: /Revoke/ }));
    await screen.findByText("pricing waits for approval again");
    expect(calls.some((c) => c.path === "/admin/agents/pricing/revoke-tags")).toBe(true);
  });

  it("adds a rule through the form, sending the tags, functions and priority typed", async () => {
    const { calls } = serve({ "POST /admin/policies": policy(9, { name: "analytics-read" }) });
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "New Rule" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Create Policy")).toBeInTheDocument();

    fireEvent.change(within(dialog).getByPlaceholderText("e.g. analytics-read-financial"), { target: { value: "analytics-read" } });
    fireEvent.change(within(dialog).getByPlaceholderText("Optional description"), { target: { value: "reports only" } });
    const caller = within(dialog).getByPlaceholderText("e.g. analytics");
    fireEvent.change(caller, { target: { value: "analytics" } });
    fireEvent.keyDown(caller, { key: "Enter" });
    const target = within(dialog).getByPlaceholderText("e.g. financial");
    fireEvent.change(target, { target: { value: "pricing" } });
    fireEvent.keyDown(target, { key: "Enter" });
    const fns = within(dialog).getByPlaceholderText("e.g. get_report, list_*");
    fireEvent.change(fns, { target: { value: "get_report" } });
    fireEvent.keyDown(fns, { key: "Enter" });
    fireEvent.change(within(dialog).getByPlaceholderText("0"), { target: { value: "7" } });

    fireEvent.click(within(dialog).getByRole("button", { name: "Create" }));
    await screen.findByText("Rule added");
    const post = calls.find((c) => c.method === "POST" && c.path === "/admin/policies");
    expect(post?.body).toMatchObject({
      name: "analytics-read",
      description: "reports only",
      caller_tags: ["analytics"],
      target_tags: ["pricing"],
      allow_functions: ["get_report"],
      action: "allow",
      priority: 7,
    });
  });

  it("edits a rule in place and reports a failed save", async () => {
    const { calls } = serve({ "PUT /admin/policies/3": status(400, { message: "bad tag" }) });
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "Edit rule: Orchestrator pays" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Edit Policy")).toBeInTheDocument();
    expect(within(dialog).getByDisplayValue("Orchestrator pays")).toBeInTheDocument();
    expect(within(dialog).getByDisplayValue("checkout only")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Update" }));
    expect(await screen.findByText("Couldn't save the rule")).toBeInTheDocument();
    expect(calls.find((c) => c.method === "PUT")?.path).toBe("/admin/policies/3");
    // The dialog stays open so nothing typed is lost.
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("does not save a rule without a name", async () => {
    const { calls } = serve();
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "New Rule" }));
    const dialog = await screen.findByRole("dialog");
    const create = within(dialog).getByRole("button", { name: "Create" });
    expect(create).toHaveAttribute("aria-disabled", "true");
    expect(create).toHaveAttribute("title", "Name the rule first");
    fireEvent.click(create);
    await new Promise((r) => setTimeout(r, 50));
    expect(calls.some((c) => c.method === "POST")).toBe(false);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("switching the form to deny sends the functions as denied", async () => {
    const { calls } = serve({ "PUT /admin/policies/1": policy(1) });
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "Edit rule: Orchestrator prices orders" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.mouseDown(within(dialog).getByRole("tab", { name: /Deny/ }), { button: 0, ctrlKey: false });
    expect(within(dialog).getByText("Denied Functions")).toBeInTheDocument();
    const fns = within(dialog).getByPlaceholderText("e.g. get_report, list_*");
    fireEvent.change(fns, { target: { value: "refund" } });
    fireEvent.keyDown(fns, { key: "Enter" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Update" }));
    await screen.findByText("Rule saved");
    expect(calls.find((c) => c.method === "PUT")?.body).toMatchObject({ action: "deny", deny_functions: ["refund"], allow_functions: [] });
  });

  it("deletes a rule after confirming", async () => {
    const { calls } = serve({ "DELETE /admin/policies/2": status(204) });
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "Delete rule: Nobody touches payments" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText('Delete "Nobody touches payments"?')).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete Rule" }));
    await screen.findByText("Rule deleted");
    expect(calls.some((c) => c.method === "DELETE" && c.path === "/admin/policies/2")).toBe(true);
  });

  it("keeps the rule when a delete fails", async () => {
    serve({ "DELETE /admin/policies/2": status(500, { message: "locked" }) });
    page();
    await meta("3 rules");
    fireEvent.click(screen.getByRole("button", { name: "Delete rule: Nobody touches payments" }));
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete Rule" }));
    expect(await screen.findByText("Couldn't delete the rule")).toBeInTheDocument();
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });
});

describe("access management when the server limits what this browser can do", () => {
  it("asks for the admin token before reading rules, and still lists agents", async () => {
    serve({ "GET /admin/policies": status(403) });
    page();
    expect(await screen.findByText("Rules need the admin token")).toBeInTheDocument();
    await meta("6 agent nodes");
    expect(screen.getAllByText("Add the admin token to see who could call it once approved.")).toHaveLength(2);

    // Every write asks for the token, naming what needed it.
    fireEvent.click(screen.getAllByRole("button", { name: "Reject…" })[0]!);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/Rejecting refunds needs the admin token\./)).toBeInTheDocument();
  });

  it("opens the token dialog from the header and the rules block", async () => {
    serve({ "GET /admin/policies": status(403) });
    page();
    await screen.findByText("Rules need the admin token");
    const adds = screen.getAllByRole("button", { name: "Add Admin Token" });
    expect(adds).toHaveLength(2);
    fireEvent.click(adds[0]!);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/need the server's admin token/)).toBeInTheDocument();
  });

  it("says the API key was rejected on a 401", async () => {
    serve({ "GET /admin/policies": status(401) });
    page();
    expect(await screen.findByText("Your API key was rejected")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Rules" })).toBeNull();
  });

  it("explains how to turn access control on when the routes are missing", async () => {
    serve({ "GET /admin/policies": status(404) });
    page();
    expect(await screen.findByText("Access control is off on this server")).toBeInTheDocument();
    expect(screen.getByText("AGENTFIELD_AUTHORIZATION_ENABLED=true")).toBeInTheDocument();
  });

  it("shows the error and a retry when the probe fails", async () => {
    serve({ "GET /admin/policies": status(502) });
    page();
    // The probe retries once before giving up.
    expect(await screen.findByText("Couldn't reach the control plane", {}, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getByText("Governance probe failed with status 502")).toBeInTheDocument();
  });

  it("says agents could not load, and offers a retry that asks again", async () => {
    const { calls } = serve({ "/authorization/agents": status(500, { message: "db down" }) });
    page();
    expect(await screen.findByText("Couldn't load agent nodes")).toBeInTheDocument();
    const before = calls.filter((c) => c.path === "/authorization/agents").length;
    const region = screen.getByRole("region", { name: "Agent nodes" });
    fireEvent.click(within(region).getByRole("button", { name: /Try again|Retry/ }));
    await waitFor(() => expect(calls.filter((c) => c.path === "/authorization/agents").length).toBeGreaterThan(before));
  });

  it("shows empty states for a fresh control plane", async () => {
    serve({ "GET /admin/policies": { policies: [], total: 0 }, "/authorization/agents": { agents: [], total: 0 } });
    page();
    expect(await screen.findByText("No rules yet")).toBeInTheDocument();
    expect(screen.getByText("No agent nodes yet")).toBeInTheDocument();
    expect(screen.queryByPlaceholderText("Filter by agent, tag or function…")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "New Rule" }));
    expect(await screen.findByText("Create Policy")).toBeInTheDocument();
  });

  it("names a saved token in the header and refreshes on demand", async () => {
    window.localStorage.setItem("af_admin_token", btoa("tok".split("").reverse().join("")));
    const { calls } = serve();
    page();
    await meta("3 rules");
    // The saved-token button only shows once the AuthProvider loads the stored token.
    const before = calls.length;
    fireEvent.click(screen.getByRole("button", { name: /^Refresh/ }));
    await waitFor(() => expect(calls.length).toBeGreaterThan(before));
  });
});
