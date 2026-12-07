import { describe, expect, it } from "vitest";
import type { AccessPolicy } from "@/services/accessPoliciesApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import {
  approvalEffect,
  componentsText,
  describeRule,
  groupByTarget,
  pairVerdict,
  ruleText,
  tagMatches,
} from "@/components/authorization/accessModel";

// Shapes taken from the order-mesh demo config (control-plane/config/agentfield.order-mesh.yaml).
const rule = (p: Partial<AccessPolicy> & { id: number }): AccessPolicy => ({
  name: `rule ${p.id}`,
  caller_tags: [],
  target_tags: [],
  allow_functions: [],
  deny_functions: [],
  action: "allow",
  priority: 100,
  enabled: true,
  created_at: "",
  updated_at: "",
  ...p,
});
const agent = (id: string, tags: string[], status = "ready"): AgentTagSummary => ({
  agent_id: id,
  proposed_tags: tags,
  approved_tags: status === "pending_approval" ? [] : tags,
  lifecycle_status: status,
  registered_at: "2026-11-08T22:04:32Z",
  components: { reasoners: [{ id: "a", kind: "reasoner", proposed_tags: [], approved_tags: [] }], skills: [], sessions: [] },
});

const policies = [
  rule({ id: 3, caller_tags: ["accounts-payable"], target_tags: ["payments"], allow_functions: ["pay_*"], constraints: { amount: { operator: "<=", value: 50000 } } }),
  rule({ id: 48, caller_tags: ["support"], target_tags: ["refunds"], allow_functions: ["issue_refund"], constraints: { amount: { operator: "<=", value: 500 } } }),
  rule({ id: 4, caller_tags: ["accounts-payable", "payments"], target_tags: ["notify"], allow_functions: ["*"], priority: 50 }),
  rule({ id: 5, caller_tags: ["*"], target_tags: ["payments"], deny_functions: ["*"], action: "deny", priority: 10 }),
  rule({ id: 36, caller_tags: ["*"], target_tags: ["pricing"], allow_functions: ["override_*"], deny_functions: ["override_*"], action: "deny", priority: 150 }),
];
const agents = [
  agent("accounts-payable", ["accounts-payable"]),
  agent("support-service", ["support"]),
  agent("notifier", ["notify"]),
  agent("order-orchestrator", ["orchestrator"]),
  agent("payments", ["payments", "refunds"], "pending_approval"),
];

describe("accessModel", () => {
  it("matches tag patterns the way the server does", () => {
    expect(tagMatches("*", "x")).toBe(true);
    expect(tagMatches("pay*", "payments")).toBe(true);
    expect(tagMatches("*ments", "payments")).toBe(true);
    expect(tagMatches("Payments", "payments")).toBe(true);
    expect(tagMatches("pay", "payments")).toBe(false);
  });

  it("reads a rule as a sentence with its limit", () => {
    expect(ruleText(describeRule(policies[0], agents))).toBe("accounts-payable may call payments: pay_*, when amount ≤ 50,000");
  });

  it("reads a deny rule narrowed by an allow list as refusing those functions", () => {
    const r = describeRule(policies[4], agents);
    expect(r.allow).toBe(false);
    expect(r.functions).toEqual(["override_*"]);
    expect(r.callers.any).toBe(true);
  });

  it("groups rules by the agent being called, highest priority first, any-target last", () => {
    const groups = groupByTarget(policies, agents);
    const pay = groups.find((g) => g.key === "payments");
    expect(pay?.rules.map((r) => r.policy.id)).toEqual([3, 5]);
    expect(pay?.waiting).toBe(true);
  });

  it("lets a call through when an allow rule outranks a blanket deny", () => {
    const v = pairVerdict(["accounts-payable"], ["payments", "refunds"], policies);
    expect(v.kind).toBe("some");
    expect(v.kind === "some" && v.functions).toEqual(["pay_*"]);
    expect(pairVerdict(["orchestrator"], ["payments"], policies).kind).toBe("denied");
  });

  it("says what approving a waiting agent opens", () => {
    const pay = agents[4];
    const effect = approvalEffect(pay, pay.proposed_tags, policies, agents);
    expect(effect.callers.map((e) => e.agent).sort()).toEqual(["accounts-payable", "support-service"]);
    expect(effect.calls.map((e) => e.agent)).toEqual(["notifier"]);
    expect(effect.calls[0].verdict.kind).toBe("all");
    expect(effect.callers.every((e) => !e.viaAny)).toBe(true);
  });

  it("drops a refused tag from the effect", () => {
    const pay = agents[4];
    const effect = approvalEffect(pay, ["payments"], policies, agents);
    expect(effect.callers.map((e) => e.agent)).toEqual(["accounts-payable"]);
  });

  it("writes components as text plus a unit", () => {
    expect(componentsText(agents[0].components)).toBe("1 reasoner");
  });
});
