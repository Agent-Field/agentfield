/*
 * The Access page's reading of rules and agent tags, kept pure so every view (sentences, the map, the approval
 * card) says the same thing. Matching follows the control plane's EvaluateAccess
 * (internal/services/access_policy_service.go): rules run highest priority first and the first one that matches
 * decides; an empty tag list or "*" matches any agent; a function on a rule's deny list is refused before its allow
 * list is read; an allow list narrows which calls the rule matches.
 */
import type { AccessPolicy } from "@/services/accessPoliciesApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import { getAgentTagRowStatus } from "@/lib/governanceUtils";

const norm = (t: string) => t.trim().toLowerCase();

/** The server's tag pattern: "*", "prefix*", "*suffix", or an exact tag. */
export function tagMatches(pattern: string, tag: string): boolean {
  const p = norm(pattern);
  const t = norm(tag);
  if (p === "*") return true;
  if (p.endsWith("*")) return t.startsWith(p.slice(0, -1));
  if (p.startsWith("*")) return t.endsWith(p.slice(1));
  return p === t;
}

/** True when a rule's tag list matches the agent's tags (an empty list matches anyone). */
export function tagsIntersect(ruleTags: string[] | null | undefined, agentTags: string[]): boolean {
  if (!ruleTags || ruleTags.length === 0) return true;
  return ruleTags.some((p) => agentTags.some((t) => tagMatches(p, t)));
}

export const isAnyTags = (tags: string[] | null | undefined) => !tags || tags.length === 0 || tags.some((t) => norm(t) === "*");

/** The tags an agent is checked with today: approved tags. A waiting agent holds none until someone approves it. */
export function grantedTags(agent: AgentTagSummary): string[] {
  return agent.approved_tags ?? [];
}

export function isPending(agent: AgentTagSummary) {
  return getAgentTagRowStatus(agent) === "pending_approval";
}

export function sortRules(policies: AccessPolicy[]): AccessPolicy[] {
  return [...policies].sort((a, b) => b.priority - a.priority || a.id - b.id);
}

// ── Who a tag list names ─────────────────────────────────────────────────────────────────────────────

export interface Party {
  /** Matches every agent. */
  any: boolean;
  /** Agents that hold one of the tags now. */
  agents: string[];
  /** Agents that asked for one of the tags and wait for approval. */
  waiting: string[];
  /** Tags no agent holds or asks for. */
  unheld: string[];
  tags: string[];
}

export function resolveParty(tags: string[] | null | undefined, agents: AgentTagSummary[]): Party {
  const list = tags ?? [];
  if (isAnyTags(list)) return { any: true, agents: [], waiting: [], unheld: [], tags: list };
  const holders = agents.filter((a) => !isPending(a) && tagsIntersect(list, grantedTags(a))).map((a) => a.agent_id);
  const waiting = agents.filter((a) => isPending(a) && tagsIntersect(list, a.proposed_tags ?? [])).map((a) => a.agent_id);
  const unheld = list.filter(
    (p) => !agents.some((a) => [...grantedTags(a), ...(isPending(a) ? a.proposed_tags ?? [] : [])].some((t) => tagMatches(p, t))),
  );
  return { any: false, agents: holders, waiting, unheld, tags: list };
}

// ── A rule as a sentence ─────────────────────────────────────────────────────────────────────────────

export interface RuleSentence {
  policy: AccessPolicy;
  allow: boolean;
  callers: Party;
  targets: Party;
  /** The functions the rule speaks about; null means every function. */
  functions: string[] | null;
  /** Functions an allow rule still refuses. */
  except: string[];
  /** Readable limits, such as "amount ≤ 50,000". */
  limits: string[];
}

const isAllFns = (fns: string[] | null | undefined) => !fns || fns.length === 0 || fns.includes("*");

function formatValue(v: string | number) {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) && String(v).trim() !== "" ? n.toLocaleString("en-US") : String(v);
}

export function describeLimits(policy: AccessPolicy): string[] {
  const c = policy.constraints ?? {};
  const op: Record<string, string> = { "<=": "≤", ">=": "≥", "==": "=", "!=": "≠", "<": "<", ">": ">" };
  return Object.entries(c).map(([field, k]) => `${field} ${op[k.operator] ?? k.operator} ${formatValue(k.value)}`);
}

export function describeRule(policy: AccessPolicy, agents: AgentTagSummary[]): RuleSentence {
  const allow = policy.action === "allow";
  const allowFns = policy.allow_functions ?? [];
  const denyFns = policy.deny_functions ?? [];
  let functions: string[] | null;
  let except: string[] = [];
  if (allow) {
    functions = isAllFns(allowFns) ? null : allowFns;
    except = isAllFns(denyFns) && denyFns.length ? ["*"] : denyFns;
  } else if (isAllFns(denyFns) && denyFns.length) {
    functions = null;
  } else if (allowFns.length) {
    // A deny rule with an allow list only matches those calls, and refuses them; its deny list is refused too.
    functions = [...new Set([...allowFns, ...denyFns])];
  } else {
    functions = null;
  }
  return {
    policy,
    allow,
    callers: resolveParty(policy.caller_tags, agents),
    targets: resolveParty(policy.target_tags, agents),
    functions,
    except,
    limits: describeLimits(policy),
  };
}

/** "orchestrator, support-service" / "any agent" / "agents tagged refunds". */
export function partyText(p: Party, opts: { capital?: boolean } = {}): string {
  const cap = (s: string) => (opts.capital ? s.charAt(0).toUpperCase() + s.slice(1) : s);
  if (p.any) return cap("any agent");
  const names = [...p.agents, ...p.waiting];
  // Agent names are identifiers: never capitalised.
  if (names.length) return names.length > 3 ? `${names.slice(0, 2).join(", ")} and ${names.length - 2} more` : listText(names);
  return cap(`agents tagged ${listText(p.unheld.length ? p.unheld : p.tags)}`);
}

export function listText(items: string[], conj = "and"): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} ${conj} ${items[items.length - 1]}`;
}

/** The whole sentence as plain text, for screen readers, search and copy. */
export function ruleText(r: RuleSentence): string {
  const fn = r.functions ? listText(r.functions, "or") : "anything";
  const parts = [
    `${partyText(r.callers, { capital: true })} ${r.allow ? "may call" : "may not call"} ${partyText(r.targets)}`,
    r.functions || !r.allow ? `: ${fn}` : "",
    r.except.length ? `, except ${listText(r.except, "or")}` : "",
    r.limits.length ? `, when ${listText(r.limits)}` : "",
  ];
  return parts.join("");
}

// ── Groups: who can call each agent ──────────────────────────────────────────────────────────────────

export interface RuleGroup {
  key: string;
  /** The agent (or tag) these rules protect. */
  label: string;
  /** Agents in the group that wait for approval. */
  waiting: boolean;
  tags: string[];
  rules: RuleSentence[];
}

/** Rules grouped by what they protect (their target), each group in the order the server reads them. */
export function groupByTarget(policies: AccessPolicy[], agents: AgentTagSummary[]): RuleGroup[] {
  const groups = new Map<string, RuleGroup>();
  for (const p of sortRules(policies)) {
    const r = describeRule(p, agents);
    const key = r.targets.any ? "*" : [...r.targets.tags].map(norm).sort().join(",");
    let g = groups.get(key);
    if (!g) {
      g = {
        key,
        label: r.targets.any ? "Any agent" : partyText(r.targets),
        waiting: !r.targets.any && r.targets.agents.length === 0 && r.targets.waiting.length > 0,
        tags: r.targets.tags,
        rules: [],
      };
      groups.set(key, g);
    }
    g.rules.push(r);
  }
  return [...groups.values()].sort((a, b) => (a.key === "*" ? 1 : b.key === "*" ? -1 : a.label.localeCompare(b.label)));
}

// ── One caller, one target: what the rules let through ───────────────────────────────────────────────

export type PairVerdict =
  /** The first matching rule allows every call. */
  | { kind: "all"; rule: AccessPolicy }
  /** Some calls are allowed (an allow rule with a function list or a limit), before any blanket refusal. */
  | { kind: "some"; functions: string[]; rules: AccessPolicy[] }
  /** A rule refuses every call. */
  | { kind: "denied"; rule: AccessPolicy }
  /** No rule speaks about this pair. */
  | { kind: "none" };

export function pairVerdict(callerTags: string[], targetTags: string[], policies: AccessPolicy[]): PairVerdict {
  const fns: string[] = [];
  const rules: AccessPolicy[] = [];
  for (const p of sortRules(policies)) {
    if (!p.enabled) continue;
    if (!tagsIntersect(p.caller_tags, callerTags) || !tagsIntersect(p.target_tags, targetTags)) continue;
    const allowFns = p.allow_functions ?? [];
    const denyFns = p.deny_functions ?? [];
    const blanketDeny = isAllFns(denyFns) && denyFns.length > 0;
    if (p.action === "deny") {
      if (allowFns.length === 0 || blanketDeny) return rules.length ? { kind: "some", functions: fns, rules } : { kind: "denied", rule: p };
      continue; // A deny rule narrowed to some functions leaves the others to the next rule.
    }
    if (blanketDeny) continue;
    const limited = Object.keys(p.constraints ?? {}).length > 0;
    if (isAllFns(allowFns) && !limited && denyFns.length === 0) {
      return rules.length ? { kind: "some", functions: [...fns, "*"], rules: [...rules, p] } : { kind: "all", rule: p };
    }
    rules.push(p);
    fns.push(...(isAllFns(allowFns) ? ["*"] : allowFns));
  }
  return rules.length ? { kind: "some", functions: [...new Set(fns)], rules } : { kind: "none" };
}

// ── What approving an agent changes ──────────────────────────────────────────────────────────────────

export interface EffectEntry {
  agent: string;
  verdict: PairVerdict;
  /** Only rules open to any agent let this through; no rule names the tags. */
  viaAny: boolean;
}

function verdictRules(v: PairVerdict): AccessPolicy[] {
  return v.kind === "all" ? [v.rule] : v.kind === "some" ? v.rules : [];
}

export interface ApprovalEffect {
  /** Agents that may call it once approved, with the functions they may call. */
  callers: EffectEntry[];
  /** Agents it may call once approved. */
  calls: EffectEntry[];
  /** Rules that name one of the tags. */
  rules: AccessPolicy[];
}

export function approvalEffect(agent: AgentTagSummary, tags: string[], policies: AccessPolicy[], agents: AgentTagSummary[]): ApprovalEffect {
  const others = agents.filter((a) => a.agent_id !== agent.agent_id && !isPending(a));
  const entry = (name: string, verdict: PairVerdict, side: "caller" | "target"): EffectEntry => ({
    agent: name,
    verdict,
    viaAny: verdictRules(verdict).every((p) => isAnyTags(side === "caller" ? p.caller_tags : p.target_tags)),
  });
  const open = (v: PairVerdict) => v.kind === "all" || v.kind === "some";
  const callers = others
    .map((o) => entry(o.agent_id, pairVerdict(grantedTags(o), tags, policies), "target"))
    .filter((x) => open(x.verdict));
  const calls = others
    .map((o) => entry(o.agent_id, pairVerdict(tags, grantedTags(o), policies), "caller"))
    .filter((x) => open(x.verdict));
  const rules = sortRules(policies).filter(
    (p) => (!isAnyTags(p.caller_tags) && tagsIntersect(p.caller_tags, tags)) || (!isAnyTags(p.target_tags) && tagsIntersect(p.target_tags, tags)),
  );
  return { callers, calls, rules };
}

/** "pay_*" / "anything" for a verdict's functions. */
export function verdictFunctions(v: PairVerdict): string {
  if (v.kind === "all") return "anything";
  if (v.kind === "some") return v.functions.includes("*") ? "anything" : listText(v.functions, "or");
  return "";
}

/** Components as a sentence: "10 reasoners", "2 reasoners · 1 skill". */
export function componentsText(c: AgentTagSummary["components"]): string {
  if (!c) return "";
  const part = (n: number, one: string) => (n ? `${n} ${n === 1 ? one : `${one}s`}` : "");
  return [part(c.reasoners?.length ?? 0, "reasoner"), part(c.skills?.length ?? 0, "skill"), part(c.sessions?.length ?? 0, "session")]
    .filter(Boolean)
    .join(" · ");
}
