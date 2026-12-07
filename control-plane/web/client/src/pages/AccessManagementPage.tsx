import { useMemo, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";

import { AdminTokenButton, AdminTokenDialog } from "@/components/authorization/AdminTokenControl";
import { AgentList } from "@/components/authorization/AgentList";
import { PendingApprovals } from "@/components/authorization/PendingApprovals";
import { RuleList } from "@/components/authorization/RuleList";
import { isPending } from "@/components/authorization/accessModel";
import { EmptyState, ErrorState, PageHeader, SkelRows } from "@/components/kit/Kit";
import { SearchBar } from "@/components/ui/SearchBar";
import { useAuth } from "@/contexts/AuthContext";
import {
  ACCESS_MANAGEMENT_QUERY_KEY,
  useAgentTagSummaries,
  useAccessAdminRoutesProbe,
  useAccessPolicies,
} from "@/hooks/queries";
import { cn } from "@/lib/utils";

const asError = (e: unknown) => (e ? (e instanceof Error ? e : new Error(String(e))) : null);

export function AccessManagementPage() {
  const queryClient = useQueryClient();
  const { adminToken } = useAuth();

  const probeQuery = useAccessAdminRoutesProbe();
  const access = probeQuery.data;
  const adminRoutesAvailable = access === "open" || access === "token-required";
  const tokenRequired = access === "token-required";
  // Admin calls work now: the routes exist, and either no token is enforced or this browser has one to send.
  const canAdmin = adminRoutesAvailable && (!tokenRequired || !!adminToken);
  const needsToken = tokenRequired && !adminToken;

  const policiesQuery = useAccessPolicies(probeQuery.isSuccess && canAdmin);
  const tagsQuery = useAgentTagSummaries();
  const policies = policiesQuery.data ?? [];
  const agents = tagsQuery.data ?? [];

  const [query, setQuery] = useState("");
  const [tokenOpen, setTokenOpen] = useState(false);
  const [tokenReason, setTokenReason] = useState<string | null>(null);

  const pending = useMemo(() => agents.filter(isPending), [agents]);
  const settled = useMemo(() => agents.filter((a) => !isPending(a)), [agents]);

  const refresh = () => void queryClient.invalidateQueries({ queryKey: [ACCESS_MANAGEMENT_QUERY_KEY] });
  const needToken = (reason: string) => {
    setTokenReason(reason || null);
    setTokenOpen(true);
  };
  const fetching = probeQuery.isFetching || policiesQuery.isFetching || tagsQuery.isFetching;
  const rulesLoading = probeQuery.isLoading || (canAdmin && policiesQuery.isLoading);

  const meta = [
    tagsQuery.isSuccess ? `${agents.length} agent ${agents.length === 1 ? "node" : "nodes"}` : null,
    canAdmin && policiesQuery.isSuccess ? `${policies.length} ${policies.length === 1 ? "rule" : "rules"}` : null,
  ];

  const header = (
    <PageHeader
      title="Access management"
      meta={meta}
      actions={
        <>
          <AdminTokenButton access={access} saved={!!adminToken} onOpen={() => needToken("")} />
          <button
            type="button"
            className="af-icon-btn"
            aria-label={fetching ? "Refreshing" : "Refresh"}
            aria-disabled={fetching || undefined}
            title={fetching ? "Refreshing…" : "Refresh"}
            onClick={() => !fetching && refresh()}
          >
            <RefreshCw aria-hidden className={cn("size-4", fetching && "motion-safe:animate-spin")} />
          </button>
        </>
      }
    />
  );

  // The server can't be read, or has no access control turned on: say so in place of everything else.
  let blocked: ReactNode = null;
  if (probeQuery.isError) {
    blocked = <ErrorState title="Couldn't reach the control plane" reason={asError(probeQuery.error)?.message ?? "Check your API key and network."} onRetry={refresh} />;
  } else if (access === "unauthorized") {
    blocked = <ErrorState title="Your API key was rejected" reason="Sign in again with a current key. The admin token isn't involved in this error." />;
  } else if (probeQuery.isSuccess && !adminRoutesAvailable) {
    blocked = (
      <EmptyState title="Access control is off on this server">
        Rules and tag approvals appear here once it's on. Set <code className="font-mono">AGENTFIELD_AUTHORIZATION_ENABLED=true</code> (and{" "}
        <code className="font-mono">AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN</code> for production), or{" "}
        <code className="font-mono">features.did.authorization</code> in <code className="font-mono">agentfield.yaml</code>. See{" "}
        <a className="underline" href="/api/v1/agentic/kb/articles/identity/tag-authorization" target="_blank" rel="noreferrer">
          tag-based authorization
        </a>
        .
      </EmptyState>
    );
  }

  const pendingBlock = (
    <PendingApprovals
      pending={pending}
      agents={agents}
      policies={policies}
      rulesKnown={canAdmin && policiesQuery.isSuccess}
      rulesNote={
        needsToken
          ? "Add the admin token to see who could call it once approved."
          : policiesQuery.isError
            ? "Rules didn't load, so what approving changes can't be shown."
            : undefined
      }
      canAdmin={canAdmin}
      onNeedToken={needToken}
      onChanged={refresh}
    />
  );

  const ruleProps = {
    policies,
    agents,
    loading: rulesLoading,
    error: asError(policiesQuery.error),
    needsToken,
    canAdmin,
    onNeedToken: needToken,
    onRetry: () => void policiesQuery.refetch(),
    onChanged: refresh,
  };
  const agentProps = {
    agents: settled,
    loading: tagsQuery.isLoading,
    error: asError(tagsQuery.error),
    canAdmin,
    onNeedToken: needToken,
    onRetry: () => void tagsQuery.refetch(),
    onChanged: refresh,
  };

  const search = (
    <SearchBar
      value={query}
      onChange={setQuery}
      placeholder="Filter by agent, tag or function…"
      size="sm"
      wrapperClassName="w-full max-w-md"
    />
  );

  const content = (
    <div className="flex flex-col gap-8">
      {agents.length || policies.length ? search : null}
      <RuleList {...ruleProps} query={query} />
      <AgentList {...agentProps} query={query} title={pending.length ? "Approved agent nodes" : "Agent nodes"} />
    </div>
  );

  return (
    <div className="flex flex-col gap-6">
      {header}
      {probeQuery.isLoading ? (
        <SkelRows count={6} label="Loading access" />
      ) : blocked ? (
        blocked
      ) : (
        <>
          {pendingBlock}
          {content}
        </>
      )}
      <AdminTokenDialog
        open={tokenOpen}
        onOpenChange={(o) => {
          setTokenOpen(o);
          if (!o) setTokenReason(null);
        }}
        access={access}
        reason={tokenReason}
        onTokenSet={refresh}
      />
    </div>
  );
}

export default AccessManagementPage;
