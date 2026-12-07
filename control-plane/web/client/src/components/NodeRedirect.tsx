import { Navigate, useLocation, useParams } from "react-router";

/** The old `/nodes/:nodeId` link lands on that node's page in Agents (`/agents?node=…`), keeping its query string. */
export function NodeRedirect() {
  const { nodeId } = useParams();
  const { search } = useLocation();
  const params = new URLSearchParams(search);
  if (nodeId) params.set("node", nodeId);
  const query = params.toString();
  return <Navigate to={query ? `/agents?${query}` : "/agents"} replace />;
}
